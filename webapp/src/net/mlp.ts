/**
 * Plain MLP policy-value network, loaded from the manifest + binary written by
 * webapp/tools/export_model.py. The forward pass is exposed layer by layer so the UI can
 * animate it; `Activations` holds every intermediate vector.
 */
export interface Manifest {
  name: string; game: string; obs_shape: number[]; action_size: number; hidden: number; n_layers: number;
  n_params: number; tensors: { name: string; shape: number[]; offset: number; length: number }[];
  source?: { checkpoint?: string; iteration?: number | null; run?: string };
}

export interface Linear { W: Float32Array; b: Float32Array; out: number; inp: number; }

export interface Activations {
  input: Float32Array;
  hidden: Float32Array[];       // after each trunk layer (post-ReLU)
  policyLogits: Float32Array;
  policy: Float32Array;         // masked softmax
  value: number;                // tanh
}

export class MLP {
  constructor(readonly manifest: Manifest, readonly trunk: Linear[], readonly policy: Linear, readonly value: Linear) {}

  static fromBuffers(manifest: Manifest, bin: ArrayBuffer): MLP {
    const f32 = new Float32Array(bin);
    const get = (name: string) => {
      const t = manifest.tensors.find((x) => x.name === name)!;
      return { data: f32.subarray(t.offset / 4, t.offset / 4 + t.length), shape: t.shape };
    };
    const lin = (prefix: string): Linear => {
      const W = get(prefix + ".W"), b = get(prefix + ".b");
      return { W: W.data, b: b.data, out: W.shape[0], inp: W.shape[1] };
    };
    const trunkNames = manifest.tensors.filter((t) => t.name.startsWith("trunk") && t.name.endsWith(".W")).map((t) => t.name.slice(0, -2));
    return new MLP(manifest, trunkNames.map(lin), lin("policy"), lin("value"));
  }

  static async load(url: string): Promise<MLP> {
    const manifest: Manifest = await (await fetch(url)).json();
    const bin = await (await fetch(url.replace(/\.json$/, ".bin"))).arrayBuffer();
    return MLP.fromBuffers(manifest, bin);
  }

  get nParams(): number { return this.manifest.n_params; }
  describe(): string { return `MLP ${this.manifest.n_layers}x${this.manifest.hidden}`; }

  /** Generator version of the forward pass: yields after each layer with the partial activations. */
  *forwardSteps(x: Float32Array, mask: Uint8Array | boolean[]): Generator<{ layer: number; label: string; acts: Activations }, Activations> {
    const acts: Activations = { input: x, hidden: [], policyLogits: new Float32Array(0), policy: new Float32Array(0), value: 0 };
    let h = x;
    for (let i = 0; i < this.trunk.length; i++) {
      h = linearRelu(this.trunk[i], h);
      acts.hidden.push(h);
      yield { layer: i, label: `hidden ${i + 1}`, acts };
    }
    acts.policyLogits = linear(this.policy, h);
    acts.policy = maskedSoftmax(acts.policyLogits, mask);
    acts.value = Math.tanh(linear(this.value, h)[0]);
    yield { layer: this.trunk.length, label: "heads", acts };
    return acts;
  }

  forward(x: Float32Array, mask: Uint8Array | boolean[]): Activations {
    const g = this.forwardSteps(x, mask);
    let r = g.next();
    while (!r.done) r = g.next();
    return r.value;
  }
}

function linear(l: Linear, x: Float32Array): Float32Array {
  const y = new Float32Array(l.out);
  for (let o = 0; o < l.out; o++) {
    let s = l.b[o]; const row = o * l.inp;
    for (let i = 0; i < l.inp; i++) s += l.W[row + i] * x[i];
    y[o] = s;
  }
  return y;
}

function linearRelu(l: Linear, x: Float32Array): Float32Array {
  const y = linear(l, x);
  for (let i = 0; i < y.length; i++) if (y[i] < 0) y[i] = 0;
  return y;
}

export function maskedSoftmax(logits: Float32Array, mask: Uint8Array | boolean[]): Float32Array {
  const p = new Float32Array(logits.length);
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (mask[i] && logits[i] > max) max = logits[i];
  let sum = 0;
  for (let i = 0; i < logits.length; i++) if (mask[i]) { p[i] = Math.exp(logits[i] - max); sum += p[i]; }
  for (let i = 0; i < logits.length; i++) p[i] = mask[i] ? p[i] / sum : 0;
  return p;
}
