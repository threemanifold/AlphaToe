/**
 * Plain MLP policy-value network, loaded from the manifest + binary written by
 * webapp/tools/export_model.py. The forward pass is exposed layer by layer so the UI can
 * animate it; `Activations` holds every intermediate vector.
 */
import { Activations, Manifest, NetStep, PolicyValueModel, maskedSoftmax, runSteps, tensorGetter } from "./model";

export interface Linear { W: Float32Array; b: Float32Array; out: number; inp: number; }

export class MLP implements PolicyValueModel {
  constructor(readonly manifest: Manifest, readonly trunk: Linear[], readonly policy: Linear, readonly value: Linear) {}

  static fromBuffers(manifest: Manifest, bin: ArrayBuffer): MLP {
    const get = tensorGetter(manifest, bin);
    const lin = (prefix: string): Linear => {
      const W = get(prefix + ".W"), b = get(prefix + ".b");
      return { W: W.data, b: b.data, out: W.shape[0], inp: W.shape[1] };
    };
    const trunkNames = manifest.tensors.filter((t) => t.name.startsWith("trunk") && t.name.endsWith(".W")).map((t) => t.name.slice(0, -2));
    return new MLP(manifest, trunkNames.map(lin), lin("policy"), lin("value"));
  }

  get nParams(): number { return this.manifest.n_params; }
  describe(): string { return `MLP ${this.manifest.n_layers}x${this.manifest.hidden}`; }

  /** Generator version of the forward pass: yields after each layer with the partial activations. */
  *forwardSteps(x: Float32Array, mask: Uint8Array | boolean[]): Generator<NetStep, Activations> {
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

  forward(x: Float32Array, mask: Uint8Array | boolean[]): Activations { return runSteps(this.forwardSteps(x, mask)); }
}

export function linear(l: Linear, x: Float32Array): Float32Array {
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
