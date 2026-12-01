/**
 * The AlphaZero residual network (mirrors ResNetPolicyValueNet in agents/network.py), loaded from
 * the manifest + binary written by webapp/tools/export_model.py; tensors keep their PyTorch names.
 *
 * Feature maps are C x n x n in C order. The tower: 3x3 conv -> norm -> ReLU, then blocks of
 * relu(x + norm(conv(relu(norm(conv(x)))))). Norm is per square over the channels (RMS, or none).
 * Heads: policy 1x1 conv to 2 planes -> flatten -> linear to actions; value 1x1 conv to 1 plane
 * -> flatten -> linear -> ReLU -> linear -> tanh; a ReLU after the heads' 1x1 convs only if the
 * manifest says `head_relu`.
 *
 * Each 3x3 conv is an im2col matrix product: the 9 * C_in shifted copies of the input (zero
 * padded) are laid out once, then every output channel is a weighted sum of those rows, with the
 * innermost loop running over the n * n squares.
 */
import { Linear, linear } from "./mlp";
import { Activations, Manifest, NetStep, PolicyValueModel, maskedSoftmax, runSteps, tensorGetter } from "./model";

interface Conv { W: Float32Array; b: Float32Array | null; cout: number; cin: number; k: number }
interface Norm { w: Float32Array; eps: number }
interface Block { conv1: Conv; norm1: Norm | null; conv2: Conv; norm2: Norm | null }

export class ResNet implements PolicyValueModel {
  readonly n: number;
  constructor(readonly manifest: Manifest, readonly stem: Conv, readonly stemNorm: Norm | null, readonly blocks: Block[],
              readonly policyConv: Conv, readonly policyFc: Linear, readonly valueConv: Conv, readonly valueFc1: Linear,
              readonly valueFc2: Linear) {
    this.n = manifest.obs_shape[1];
  }

  static fromBuffers(manifest: Manifest, bin: ArrayBuffer): ResNet {
    const get = tensorGetter(manifest, bin);
    const has = (name: string) => manifest.tensors.some((t) => t.name === name);
    const conv = (prefix: string): Conv => {
      const W = get(prefix + ".weight");
      return { W: W.data, b: has(prefix + ".bias") ? get(prefix + ".bias").data : null, cout: W.shape[0], cin: W.shape[1], k: W.shape[2] };
    };
    const norm = (prefix: string): Norm | null => manifest.norm === "rms" ? { w: get(prefix + ".norm.weight").data, eps: manifest.eps! } : null;
    const lin = (prefix: string): Linear => {
      const W = get(prefix + ".weight");
      return { W: W.data, b: get(prefix + ".bias").data, out: W.shape[0], inp: W.shape[1] };
    };
    // state-dict layout: trunk.0 conv, trunk.1 norm, trunk.2 ReLU, trunk.3.. blocks
    const blocks: Block[] = [];
    for (let i = 0; i < manifest.n_blocks!; i++) {
      const p = `trunk.${3 + i}`;
      blocks.push({ conv1: conv(`${p}.conv1`), norm1: norm(`${p}.norm1`), conv2: conv(`${p}.conv2`), norm2: norm(`${p}.norm2`) });
    }
    return new ResNet(manifest, conv("trunk.0"), norm("trunk.1"), blocks, conv("policy_head.0"), lin("policy_head.4"),
                      conv("value_head.0"), lin("value_head.4"), lin("value_head.6"));
  }

  get nParams(): number { return this.manifest.n_params; }
  describe(): string { return `resnet ${this.blocks.length}x${this.manifest.channels}`; }

  /** Yields after the input conv, after each residual block, and once for the heads. */
  *forwardSteps(x: Float32Array, mask: Uint8Array | boolean[]): Generator<NetStep, Activations> {
    const n2 = this.n * this.n;
    const acts: Activations = { input: x, hidden: [], policyLogits: new Float32Array(0), policy: new Float32Array(0), value: 0 };
    let h = relu(normalize(conv(this.stem, x, this.n), this.stemNorm, n2));
    acts.hidden.push(h);
    yield { layer: 0, label: "input conv", acts };
    for (let i = 0; i < this.blocks.length; i++) {
      const b = this.blocks[i];
      const t = relu(normalize(conv(b.conv1, h, this.n), b.norm1, n2));
      const u = normalize(conv(b.conv2, t, this.n), b.norm2, n2);
      for (let j = 0; j < u.length; j++) u[j] += h[j];
      h = relu(u);
      acts.hidden.push(h);
      yield { layer: i + 1, label: `residual block ${i + 1}`, acts };
    }
    const headAct = this.manifest.head_relu ? relu : (v: Float32Array) => v;
    acts.policyLogits = linear(this.policyFc, headAct(conv(this.policyConv, h, this.n)));
    acts.policy = maskedSoftmax(acts.policyLogits, mask);
    const v1 = relu(linear(this.valueFc1, headAct(conv(this.valueConv, h, this.n))));
    acts.value = Math.tanh(linear(this.valueFc2, v1)[0]);
    yield { layer: this.blocks.length + 1, label: "heads", acts };
    return acts;
  }

  forward(x: Float32Array, mask: Uint8Array | boolean[]): Activations { return runSteps(this.forwardSteps(x, mask)); }
}

/** k x k convolution (k = 1 or 3), stride 1, zero padding k / 2, on C_in x n x n -> C_out x n x n. */
function conv(c: Conv, x: Float32Array, n: number): Float32Array {
  const n2 = n * n, K = c.cin * c.k * c.k, pad = (c.k - 1) / 2;
  // im2col: row (ci, ky, kx) holds input channel ci shifted by (ky - pad, kx - pad), zeros outside
  let cols: Float32Array;
  if (c.k === 1) cols = x;
  else {
    cols = new Float32Array(K * n2);
    for (let ci = 0; ci < c.cin; ci++) for (let ky = 0; ky < c.k; ky++) for (let kx = 0; kx < c.k; kx++) {
      const row = ((ci * c.k + ky) * c.k + kx) * n2, dy = ky - pad, dx = kx - pad;
      for (let r = Math.max(0, -dy); r < Math.min(n, n - dy); r++) {
        const src = ci * n2 + (r + dy) * n + dx, dst = row + r * n;
        for (let q = Math.max(0, -dx); q < Math.min(n, n - dx); q++) cols[dst + q] = x[src + q];
      }
    }
  }
  const y = new Float32Array(c.cout * n2);
  for (let co = 0; co < c.cout; co++) {
    const out = co * n2, wrow = co * K;
    if (c.b) y.fill(c.b[co], out, out + n2);
    for (let k = 0; k < K; k++) {
      const w = c.W[wrow + k];
      if (w === 0) continue;
      const src = k * n2;
      for (let p = 0; p < n2; p++) y[out + p] += w * cols[src + p];
    }
  }
  return y;
}

/** Per-square RMS norm over the channels, in place (nn.RMSNorm over the channel axis). */
function normalize(x: Float32Array, norm: Norm | null, n2: number): Float32Array {
  if (!norm) return x;
  const C = x.length / n2;
  for (let p = 0; p < n2; p++) {
    let ss = 0;
    for (let ch = 0; ch < C; ch++) { const v = x[ch * n2 + p]; ss += v * v; }
    const inv = 1 / Math.sqrt(ss / C + norm.eps);
    for (let ch = 0; ch < C; ch++) x[ch * n2 + p] *= inv * norm.w[ch];
  }
  return x;
}

function relu(x: Float32Array): Float32Array {
  for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0;
  return x;
}
