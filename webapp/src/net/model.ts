/**
 * What the search and the UI need from a policy-value network, whatever its architecture
 * (`mlp.ts`, `resnet.ts`; `load.ts` picks one from the manifest written by
 * webapp/tools/export_model.py).
 */

export interface Manifest {
  name: string; game: string; arch?: "mlp" | "resnet"; obs_shape: number[]; action_size: number; n_params: number;
  tensors: { name: string; shape: number[]; offset: number; length: number }[];
  hidden?: number; n_layers?: number;                                                       // mlp
  channels?: number; n_blocks?: number; value_hidden?: number; norm?: "rms" | "none"; head_relu?: boolean; eps?: number;  // resnet
  source?: { checkpoint?: string; iteration?: number | null; version?: number | null; run?: string };
}

export interface Activations {
  input: Float32Array;
  hidden: Float32Array[];       // after each trunk stage (MLP: a layer's units; resnet: a block's C x n x n feature map)
  policyLogits: Float32Array;
  policy: Float32Array;         // masked softmax
  value: number;                // tanh
}

/** One forward-pass stage, yielded so the UI can animate the computation. */
export interface NetStep { layer: number; label: string; acts: Activations }

export interface PolicyValueModel {
  readonly manifest: Manifest;
  readonly nParams: number;
  describe(): string;
  /** Yields after each trunk stage and once for the heads; returns the finished activations. */
  forwardSteps(x: Float32Array, mask: Uint8Array | boolean[]): Generator<NetStep, Activations>;
  forward(x: Float32Array, mask: Uint8Array | boolean[]): Activations;
}

/** Runs a step generator to the end. */
export function runSteps(g: Generator<NetStep, Activations>): Activations {
  let r = g.next();
  while (!r.done) r = g.next();
  return r.value;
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

/** Tensor lookup by name in the manifest's weight blob. */
export function tensorGetter(manifest: Manifest, bin: ArrayBuffer): (name: string) => { data: Float32Array; shape: number[] } {
  const f32 = new Float32Array(bin);
  return (name: string) => {
    const t = manifest.tensors.find((x) => x.name === name);
    if (!t) throw new Error(`tensor ${name} missing from the ${manifest.game} model`);
    return { data: f32.subarray(t.offset / 4, t.offset / 4 + t.length), shape: t.shape };
  };
}
