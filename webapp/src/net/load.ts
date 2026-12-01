import { MLP } from "./mlp";
import { Manifest, PolicyValueModel } from "./model";
import { ResNet } from "./resnet";

export function modelFromBuffers(manifest: Manifest, bin: ArrayBuffer): PolicyValueModel {
  return (manifest.arch ?? "mlp") === "resnet" ? ResNet.fromBuffers(manifest, bin) : MLP.fromBuffers(manifest, bin);
}

export async function loadModel(url: string): Promise<PolicyValueModel> {
  const manifest: Manifest = await (await fetch(url)).json();
  const bin = await (await fetch(url.replace(/\.json$/, ".bin"))).arrayBuffer();
  return modelFromBuffers(manifest, bin);
}
