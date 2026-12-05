import { join } from "node:path";
import type { QwenImageModelPaths } from "./qwenImageAssets";
import { measuredPrintNegative } from "./qwenControlSampling";
import { referenceInstructions } from "./qwenPrintedReference";
import type { nativePrintedStock } from "./qwenPrintedStock";

export const GPU_RESIDENT_WEIGHTS_MIN_MIB = 20 * 1024;

const DEFAULT_RESTORE_INSTRUCTION =
  "Restore the first manga illustration. The lettering has been cleared from the area shown in white in the second image. Finish the underlying artwork using the visible ends of the original pen lines, shading, paper grain and screentone. Preserve the original framing, objects and empty paper. Keep the repaired illustration completely free of text or lettering.";

type NativeModels = Omit<QwenImageModelPaths, "vision"> & { vision?: string };
type NativeAdapter = { directory: string; name: string; strength: number };

export function shouldKeepQwenWeightsOnGpu(
  device: string | undefined,
  encodersOnCpu: boolean,
  totalMemoryMiB: number | undefined,
): boolean {
  return (
    Boolean(device) &&
    !encodersOnCpu &&
    (totalMemoryMiB ?? 0) >= GPU_RESIDENT_WEIGHTS_MIN_MIB
  );
}

function buildNativeContext(
  models: Omit<QwenImageModelPaths, "vision"> & { vision: string },
  encoderDevice: string,
  device?: string,
  keepWeightsOnGpu = false,
) {
  return {
    diffusion_model_path: models.diffusion,
    llm_path: models.text,
    llm_vision_path: models.vision,
    vae_path: models.vae,
    backend: device
      ? `clip=${encoderDevice},vae=${encoderDevice},diffusion=${device}`
      : "clip=cpu,vae=cpu",
    ...(keepWeightsOnGpu && device
      ? { params_backend: `*=${device}`, enable_mmap: false }
      : { params_backend: "*=cpu", max_vram: "3.5", enable_mmap: true }),
    flash_attn_mode: "off,diffusion=on",
    n_threads: 8,
  };
}

export function buildQwenNativeSettings(options: {
  models: NativeModels;
  adapter?: NativeAdapter;
  imagePath: string;
  stencilPath: string;
  size: { width: number; height: number };
  encoderDevice: string;
  device?: string;
  material?: ReturnType<typeof nativePrintedStock>;
  keepWeightsOnGpu?: boolean;
}) {
  const {
    models,
    adapter,
    imagePath,
    stencilPath,
    size,
    encoderDevice,
    device,
    material,
    keepWeightsOnGpu = false,
  } = options;
  if (!models.vision) throw new Error("Qwen 이미지 참조 인코더가 없습니다.");
  return {
    context: buildNativeContext(
      { ...models, vision: models.vision },
      encoderDevice,
      device,
      keepWeightsOnGpu,
    ),
    generation: {
      prompt: material
        ? referenceInstructions[material]
        : DEFAULT_RESTORE_INSTRUCTION,
      negative_prompt:
        (material === "drawnCloth" && measuredPrintNegative(material)) ||
        "letters, Japanese writing, watermark, ghost strokes, residual text, altered pose, duplicated arms, extra fingers",
      width: size.width,
      height: size.height,
      seed: material ? 20 : 42,
      "sample.steps": material ? 28 : 40,
      "sample.guidance.txt_cfg": material ? 2.5 : 3.1,
      "sample.method": "euler",
      ...(material === "drawnCloth" ? { "sample.scheduler": "simple" } : {}),
      "vae_tiling.enabled": true,
      "vae_tiling.tile_size_w": 512,
      "vae_tiling.tile_size_h": 512,
    },
    references: [imagePath, stencilPath],
    ...(adapter
      ? {
          lora: {
            path: join(adapter.directory, adapter.name + ".safetensors"),
            multiplier: adapter.strength,
            is_high_noise: false,
          },
        }
      : {}),
  };
}
