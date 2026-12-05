import { join } from "node:path";
import { expect, it, vi } from "vitest";
import {
  ensureQwenControlModels,
  ensureQwenStrixHaloModels,
} from "../src/main/inpainting/qwenImageAssets";
import * as downloads from "../src/main/runtimeSupport/modelDownloads";

it("requires the pinned vision projector beside the ControlNet text encoder", async () => {
  const modelDir = "existing-qwen-install";
  const name = "mmproj-Qwen3VL-8B-Instruct-F16.gguf";
  const remote = vi
    .spyOn(downloads, "ensureRemoteFile")
    .mockImplementation(async ({ modelDir, fileName }) =>
      join(modelDir, fileName),
    );
  try {
    const models = await ensureQwenControlModels({ modelDir });
    expect(models.text).toBe(join(modelDir, "Qwen3VL-8B-Instruct-Q4_K_M.gguf"));
    expect(models.vision).toBe(join(modelDir, name));
    expect(remote).toHaveBeenCalledWith(
      expect.objectContaining({
        modelDir,
        fileName: name,
        url: downloads.hfResolveUrl(
          "Qwen/Qwen3-VL-8B-Instruct-GGUF",
          name,
          "f982a07559d4a2f6c8744d840bf6fccab30eea96",
        ),
        expectedTotalBytes: 1_159_029_824,
        expectedSha256:
          "ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38",
      }),
    );
  } finally {
    remote.mockRestore();
  }
});

it("pins Qwen Image 2.1 Turbo Q8_0 GGUF while reusing text, vision, VAE and prior for Strix Halo", async () => {
  const modelDir = "strix-halo-qwen";
  const remote = vi
    .spyOn(downloads, "ensureRemoteFile")
    .mockImplementation(async ({ modelDir, fileName }) =>
      join(modelDir, fileName),
    );
  try {
    const models = await ensureQwenStrixHaloModels({ modelDir });
    expect(models.diffusion).toBe(
      join(modelDir, "qwen-image-2.1-turbo-Q8_0.gguf"),
    );
    expect(models.text).toBe(join(modelDir, "Qwen3VL-8B-Instruct-Q4_K_M.gguf"));
    expect(models.vae).toBe(join(modelDir, "qwen_image_2.1_vae_bf16.safetensors"));
    expect(remote).toHaveBeenCalledWith(
      expect.objectContaining({
        modelDir,
        fileName: "qwen-image-2.1-turbo-Q8_0.gguf",
        url: downloads.hfResolveUrl(
          "unsloth/Qwen-Image-2.1-Turbo-GGUF",
          "qwen-image-2.1-turbo-Q8_0.gguf",
          "bd53e520a64472adaff780da0b2f2d7eb1605e30",
        ),
        expectedTotalBytes: 7_640_860_480,
        expectedSha256:
          "399d2ddc3636f36456e2f5bfa57187da4e38721bc046430317f42a9eab5b1712",
      }),
    );
  } finally {
    remote.mockRestore();
  }
});
