import { describe, expect, it } from "vitest";
import { buildPatternPageMask } from "../src/main/inpainting/patternPageMask";
import { makeFilledDetection, makePage } from "./koharuTypographyMask.fixture";

describe("Flux pattern mask peer-protection empty fallback", () => {
  it("falls back to the protected manual region mask when neighbor protection empties typography compositeMask", () => {
    const width = 400;
    const height = 400;
    const bitmap = Buffer.alloc(width * height * 4, 255);
    const basePage = makePage();
    const neighborBlock = {
      ...basePage.blocks[0],
      id: "neighbor-block",
      bbox: { x: 40, y: 100, w: 66, h: 120 },
      bboxSpace: "pixels" as const,
      sourceText: "アキラさん!?",
    };
    const manualBlock = {
      ...basePage.blocks[0],
      id: "manual-block",
      bbox: { x: 104, y: 100, w: 60, h: 120 },
      bboxSpace: "pixels" as const,
      sourceText: "",
    };
    const page = {
      ...basePage,
      width,
      height,
      blocks: [neighborBlock, manualBlock],
    };

    // Koharu only detected text inside neighborBlock slightly overlapping manualBlock's left edge (x=104..106).
    const neighborTextDetection = makeFilledDetection("text", 0, [
      50, 110, 106, 210,
    ]);

    const context = buildPatternPageMask({
      blockId: manualBlock.id,
      page,
      bitmap,
      width,
      height,
      mode: "flux-region",
      conditionOnTypography: false,
      typographySegmentation: {
        imageWidth: width,
        imageHeight: height,
        detections: [neighborTextDetection],
      },
    });

    expect(context.validationBlockIds).toEqual([manualBlock.id]);
    const validationMask = context.validationWindowMasks[0];
    expect(validationMask).toBeDefined();
    const maskedCount = validationMask.data.reduce(
      (sum, value) => sum + (value ? 1 : 0),
      0,
    );
    expect(maskedCount).toBeGreaterThan(0);

    // Neighbor block's protected pixels must remain cleared.
    const { bounds, data } = validationMask;
    let leakedIntoNeighbor = 0;
    for (let y = 0; y < bounds.h; y += 1) {
      const py = bounds.y + y;
      if (
        py < neighborBlock.bbox.y ||
        py >= neighborBlock.bbox.y + neighborBlock.bbox.h
      ) {
        continue;
      }
      for (let x = 0; x < bounds.w; x += 1) {
        const px = bounds.x + x;
        if (
          data[y * bounds.w + x] &&
          px >= neighborBlock.bbox.x &&
          px < neighborBlock.bbox.x + neighborBlock.bbox.w
        ) {
          leakedIntoNeighbor += 1;
        }
      }
    }
    expect(leakedIntoNeighbor).toBe(0);
  });
});
