import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createRequire } from "node:module";
import { afterEach, describe, expect, it, vi } from "vitest";

const require = createRequire(import.meta.url);
const singleTurn = require(
  "../src/main/runtime/transport/single-turn-text-translation.cjs",
) as {
  isSingleTurnTextTranslator: (options?: Record<string, unknown>) => boolean;
  buildSingleTurnGlossarySystemMessage: (
    options: Record<string, unknown>,
  ) => string;
  requestSingleTurnFixedBlockTranslation: (
    server: { baseUrl: string },
    options: Record<string, unknown>,
    context: { plan: unknown; requestSummary: Record<string, unknown> },
    requestStartedAt: number,
  ) => Promise<{ outputText: string }>;
};
const { requestTranslation } = require(
  "../src/main/runtime/transport/translation-request.cjs",
) as {
  requestTranslation: (
    server: { baseUrl: string },
    options: Record<string, unknown>,
  ) => Promise<{ requestBody: Record<string, unknown>; outputText: string }>;
};
const { parseRegionSingleItem, normalizeRegionSingleItem } = require(
  "../src/main/runtime/overlay-parser.cjs",
) as {
  parseRegionSingleItem: (text: string) => { item: unknown | null };
  normalizeRegionSingleItem: (payload: { item: unknown | null }) => Array<{
    jp: string;
    ko: string;
    bbox: { x: number; y: number; w: number; h: number };
  }>;
};

const TINY_PNG_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII=";
const tempDirs: string[] = [];

function createTempImage(): string {
  const dir = mkdtempSync(join(tmpdir(), "cmt-single-turn-"));
  tempDirs.push(dir);
  const imagePath = join(dir, "crop.png");
  writeFileSync(imagePath, Buffer.from(TINY_PNG_BASE64, "base64"));
  return imagePath;
}

describe("single-turn text translation (ja-ko-vn)", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    while (tempDirs.length > 0) {
      const dir = tempDirs.pop();
      if (dir) rmSync(dir, { recursive: true, force: true });
    }
  });

  it("activates only for openai-api ja-ko-vn models", () => {
    expect(
      singleTurn.isSingleTurnTextTranslator({
        modelProvider: "openai-api",
        apiModel: "ja-ko-vn-12b-v2",
      }),
    ).toBe(true);
    expect(
      singleTurn.isSingleTurnTextTranslator({
        modelProvider: "openai-api",
        apiModel: "gpt-5.5",
      }),
    ).toBe(false);
    expect(
      singleTurn.isSingleTurnTextTranslator({
        modelProvider: "gemma",
        apiModel: "ja-ko-vn-12b-v2",
      }),
    ).toBe(false);
  });

  it("formats glossary and character names as source=target pairs", () => {
    const system = singleTurn.buildSingleTurnGlossarySystemMessage({
      workContext: {
        styleGuide: {
          glossary: [
            { source: "冬の海", target: "겨울 바다" },
            { source: "skip", target: "무시", omitFromPrompt: true },
          ],
          characters: [
            {
              displayName: "사토코",
              targetName: "사토코",
              sourceNames: ["聡子", "聡子さん"],
            },
          ],
        },
      },
    });
    expect(system).toBe("冬の海=겨울 바다,聡子=사토코,聡子さん=사토코");
  });

  it("translates planned blocks via text-only single-turn chat completions", async () => {
    const requests: Array<Record<string, unknown>> = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
      const parsed = JSON.parse(String(init?.body ?? "{}")) as Record<
        string,
        unknown
      >;
      requests.push(parsed);
      const messages = parsed.messages as Array<{
        role: string;
        content: string;
      }>;
      const user = messages[messages.length - 1]?.content ?? "";
      return new Response(
        JSON.stringify({
          choices: [{ message: { content: `KO:${user}` } }],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    const plan = {
      version: 6 as const,
      blocks: [
        {
          blockId: "B1",
          representativeId: 1,
          candidateIds: [1],
          directionVoterCandidateIds: [1],
          jp: "…はい",
          direction: "vertical" as const,
          bbox: { x1: 10, y1: 20, x2: 50, y2: 80 },
          confidence: 0.95,
          soundCandidate: false,
          ordinaryOnly: true,
          fragments: [],
        },
        {
          blockId: "B2",
          representativeId: 2,
          candidateIds: [2],
          directionVoterCandidateIds: [2],
          jp: "おはよう",
          direction: "vertical" as const,
          bbox: { x1: 100, y1: 20, x2: 150, y2: 80 },
          confidence: 0.92,
          soundCandidate: false,
          ordinaryOnly: true,
          fragments: [],
        },
      ],
    };

    const result = await singleTurn.requestSingleTurnFixedBlockTranslation(
      { baseUrl: "http://127.0.0.1:8087/v1" },
      {
        modelProvider: "openai-api",
        apiModel: "ja-ko-vn-12b-v2",
        apiTemperature: 0.1,
        apiTopP: 0.95,
        maxTokens: 32768,
        workContext: {
          styleGuide: {
            glossary: [{ source: "おはよう", target: "좋은 아침" }],
            characters: [],
          },
        },
      },
      { plan, requestSummary: {} },
      Date.now(),
    );

    expect(requests).toHaveLength(2);
    expect(requests[0].max_tokens).toBe(1024);
    expect(requests[0].messages).toEqual([
      { role: "system", content: "おはよう=좋은 아침" },
      { role: "user", content: "…はい" },
    ]);
    const payload = JSON.parse(result.outputText) as {
      items: Array<{ id: number; jp: string; ko: string }>;
    };
    expect(payload.items).toHaveLength(2);
    expect(payload.items[0].ko).toBe("KO:…はい");
    expect(payload.items[1].ko).toBe("KO:おはよう");
  });

  it("routes region crop translation through text-only single-turn transport without image_url", async () => {
    const requests: Array<Record<string, unknown>> = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
      const parsed = JSON.parse(String(init?.body ?? "{}")) as Record<
        string,
        unknown
      >;
      requests.push(parsed);
      return new Response(
        JSON.stringify({
          choices: [{ message: { content: "잠깐 기다려!" } }],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    const imagePath = createTempImage();
    const result = await requestTranslation(
      { baseUrl: "http://127.0.0.1:8087/v1" },
      {
        modelProvider: "openai-api",
        apiModel: "ja-ko-vn-12b-v2",
        regionCropMode: true,
        imagePath,
        imageWidth: 400,
        imageHeight: 500,
        ocrPipeline: "hayai",
        ocrBboxResult: {
          hints: [
            {
              id: 1,
              x1: 40,
              y1: 50,
              x2: 360,
              y2: 450,
              ocrText: "ちょっと待って！",
              score: 0.96,
              orientation: "vertical",
              geometryLocked: true,
            },
          ],
          noTextDetected: false,
          textEvidenceCount: 1,
          diagnostics: [{ provider: "region-context", cropHintCount: 1 }],
        },
      },
    );

    expect(requests).toHaveLength(1);
    expect(JSON.stringify(requests[0])).not.toContain("image_url");
    expect(requests[0].messages).toEqual([
      { role: "user", content: "ちょっと待って！" },
    ]);
    const parsed = parseRegionSingleItem(result.outputText);
    const normalized = normalizeRegionSingleItem(parsed);
    expect(normalized).toHaveLength(1);
    expect(normalized[0]?.jp).toBe("ちょっと待って！");
    expect(normalized[0]?.ko).toBe("잠깐 기다려!");
    expect(normalized[0]?.bbox).toEqual({ x: 100, y: 100, w: 800, h: 800 });
  });

  it("merges multiple region crop OCR hints into one region single-item payload", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
      const parsed = JSON.parse(String(init?.body ?? "{}")) as {
        messages: Array<{ content: string }>;
      };
      const text = parsed.messages[parsed.messages.length - 1]?.content ?? "";
      return new Response(
        JSON.stringify({
          choices: [{ message: { content: `번역:${text}` } }],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    const imagePath = createTempImage();
    const result = await requestTranslation(
      { baseUrl: "http://127.0.0.1:8087/v1" },
      {
        modelProvider: "openai-api",
        apiModel: "ja-ko-vn-12b-v2",
        regionCropMode: true,
        imagePath,
        imageWidth: 1000,
        imageHeight: 1000,
        ocrPipeline: "hayai",
        ocrBboxResult: {
          hints: [
            {
              id: 1,
              x1: 100,
              y1: 100,
              x2: 400,
              y2: 300,
              ocrText: "おはよう",
              score: 0.95,
              orientation: "vertical",
              geometryLocked: true,
            },
            {
              id: 2,
              x1: 500,
              y1: 200,
              x2: 900,
              y2: 800,
              ocrText: "元気？",
              score: 0.94,
              orientation: "vertical",
              geometryLocked: true,
            },
          ],
          noTextDetected: false,
          textEvidenceCount: 2,
          diagnostics: [],
        },
      },
    );

    const normalized = normalizeRegionSingleItem(
      parseRegionSingleItem(result.outputText),
    );
    expect(normalized).toHaveLength(1);
    expect(normalized[0]?.jp).toBe("おはよう\n元気？");
    expect(normalized[0]?.ko).toBe("번역:おはよう\n번역:元気？");
    expect(normalized[0]?.bbox).toEqual({ x: 100, y: 100, w: 800, h: 700 });
  });

  it("returns item:null without HTTP requests when region crop has no OCR hints", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const imagePath = createTempImage();
    const result = await requestTranslation(
      { baseUrl: "http://127.0.0.1:8087/v1" },
      {
        modelProvider: "openai-api",
        apiModel: "ja-ko-vn-12b-v2",
        regionCropMode: true,
        imagePath,
        imageWidth: 400,
        imageHeight: 500,
        ocrPipeline: "hayai",
        ocrBboxResult: {
          hints: [],
          noTextDetected: false,
          textEvidenceCount: 0,
          diagnostics: [],
        },
      },
    );

    expect(fetchSpy).not.toHaveBeenCalled();
    expect(parseRegionSingleItem(result.outputText)).toEqual({ item: null });
  });

  it("handles sound effect translation and dialogue-free pages without sending images", async () => {
    const requests: Array<Record<string, unknown>> = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
      const parsed = JSON.parse(String(init?.body ?? "{}")) as Record<
        string,
        unknown
      >;
      requests.push(parsed);
      return new Response(
        JSON.stringify({ choices: [{ message: { content: "쾅!" } }] }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    const sfxResult = await requestTranslation(
      { baseUrl: "http://127.0.0.1:8087/v1" },
      {
        modelProvider: "openai-api",
        apiModel: "ja-ko-vn-12b-v2",
        soundEffectTranslationMode: true,
        soundEffectTranslationRegions: [
          {
            regionId: "sfx-1",
            bbox: { x: 0.1, y: 0.1, w: 0.2, h: 0.2 },
            recognizedText: "ドン",
            detectorConfidence: 0.91,
          },
        ],
        ocrBboxResult: {
          hints: [],
          noTextDetected: true,
          textEvidenceCount: 0,
          diagnostics: [],
        },
      },
    );

    expect(requests).toHaveLength(1);
    expect(JSON.stringify(requests[0])).not.toContain("image_url");
    expect(JSON.parse(sfxResult.outputText)).toEqual({
      items: [
        {
          regionId: "sfx-1",
          verdict: "sound",
          confirmedSource: "ドン",
          translation: "쾅!",
          confidence: 0.91,
        },
      ],
    });

    const emptySfx = await requestTranslation(
      { baseUrl: "http://127.0.0.1:8087/v1" },
      {
        modelProvider: "openai-api",
        apiModel: "ja-ko-vn-12b-v2",
        soundEffectTranslationMode: true,
        soundEffectTranslationRegions: [
          {
            regionId: "sfx-2",
            bbox: { x: 0.1, y: 0.1, w: 0.2, h: 0.2 },
            recognizedText: "",
            detectorConfidence: 0.8,
          },
        ],
        ocrBboxResult: {
          hints: [],
          noTextDetected: true,
          textEvidenceCount: 0,
          diagnostics: [],
        },
      },
    );
    expect(requests).toHaveLength(1);
    expect(JSON.parse(emptySfx.outputText)).toEqual({
      items: [
        {
          regionId: "sfx-2",
          verdict: "uncertain",
          confirmedSource: "",
          translation: "",
          confidence: 0,
        },
      ],
    });

    const noTextPage = await requestTranslation(
      { baseUrl: "http://127.0.0.1:8087/v1" },
      {
        modelProvider: "openai-api",
        apiModel: "ja-ko-vn-12b-v2",
        collectPageContext: true,
        ocrBboxResult: {
          hints: [],
          noTextDetected: true,
          textEvidenceCount: 0,
          diagnostics: [],
        },
      },
    );
    expect(requests).toHaveLength(1);
    expect(noTextPage.outputText).toBe('{"items":[]}');
  });
});
