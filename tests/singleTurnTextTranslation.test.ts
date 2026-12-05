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

describe("single-turn text translation (ja-ko-vn)", () => {
  afterEach(() => {
    vi.restoreAllMocks();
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
});
