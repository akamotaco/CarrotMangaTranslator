// @ts-check

/**
 * Single-turn text-only translation transport for dedicated local translators
 * such as `ja-ko-vn-12b-v2`, which reject image inputs and expect raw source
 * text in `user` with optional `source=target,...` glossary hints in `system`.
 */

const { isOpenAIApiProvider } = require("../simple-page-model-config.cjs");
const { resolveRequestModelName } = require("../simple-page-request-summary.cjs");
const {
  buildFixedBlockOverlayPayload,
} = require("../semantic-ocr/fixed-block-translation.cjs");
const {
  omitGlossaryTermsFromPromptText,
} = require("../prompts/glossary-omission.cjs");
const { runWithApiKeyRetry } = require("./api-key-retry.cjs");
const {
  readChatCompletionResult,
  sendChatCompletion,
} = require("./chat-completion.cjs");
const { emitRuntimeProgress } = require("./model-runtime-services.cjs");

const SINGLE_TURN_TRANSLATOR_PATTERN = /\bja-ko-vn\b/i;
const SINGLE_TURN_CONCURRENCY = 2;
const SINGLE_TURN_MAX_TOKENS = 1024;

/** @typedef {import("../runtime-jsdoc-types").RuntimeOptions & { [key: string]: unknown }} SingleTurnOptions */
/** @typedef {{ baseUrl: string; [key: string]: unknown }} ModelServer */
/** @typedef {Record<string, unknown>} RequestSummary */
/** @typedef {{ blockId: string; jp: string; soundCandidate: boolean }} PlannedBlock */

/** @param {SingleTurnOptions} [options] */
function isSingleTurnTextTranslator(options = {}) {
  if (!isOpenAIApiProvider(options)) return false;
  return SINGLE_TURN_TRANSLATOR_PATTERN.test(resolveRequestModelName(options));
}

function buildSingleTurnProbeMessages() {
  return [{ role: "user", content: "おはよう" }];
}

/** @param {unknown} value @returns {Record<string, unknown> | null} */
function asRecord(value) {
  return value && typeof value === "object" && !Array.isArray(value)
    ? /** @type {Record<string, unknown>} */ (value)
    : null;
}

/**
 * @param {unknown} items
 * @param {(source: unknown, target: unknown) => void} addPair
 */
function collectGlossaryPairs(items, addPair) {
  if (!Array.isArray(items)) return;
  for (const item of items) {
    const record = asRecord(item);
    if (!record || record.omitFromPrompt === true) continue;
    addPair(record.source, record.target);
  }
}

/**
 * @param {unknown} items
 * @param {(source: unknown, target: unknown) => void} addPair
 */
function collectCharacterPairs(items, addPair) {
  if (!Array.isArray(items)) return;
  for (const item of items) {
    const record = asRecord(item);
    if (!record) continue;
    const targetName = record.targetName ?? record.displayName;
    const names = Array.isArray(record.sourceNames) ? record.sourceNames : [];
    for (const sourceName of names) addPair(sourceName, targetName);
  }
}

/** @param {SingleTurnOptions} options */
function buildSingleTurnGlossarySystemMessage(options) {
  const styleGuide = asRecord(asRecord(options.workContext)?.styleGuide);
  if (!styleGuide) return "";
  /** @type {string[]} */
  const pairs = [];
  const seen = new Set();
  const addPair = (
    /** @type {unknown} */ source,
    /** @type {unknown} */ target,
  ) => {
    const src = String(source ?? "").trim();
    const tgt = String(target ?? "").trim();
    if (!src || !tgt) return;
    const entry = `${src}=${tgt}`;
    if (seen.has(entry)) return;
    seen.add(entry);
    pairs.push(entry);
  };
  collectGlossaryPairs(styleGuide.glossary, addPair);
  collectCharacterPairs(styleGuide.characters, addPair);
  return pairs.join(",");
}

/**
 * @param {SingleTurnOptions} options
 * @param {string} sourceText
 * @param {string} glossary
 */
function buildSingleTurnRequestBody(options, sourceText, glossary) {
  const configuredTemp = Number(options.apiTemperature);
  const configuredTopP = Number(options.apiTopP);
  const configuredMax = Number(options.maxTokens);
  const maxTokens = Number.isFinite(configuredMax) && configuredMax > 0
    ? Math.min(SINGLE_TURN_MAX_TOKENS, Math.max(128, Math.round(configuredMax)))
    : SINGLE_TURN_MAX_TOKENS;
  /** @type {Array<{ role: string; content: string }>} */
  const messages = [];
  if (glossary) messages.push({ role: "system", content: glossary });
  messages.push({ role: "user", content: sourceText });
  return {
    model: resolveRequestModelName(options),
    messages,
    temperature: Number.isFinite(configuredTemp) ? configuredTemp : 0.1,
    top_p: Number.isFinite(configuredTopP) ? configuredTopP : 0.95,
    repeat_penalty: 1.05,
    max_tokens: maxTokens,
  };
}

/**
 * @param {ModelServer} server
 * @param {SingleTurnOptions} options
 * @param {PlannedBlock} block
 * @param {string} glossary
 * @param {RequestSummary} requestSummary
 * @param {number} requestStartedAt
 */
async function translateSingleBlock(
  server,
  options,
  block,
  glossary,
  requestSummary,
  requestStartedAt,
) {
  const sourceText = omitGlossaryTermsFromPromptText(
    block.jp,
    options.glossaryOmissionTerms,
  ).trim();
  if (!sourceText) {
    return {
      item: {
        blockId: block.blockId,
        ko: "",
        textRole: /** @type {"ordinary" | "sound"} */ (
          block.soundCandidate ? "sound" : "ordinary"
        ),
      },
      rawResponse: { blockId: block.blockId, skipped: true },
    };
  }
  const requestBody = buildSingleTurnRequestBody(options, sourceText, glossary);
  const result = await runWithApiKeyRetry(options, async (apiKey) => {
    const response = await sendChatCompletion(
      server,
      options,
      requestBody,
      requestSummary,
      apiKey,
    );
    return readChatCompletionResult(
      response,
      options,
      requestSummary,
      requestStartedAt,
    );
  });
  return {
    item: {
      blockId: block.blockId,
      ko: String(result.outputText ?? "").trim(),
      textRole: /** @type {"ordinary" | "sound"} */ (
        block.soundCandidate ? "sound" : "ordinary"
      ),
    },
    rawResponse: {
      blockId: block.blockId,
      sourceText,
      outputText: result.outputText,
      rawResponse: result.rawResponse,
    },
  };
}

/**
 * @param {ModelServer} server
 * @param {SingleTurnOptions} options
 * @param {{ plan: Parameters<typeof buildFixedBlockOverlayPayload>[0]; requestSummary: RequestSummary }} context
 * @param {number} requestStartedAt
 */
async function requestSingleTurnFixedBlockTranslation(
  server,
  options,
  context,
  requestStartedAt,
) {
  const { plan, requestSummary } = context;
  const glossary = buildSingleTurnGlossarySystemMessage(options);
  const total = plan.blocks.length;
  /** @type {Array<{ blockId: string; ko: string; textRole: "ordinary" | "sound" }>} */
  const items = new Array(total);
  /** @type {unknown[]} */
  const rawResponses = new Array(total);
  let nextIndex = 0;
  let completed = 0;
  const workerCount = Math.min(SINGLE_TURN_CONCURRENCY, total);

  const worker = async () => {
    while (nextIndex < total) {
      options.abortSignal?.throwIfAborted();
      const index = nextIndex++;
      const block = plan.blocks[index];
      const translated = await translateSingleBlock(
        server,
        options,
        block,
        glossary,
        requestSummary,
        requestStartedAt,
      );
      items[index] = translated.item;
      rawResponses[index] = translated.rawResponse;
      completed += 1;
      emitRuntimeProgress(
        options,
        "model_requesting",
        `단문 번역 중 (${completed}/${total})`,
        resolveRequestModelName(options),
      );
    }
  };

  await Promise.all(Array.from({ length: workerCount }, () => worker()));
  requestSummary.singleTurnTextTranslation = true;
  requestSummary.singleTurnGlossaryCount = glossary
    ? glossary.split(",").length
    : 0;
  return {
    requestBody: requestSummary,
    rawResponse: {
      mode: "single-turn-text",
      blocks: rawResponses,
    },
    outputText: JSON.stringify(buildFixedBlockOverlayPayload(plan, { items })),
  };
}

module.exports = {
  buildSingleTurnGlossarySystemMessage,
  buildSingleTurnProbeMessages,
  buildSingleTurnRequestBody,
  isSingleTurnTextTranslator,
  requestSingleTurnFixedBlockTranslation,
};
