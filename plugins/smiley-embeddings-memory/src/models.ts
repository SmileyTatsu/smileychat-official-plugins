/**
 * What memory still knows about embedding models after the engine moved out.
 *
 * The provider owns the model catalog, the downloads and the text prefixes; the
 * app's `embeddings@1` contract applies the prefix (or instruction) the model
 * expects when it is told the `role` of a text. What stays here is the one
 * number a consumer cannot get from the contract: the cosine cut-off that
 * separates a real memory from unrelated chat noise, which is calibrated per
 * model family and measured, not guessed.
 */

/** Model families with a measured similarity cut-off. */
export type ModelFamily = "gemma" | "qwen3";

export const DEFAULT_QWEN3_TASK =
    "Given a chat message, retrieve relevant past events from the same conversation";

/**
 * Cosine cut-offs per model family, measured on three chats (SEM-E2E-TEST 44,
 * SEM-E2E-TEST-2 45 and SEM-E2E-BIG 600 messages -> 873 chunks, chunkText
 * 400/40) with 43 relevant and 54 unrelated probes, each user message scored
 * on its own against the older history:
 *
 *   family   model                  RELEVANT best     UNRELATED best  -> cut-off
 *   gemma    EmbeddingGemma-2 Q4    0.737 - 0.903     0.564 - 0.735      0.76
 *   qwen3    Qwen3-Embedding-4B     0.517 - 0.864     0.247 - 0.551      0.59
 *
 * Each value is the highest cut-off that still retrieves something for over
 * 90% of the relevant probes while none of the unrelated probes pass (both
 * keep 40/43 = 93%). Gemma scores unrelated text far higher than Qwen3, so one
 * shared 0.3 let nonsense through and 0.73 still passed "ok" (0.735) in a long
 * chat.
 *
 * Neither model separates the two-message window the plugin actually sends
 * (last message + previous reply, best score wins): an unrelated question
 * inherits its neighbour's score, 0.81 - 0.94 for gemma against repetitive
 * prose, which is the same range as relevant text. No cut-off fixes that, so
 * these values are calibrated on a single message and stay precision-first.
 *
 * `none` keeps the generic 0.3 of uncalibrated endpoints (an API model, or a
 * provider that reports no family): not calibrated.
 */
export const DEFAULT_THRESHOLDS: Record<ModelFamily | "none", number> = {
    gemma: 0.76,
    qwen3: 0.59,
    none: 0.3,
};

/**
 * The cut-off for the provider's reported family. Unknown or absent families
 * (an API model, a provider that does not say) get the uncalibrated 0.3, which
 * is the safest assumption: it is far below both calibrated values and only
 * drops clearly unrelated chunks.
 */
export function thresholdForFamily(family: string | undefined): number {
    return family === "gemma" || family === "qwen3" ? DEFAULT_THRESHOLDS[family] : DEFAULT_THRESHOLDS.none;
}
