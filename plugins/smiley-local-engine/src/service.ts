/**
 * The `embeddings@1` provider.
 *
 * Thin by design: prefixing, batching, retries and normalisation already live in `embedder.ts`
 * (ported from the memory plugin, where they were measured). This module adds the three things
 * a capability needs on top of them:
 *
 *   1. `info()` — a stable model identity plus what a consumer needs to size its storage, and
 *      whether the texts leave the device.
 *   2. `embed()` — one entry point for documents and queries, with the role's prefixes and an
 *      optional instruction for instruction-tuned models.
 *   3. Dimension learning — a custom model or an API endpoint has no catalog entry, so the
 *      vector length is only known after the first successful batch. It is remembered per model
 *      id and dropped as soon as the model changes, so a stale number never describes another
 *      vector space.
 */

import type { EmbeddingsEmbedOptions, EmbeddingsInfo, EmbeddingsService } from "../types/smileychat-plugin-api";

import { EmbeddingError, createEmbedder } from "./embedder";
import type { ActiveModel, HostFetch } from "./embedder";
import { LOCAL_MODELS } from "./models";
import { activeModelOf } from "./settings";
import type { PluginSettings } from "./settings";
import { API_NOTICE_HINT, apiNoticeMessage } from "./status";

/**
 * Largest single text the local server accepts (`MAX_TEXT_CHARS` in `server/main.ts`).
 *
 * Advertised only for the local source: an OpenAI-compatible endpoint sets its own limit and
 * guessing one would make consumers split text they did not need to split.
 */
export const MAX_LOCAL_INPUT_CHARS = 8000;

export type EmbedOutcome =
    | { ok: true; modelId: string; dimensions: number }
    | { ok: false; modelId: string; error: EmbeddingError };

export type EmbeddingsServiceOptions = {
    /** Read on every call: a settings change takes effect on the next embed, with no rebuild. */
    getSettings(): PluginSettings;
    hostFetch: HostFetch;
    fetchImpl?: typeof fetch;
    /** Injected by tests so retry backoff does not sleep for real. */
    delay?: (ms: number) => Promise<void>;
    /** Lets the controller keep the provision status honest after every attempt. */
    onEmbed?(outcome: EmbedOutcome): void;
};

export function createEmbeddingsService(options: EmbeddingsServiceOptions): EmbeddingsService {
    /** Vector length of the last successful embed, keyed by model id so a switch drops it. */
    let learned: { modelId: string; dimensions: number } | null = null;

    function info(): EmbeddingsInfo {
        const settings = options.getSettings();
        const model = activeModelOf(settings);
        const dimensions =
            model.dim ?? (learned && learned.modelId === model.id ? learned.dimensions : undefined);

        return {
            modelId: model.id,
            label: labelOf(settings, model),
            // `none` is not a family: consumers would look it up in a calibration table.
            ...(model.prefixProfile === "none" ? {} : { family: model.prefixProfile }),
            ...(dimensions === undefined ? {} : { dimensions }),
            ...(model.source === "local" ? { maxInputChars: MAX_LOCAL_INPUT_CHARS } : {}),
            // The texts leave the device with an API source; a consumer doing bulk or automatic
            // work has to know that before it spends the user's money or shares their chat.
            ...(model.source === "api" ? { remote: true } : {}),
        };
    }

    async function embed(texts: string[], embedOptions: EmbeddingsEmbedOptions): Promise<Float32Array[]> {
        if (!Array.isArray(texts) || texts.length === 0) {
            return [];
        }

        const settings = options.getSettings();
        const model = activeModelOf(settings);

        if (settings.source === "api" && !settings.apiNoticeAccepted) {
            // The status already says this, but a consumer is allowed to call `embed()` without
            // reading it, and sending a chat before the user agreed is not recoverable.
            const failure = new EmbeddingError(
                "not-ready",
                apiNoticeMessage(settings.api.baseUrl),
                `${API_NOTICE_HINT} Tick the API notice in step 2 there, then try again.`,
            );

            options.onEmbed?.({ ok: false, modelId: model.id, error: failure });

            throw failure;
        }

        const embedder = createEmbedder(settings, {
            hostFetch: options.hostFetch,
            ...(options.fetchImpl ? { fetchImpl: options.fetchImpl } : {}),
            ...(options.delay ? { delay: options.delay } : {}),
        });

        let vectors: Float32Array[];

        try {
            vectors =
                embedOptions.role === "query"
                    ? await embedder.embedQueries(texts, embedOptions.signal, embedOptions.instruction)
                    : await embedder.embedDocuments(texts, embedOptions.signal);
        } catch (error) {
            const failure = asEmbeddingError(error);

            options.onEmbed?.({ ok: false, modelId: model.id, error: failure });

            throw failure;
        }

        const dimensions = vectors[0]?.length ?? 0;

        if (dimensions > 0) {
            learned = { modelId: model.id, dimensions };
        }

        options.onEmbed?.({ ok: true, modelId: model.id, dimensions });

        return vectors;
    }

    return { info, embed };
}

/**
 * Human name for settings screens and consumer UIs.
 *
 * The catalog label for tested models; the file, repo or API model name otherwise. Never the
 * `modelId`: that one is built for storage keys and reads like `local:org/repo/file.gguf`.
 */
function labelOf(settings: PluginSettings, model: ActiveModel): string {
    if (settings.source === "api") {
        return settings.api.model || "API model";
    }

    if (settings.modelPath) {
        return baseName(settings.modelPath);
    }

    if (settings.profile === "custom") {
        return settings.customModel.file || settings.customModel.repo || "Custom model";
    }

    return LOCAL_MODELS[settings.profile].label;
}

/**
 * Every failure a consumer can see is an `EmbeddingError`; a stray exception (a bug in this
 * plugin, an aborted fetch from another library) is wrapped rather than leaking a bare TypeError.
 */
function asEmbeddingError(error: unknown): EmbeddingError {
    if (error instanceof EmbeddingError) {
        return error;
    }

    if (error instanceof Error && error.name === "AbortError") {
        return new EmbeddingError("aborted", "The embedding request was cancelled.", "Nothing to do; it was cancelled.");
    }

    return new EmbeddingError(
        "bad-response",
        `The embedding request failed: ${error instanceof Error ? error.message : String(error)}`,
        "Check Local Engine settings in Options > Plugins, then try again.",
    );
}

function baseName(path: string): string {
    const parts = path.split(/[\\/]/);

    return parts[parts.length - 1] || path;
}
