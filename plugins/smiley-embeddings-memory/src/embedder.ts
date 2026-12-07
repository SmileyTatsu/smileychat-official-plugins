/**
 * The embedder: a thin, honest view over the app's `embeddings@1` service.
 *
 * This plugin owns no HTTP client, no model catalog and no prefixes since
 * 0.2.0. It asks a provider plugin (Smiley Local Engine is the official one) to
 * embed text and only decides *how much of the chat* to embed. The provider
 * applies whatever prefix or instruction the model expects, because it is told
 * the `role` of each text: `document` for stored chunks, `query` for search.
 *
 * Two properties matter for the rest of the plugin:
 * - `model` is read at call time, so a provider that switches model is picked up
 *   by the next index read, and the existing "index built with another model"
 *   handling fires by itself (indexes are keyed by `EmbeddingsInfo.modelId`,
 *   whose ids for a user's local setup are the same strings 0.1.x wrote).
 * - `status` never throws and says `missing` when no provider is registered, so
 *   callers can go quiet instead of throwing once per chat message.
 */

import type {
    EmbeddingsEmbedOptions,
    EmbeddingsError,
    EmbeddingsErrorCode,
    EmbeddingsInfo,
    EmbeddingsService,
    ServiceHandle,
    ServiceHandleStatus,
} from "../types/smileychat-plugin-api";

import { normalize } from "./vectors";

/**
 * The contract's codes plus `no-provider`, which is this plugin's own: the
 * capability has no such error because a missing provider never reaches
 * `embed()` at all (it has no implementation to call).
 */
export type EmbeddingErrorCode = EmbeddingsErrorCode | "no-provider";

/**
 * `message` says what happened, `hint` says what the user can do about it; the
 * settings panel and the log show both, and a bare status line would leave the
 * user with nothing to try.
 */
export class EmbeddingError extends Error {
    code: EmbeddingErrorCode;
    hint: string;

    constructor(code: EmbeddingErrorCode, message: string, hint: string) {
        super(message);
        this.name = "EmbeddingError";
        this.code = code;
        this.hint = hint;
    }
}

/** What the provider says about itself right now. */
export type ProviderStatus = {
    state: ServiceHandleStatus["state"];
    message?: string;
    providerId?: string;
    /** The provider's `info()`, when one is registered. */
    info?: EmbeddingsInfo;
};

/** The model identity the index is keyed by. */
export type ActiveModel = {
    /** `EmbeddingsInfo.modelId`; empty while no provider is registered. */
    id: string;
    /** Vector length, when the provider knows it before the first embed. */
    dim?: number;
    /** Coarse family from the provider, e.g. `gemma` or `qwen3`; drives the threshold. */
    family?: string;
    /**
     * `info().remote`: true when the provider sends the texts to an API endpoint.
     * Automatic indexing is capped then (see the indexer's REMOTE_AUTO_LIMIT).
     */
    remote?: boolean;
    /** Human-readable name for the settings panel. */
    label?: string;
};

export type Embedder = {
    /** Read at call time: a provider that switched model changes this. */
    model: ActiveModel;
    /** Read at call time; never throws. */
    status: ProviderStatus;
    embedDocuments(texts: string[], signal?: AbortSignal): Promise<Float32Array[]>;
    embedQueries(texts: string[], signal?: AbortSignal): Promise<Float32Array[]>;
};

export type EmbedderDeps = {
    service: ServiceHandle<EmbeddingsService>;
    /** Read at call time: the query instruction lives in the live settings. */
    getSettings(): { qwenTask: string };
};

const PROBE_TEXT = "The quick brown fox jumps over the lazy dog.";

/** True when a provider is registered and able to embed right now. */
export function isProviderReady(status: ProviderStatus): boolean {
    return status.state === "ready";
}

/** One line for the trace log, used when the provider state changes. */
export function describeProvider(status: ProviderStatus): string {
    if (status.state === "missing") {
        return "no embeddings provider";
    }

    const name = status.info?.label ?? status.providerId ?? "embeddings provider";
    const detail = status.message ? `: ${status.message}` : "";

    return `${status.state} (${name})${detail}`;
}

export function createEmbedder(deps: EmbedderDeps): Embedder {
    const readStatus = (): ProviderStatus => {
        const handle = deps.service.status();
        let info: EmbeddingsInfo | undefined;

        try {
            info = deps.service.get()?.info();
        } catch {
            // `info()` is synchronous and cheap by contract; a broken provider
            // must not break a whole prompt build over it.
            info = undefined;
        }

        return {
            state: handle.state,
            ...(handle.message ? { message: handle.message } : {}),
            ...(handle.providerId ? { providerId: handle.providerId } : {}),
            ...(info ? { info } : {}),
        };
    };

    const readModel = (status: ProviderStatus): ActiveModel => {
        const info = status.info;

        if (!info) {
            return { id: "" };
        }

        return {
            id: info.modelId,
            ...(info.dimensions ? { dim: info.dimensions } : {}),
            ...(info.family ? { family: info.family } : {}),
            // Absent means local; only an explicit `true` marks a remote provider.
            ...(info.remote ? { remote: true } : {}),
            label: info.label,
        };
    };

    const embed = async (
        texts: string[],
        role: "document" | "query",
        signal?: AbortSignal,
    ): Promise<Float32Array[]> => {
        if (texts.length === 0) {
            return [];
        }

        if (signal?.aborted) {
            throw abortedError();
        }

        const status = readStatus();

        // Checked before the call so a provider that is starting or gone costs
        // nothing per message: the answer is an error the callers translate into
        // "no memories" at most once.
        if (!isProviderReady(status)) {
            throw unavailableError(status);
        }

        const service = deps.service.get();

        if (!service) {
            throw unavailableError({ state: "missing" });
        }

        // Document and query are separate roles on purpose: the provider turns
        // them into the prefix or instruction the model was trained with. The
        // instruction is only meaningful for query text (Qwen3-style models).
        const options: EmbeddingsEmbedOptions = {
            role,
            ...(role === "query" ? { instruction: deps.getSettings().qwenTask } : {}),
            ...(signal ? { signal } : {}),
        };

        let vectors: Float32Array[];

        try {
            vectors = await service.embed(texts, options);
        } catch (error) {
            throw asEmbeddingError(error, signal);
        }

        return checkVectors(vectors, texts.length);
    };

    return {
        get model() {
            return readModel(readStatus());
        },
        get status() {
            return readStatus();
        },
        embedDocuments: (texts, signal) => embed(texts, "document", signal),
        embedQueries: (texts, signal) => embed(texts, "query", signal),
    };
}

/** Embeds one sentence so the settings panel can show dimension and latency. */
export async function testEmbedding(embedder: Embedder): Promise<{ dim: number; latencyMs: number }> {
    const started = performance.now();
    const vectors = await embedder.embedDocuments([PROBE_TEXT]);
    const latencyMs = Math.round(performance.now() - started);

    if (vectors.length !== 1) {
        throw new EmbeddingError(
            "bad-response",
            "The embeddings provider returned no vector for the test sentence.",
            "Check the embeddings provider in Options > Plugins; it is not answering like an embeddings service.",
        );
    }

    return { dim: vectors[0].length, latencyMs };
}

/**
 * The provider promises finite, unit-length vectors of one size. They are
 * checked here anyway (a shape surprise must be a clear error, not a corrupt
 * index) and normalised once more so a slightly-off provider cannot skew every
 * cosine: normalising a unit vector changes nothing.
 */
function checkVectors(vectors: Float32Array[], expected: number): Float32Array[] {
    if (!Array.isArray(vectors) || vectors.length !== expected) {
        throw new EmbeddingError(
            "bad-response",
            `The embeddings provider returned ${Array.isArray(vectors) ? vectors.length : 0} vectors for ${expected} texts.`,
            "Check the embeddings provider in Options > Plugins; it is not answering like an embeddings service.",
        );
    }

    const dim = vectors[0]?.length ?? 0;

    if (dim === 0) {
        throw new EmbeddingError(
            "bad-response",
            "The embeddings provider returned an empty vector.",
            "Check the model in the embeddings provider's settings; an embedding model returns at least one number per text.",
        );
    }

    return vectors.map((vector) => {
        if (!(vector instanceof Float32Array) || vector.length !== dim) {
            throw new EmbeddingError(
                "bad-response",
                `The embeddings provider returned vectors of different sizes (${dim} and ${vector?.length ?? 0}).`,
                "Check the model in the embeddings provider's settings; a router that spreads requests across models cannot be indexed.",
            );
        }

        for (let i = 0; i < vector.length; i += 1) {
            if (!Number.isFinite(vector[i])) {
                throw new EmbeddingError(
                    "bad-response",
                    "The embeddings provider returned a vector with a non-finite value.",
                    "Check the model in the embeddings provider's settings, then try again.",
                );
            }
        }

        return normalize(vector);
    });
}

/** The hint every "no provider" path points at, so the fix is one place. */
export const NO_PROVIDER_HINT =
    "Enable Smiley Local Engine (or another embeddings provider) in Options > Plugins";

function unavailableError(status: ProviderStatus): EmbeddingError {
    if (status.state === "starting") {
        return new EmbeddingError(
            "not-ready",
            `The embeddings provider is still starting${status.message ? `: ${status.message}` : "."}`,
            "Wait a few seconds and try again; the first load reads the model.",
        );
    }

    if (status.state === "missing") {
        return new EmbeddingError(
            "no-provider",
            "No embeddings provider is enabled.",
            NO_PROVIDER_HINT,
        );
    }

    return new EmbeddingError(
        "no-provider",
        status.message || "The embeddings provider is not available.",
        NO_PROVIDER_HINT,
    );
}

function abortedError(): EmbeddingError {
    return new EmbeddingError("aborted", "The embedding request was cancelled.", "Nothing to do; the app cancelled it.");
}

/**
 * Provider errors already carry a code and a hint that describe the provider's
 * own setup, which is exactly what the user has to fix, so both are kept. The
 * contract types that shape as `EmbeddingsError`; this plugin's UI also knows
 * `EmbeddingError`, so the object is re-wrapped in that class and stays
 * assignable to `EmbeddingsError` whenever the code came from a provider.
 */
function asEmbeddingError(error: unknown, signal?: AbortSignal): EmbeddingError {
    if (error instanceof EmbeddingError) {
        return error;
    }

    if (signal?.aborted || (error instanceof Error && error.name === "AbortError")) {
        return abortedError();
    }

    const candidate = error as Partial<EmbeddingsError> | null;
    const message =
        typeof candidate?.message === "string" && candidate.message
            ? candidate.message
            : "The embedding request failed.";
    const hint =
        typeof candidate?.hint === "string"
            ? candidate.hint
            : "Check the embeddings provider in Options > Plugins, then try again.";

    // Only codes the contract defines are passed through: a provider inventing
    // one would otherwise smuggle an unhandled value into the UI and the log.
    if (typeof candidate?.code === "string" && isProviderErrorCode(candidate.code)) {
        return new EmbeddingError(candidate.code, message, hint);
    }

    return new EmbeddingError("bad-response", message, hint);
}

/** The contract's codes, without this plugin's own `no-provider`. */
const PROVIDER_ERROR_CODES: readonly EmbeddingsErrorCode[] = [
    "auth",
    "unreachable",
    "not-found",
    "rate-limit",
    "server",
    "bad-response",
    "timeout",
    "aborted",
    "too-long",
    "not-ready",
    "not-installed",
];

function isProviderErrorCode(value: string): value is EmbeddingsErrorCode {
    return (PROVIDER_ERROR_CODES as readonly string[]).includes(value);
}
