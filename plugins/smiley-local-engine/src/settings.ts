/**
 * Engine settings: shape, defaults, normalization and the two values other modules derive from
 * them (the server config and the active model identity).
 *
 * The embedding API key lives in these settings, which the app stores as plain local JSON
 * (`api.settings`). `connections:secrets` is not used on purpose: the app only exposes provider
 * secrets to plugins that declare that permission, and this key is not a chat-provider key.
 *
 * Similarity cut-offs, chunk sizes, top-K and injection options are NOT here: the engine only
 * turns text into vectors, so those belong to the plugin that consumes them.
 */

import type { DeviceChoice, GpuBackendChoice, ModelProfileChoice } from "./server/types";
import type { ActiveModel } from "./embedder";
import { DEFAULT_PROFILE, DEFAULT_QWEN3_TASK, LOCAL_MODELS } from "./models";
import type { PrefixProfile } from "./models";

export type EmbeddingSource = "local" | "api";

export type PluginSettings = {
    source: EmbeddingSource;
    /** `custom` means the user typed a Hugging Face repo + file themselves. */
    profile: ModelProfileChoice;
    customModel: {
        repo: string;
        file: string;
        pooling: "mean" | "last";
        prefixProfile: PrefixProfile;
    };
    device: DeviceChoice;
    gpuBackend: GpuBackendChoice;
    /** llama.cpp tag such as `b12686`, or `latest`. */
    releaseTag: string;
    /** Manual paths win over the downloaded files when set. */
    binaryPath: string;
    modelPath: string;
    ctx: number;
    idleMinutes: number;
    api: {
        baseUrl: string;
        apiKey: string;
        model: string;
        prefixProfile: PrefixProfile;
    };
    /** Default instruction for Qwen3 when a consumer passes none. */
    qwenTask: string;
    /** Set once the user has seen "your text will be sent to {host}". */
    apiNoticeAccepted: boolean;
    /** Set once the user has seen that local mode downloads programs and models. */
    downloadNoticeAccepted: boolean;
    /** First successful test; keeps the wizard collapsed after a reload. */
    setupComplete: boolean;
};

export const SETTINGS_KEY = "settings";

const DEFAULT_API_BASE_URL = "https://api.openai.com/v1";
const DEFAULT_API_MODEL = "text-embedding-3-small";
const DEFAULT_RELEASE_TAG = "b12686";

export const DEFAULT_SETTINGS: PluginSettings = {
    source: "local",
    profile: DEFAULT_PROFILE,
    customModel: {
        repo: "",
        file: "",
        pooling: "mean",
        prefixProfile: "none",
    },
    device: "auto",
    gpuBackend: "auto",
    releaseTag: DEFAULT_RELEASE_TAG,
    binaryPath: "",
    modelPath: "",
    ctx: 4096,
    idleMinutes: 10,
    api: {
        baseUrl: DEFAULT_API_BASE_URL,
        apiKey: "",
        model: DEFAULT_API_MODEL,
        prefixProfile: "none",
    },
    qwenTask: DEFAULT_QWEN3_TASK,
    apiNoticeAccepted: false,
    downloadNoticeAccepted: false,
    setupComplete: false,
};

/**
 * Rebuilds settings from whatever was stored, dropping unknown keys.
 *
 * Stored settings come from another version of this plugin (or from the memory plugin's copy,
 * through the one-time import), so nothing is trusted: every field falls back to its default and
 * every number is clamped to a range the rest of the code assumes.
 */
export function normalizeSettings(raw: unknown): PluginSettings {
    const source = isRecord(raw) ? raw : {};
    const api = isRecord(source.api) ? source.api : {};
    const custom = isRecord(source.customModel) ? source.customModel : {};

    return {
        source: source.source === "api" || source.source === "local" ? source.source : DEFAULT_SETTINGS.source,
        profile: normalizeProfile(source.profile),
        customModel: {
            repo: stringValue(custom.repo),
            file: stringValue(custom.file),
            pooling: custom.pooling === "last" ? "last" : "mean",
            prefixProfile: normalizePrefixProfile(custom.prefixProfile),
        },
        device: normalizeDevice(source.device),
        gpuBackend: normalizeGpuBackend(source.gpuBackend),
        // An empty tag would make the installer ask GitHub for nothing.
        releaseTag: stringValue(source.releaseTag) || DEFAULT_RELEASE_TAG,
        binaryPath: stringValue(source.binaryPath),
        modelPath: stringValue(source.modelPath),
        ctx: integerValue(source.ctx, 512, 32768, DEFAULT_SETTINGS.ctx),
        idleMinutes: integerValue(source.idleMinutes, 0, 1440, DEFAULT_SETTINGS.idleMinutes),
        api: {
            // The rest of the client appends `/embeddings`, so a trailing slash
            // would produce `//embeddings` and a 404 on strict servers.
            baseUrl: stripTrailingSlash(stringValue(api.baseUrl)) || DEFAULT_API_BASE_URL,
            apiKey: stringValue(api.apiKey),
            model: stringValue(api.model) || DEFAULT_API_MODEL,
            prefixProfile: normalizePrefixProfile(api.prefixProfile),
        },
        qwenTask: stringValue(source.qwenTask) || DEFAULT_QWEN3_TASK,
        apiNoticeAccepted: booleanValue(source.apiNoticeAccepted, DEFAULT_SETTINGS.apiNoticeAccepted),
        downloadNoticeAccepted: booleanValue(
            source.downloadNoticeAccepted,
            DEFAULT_SETTINGS.downloadNoticeAccepted,
        ),
        setupComplete: booleanValue(source.setupComplete, DEFAULT_SETTINGS.setupComplete),
    };
}

/**
 * The subset `POST /config` accepts.
 *
 * The two path fields are always sent, as `""` when empty: the server reads an explicit empty
 * string as "clear this key". Omitting them made clearing the Binary path field a no-op —
 * config.json kept the old path and every later Test failed on it.
 */
export function serverConfigOf(s: PluginSettings): Record<string, unknown> {
    const config: Record<string, unknown> = {
        profile: s.profile,
        ctx: s.ctx,
        idleMinutes: s.idleMinutes,
        device: s.device,
        gpuBackend: s.gpuBackend,
        releaseTag: s.releaseTag,
        binaryPath: s.binaryPath.trim(),
        modelPath: s.modelPath.trim(),
    };

    if (s.profile === "custom") {
        config.customModel = { repo: s.customModel.repo, file: s.customModel.file, pooling: s.customModel.pooling };
    }

    return config;
}

/**
 * Identity of the model the embedder will use.
 *
 * `id` is a stored contract, not a display name: consumers key their saved vectors on it, so the
 * exact strings below must not change. `dim` stays undefined for anything not in the catalog: a
 * custom repo or a manual file can be any size, and guessing 768 there would make a correct index
 * look mismatched.
 */
export function activeModelOf(s: PluginSettings): ActiveModel {
    if (s.source === "api") {
        return {
            id: `api:${hostLabel(s.api.baseUrl)}/${s.api.model}`,
            source: "api",
            prefixProfile: s.api.prefixProfile,
        };
    }

    // A manual file wins over the profile: the user pointed at a specific model,
    // but the profile still says which prefix/task that model expects.
    const prefixProfile = s.profile === "custom" ? s.customModel.prefixProfile : LOCAL_MODELS[s.profile].prefixProfile;

    if (s.modelPath) {
        return {
            id: `local-file:${baseName(s.modelPath)}`,
            source: "local",
            prefixProfile,
        };
    }

    if (s.profile === "custom") {
        return {
            id: `local:${s.customModel.repo}/${s.customModel.file}`,
            source: "local",
            prefixProfile,
        };
    }

    const spec = LOCAL_MODELS[s.profile];

    return {
        id: `local:${spec.repo}/${spec.file}`,
        source: "local",
        prefixProfile,
        dim: spec.dim,
    };
}

function normalizeProfile(value: unknown): ModelProfileChoice {
    return value === "strong" || value === "custom" || value === "default" ? value : DEFAULT_PROFILE;
}

function normalizeDevice(value: unknown): DeviceChoice {
    return value === "gpu" || value === "cpu" || value === "auto" ? value : "auto";
}

function normalizeGpuBackend(value: unknown): GpuBackendChoice {
    return value === "cuda" || value === "vulkan" || value === "auto" ? value : "auto";
}

function normalizePrefixProfile(value: unknown): PrefixProfile {
    return value === "qwen3" || value === "gemma" || value === "none" ? value : "none";
}

/**
 * Host of a base URL, for ids and user-facing sentences ("your text will be sent to …").
 *
 * `new URL` needs a scheme; a half-typed URL must not throw or change identity.
 */
export function hostLabel(url: string): string {
    try {
        const parsed = new URL(url);

        // `new URL("localhost:8080/v1")` parses as the protocol "localhost:" with
        // no host, which is not a URL a fetch would accept; treat it as unsafe.
        if (parsed.host) {
            return parsed.host;
        }
    } catch {
        // No scheme at all: fall through to splitting the string by hand.
    }

    return url.replace(/^[a-z]+:\/\//i, "").replace(/\/.*$/, "");
}

/** Splits on both separators: Windows paths arrive with backslashes. */
function baseName(path: string): string {
    const parts = path.split(/[\\/]/);
    return parts[parts.length - 1] || path;
}

function stripTrailingSlash(url: string): string {
    return url.replace(/\/+$/, "");
}

function integerValue(value: unknown, minimum: number, maximum: number, fallback: number): number {
    const number = Number(value);

    if (!Number.isFinite(number)) {
        return fallback;
    }

    return Math.min(maximum, Math.max(minimum, Math.round(number)));
}

function booleanValue(value: unknown, fallback: boolean): boolean {
    return typeof value === "boolean" ? value : fallback;
}

function stringValue(value: unknown): string {
    return typeof value === "string" ? value.trim() : "";
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === "object" && value !== null && !Array.isArray(value);
}
