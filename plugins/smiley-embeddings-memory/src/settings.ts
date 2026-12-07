/**
 * Browser-side settings: shape, defaults and normalization.
 *
 * This plugin runs no embedding engine of its own since 0.2.0. Everything that
 * describes the engine (which model, where it runs, which files were
 * downloaded) now belongs to the provider plugin, so those keys were dropped
 * from the live settings here. They are not thrown away, though: on the first
 * normalize after an update they are copied verbatim into `legacyEngine`, and
 * the engine plugin imports them by reading this plugin's stored `settings`
 * key. Memory itself never reads that object.
 */

import { DEFAULT_QWEN3_TASK, DEFAULT_THRESHOLDS, thresholdForFamily } from "./models";

export type PluginSettings = {
    enabled: boolean;
    /** Task text sent as the `instruction` of query embeddings (Qwen3-style models). */
    qwenTask: string;
    chunkSize: number;
    chunkOverlap: number;
    queryMessages: number;
    topK: number;
    retain: number;
    /** null = auto: the active model family's calibrated default. */
    threshold: number | null;
    depth: number;
    template: string;
    maxMemoryTokens: number;
    timeoutMs: number;
    autoIndexBacklog: boolean;
    /**
     * 0.1.x engine settings, kept once so the engine plugin can import them.
     * Opaque on purpose: nothing in this plugin reads or validates them.
     */
    legacyEngine?: Record<string, unknown>;
};

export const SETTINGS_KEY = "settings";

export const DEFAULT_TEMPLATE = `Relevant memories of past events from this conversation. They already happened; use them as background and do not repeat them as if they were new:
{{memories}}`;

const MEMORIES_MARKER = "{{memories}}";

/** Also used by retrieval.ts to render the template. */
export const MEMORIES_PLACEHOLDER = MEMORIES_MARKER;

/**
 * The settings 0.1.x kept next to the memory feature, all of them about the old
 * bundled engine. `qwenTask` is deliberately absent: it is still a live setting.
 */
export const LEGACY_ENGINE_KEYS = [
    "source",
    "profile",
    "customModel",
    "device",
    "gpuBackend",
    "releaseTag",
    "binaryPath",
    "modelPath",
    "ctx",
    "idleMinutes",
    "api",
    "apiNoticeAccepted",
    "downloadNoticeAccepted",
    "setupComplete",
] as const;

export const DEFAULT_SETTINGS: PluginSettings = {
    enabled: true,
    qwenTask: DEFAULT_QWEN3_TASK,
    chunkSize: 400,
    chunkOverlap: 40,
    queryMessages: 1,
    topK: 3,
    threshold: null,
    retain: 5,
    depth: 2,
    template: DEFAULT_TEMPLATE,
    maxMemoryTokens: 600,
    timeoutMs: 8000,
    autoIndexBacklog: true,
};

/**
 * Rebuilds settings from whatever was stored, dropping unknown keys.
 *
 * Stored settings come from another version of this plugin, so nothing is
 * trusted: every field falls back to its default and every number is clamped to
 * a range the rest of the code assumes (a stored `topK: 5000` must not make a
 * retrieval walk the whole index).
 */
export function normalizeSettings(raw: unknown): PluginSettings {
    const source = isRecord(raw) ? raw : {};

    const chunkSize = integerValue(source.chunkSize, 100, 2000, DEFAULT_SETTINGS.chunkSize);

    const settings: PluginSettings = {
        enabled: booleanValue(source.enabled, DEFAULT_SETTINGS.enabled),
        qwenTask: stringValue(source.qwenTask) || DEFAULT_QWEN3_TASK,
        chunkSize,
        chunkOverlap: integerValue(source.chunkOverlap, 0, Math.floor(chunkSize / 2), DEFAULT_SETTINGS.chunkOverlap),
        queryMessages: integerValue(source.queryMessages, 1, 10, DEFAULT_SETTINGS.queryMessages),
        topK: integerValue(source.topK, 1, 20, DEFAULT_SETTINGS.topK),
        // A threshold is a cosine, so the only meaningful range is 0..1.
        threshold: thresholdValue(source.threshold),
        retain: integerValue(source.retain, 0, 50, DEFAULT_SETTINGS.retain),
        depth: integerValue(source.depth, 0, 50, DEFAULT_SETTINGS.depth),
        template: templateValue(source.template),
        maxMemoryTokens: integerValue(source.maxMemoryTokens, 50, 4000, DEFAULT_SETTINGS.maxMemoryTokens),
        timeoutMs: integerValue(source.timeoutMs, 1000, 60000, DEFAULT_SETTINGS.timeoutMs),
        autoIndexBacklog: booleanValue(source.autoIndexBacklog, DEFAULT_SETTINGS.autoIndexBacklog),
    };

    // Pass an existing snapshot through unchanged: a second normalize must not
    // touch it, or the engine plugin would import a half-rebuilt copy.
    const legacy =
        isRecord(source.legacyEngine) ? source.legacyEngine : legacyEngineSnapshot(source);

    if (legacy) {
        settings.legacyEngine = legacy;
    }

    return settings;
}

/**
 * The 0.1.x engine keys that were present in a stored value, copied verbatim.
 * `undefined` when there is nothing to preserve, so a fresh install never grows
 * an empty `legacyEngine` key.
 */
function legacyEngineSnapshot(source: Record<string, unknown>): Record<string, unknown> | undefined {
    const snapshot: Record<string, unknown> = {};

    for (const key of LEGACY_ENGINE_KEYS) {
        if (source[key] !== undefined) {
            snapshot[key] = source[key];
        }
    }

    return Object.keys(snapshot).length > 0 ? snapshot : undefined;
}

/**
 * The cosine cut-off retrieval should use.
 *
 * Family-aware on purpose: EmbeddingGemma scores unrelated text around
 * 0.61-0.69 while Qwen3-4B scores it at 0.26-0.48, so a single 0.3 either
 * injects nonsense (gemma) or drops real memories (qwen3). A stored number
 * always wins; `null` means "auto" and picks the family's calibrated default
 * (see DEFAULT_THRESHOLDS).
 */
export function effectiveThreshold(s: PluginSettings, family: string | undefined): number {
    const fallback = thresholdForFamily(family);
    const value = s.threshold ?? fallback;

    // Clamped again here so a hand-built settings object cannot pass 1.5 through.
    return Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : fallback;
}

/** The auto value for the settings panel, so the field can show what is in use. */
export function autoThresholdFor(s: PluginSettings, family: string | undefined): number {
    return effectiveThreshold({ ...s, threshold: null }, family);
}

/** Exposed for the panel: the calibrated table, without importing models.ts twice. */
export { DEFAULT_THRESHOLDS };

function templateValue(value: unknown): string {
    const template = stringValue(value);

    // The memories block is the only reason the injection exists; a template
    // without the marker would silently inject the instructions and no memories.
    return template.includes(MEMORIES_MARKER) ? template : DEFAULT_TEMPLATE;
}

function integerValue(value: unknown, minimum: number, maximum: number, fallback: number): number {
    const number = Number(value);

    if (!Number.isFinite(number)) {
        return fallback;
    }

    return Math.min(maximum, Math.max(minimum, Math.round(number)));
}

/** `null` means auto: the family's calibrated default is used at retrieval time. */
function thresholdValue(value: unknown): number | null {
    // A string or a missing value is "auto", not 0: 0 would inject everything.
    if (typeof value !== "number" || !Number.isFinite(value)) {
        return null;
    }

    return Math.min(1, Math.max(0, value));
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
