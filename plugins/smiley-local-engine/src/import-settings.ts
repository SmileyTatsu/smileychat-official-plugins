/**
 * One-time import of the engine settings the Semantic Memory plugin saved.
 *
 * Semantic Memory used to own the whole engine, so a user who had it set up has working paths,
 * device and API settings stored under that plugin's storage. This plugin starts empty, and
 * asking them to fill the wizard in again would be the wrong first impression.
 *
 * The read is a plain same-origin GET of the other plugin's storage file: the app answers it with
 * the stored JSON, and 404 when that plugin is not installed or never saved anything. Nothing is
 * written here — `activate()` decides whether the import applies.
 */

import { normalizeSettings } from "./settings";
import type { PluginSettings } from "./settings";

export const LEGACY_PLUGIN_ID = "smiley-embeddings-memory";

/** The plugin storage file the app serves for a key (see SmileyChat server/plugins.ts). */
export const LEGACY_SETTINGS_URL = `/api/plugins/${LEGACY_PLUGIN_ID}/storage/settings`;

/**
 * Fields that only exist because Semantic Memory hosted the engine. At least one must be
 * present, or the file is something else and normalizing it would import defaults over an
 * intentional choice.
 */
const ENGINE_KEYS = [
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
    "qwenTask",
    "apiNoticeAccepted",
    "downloadNoticeAccepted",
    "setupComplete",
] as const;

export type LegacySettingsImport = {
    /** True only when engine settings were found; `settings` is then always set. */
    found: boolean;
    settings: PluginSettings | null;
    /** Why nothing was imported. For the log, not for the user. */
    reason?: string;
};

export async function readLegacySettings(fetchImpl: typeof fetch): Promise<LegacySettingsImport> {
    let response: Response;

    try {
        response = await fetchImpl(LEGACY_SETTINGS_URL, {
            headers: { accept: "application/json" },
            // Same-origin read of a file the app already serves; a cached copy
            // would be fine, but the plugin is usually freshly installed.
            cache: "no-store",
        });
    } catch (error) {
        return { found: false, settings: null, reason: `could not read Semantic Memory's settings (${describe(error)})` };
    }

    if (!response.ok) {
        return {
            found: false,
            settings: null,
            reason:
                response.status === 404
                    ? "Semantic Memory has no saved settings to import"
                    : `Semantic Memory's settings answered HTTP ${response.status}`,
        };
    }

    let body: unknown;

    try {
        body = await response.json();
    } catch {
        return { found: false, settings: null, reason: "Semantic Memory's settings were not JSON" };
    }

    // `legacyEngine` is the shape the consumer plugin writes when it hands the
    // engine settings over itself; the top level is what 0.1.x stored.
    const value = isRecord(body) && isRecord(body.legacyEngine) ? body.legacyEngine : body;

    if (!isRecord(value)) {
        return { found: false, settings: null, reason: "Semantic Memory's settings were not an object" };
    }

    if (!ENGINE_KEYS.some((key) => key in value)) {
        return { found: false, settings: null, reason: "Semantic Memory's settings hold no engine fields" };
    }

    return { found: true, settings: normalizeSettings(value) };
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === "object" && value !== null && !Array.isArray(value);
}

function describe(error: unknown): string {
    return error instanceof Error ? error.message : String(error);
}
