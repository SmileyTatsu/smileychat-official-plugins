import { describe, expect, test } from "bun:test";

import { DEFAULT_SETTINGS, DEFAULT_TEMPLATE, LEGACY_ENGINE_KEYS, effectiveThreshold, normalizeSettings } from "./settings";

/** What a 0.1.x install could have on disk. */
const OLD_SETTINGS = {
    enabled: true,
    qwenTask: "old task text",
    chunkSize: 500,
    chunkOverlap: 50,
    topK: 4,
    threshold: 0.8,
    source: "local",
    profile: "strong",
    customModel: { repo: "acme/model", file: "m.gguf", prefixProfile: "gemma" },
    device: "gpu",
    gpuBackend: "vulkan",
    releaseTag: "b12686",
    binaryPath: "",
    modelPath: "C:/models/x.gguf",
    ctx: 4096,
    idleMinutes: 10,
    api: { baseUrl: "https://api.example.com", key: "sk-secret", model: "text-embedding-3-small", prefixProfile: "none" },
    apiNoticeAccepted: true,
    downloadNoticeAccepted: true,
    setupComplete: true,
};

describe("normalizeSettings", () => {
    test("keeps the memory settings and clamps them", () => {
        const settings = normalizeSettings({
            enabled: false,
            qwenTask: "  custom task  ",
            chunkSize: 5000,
            chunkOverlap: 4000,
            topK: 0,
            queryMessages: 99,
            retain: -3,
            depth: 999,
            maxMemoryTokens: 1,
            timeoutMs: 5,
            autoIndexBacklog: false,
        });

        expect(settings).toMatchObject({
            enabled: false,
            qwenTask: "custom task",
            chunkSize: 2000,
            // Overlap is capped at half the chunk so the splitter always advances.
            chunkOverlap: 1000,
            topK: 1,
            queryMessages: 10,
            retain: 0,
            depth: 50,
            maxMemoryTokens: 50,
            timeoutMs: 1000,
            autoIndexBacklog: false,
        });
    });

    test("garbage in a stored value becomes the default, not a broken setting", () => {
        const settings = normalizeSettings("not an object");

        expect(settings).toEqual(DEFAULT_SETTINGS);
    });

    test("a threshold that is not a number means auto, not zero", () => {
        expect(normalizeSettings({ threshold: "0.7" }).threshold).toBeNull();
        expect(normalizeSettings({ threshold: 2 }).threshold).toBe(1);
        expect(normalizeSettings({ threshold: -1 }).threshold).toBe(0);
        expect(normalizeSettings({ threshold: 0.55 }).threshold).toBe(0.55);
    });

    test("a template without the memories marker is refused", () => {
        expect(normalizeSettings({ template: "just words" }).template).toBe(DEFAULT_TEMPLATE);
        expect(normalizeSettings({ template: "See {{memories}}" }).template).toBe("See {{memories}}");
    });

    test("engine settings are copied once into legacyEngine, verbatim", () => {
        // Everything 0.1.x wrote is preserved, secrets included: the engine plugin
        // imports this object as its own starting state.
        const first = normalizeSettings(OLD_SETTINGS);
        const legacy = first.legacyEngine ?? {};

        for (const key of LEGACY_ENGINE_KEYS) {
            expect(legacy[key]).toEqual((OLD_SETTINGS as Record<string, unknown>)[key]);
        }

        expect(Object.keys(legacy).sort()).toEqual([...LEGACY_ENGINE_KEYS].sort());

        // The live settings no longer carry any of them.
        for (const key of LEGACY_ENGINE_KEYS) {
            expect(key in first).toBe(false);
        }

        // Values that are still this plugin's own survive.
        expect(first.qwenTask).toBe("old task text");
        expect(first.chunkSize).toBe(500);
        expect(first.threshold).toBe(0.8);
    });

    test("a second normalize keeps legacyEngine identical, byte for byte", () => {
        const once = normalizeSettings(OLD_SETTINGS);
        const twice = normalizeSettings(JSON.parse(JSON.stringify(once)) as unknown);

        expect(twice.legacyEngine).toEqual(once.legacyEngine);
        // A round trip through JSON is what the app actually does.
        expect(JSON.stringify(twice.legacyEngine)).toBe(JSON.stringify(once.legacyEngine));
    });

    test("only the legacy keys that were present are kept", () => {
        const legacy = normalizeSettings({ enabled: true, source: "api", apiNoticeAccepted: false }).legacyEngine;

        expect(legacy).toEqual({ source: "api", apiNoticeAccepted: false });
    });

    test("a fresh install grows no legacyEngine key at all", () => {
        const settings = normalizeSettings({ ...DEFAULT_SETTINGS });

        expect("legacyEngine" in settings).toBe(false);
        expect(normalizeSettings({}).legacyEngine).toBeUndefined();
    });

    test("an existing legacyEngine is passed through untouched", () => {
        const stored = { legacyEngine: { source: "local", modelPath: "D:/m.gguf", api: null } };
        const settings = normalizeSettings(stored);

        expect(settings.legacyEngine).toEqual(stored.legacyEngine);
        // Passed through as-is rather than rebuilt: nothing here reads it, so a
        // copy would only risk losing a field the engine plugin knows about.
        expect(settings.legacyEngine).toBe(stored.legacyEngine);
    });

    test("user_task from 0.1.x is not treated as an engine key", () => {
        expect(LEGACY_ENGINE_KEYS).not.toContain("qwenTask");
        expect(normalizeSettings({ qwenTask: "", source: "local" }).qwenTask.length).toBeGreaterThan(0);
    });
});

describe("effectiveThreshold", () => {
    const base = normalizeSettings({ threshold: null });

    test("auto follows the model family", () => {
        expect(effectiveThreshold(base, "gemma")).toBe(0.76);
        expect(effectiveThreshold(base, "qwen3")).toBe(0.59);
        expect(effectiveThreshold(base, undefined)).toBe(0.3);
        expect(effectiveThreshold(base, "something-else")).toBe(0.3);
    });

    test("an explicit value wins over the family", () => {
        expect(effectiveThreshold({ ...base, threshold: 0.9 }, "qwen3")).toBe(0.9);
        expect(effectiveThreshold({ ...base, threshold: 0 }, "gemma")).toBe(0);
    });
});
