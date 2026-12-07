import { describe, expect, test } from "bun:test";

import { DEFAULT_QWEN3_TASK, LOCAL_MODELS } from "./models";
import { activeModelOf, DEFAULT_SETTINGS, normalizeSettings, serverConfigOf, SETTINGS_KEY } from "./settings";

describe("normalizeSettings", () => {
    test("returns the defaults for missing or unusable input", () => {
        expect(normalizeSettings(undefined)).toEqual(DEFAULT_SETTINGS);
        expect(normalizeSettings(null)).toEqual(DEFAULT_SETTINGS);
        expect(normalizeSettings("nonsense")).toEqual(DEFAULT_SETTINGS);
        expect(normalizeSettings([])).toEqual(DEFAULT_SETTINGS);
        expect(normalizeSettings({})).toEqual(DEFAULT_SETTINGS);
    });

    test("drops keys it does not know, including the consumer's own settings", () => {
        // The engine must never grow a retrieval knob: chunk size, cut-offs and
        // top-K belong to whatever consumes the vectors.
        const settings = normalizeSettings({
            enabled: true,
            topK: 4,
            chunkSize: 800,
            threshold: 0.5,
            leftover: "x",
        });

        expect(Object.keys(settings).sort()).toEqual(Object.keys(DEFAULT_SETTINGS).sort());
        expect((settings as unknown as Record<string, unknown>).leftover).toBeUndefined();
        expect((settings as unknown as Record<string, unknown>).topK).toBeUndefined();
    });

    test("clamps every number to the range the rest of the plugin assumes", () => {
        const low = normalizeSettings({ ctx: 100, idleMinutes: -2 });
        expect(low.ctx).toBe(512);
        expect(low.idleMinutes).toBe(0);

        const high = normalizeSettings({ ctx: 1_000_000, idleMinutes: 99_999 });
        expect(high.ctx).toBe(32768);
        expect(high.idleMinutes).toBe(1440);
    });

    test("rounds fractional numbers", () => {
        expect(normalizeSettings({ ctx: 4096.7 }).ctx).toBe(4097);
    });

    test("falls back to defaults for unknown enum values", () => {
        const settings = normalizeSettings({
            source: "quantum",
            profile: "huge",
            device: "tpu",
            gpuBackend: "metal",
            customModel: { pooling: "max", prefixProfile: "clip" },
            api: { prefixProfile: "clip" },
        });

        expect(settings.source).toBe("local");
        expect(settings.profile).toBe("default");
        expect(settings.device).toBe("auto");
        expect(settings.gpuBackend).toBe("auto");
        expect(settings.customModel.pooling).toBe("mean");
        expect(settings.customModel.prefixProfile).toBe("none");
        expect(settings.api.prefixProfile).toBe("none");
    });

    test("trims strings and strips the trailing slash from the base URL", () => {
        const settings = normalizeSettings({
            binaryPath: "  C:/llama/llama-server.exe  ",
            modelPath: " C:/models/mine.gguf ",
            releaseTag: "  latest ",
            qwenTask: "  find things  ",
            api: { baseUrl: " https://example.test/v1/// ", apiKey: " sk-abc ", model: " m " },
        });

        expect(settings.binaryPath).toBe("C:/llama/llama-server.exe");
        expect(settings.modelPath).toBe("C:/models/mine.gguf");
        expect(settings.releaseTag).toBe("latest");
        expect(settings.qwenTask).toBe("find things");
        expect(settings.api.baseUrl).toBe("https://example.test/v1");
        expect(settings.api.apiKey).toBe("sk-abc");
        expect(settings.api.model).toBe("m");
    });

    test("replaces empty required strings with their defaults", () => {
        const settings = normalizeSettings({
            releaseTag: "   ",
            qwenTask: "",
            api: { baseUrl: "", model: "" },
        });

        expect(settings.releaseTag).toBe(DEFAULT_SETTINGS.releaseTag);
        expect(settings.qwenTask).toBe(DEFAULT_QWEN3_TASK);
        expect(settings.api.baseUrl).toBe(DEFAULT_SETTINGS.api.baseUrl);
        expect(settings.api.model).toBe(DEFAULT_SETTINGS.api.model);
    });

    test("keeps booleans but refuses truthy stand-ins", () => {
        const settings = normalizeSettings({
            apiNoticeAccepted: 1,
            downloadNoticeAccepted: "yes",
            setupComplete: true,
        });

        expect(settings.apiNoticeAccepted).toBe(false);
        expect(settings.downloadNoticeAccepted).toBe(false);
        expect(settings.setupComplete).toBe(true);
    });

    test("round-trips the defaults", () => {
        expect(normalizeSettings(DEFAULT_SETTINGS)).toEqual(DEFAULT_SETTINGS);
    });

    test("uses a stable storage key", () => {
        expect(SETTINGS_KEY).toBe("settings");
    });
});

describe("serverConfigOf", () => {
    test("sends the catalog profile without a custom model", () => {
        expect(serverConfigOf(normalizeSettings({ profile: "strong", device: "cpu", gpuBackend: "vulkan" }))).toEqual({
            profile: "strong",
            ctx: 4096,
            idleMinutes: 10,
            device: "cpu",
            gpuBackend: "vulkan",
            releaseTag: "b12686",
            binaryPath: "",
            modelPath: "",
        });
    });

    test("includes the custom model only for the custom profile", () => {
        const config = serverConfigOf(
            normalizeSettings({
                profile: "custom",
                customModel: { repo: "org/model-GGUF", file: "m.gguf", pooling: "last" },
            }),
        );

        expect(config.customModel).toEqual({ repo: "org/model-GGUF", file: "m.gguf", pooling: "last" });
        expect(serverConfigOf(DEFAULT_SETTINGS)).not.toHaveProperty("customModel");
    });

    test("always sends both path fields, empty when unset, so clearing one reaches the server", () => {
        // Omitting an empty path would keep the value config.json already has: clearing the
        // field in the UI has to be an explicit "".
        expect(serverConfigOf(DEFAULT_SETTINGS)).toMatchObject({ binaryPath: "", modelPath: "" });

        const config = serverConfigOf(
            normalizeSettings({ binaryPath: "  C:/bin/llama-server.exe  ", modelPath: "C:/models/a.gguf" }),
        );

        expect(config.binaryPath).toBe("C:/bin/llama-server.exe");
        expect(config.modelPath).toBe("C:/models/a.gguf");
    });

    test("a path that is only whitespace counts as cleared", () => {
        expect(serverConfigOf(normalizeSettings({ binaryPath: "   ", modelPath: "\t" }))).toMatchObject({
            binaryPath: "",
            modelPath: "",
        });
    });

    test("never sends the browser-only settings to the server", () => {
        const config = serverConfigOf(
            normalizeSettings({ setupComplete: true, downloadNoticeAccepted: true, source: "local" }),
        );

        // The module has no use for them and its validator rejects unknown keys.
        expect(config).not.toHaveProperty("setupComplete");
        expect(config).not.toHaveProperty("downloadNoticeAccepted");
        expect(config).not.toHaveProperty("source");
        expect(config).not.toHaveProperty("api");
        expect(config).not.toHaveProperty("qwenTask");
    });
});

describe("activeModelOf", () => {
    test("names a catalog model by repo and file and keeps its dimension", () => {
        expect(activeModelOf(DEFAULT_SETTINGS)).toEqual({
            id: "local:unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-UD-Q4_K_XL.gguf",
            source: "local",
            prefixProfile: "gemma",
            dim: 768,
        });

        const strong = activeModelOf(normalizeSettings({ profile: "strong" }));
        expect(strong.id).toBe("local:Qwen/Qwen3-Embedding-4B-GGUF/Qwen3-Embedding-4B-Q4_K_M.gguf");
        expect(strong.dim).toBe(2560);
        expect(strong.prefixProfile).toBe("qwen3");
    });

    test("keeps the id tied to the catalog, not to the display label", () => {
        // Consumers key their stored vectors on this string; changing it orphans every index.
        expect(activeModelOf(DEFAULT_SETTINGS).id).toBe(
            `local:${LOCAL_MODELS.default.repo}/${LOCAL_MODELS.default.file}`,
        );
    });

    test("leaves the dimension unknown for a custom repo", () => {
        const model = activeModelOf(
            normalizeSettings({
                profile: "custom",
                customModel: { repo: "org/custom-GGUF", file: "custom.gguf", prefixProfile: "qwen3" },
            }),
        );

        expect(model).toEqual({
            id: "local:org/custom-GGUF/custom.gguf",
            source: "local",
            prefixProfile: "qwen3",
            dim: undefined,
        });
    });

    test("identifies a manual file by name and keeps the profile's prefixes", () => {
        const model = activeModelOf(normalizeSettings({ modelPath: "C:\\models\\mine.gguf" }));

        expect(model.id).toBe("local-file:mine.gguf");
        expect(model.dim).toBeUndefined();
        expect(model.prefixProfile).toBe("gemma");

        const strong = activeModelOf(normalizeSettings({ profile: "strong", modelPath: "/opt/models/q.gguf" }));
        expect(strong.id).toBe("local-file:q.gguf");
        expect(strong.prefixProfile).toBe("qwen3");
    });

    test("names an API model by host and model id", () => {
        const model = activeModelOf(
            normalizeSettings({
                source: "api",
                api: { baseUrl: "https://api.openai.com/v1/", model: "text-embedding-3-large", prefixProfile: "none" },
            }),
        );

        expect(model).toEqual({
            id: "api:api.openai.com/text-embedding-3-large",
            source: "api",
            prefixProfile: "none",
            dim: undefined,
        });
    });

    test("still produces a stable id for a base URL without a scheme", () => {
        const model = activeModelOf(
            normalizeSettings({ source: "api", api: { baseUrl: "localhost:8080/v1", model: "m" } }),
        );

        expect(model.id).toBe("api:localhost:8080/m");
    });
});
