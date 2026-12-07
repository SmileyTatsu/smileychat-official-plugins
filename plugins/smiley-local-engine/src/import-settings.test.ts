import { describe, expect, test } from "bun:test";

import { LEGACY_PLUGIN_ID, LEGACY_SETTINGS_URL, readLegacySettings } from "./import-settings";
import { DEFAULT_SETTINGS } from "./settings";
import { deriveServiceStatus } from "./status";

function respondWith(body: unknown, init: ResponseInit = {}): typeof fetch {
    return (async () => Response.json(body as Record<string, unknown>, init)) as unknown as typeof fetch;
}

describe("readLegacySettings", () => {
    test("reads the semantic memory plugin's settings file", async () => {
        let seen = "";

        const result = await readLegacySettings((async (url: string) => {
            seen = String(url);

            return Response.json({ source: "local", device: "cpu", profile: "strong" });
        }) as unknown as typeof fetch);

        expect(seen).toBe(LEGACY_SETTINGS_URL);
        expect(seen).toBe(`/api/plugins/${LEGACY_PLUGIN_ID}/storage/settings`);
        expect(result.found).toBe(true);
        expect(result.settings?.device).toBe("cpu");
        expect(result.settings?.profile).toBe("strong");
    });

    test("prefers legacyEngine when the consumer stored the engine settings there", async () => {
        const result = await readLegacySettings(
            respondWith({ enabled: true, topK: 4, legacyEngine: { source: "api", api: { model: "m" } } }),
        );

        expect(result.found).toBe(true);
        expect(result.settings?.source).toBe("api");
        expect(result.settings?.api.model).toBe("m");
        // Whatever the consumer keeps for itself does not leak into the engine settings.
        expect(result.settings).not.toHaveProperty("topK");
    });

    test("normalizes what it imports", async () => {
        const result = await readLegacySettings(
            respondWith({ ctx: 99_999, idleMinutes: -5, api: { baseUrl: " https://example.test/v1/// " } }),
        );

        expect(result.settings?.ctx).toBe(32768);
        expect(result.settings?.idleMinutes).toBe(0);
        expect(result.settings?.api.baseUrl).toBe("https://example.test/v1");
    });

    test("treats a missing file as nothing to import", async () => {
        const result = await readLegacySettings(respondWith({ error: "Plugin storage key not found." }, { status: 404 }));

        expect(result.found).toBe(false);
        expect(result.settings).toBeNull();
        expect(result.reason).toContain("no saved settings");
    });

    test("treats a failed request as nothing to import", async () => {
        const result = await readLegacySettings((async () => {
            throw new TypeError("Failed to fetch");
        }) as unknown as typeof fetch);

        expect(result.found).toBe(false);
        expect(result.reason).toContain("Failed to fetch");
    });

    test("refuses a file that holds no engine fields", async () => {
        const result = await readLegacySettings(respondWith({ chunkSize: 800, threshold: 0.5 }));

        expect(result.found).toBe(false);
        expect(result.reason).toContain("no engine fields");
    });

    test("refuses a file that is not an object", async () => {
        expect((await readLegacySettings(respondWith([1, 2, 3]))).found).toBe(false);
        expect((await readLegacySettings(respondWith("nope"))).found).toBe(false);
    });

    test("an imported file keeps the defaults for fields it does not have", async () => {
        const result = await readLegacySettings(respondWith({ source: "local" }));

        expect(result.settings?.profile).toBe(DEFAULT_SETTINGS.profile);
        expect(result.settings?.qwenTask).toBe(DEFAULT_SETTINGS.qwenTask);
    });
});

describe("imported API consent", () => {
    test("an accepted notice keeps an imported API setup ready", async () => {
        const result = await readLegacySettings(
            respondWith({
                source: "api",
                apiNoticeAccepted: true,
                api: { baseUrl: "https://api.example.test/v1", model: "m" },
            }),
        );

        expect(result.settings?.apiNoticeAccepted).toBe(true);
        // The user already agreed in Semantic Memory: the import must not ask again.
        expect(deriveServiceStatus({ settings: result.settings!, server: null, serverError: null })).toEqual({
            state: "ready",
        });
    });

    test("an import without the notice stays unavailable until the box is ticked", async () => {
        const result = await readLegacySettings(
            respondWith({ source: "api", api: { baseUrl: "https://api.example.test/v1", model: "m" } }),
        );

        expect(result.settings?.apiNoticeAccepted).toBe(false);
        expect(deriveServiceStatus({ settings: result.settings!, server: null, serverError: null })).toEqual({
            state: "unavailable",
            message: "Confirm in Local Engine settings that your text will be sent to api.example.test.",
        });
    });

    test("a fresh local setup imported from memory is ready without either notice", async () => {
        const result = await readLegacySettings(respondWith({ source: "local", downloadNoticeAccepted: true }));

        expect(
            deriveServiceStatus({
                settings: result.settings!,
                server: {
                    installer: {
                        binary: { installed: true, bytesOnDisk: 1, task: { state: "done", received: 0, total: 0 } },
                        model: { installed: true, bytesOnDisk: 1, task: { state: "done", received: 0, total: 0 } },
                    },
                    process: { state: "stopped" },
                },
                serverError: null,
            }),
        ).toEqual({ state: "ready" });
    });
});
