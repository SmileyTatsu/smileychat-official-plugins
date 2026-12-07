import { describe, expect, test } from "bun:test";

import type { InstallerStatus, ProcessStatus } from "./server/types";
import { DEFAULT_SETTINGS, normalizeSettings } from "./settings";
import type { PluginSettings } from "./settings";
import { APPROVAL_SENTENCE, deriveServiceStatus } from "./status";
import type { EngineSnapshot } from "./status";

function task(state: InstallerStatus["binary"]["task"]["state"], extra: Partial<InstallerStatus["binary"]["task"]> = {}) {
    return { state, received: 0, total: 0, ...extra };
}

function installer(overrides: {
    binary?: Partial<InstallerStatus["binary"]>;
    model?: Partial<InstallerStatus["model"]>;
} = {}): InstallerStatus {
    return {
        binary: {
            installed: true,
            backend: "cpu",
            bytesOnDisk: 1000,
            task: task("done"),
            ...overrides.binary,
        },
        model: {
            installed: true,
            file: "m.gguf",
            bytesOnDisk: 1000,
            task: task("done"),
            ...overrides.model,
        },
    };
}

function process(state: ProcessStatus["state"], extra: Partial<ProcessStatus> = {}): ProcessStatus {
    return { state, ...extra };
}

function snapshot(binary: Partial<InstallerStatus["binary"]>, model: Partial<InstallerStatus["model"]>, proc: ProcessStatus) {
    return { installer: installer({ binary, model }), process: proc } satisfies EngineSnapshot;
}

function statusOf(settings: PluginSettings, server: EngineSnapshot | null, error: Error | null = null) {
    return deriveServiceStatus({ settings, server, serverError: error });
}

describe("deriveServiceStatus", () => {
    test("an API source with a base URL and the notice accepted is ready", () => {
        const settings = normalizeSettings({ source: "api", apiNoticeAccepted: true });

        expect(statusOf(settings, null)).toEqual({ state: "ready" });
    });

    test("an API source without a base URL is unavailable and says where to fix it", () => {
        const settings = normalizeSettings({ source: "api", apiNoticeAccepted: true });
        // Bypasses normalization on purpose: the rule must hold for a hand-built value too.
        settings.api.baseUrl = "   ";

        const status = statusOf(settings, null);

        expect(status.state).toBe("unavailable");
        expect(status.message).toContain("Local Engine settings");
    });

    test("an API source without the notice is unavailable and names the endpoint", () => {
        const settings = normalizeSettings({
            source: "api",
            api: { baseUrl: "https://api.example.test/v1" },
        });

        const status = statusOf(settings, null);

        expect(status).toEqual({
            state: "unavailable",
            message: "Confirm in Local Engine settings that your text will be sent to api.example.test.",
        });
    });

    test("the consent gate only applies to the API source", () => {
        // Local installs moved over from Semantic Memory must keep working without a new answer:
        // their notice covers downloads, and the panel asks for that at install time.
        const local = normalizeSettings({ source: "local", apiNoticeAccepted: false });

        expect(statusOf(local, snapshot({}, {}, process("stopped")))).toEqual({ state: "ready" });
    });

    test("says starting before the first /status answer", () => {
        expect(statusOf(DEFAULT_SETTINGS, null)).toEqual({ state: "starting", message: "Checking the local engine…" });
    });

    test("an unreachable server module is unavailable and names the approval", () => {
        const status = statusOf(DEFAULT_SETTINGS, null, new Error("no approval"));

        expect(status.state).toBe("unavailable");
        expect(status.message).toContain(APPROVAL_SENTENCE);
    });

    test("a running download is starting and quotes the installer's own progress text", () => {
        const server = snapshot(
            { installed: false, task: task("running", { message: "Downloading llama-b12686-bin-win-cpu-x64.zip", received: 10, total: 100 }) },
            {},
            process("stopped"),
        );

        expect(statusOf(DEFAULT_SETTINGS, server)).toEqual({
            state: "starting",
            message: "Downloading llama-b12686-bin-win-cpu-x64.zip",
        });
    });

    test("a model download is starting even when llama.cpp is already installed", () => {
        const server = snapshot({}, { installed: false, task: task("running") }, process("stopped"));

        expect(statusOf(DEFAULT_SETTINGS, server)).toEqual({ state: "starting", message: "Downloading the embedding model…" });
    });

    test("a server that is coming up is starting", () => {
        const server = snapshot({}, {}, process("starting"));

        expect(statusOf(DEFAULT_SETTINGS, server)).toEqual({
            state: "starting",
            message: "Starting the local embedding server…",
        });
    });

    test("a failed download is unavailable and names the task", () => {
        const server = snapshot(
            { installed: false, task: task("error", { error: "connection reset" }) },
            {},
            process("stopped"),
        );

        const status = statusOf(DEFAULT_SETTINGS, server);

        expect(status.state).toBe("unavailable");
        expect(status.message).toContain("llama.cpp download failed: connection reset");
    });

    test("nothing installed yet is unavailable and points at the button", () => {
        const server = snapshot(
            { installed: false, task: task("idle") },
            { installed: false, task: task("idle") },
            process("stopped"),
        );

        const status = statusOf(DEFAULT_SETTINGS, server);

        expect(status.state).toBe("unavailable");
        expect(status.message).toContain("llama.cpp and the embedding model are not installed yet");
        expect(status.message).toContain("Install and test");
    });

    test("a manual path that points at nothing is called out instead of blamed on a download", () => {
        const settings = normalizeSettings({ modelPath: "C:\\nope\\missing.gguf" });
        const server = snapshot({}, { installed: false, task: task("idle") }, process("stopped"));

        const status = statusOf(settings, server);

        expect(status.state).toBe("unavailable");
        expect(status.message).toContain("does not point at a file");
    });

    test("an installed engine with a failed start is unavailable and keeps the server's error", () => {
        const server = snapshot({}, {}, process("error", { lastError: "CUDA driver version is insufficient" }));

        const status = statusOf(DEFAULT_SETTINGS, server);

        expect(status.state).toBe("unavailable");
        expect(status.message).toContain("CUDA driver version is insufficient");
        expect(status.message).toContain("Device");
    });

    test("an installed engine whose server is stopped is ready: the next embed cold-starts it", () => {
        expect(statusOf(DEFAULT_SETTINGS, snapshot({}, {}, process("stopped")))).toEqual({ state: "ready" });
        expect(statusOf(DEFAULT_SETTINGS, snapshot({}, {}, process("ready")))).toEqual({ state: "ready" });
    });
});
