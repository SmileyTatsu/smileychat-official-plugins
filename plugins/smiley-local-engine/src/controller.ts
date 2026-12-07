// The seam between the plugin's logic (index.tsx) and its UI (settings-panel.tsx): the UI only
// talks to a LocalEngineController, and activate() builds exactly one.
//
// The controller owns the two things the capability depends on: the current settings (with the
// debounced push to the server module) and the last `/status` answer. Every path that can change
// either one republishes the service status, so a consumer never acts on a stale "ready".

import type {
    EmbeddingsInfo,
    EmbeddingsService,
    ServiceProvision,
    ServiceStatus,
} from "../types/smileychat-plugin-api";

import { EmbeddingError } from "./embedder";
import type { HostFetch } from "./embedder";
import { createHostClient } from "./host-client";
import type { LegacyInstall } from "./server/adopt";
import type { InstallerStatus, ProcessStatus, ServerConfig } from "./server/types";
import { createEmbeddingsService } from "./service";
import { normalizeSettings, serverConfigOf } from "./settings";
import type { PluginSettings } from "./settings";
import { deriveServiceStatus } from "./status";

/** Payload of GET /status on the server module. */
export type ServerStatus = {
    process: ProcessStatus;
    installer: InstallerStatus;
    config: ServerConfig;
    platform: { os: string; arch: string };
    /** Files the memory plugin used to own, and whether they now live here. */
    legacyInstall: LegacyInstall;
};

/**
 * Thin typed wrapper over `api.host.fetch`. Every method rejects with an Error whose message is
 * the server's `{ error: { message } }` text, or an actionable "approve the plugin" message when
 * the host call itself fails (plugin not approved / server module not running).
 *
 * Routes (all relative to /api/plugins/smiley-local-engine/host):
 *   GET /status, POST /config, POST /start, POST /stop, POST /adopt,
 *   POST /binary/install, POST /binary/cancel, DELETE /binary,
 *   POST /models/download, POST /models/cancel, DELETE /models
 */
export type HostClient = {
    status(): Promise<ServerStatus>;
    /** Persists the server-relevant subset of the settings (see serverConfigOf). Returns the saved config. */
    saveConfig(config: Record<string, unknown>): Promise<ServerConfig>;
    /** Starts llama-server now (warm-up) and resolves with its status once ready; rejects with the server's message on failure. */
    start(): Promise<ProcessStatus>;
    stop(): Promise<void>;
    /** Asks the server module to move the memory plugin's llama.cpp and model files here, again. */
    adopt(): Promise<LegacyInstall>;
    installBinary(): Promise<void>;
    cancelBinary(): Promise<void>;
    removeBinary(): Promise<void>;
    downloadModel(): Promise<void>;
    cancelModel(): Promise<void>;
    removeModels(): Promise<void>;
};

export type LastTest = { dim: number; latencyMs: number; at: string };

export type LocalEngineController = {
    // settings
    settings(): PluginSettings;
    updateSettings(patch: Partial<PluginSettings>): void;
    /** Adopts settings saved elsewhere (the app's settings handle); no write-back. */
    replaceSettings(next: PluginSettings): void;
    /** Pushes the server config and reads `/status` once; call after `provide()`. */
    start(): void;
    subscribe(listener: () => void): () => void; // fires on settings, server, test and status changes

    // capability
    service: EmbeddingsService;
    info(): EmbeddingsInfo;
    /** What consumers currently see through `api.services`. */
    status(): ServiceStatus;

    // server
    host: HostClient;
    server(): ServerStatus | null;
    serverError(): Error | null;
    /** Re-reads `/status`, republishes the service status and re-renders the panel. */
    refresh(): Promise<ServerStatus>;

    // probes and migration
    lastTest(): LastTest | null;
    /** Embeds a probe sentence through the same path consumers use; rejects with EmbeddingError. */
    test(): Promise<{ dim: number; latencyMs: number }>;
    adopt(): Promise<LegacyInstall>;
    importedFromMemory(): boolean;
    dismissImportNote(): void;

    dispose(): void;
};

export type ControllerDeps = {
    initialSettings: PluginSettings;
    /** Persists the settings; resolves with the normalized value the app stored. */
    saveSettings(next: PluginSettings): Promise<PluginSettings>;
    hostFetch: HostFetch;
    provision: ServiceProvision;
    /** Whether the one-time import from Semantic Memory happened (kept in `api.storage`). */
    importNote: boolean;
    clearImportNote(): void;
    log?(level: "debug" | "info" | "warn" | "error", message: string, detail?: unknown): void;
    fetchImpl?: typeof fetch;
    /** Injected by tests so the config push does not need a real timer. */
    schedule?: (run: () => void, ms: number) => () => void;
};

/** Settings writes are debounced: the wizard changes several fields in a row. */
const CONFIG_PUSH_DELAY_MS = 800;

/** Same sentence the panel and the log use; one probe keeps "Test" cheap on CPU models. */
const PROBE_TEXT = "The quick brown fox jumps over the lazy dog.";

export function createLocalEngineController(deps: ControllerDeps): LocalEngineController {
    let settings = normalizeSettings(deps.initialSettings);
    let serverStatus: ServerStatus | null = null;
    let serverError: Error | null = null;
    let lastTest: LastTest | null = null;
    let importNote = deps.importNote;
    let disposed = false;

    const host = createHostClient(deps.hostFetch);
    const listeners = new Set<() => void>();
    const schedule = deps.schedule ?? defaultSchedule;
    let cancelConfigPush: (() => void) | null = null;
    let lastConfig = JSON.stringify(serverConfigOf(settings));
    let lastInfoKey = "";
    let notifyQueued = false;

    function notify(): void {
        if (notifyQueued || disposed) {
            return;
        }

        notifyQueued = true;

        queueMicrotask(() => {
            notifyQueued = false;

            for (const listener of [...listeners]) {
                try {
                    listener();
                } catch {
                    // A broken panel must not stop the others.
                }
            }
        });
    }

    const service = createEmbeddingsService({
        getSettings: () => settings,
        hostFetch: deps.hostFetch,
        ...(deps.fetchImpl ? { fetchImpl: deps.fetchImpl } : {}),
        onEmbed(outcome) {
            if (disposed) {
                return;
            }

            if (outcome.ok) {
                // A vector came back: the engine either just worked or just learned its
                // dimension count. Both are worth telling consumers about.
                publish();

                if (!serverStatus) {
                    void refresh().catch(() => undefined);
                }

                notify();

                return;
            }

            // Setup-shaped failures mean the cached /status is wrong (the user may have deleted
            // the model, or the module restarted); re-read it so the message tells the truth.
            if (
                outcome.error.code === "not-ready" ||
                outcome.error.code === "not-installed" ||
                outcome.error.code === "server"
            ) {
                void refresh().catch(() => undefined);
            }
        },
    });

    /** Publishes status + info changes; identical values are dropped by the app's registry. */
    function publish(): void {
        if (disposed) {
            return;
        }

        const info = service.info();
        const key = `${info.modelId}|${info.label}|${info.family ?? ""}|${info.dimensions ?? ""}`;

        if (key !== lastInfoKey) {
            lastInfoKey = key;
            // The model (or its dimension count) changed without a status change.
            deps.provision.notifyChanged();
        }

        deps.provision.setStatus(
            deriveServiceStatus({ settings, server: serverStatus, serverError }),
        );
    }

    /** Pushes the server-relevant settings; local only, and only when something changed. */
    function pushConfig(): void {
        if (settings.source !== "local") {
            return;
        }

        const next = JSON.stringify(serverConfigOf(settings));

        if (next === lastConfig) {
            return;
        }

        lastConfig = next;
        cancelConfigPush?.();
        cancelConfigPush = schedule(() => {
            cancelConfigPush = null;

            if (disposed) {
                return;
            }

            void host
                .saveConfig(serverConfigOf(settings))
                // Debug, not error: the plugin may simply not be approved yet,
                // and the panel shows that state on its own.
                .then(() => deps.log?.("debug", "server: config saved"))
                .catch((error: unknown) => deps.log?.("debug", `server: config not saved (${describe(error)})`));
        }, CONFIG_PUSH_DELAY_MS);
    }

    async function refresh(): Promise<ServerStatus> {
        try {
            const status = await host.status();

            serverStatus = status;
            serverError = null;
            publish();
            notify();

            return status;
        } catch (error) {
            serverError = asError(error);
            publish();
            notify();

            throw serverError;
        }
    }

    async function test(): Promise<{ dim: number; latencyMs: number }> {
        const startedAt = new Date().toISOString();
        const before = performance.now();
        const vectors = await service.embed([PROBE_TEXT], { role: "document" });

        if (vectors.length !== 1) {
            throw new EmbeddingError(
                "bad-response",
                "The engine returned no vector for the test sentence.",
                "Check the base URL and the model name; the endpoint is not answering like an embeddings API.",
            );
        }

        const result = { dim: vectors[0].length, latencyMs: Math.round(performance.now() - before) };
        lastTest = { ...result, at: startedAt };
        notify();

        // A test that worked is proof the install is healthy; a test that failed already
        // triggered a refresh in `onEmbed`.
        await refresh().catch(() => undefined);

        return result;
    }

    return {
        settings: () => settings,

        updateSettings(patch) {
            // Optimistic so the controls respond immediately; the save echoes the normalized
            // value back below and through the app's settings subscription.
            settings = normalizeSettings({ ...settings, ...patch });
            pushConfig();
            publish();
            notify();

            void deps
                .saveSettings(settings)
                .then((saved) => {
                    if (disposed) {
                        return;
                    }

                    settings = normalizeSettings(saved);
                    pushConfig();
                    publish();
                    notify();
                })
                .catch((error: unknown) => deps.log?.("error", `settings: ${describe(error)}`));
        },

        replaceSettings(next) {
            settings = normalizeSettings(next);
            pushConfig();
            publish();
            notify();
        },

        start() {
            pushConfig();
            void refresh().catch(() => undefined);
        },

        subscribe(listener) {
            listeners.add(listener);

            return () => {
                listeners.delete(listener);
            };
        },

        service,
        info: () => service.info(),
        status: () => deriveServiceStatus({ settings, server: serverStatus, serverError }),

        host,
        server: () => serverStatus,
        serverError: () => serverError,
        refresh,

        lastTest: () => lastTest,
        test,

        async adopt() {
            const legacy = await host.adopt();

            // The moved files change what is installed, so the cached status is worthless.
            await refresh().catch(() => undefined);

            return legacy;
        },

        importedFromMemory: () => importNote,

        dismissImportNote() {
            if (!importNote) {
                return;
            }

            importNote = false;
            deps.clearImportNote();
            notify();
        },

        dispose() {
            disposed = true;
            cancelConfigPush?.();
            cancelConfigPush = null;
            listeners.clear();
        },
    };
}

function defaultSchedule(run: () => void, ms: number): () => void {
    const timer = setTimeout(run, ms);

    return () => clearTimeout(timer);
}

function describe(error: unknown): string {
    return error instanceof Error ? error.message : String(error);
}

function asError(error: unknown): Error {
    return error instanceof Error ? error : new Error(String(error));
}
