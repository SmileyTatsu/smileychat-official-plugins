/**
 * Plugin entry point: the browser half of Smiley Embeddings Memory.
 *
 * `activate()` builds one `MemoryController` and wires the app's extension points
 * to it: settings (Options), the settings panel, the viewer modal, the prompt
 * injector, the message-update middleware, the state subscription that drives
 * background indexing, and the stylesheet. Everything it creates is torn down by
 * the returned cleanup function.
 *
 * Since 0.2.0 the plugin embeds nothing itself. It takes a handle on the app's
 * `embeddings@1` capability; a provider plugin (Smiley Local Engine is the
 * official one) is what loads a model and answers. The handle is subscribed once
 * so a provider that appears, changes model or becomes ready is picked up
 * without a reload, and so an absent provider costs nothing at all.
 *
 * Nothing here is allowed to break a generation: the injector never throws and
 * indexing is fire-and-forget.
 */

import type { SmileyPluginApi } from "../types/smileychat-plugin-api";

import type { MemoryController } from "./controller";
import { EmbeddingError, createEmbedder, describeProvider, testEmbedding } from "./embedder";
import type { Embedder } from "./embedder";
import { createIndexer, createOrphanSweeper } from "./indexer";
import { buildInjection, runWithTimeout } from "./injection";
import { chatMessagesForIndex, messagesFingerprint, retrievalMessages } from "./messages";
import { MemoryModal } from "./modal";
import { emptyRetrievalResult, retrieveMemories } from "./retrieval";
import type { RetrievalResult } from "./retrieval";
import { DEFAULT_SETTINGS, SETTINGS_KEY, normalizeSettings } from "./settings";
import type { PluginSettings } from "./settings";
import { MemorySettingsPanel } from "./settings-panel";
// `with { type: "text" }` is what hands over the stylesheet itself; a plain CSS
// import would make Bun emit a separate asset and give `styles` its module
// object instead of the text `api.ui.addStyles` needs.
import styles from "./styles.css" with { type: "text" };
import { createTrace } from "./trace";
import type { Trace, TraceLevel, TraceScope } from "./trace";

/** Delay before the orphan sweep, so it never competes with activation. */
const SWEEP_DELAY_MS = 3000;

export async function activate(api: SmileyPluginApi) {
    const trace = createMirroredTrace(api);

    // These settings are plain local data (`api.settings`): no secret lives here
    // any more, because no key or endpoint does. A 0.1.x engine configuration is
    // preserved once as `legacyEngine` for the engine plugin to import.
    const handle = await api.settings.register<PluginSettings>({
        key: SETTINGS_KEY,
        defaultValues: DEFAULT_SETTINGS,
        normalize: normalizeSettings,
    });

    let settings = normalizeSettings(handle.get() ?? DEFAULT_SETTINGS);

    // One handle for the whole activation: the app keeps it valid while the
    // plugin runs, and `get()`/`status()` are cheap, so nothing is cached here.
    const service = api.services.use("embeddings");
    const embedder: Embedder = createEmbedder({
        service,
        getSettings: () => settings,
    });

    const listeners = new Set<() => void>();
    let notifyQueued = false;

    /** One notification per burst: indexing emits a change per message. */
    function notify(): void {
        if (notifyQueued) {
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

    /** The active chat as the indexer sees it (visible swipe, cleaned text). */
    function activeChat() {
        const snapshot = api.state.getSnapshot();
        const chat = snapshot?.activeChat;

        if (!snapshot || !chat) {
            return null;
        }

        return { id: chat.id, messages: chatMessagesForIndex(snapshot.messages) };
    }

    const indexer = createIndexer({
        storage: api.storage,
        getSettings: () => settings,
        getEmbedder: () => embedder,
        getChat: activeChat,
        trace,
    });

    // Index files outlive the chat they belong to; without a delete event the
    // only moments a stale one can be noticed are activation and chat switches.
    const sweeper = createOrphanSweeper({
        storage: api.storage,
        listChatIds: async () => (await api.actions.listChats()).map((chat) => chat.id),
        trace,
    });

    /**
     * The provider is the one thing whose change does not reach this plugin as a
     * settings or snapshot update, so it gets its own subscription. The line is
     * logged only when the state or the model actually changed: a provider that
     * reports progress must not fill the log once per message.
     */
    let lastProviderLine = "";

    function noteProvider(): void {
        const status = embedder.status;
        const line = describeProvider(status);
        // Once per change, never per message: the log says where the text went,
        // because that is the one thing memory cannot decide and the user
        // genuinely cannot see.
        const destination = embedder.model.remote ? "text leaves the device" : "text stays on the device";

        if (line !== lastProviderLine) {
            lastProviderLine = line;
            trace.log(
                status.state === "ready" ? "info" : "debug",
                "provider",
                `embeddings: ${line}${status.state === "ready" ? `, ${destination}` : ""}`,
            );
        }

        // A provider that just became ready resumes whatever the indexer had to
        // leave behind. `schedule()` is debounced and a no-op without a chat.
        if (status.state === "ready") {
            indexer.schedule();
        }
    }

    const unsubscribeProvider = service.onChange(() => {
        noteProvider();
        notify();
    });

    noteProvider();

    /**
     * `api.model.estimateTokens` only accepts a message array and requires the
     * `model:generate` permission this plugin does not declare, so the call is
     * guarded and a plain character estimate keeps the token cap meaningful.
     */
    function estimateTokens(text: string): number {
        try {
            return api.model.estimateTokens([{ role: "system", content: text }]);
        } catch {
            return Math.ceil(text.length / 4);
        }
    }

    /**
     * One retrieval, bounded by the settings timeout, logged either way.
     * `remember` is false for a dry run: it must not replace the record of what
     * the last real turn injected.
     */
    async function retrieve(
        chatId: string,
        messages: { id: string; text: string }[],
        draft: string | undefined,
        remember: boolean,
    ): Promise<RetrievalResult> {
        const current = settings;

        const result = await runWithTimeout(async (signal) => {
            // A message that arrived after the last state change is indexed for
            // the next turn, not after this one finishes.
            indexer.schedule();

            // A corrupt or missing index is "no match", never a failed prompt build.
            const index = await indexer.readIndex(chatId).catch(() => null);

            return retrieveMemories({
                index,
                messages,
                settings: current,
                embedder,
                estimateTokens,
                signal,
                ...(draft === undefined ? {} : { draft }),
            });
        }, current.timeoutMs);

        trace.log("info", "retrieval", result.line);

        if (remember) {
            trace.setLastInjection({
                at: new Date().toISOString(),
                chatId,
                result,
                dryRun: false,
            });
        }

        return result;
    }

    const controller: MemoryController = {
        settings: () => settings,

        updateSettings(patch) {
            // Optimistic so the controls respond immediately; the handle echoes
            // the normalized value back through its subscription. The embedder
            // reads the settings it needs at call time, so a change needs no
            // rebuild, and the next index run picks the new values up by itself.
            settings = normalizeSettings({ ...settings, ...patch });
            notify();

            void handle
                .set(settings)
                .then((saved) => {
                    settings = normalizeSettings(saved);
                    notify();
                })
                .catch((error: unknown) => {
                    trace.log("error", "ui", `settings: ${describe(error)}`);
                });
        },

        subscribe(listener) {
            listeners.add(listener);

            return () => {
                listeners.delete(listener);
            };
        },

        trace,
        embedder: () => embedder,
        provider: () => embedder.status,

        activeChatId: () => api.state.getSnapshot()?.activeChat?.id ?? null,

        // The snapshot carries no composer draft (`PluginAppSnapshot` has no such
        // field), so the viewer shows its own text box for the dry run.
        currentDraft: () => null,

        // An empty id while no provider is registered: the status is `paused`
        // then, and the id is only compared against the index's own.
        indexStatus: () => indexer.status(embedder.model.id),
        progress: () => indexer.progress(),
        indexAll: () => indexer.indexAll(),
        reindex: () => indexer.reindex(),
        cancelIndexing: () => indexer.cancel(),
        purge: () => indexer.purge(),

        async test() {
            try {
                const result = await testEmbedding(embedder);
                trace.log("info", "embed", `test: dim=${result.dim} in ${result.latencyMs} ms`);

                return result;
            } catch (error) {
                // Re-thrown for the panel to show; the log keeps the hint
                // next to the measurement it belongs to.
                trace.log("error", "embed", `test failed: ${describeEmbeddingError(error)}`);
                throw error;
            }
        },

        async dryRun(draft) {
            const snapshot = api.state.getSnapshot();
            const chat = snapshot?.activeChat;

            if (!snapshot || !chat) {
                trace.log("warn", "retrieval", "dry run: no active chat");

                return emptyRetrievalResult("no-queries", "no match: no active chat");
            }

            return retrieve(chat.id, retrievalMessages(snapshot.messages), draft, false);
        },
    };

    // Indexing trigger for chat switches, new messages, deletions, swipes and
    // edits. Message ids alone miss a new swipe: the id stays put while
    // `swipes` grows and `activeSwipeIndex` moves, so the visible text is
    // fingerprinted too. A streaming turn changes that fingerprint on every
    // token; `indexer.schedule()` debounces, so tokens coalesce into one run
    // after the text settles. The panel is only re-rendered on structural
    // changes, never per token.
    let lastStructuralKey = "";
    let lastContentKey = "";
    let lastChatKey = "";

    const unsubscribeState = api.state.subscribe((snapshot) => {
        const chatId = snapshot.activeChat?.id ?? "";
        const structuralKey = `${chatId}|${snapshot.messages.map((message) => message.id).join(",")}`;
        const contentKey = `${structuralKey}|${messagesFingerprint(snapshot.messages)}`;

        if (contentKey === lastContentKey) {
            return;
        }

        lastContentKey = contentKey;

        // The run reads the chat when it fires (see `getChat`), never here: the
        // update middleware is called before the app applies the new swipe.
        indexer.schedule();

        if (chatId !== lastChatKey) {
            lastChatKey = chatId;
            // No delete event exists, so a chat switch is the moment a deleted
            // chat's index is most likely already gone. Throttled in the sweeper.
            void sweeper.maybeSweep();
        }

        if (structuralKey !== lastStructuralKey) {
            lastStructuralKey = structuralKey;
            notify();
        }
    });

    // Edits, swipes and regenerations keep the message id, so they only reach us
    // here. Synchronous and returning `undefined`: a returned message would
    // replace the one the app is saving.
    api.chat.registerMessageUpdateMiddleware(() => {
        indexer.schedule();

        return undefined;
    });

    api.chat.registerPromptInjector(async (context) => {
        try {
            const current = settings;

            if (!current.enabled) {
                return [];
            }

            indexer.schedule();

            const result = await retrieve(
                context.chat.id,
                retrievalMessages(context.messages),
                undefined,
                true,
            );
            const injection = buildInjection(result, current);

            return injection ? [injection] : [];
        } catch (error) {
            // The app aborts the whole prompt build on a rejection, so a broken
            // injection becomes an empty one plus a log line.
            trace.log("error", "retrieval", `injector failed: ${describe(error)}`);

            return [];
        }
    });

    // Deleting a chat leaves its index behind (the app has no delete event), so
    // the registry is swept against the real chat list once the app is settled,
    // and again on chat switches through the throttle.
    const sweepTimer = setTimeout(() => {
        void sweeper.sweep();
    }, SWEEP_DELAY_MS);

    api.ui.addStyles(styles);

    api.ui.registerSettingsPanel({
        id: "settings",
        label: "Semantic Memory",
        settingsKey: SETTINGS_KEY,
        render: () => <MemorySettingsPanel controller={controller} />,
    });

    api.ui.registerHeaderAction({
        id: "open-memory",
        label: "Memory",
        // Inline SVG: `lucide-preact` is not a dependency of this plugin, and one
        // icon is not worth adding it.
        renderIcon: () => (
            <svg
                viewBox="0 0 24 24"
                width="17"
                height="17"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
            >
                <rect x="7" y="7" width="10" height="10" rx="2" />
                <path d="M10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4" />
            </svg>
        ),
        run() {
            api.ui.openModal({
                id: "memory",
                title: "Semantic Memory",
                render: ({ close }) => <MemoryModal controller={controller} onClose={close} />,
            });
        },
    });

    // Settings, index/indexer, provider and trace changes all reach the panels
    // through the controller.
    const unsubscribeSettings = handle.subscribe((next) => {
        settings = normalizeSettings(next);
        notify();
    });
    const unsubscribeIndexer = indexer.onChange(notify);
    const unsubscribeTrace = trace.onChange(notify);

    return () => {
        clearTimeout(sweepTimer);

        unsubscribeState();
        unsubscribeSettings();
        unsubscribeIndexer();
        unsubscribeTrace();
        unsubscribeProvider();
        // Aborts an in-flight embedding request and clears the debounce timer.
        indexer.dispose();
        listeners.clear();
    };
}

/**
 * The app's logger is the only record that survives a reload, so every trace
 * entry is mirrored at the same level. The in-memory buffer stays the source of
 * truth for the viewer.
 */
function createMirroredTrace(api: SmileyPluginApi): Trace {
    const inner = createTrace();

    return {
        log(level: TraceLevel, scope: TraceScope, message: string, detail?: unknown) {
            inner.log(level, scope, message, detail);

            const line = `[${scope}] ${message}`;
            const record = asDetail(detail);

            if (level === "error") {
                api.logger.error(line, detail);
            } else if (record === undefined) {
                api.logger[level](line);
            } else {
                api.logger[level](line, record);
            }
        },
        logs: () => inner.logs(),
        onChange: (listener) => inner.onChange(listener),
        setLastInjection: (injection) => inner.setLastInjection(injection),
        lastInjection: () => inner.lastInjection(),
        clear: () => inner.clear(),
    };
}

/** `api.logger` takes a record; any other detail is wrapped instead of dropped. */
function asDetail(detail: unknown): Record<string, unknown> | undefined {
    if (detail === undefined) {
        return undefined;
    }

    if (typeof detail === "object" && detail !== null && !Array.isArray(detail)) {
        return detail as Record<string, unknown>;
    }

    return { detail };
}

function describe(error: unknown): string {
    return error instanceof Error ? error.message : String(error);
}

/** An `EmbeddingError`'s hint is the actionable half, so it is kept in the log. */
function describeEmbeddingError(error: unknown): string {
    if (error instanceof EmbeddingError) {
        return error.hint ? `${error.message} ${error.hint}` : error.message;
    }

    return describe(error);
}
