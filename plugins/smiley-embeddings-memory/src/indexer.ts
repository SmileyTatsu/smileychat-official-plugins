/**
 * The background indexer: keeps one chat's embedding index in step with its
 * messages.
 *
 * Everything the app owns arrives through small injected functions, so the whole
 * state machine (debounce, batching, cancellation, error state) is testable
 * without a browser, a server or a chat store.
 *
 * Two invariants drive the design:
 * - One run per chat at a time. A second request joins the run in flight instead
 *   of restarting it, and the per-chat promise chain keeps a queued run from
 *   overlapping the previous one.
 * - Progress is persisted per message (`appendMessageChunks`), so a cancel, a
 *   crash or a reload keeps every message that already finished.
 *
 * Since 0.2.0 the vectors come from the app's `embeddings@1` service. When no
 * provider is ready (missing, disabled, or still loading its model) a run ends
 * before it reads the index: no exception, no failure state, and the next
 * trigger — the state subscription re-fires `schedule()` when the provider
 * becomes ready — picks the work up again. Automatic runs also respect the
 * provider's `remote` flag: bulk work against a provider that sends the text
 * away waits for the user to ask for it.
 */

import { chunkText } from "./chunking";
import type { Embedder } from "./embedder";
import { EmbeddingError, describeProvider } from "./embedder";
import type { IndexState, IndexStatus, IndexerProgress } from "./controller";
import type { ChatIndex, StorageLike } from "./index-store";
import {
    appendMessageChunks,
    createIndex,
    loadIndex,
    modelMatches,
    purgeIndex,
    removeMessages,
    sweepOrphans,
} from "./index-store";
import { planReconcile } from "./reconcile";
import type { ChatMessageLike, ReconcilePlan } from "./reconcile";
import type { PluginSettings } from "./settings";
import type { Trace } from "./trace";

/** The active chat reduced to what the indexer reads. */
export type IndexerChat = {
    id: string;
    /** Cleaned text per indexable message, in chat order (see messages.ts). */
    messages: ChatMessageLike[];
};

export type IndexerDeps = {
    storage: StorageLike;
    getSettings(): PluginSettings;
    /**
     * The embedder for the current settings. Read at the start of every run, so
     * a settings change is picked up by the next trigger without a restart.
     */
    getEmbedder(): Embedder;
    getChat(): IndexerChat | null;
    trace: Trace;
    /** Injected so tests get deterministic durations. */
    now?(): number;
    /** Debounce for `schedule()`; 1500 ms keeps a burst of edits to one run. */
    scheduleMs?: number;
};

export type Indexer = {
    /** Plan against the loaded index and embed/drop what changed. */
    reconcileNow(): Promise<void>;
    /** Index every message of the open chat, ignoring the auto-index policy. */
    indexAll(): Promise<void>;
    /** Purge, then index everything again with the active model. */
    reindex(): Promise<void>;
    purge(): Promise<void>;
    /** Debounced trigger used by the app subscriptions. */
    schedule(): void;
    cancel(): void;
    status(activeModelId: string): Promise<IndexStatus>;
    progress(): IndexerProgress;
    /**
     * Read-only index for `chatId`: the cache for the active chat, a plain load
     * for any other. Never writes, so the injector can call it per turn.
     */
    readIndex(chatId: string): Promise<ChatIndex | null>;
    onChange(listener: () => void): () => void;
    dispose(): void;
};

type RunKind = "reconcile" | "all";

/**
 * The embedder already batches at 16; capping here as well is what lets one
 * request cover several short messages while a single long message is split
 * across batches and appended once, when complete.
 */
const EMBED_BATCH = 16;

/**
 * Above this, an automatic run against a remote provider waits for the user's
 * own "Index this chat". The number is the 0.1.x one (it was `API_AUTO_LIMIT`
 * and keyed on the API source): 20 messages is a handful of requests at most,
 * which is small enough that a chat switch cannot quietly spend real money.
 */
export const REMOTE_AUTO_LIMIT = 20;

/**
 * True when the backlog is exactly the case automatic indexing leaves alone: a
 * remote provider and more than the cap. The UI uses it to decide whether the
 * status detail explains the wait; everything else about the policy lives in
 * `autoAllowed`.
 */
export function isAutoDeferred(
    model: { remote?: boolean },
    status: { state: IndexState; messagesPending: number },
): boolean {
    return (
        Boolean(model.remote) &&
        status.messagesPending > REMOTE_AUTO_LIMIT &&
        (status.state === "stale" || status.state === "empty")
    );
}

const DEFAULT_SCHEDULE_MS = 1500;

type Failure = { kind: "error" | "model-mismatch"; message: string };

type RunState = {
    chatId: string;
    controller: AbortController;
    cancelling: boolean;
    done: number;
    total: number;
    /** Chunks in the index right now, updated after each message is appended. */
    chunks: number;
    /**
     * Chunks this run wrote. Lives on the run, not in a local of `execute`: an
     * abort unwinds out of `embedPlan`, so a returned count was always 0 while
     * the index already held the chunks that did finish.
     */
    added: number;
    startedAt: string;
};

type Inflight = { chatId: string; promise: Promise<void> };

/** A vector whose size disagrees with the index: never mixed, never averaged. */
class DimensionMismatch extends Error {
    constructor(expected: number, actual: number) {
        super(
            `The embedder returned ${actual}d vectors but the index is ${expected}d. The model behind this id changed; press Re-index to rebuild it.`,
        );
        this.name = "DimensionMismatch";
    }
}

export function createIndexer(deps: IndexerDeps): Indexer {
    const trace = deps.trace;
    const scheduleMs = deps.scheduleMs ?? DEFAULT_SCHEDULE_MS;
    const now = deps.now ?? (() => Date.now());

    const listeners = new Set<() => void>();
    const chains = new Map<string, Promise<void>>();

    /** Only the active chat is decoded in memory; another chat is loaded on demand. */
    let cached: { chatId: string; modelId: string; index: ChatIndex } | null = null;
    let running: RunState | null = null;
    let inflight: Inflight | null = null;
    let failure: Failure | null = null;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let disposed = false;

    function notify(): void {
        for (const listener of [...listeners]) {
            try {
                listener();
            } catch {
                // A broken panel must not break indexing.
            }
        }
    }

    function fail(kind: Failure["kind"], message: string): void {
        failure = { kind, message };
        trace.log("error", "index", message, { scope: "index" });
        notify();
    }

    function clearFailure(): void {
        failure = null;
    }

    /**
     * The cache is keyed by the model that was active when it was loaded: a
     * model change must not reuse vectors from the old space, and the index on
     * disk stays untouched so status can report the mismatch.
     */
    function dropCacheFor(chatId?: string): void {
        if (!chatId || cached?.chatId === chatId) {
            cached = null;
        }
    }

    async function readIndex(chatId: string): Promise<ChatIndex | null> {
        const modelId = deps.getEmbedder().model.id;

        if (cached && cached.chatId === chatId && cached.modelId === modelId) {
            return cached.index;
        }

        const index = await loadIndex(deps.storage, chatId);
        const activeChatId = deps.getChat()?.id ?? null;

        // Loading another chat must not evict the active one: the prompt
        // injector asks for its own chat id, which can differ from the one the
        // workspace is showing while a generation is prepared.
        if (index && activeChatId === chatId) {
            cached = { chatId, modelId, index };
        }

        return index;
    }

    /**
     * Auto-index policy for the debounced path.
     *
     * A provider that keeps the text on this device costs nothing, so the user's
     * switch is the only limit: with it on, a backlog is indexed in the
     * background; with it off, an index that already exists is still kept up to
     * date, but a chat that was never indexed waits for "Index this chat".
     *
     * A provider that reports `remote` sends every text away and may charge for
     * it, so automatic indexing is capped: the small diff of a chat switch or a
     * new message is embedded, and anything bigger waits for the user to press
     * "Index this chat". This is the 0.1.x API-source rule, moved from
     * `settings.source` to the capability's own `info().remote` flag, because
     * memory no longer knows or chooses where the vectors come from. Manual runs
     * are never limited.
     */
    function autoAllowed(model: { remote?: boolean }, settings: PluginSettings, plan: ReconcilePlan, index: ChatIndex | null): boolean {
        // The same rule for every provider: a chat that already has an index keeps
        // up with new messages, and an unindexed one waits for the switch.
        if (!(settings.autoIndexBacklog || index !== null)) {
            return false;
        }

        // A remote provider is billed per message, so the run is also capped.
        return !model.remote || plan.toEmbed.length <= REMOTE_AUTO_LIMIT;
    }

    function requireManualRun(settings: PluginSettings): void {
        if (!settings.enabled) {
            throw new Error("Memory is turned off. Enable it in the plugin settings before indexing.");
        }
    }

    function enqueue(kind: RunKind, chatId: string): Promise<void> {
        if (disposed) {
            return Promise.resolve();
        }

        // A second request for the same chat joins the run in flight: starting a
        // parallel one would embed the same messages twice.
        if (inflight && inflight.chatId === chatId) {
            return inflight.promise;
        }

        const entry: Inflight = { chatId, promise: Promise.resolve() };
        const previous = chains.get(chatId) ?? Promise.resolve();
        const task = previous.then(() => execute(kind, chatId));

        entry.promise = task;
        inflight = entry;
        chains.set(chatId, task);

        void task
            .catch((error: unknown) => {
                // `execute` already catches its own failures; this is the last
                // guard for a fire-and-forget caller.
                trace.log("error", "index", `index: unexpected failure: ${describeError(error)}`);
            })
            .finally(() => {
                if (inflight === entry) {
                    inflight = null;
                }

                if (chains.get(chatId) === task) {
                    chains.delete(chatId);
                }
            });

        return task;
    }

    async function execute(kind: RunKind, chatId: string): Promise<void> {
        if (disposed) {
            return;
        }

        const settings = deps.getSettings();
        const embedder = deps.getEmbedder();
        const model = embedder.model;
        const chat = deps.getChat();

        // The open chat changed while this run was queued: the new chat has its
        // own trigger, and indexing the old one would write an index nobody sees.
        if (!chat || chat.id !== chatId) {
            return;
        }

        // No provider, or one that is still loading its model: end the run here.
        // This is the same shape as the model-mismatch branch below — no failure,
        // no error state, just "nothing to do yet" — and the provider's own state
        // change re-fires `schedule()`, so the run resumes without a user action.
        if (embedder.status.state !== "ready") {
            trace.log("debug", "index", `index: paused, ${describeProvider(embedder.status)}`);
            notify();
            return;
        }

        let index: ChatIndex | null;

        try {
            index = await readIndex(chatId);
        } catch (error) {
            fail("error", describeError(error));
            return;
        }

        const plan = planReconcile(index, chat.messages);

        if (kind === "reconcile" && !autoAllowed(model, settings, plan, index)) {
            trace.log(
                "debug",
                "index",
                `index: waiting, ${plan.toEmbed.length} messages pending and auto-indexing does not cover them${
                    model.remote ? " (remote embeddings provider)" : ""
                }`,
            );
            notify();
            return;
        }

        if (index) {
            const match = modelMatches(index, { id: model.id, dim: model.dim ?? index.model.dim });

            if (!match.ok) {
                // Never mix vectors of two models; the UI offers Re-index.
                trace.log("warn", "index", `index: skipped, ${match.reason}`);
                notify();
                return;
            }
        } else if (model.dim) {
            // Catalog models know their dimension up front. Only the manifest
            // write is deferred to the first append, so a cancelled run leaves
            // no empty index behind.
            index = createIndex(chatId, {
                id: model.id,
                dim: model.dim,
            });
            cached = { chatId, modelId: model.id, index };
        }

        if (index && plan.toDrop.length > 0) {
            try {
                await removeMessages(deps.storage, index, plan.toDrop);
            } catch (error) {
                fail("error", describeError(error));
                return;
            }

            trace.log("debug", "index", `drop: ${plan.toDrop.length} messages`, { ids: plan.toDrop });
        }

        if (plan.toEmbed.length === 0) {
            trace.log("debug", "index", `index: up to date (${index?.chunks.length ?? 0} chunks)`);
            notify();
            return;
        }

        const startedAt = now();
        const run: RunState = {
            chatId,
            controller: new AbortController(),
            cancelling: false,
            done: 0,
            total: plan.toEmbed.length,
            chunks: index?.chunks.length ?? 0,
            added: 0,
            startedAt: new Date(startedAt).toISOString(),
        };

        running = run;
        // A run clears the previous failure: this is the "next trigger retries"
        // half of "do not retry in a loop".
        clearFailure();
        notify();

        try {
            await embedPlan(plan, index, chatId, embedder, settings, run);
        } catch (error) {
            if (isAbort(error)) {
                // Cancelling is a normal outcome: the persisted messages stay,
                // and the next trigger picks up the rest. The counts come from
                // the run, so they describe what the index actually kept.
                trace.log(
                    "info",
                    "index",
                    `index: cancelled after ${run.done}/${run.total} messages, ${run.added} chunks added, ${run.chunks} chunks in the index`,
                    { chatId, chunksAdded: run.added, chunksTotal: run.chunks },
                );
            } else if (error instanceof DimensionMismatch) {
                fail("model-mismatch", error.message);
            } else {
                fail("error", describeIndexError(error));
            }
        } finally {
            running = null;
            notify();
        }

        if (run.added > 0) {
            trace.log(
                "info",
                "index",
                `index: ${run.added} chunks from ${run.done}/${run.total} messages in ${now() - startedAt} ms, ${run.chunks} chunks in the index`,
                { chatId, model: model.id },
            );
        }
    }

    /**
     * Embeds the planned messages in batches of at most `EMBED_BATCH` texts and
     * appends each message as soon as all of its vectors arrived.
     */
    async function embedPlan(
        plan: ReconcilePlan,
        index: ChatIndex | null,
        chatId: string,
        embedder: Embedder,
        settings: PluginSettings,
        run: RunState,
    ): Promise<void> {
        const chunkOptions = { size: settings.chunkSize, overlap: settings.chunkOverlap };

        type Prepared = { message: ChatMessageLike; hash: string; texts: string[] };

        const prepared: Prepared[] = plan.toEmbed.map((entry) => ({
            message: entry.message,
            hash: entry.hash,
            texts: chunkText(entry.message.text, chunkOptions).map((chunk) => chunk.text),
        }));

        // A model outside the catalog has no known dimension, so the index is
        // created from the first vector instead of guessing one.
        let target: ChatIndex | null = index;

        const pendingVectors = new Map<Prepared, Float32Array[]>();

        const appendPrepared = async (item: Prepared, vectors: Float32Array[]): Promise<void> => {
            if (vectors.length > 0) {
                if (target && vectors[0].length !== target.model.dim) {
                    throw new DimensionMismatch(target.model.dim, vectors[0].length);
                }

                if (!target) {
                    const model = embedder.model;

                    target = createIndex(chatId, {
                        id: model.id,
                        dim: vectors[0].length,
                    });
                    cached = { chatId, modelId: model.id, index: target };
                }
            }

            if (!target) {
                // Nothing to write: only reachable for a blank message, which
                // reconcile never asks for. Counted as done so progress moves.
                run.done += 1;
                notify();
                return;
            }

            await appendMessageChunks(
                deps.storage,
                target,
                item.message.id,
                item.hash,
                item.texts.map((text, i) => ({ text, vector: vectors[i] })),
            );

            run.added += item.texts.length;
            run.done += 1;
            run.chunks = target.chunks.length;
            notify();
        };

        let batchTexts: string[] = [];
        let batchOwners: { item: Prepared; count: number }[] = [];

        const flush = async (): Promise<void> => {
            if (batchTexts.length === 0) {
                return;
            }

            const texts = batchTexts;
            const owners = batchOwners;
            batchTexts = [];
            batchOwners = [];

            const vectors = await embedder.embedDocuments(texts, run.controller.signal);

            if (vectors.length !== texts.length) {
                throw new EmbeddingError(
                    "bad-response",
                    `The embedder returned ${vectors.length} vectors for ${texts.length} texts.`,
                    "Check the embedding endpoint; it is not answering like an embeddings API.",
                );
            }

            let cursor = 0;

            for (const owner of owners) {
                const slice = vectors.slice(cursor, cursor + owner.count);
                cursor += owner.count;

                const collected = pendingVectors.get(owner.item) ?? [];
                collected.push(...slice);
                pendingVectors.set(owner.item, collected);

                // Appending waits for the whole message: one storage write per
                // message keeps a cancelled run consistent.
                if (collected.length === owner.item.texts.length) {
                    pendingVectors.delete(owner.item);
                    await appendPrepared(owner.item, collected);
                }
            }
        };

        for (const item of prepared) {
            if (run.controller.signal.aborted) {
                throw abortError();
            }

            let offset = 0;

            while (offset < item.texts.length) {
                const room = EMBED_BATCH - batchTexts.length;
                const take = Math.min(room, item.texts.length - offset);

                batchTexts.push(...item.texts.slice(offset, offset + take));
                batchOwners.push({ item, count: take });
                offset += take;

                if (batchTexts.length >= EMBED_BATCH) {
                    await flush();
                }
            }

            if (item.texts.length === 0) {
                await appendPrepared(item, []);
            }
        }

        await flush();
    }

    function progress(): IndexerProgress {
        if (!running) {
            return {
                running: false,
                cancelling: false,
                chatId: inflight?.chatId ?? null,
                done: 0,
                total: 0,
                chunks: 0,
            };
        }

        return {
            running: true,
            cancelling: running.cancelling,
            chatId: running.chatId,
            done: running.done,
            total: running.total,
            chunks: running.chunks,
            startedAt: running.startedAt,
        };
    }

    async function status(activeModelId: string): Promise<IndexStatus> {
        const chat = deps.getChat();
        const settings = deps.getSettings();
        const embedder = deps.getEmbedder();
        const embedderModel = embedder.model;
        const providerState = embedder.status;

        if (!chat) {
            return {
                chatId: null,
                state: "no-chat",
                chunks: 0,
                messagesIndexed: 0,
                messagesTotal: 0,
                messagesPending: 0,
                activeModelId,
            };
        }

        const messagesTotal = chat.messages.filter((message) => message.text.trim().length > 0).length;

        let index: ChatIndex | null = null;
        let loadError: string | undefined;

        try {
            index = await readIndex(chat.id);
        } catch (error) {
            loadError = describeError(error);
        }

        const plan = planReconcile(index, chat.messages);
        const pending = plan.toEmbed.length;

        let mismatch: string | undefined;

        if (index) {
            const match = modelMatches(index, {
                id: activeModelId,
                // An unknown dimension can only be compared with the index's own.
                dim: embedderModel.dim ?? index.model.dim,
            });

            mismatch = match.ok ? undefined : match.reason;
        }

        const state = deriveState(settings, {
            running: running !== null,
            loadError,
            mismatch,
            failure,
            index,
            pending,
            providerReady: providerState.state === "ready",
        });

        const status: IndexStatus = {
            chatId: chat.id,
            state,
            chunks: index?.chunks.length ?? 0,
            messagesIndexed: index ? Object.keys(index.messages).length : 0,
            messagesTotal,
            messagesPending: pending,
            activeModelId,
        };

        if (index) {
            status.indexModelId = index.model.id;
        }

        const detail = detailFor(state, {
            mismatch,
            pending,
            lastError: failure?.message ?? loadError,
            provider: describeProvider(providerState),
            // Whether this pending backlog is the kind automatic indexing leaves
            // alone: a remote provider and more than REMOTE_AUTO_LIMIT messages.
            deferred: isAutoDeferred(embedderModel, { state, messagesPending: pending }),
        });

        if (detail) {
            status.detail = detail;
        }

        const lastError = failure?.message ?? loadError;

        if (lastError) {
            status.lastError = lastError;
        }

        return status;
    }

    async function purge(): Promise<void> {
        const chat = deps.getChat();

        if (!chat) {
            return;
        }

        // A run still appending would resurrect the index right after the purge,
        // so it is cancelled and awaited first.
        if (running && running.chatId === chat.id) {
            running.controller.abort();
        }

        if (inflight && inflight.chatId === chat.id) {
            await inflight.promise.catch(() => undefined);
        }

        await purgeIndex(deps.storage, chat.id);
        dropCacheFor(chat.id);
        clearFailure();
        trace.log("info", "index", `index: purged ${chat.id}`);
        notify();
    }

    async function indexAll(): Promise<void> {
        requireManualRun(deps.getSettings());

        const chat = deps.getChat();

        if (!chat) {
            throw new Error("Open a chat before indexing.");
        }

        await enqueue("all", chat.id);
    }

    async function reindex(): Promise<void> {
        requireManualRun(deps.getSettings());

        const chat = deps.getChat();

        if (!chat) {
            throw new Error("Open a chat before re-indexing.");
        }

        await purge();
        await enqueue("all", chat.id);
    }

    async function reconcileNow(): Promise<void> {
        const settings = deps.getSettings();
        const chat = deps.getChat();

        if (!settings.enabled || !chat) {
            return;
        }

        await enqueue("reconcile", chat.id);
    }

    async function runScheduled(): Promise<void> {
        try {
            const settings = deps.getSettings();

            if (!settings.enabled || !deps.getChat()) {
                return;
            }

            await reconcileNow();
        } catch (error) {
            // Fire-and-forget: an unhandled rejection here would surface as a
            // console error nobody can act on.
            trace.log("error", "index", `index: scheduled run failed: ${describeError(error)}`);
        }
    }

    return {
        reconcileNow,

        indexAll,

        reindex,

        purge,

        schedule() {
            if (disposed) {
                return;
            }

            if (timer !== undefined) {
                clearTimeout(timer);
            }

            timer = setTimeout(() => {
                timer = undefined;
                void runScheduled();
            }, scheduleMs);
        },

        cancel() {
            if (!running) {
                return;
            }

            running.cancelling = true;
            running.controller.abort();
            notify();
        },

        status,

        progress,

        readIndex,

        onChange(listener) {
            listeners.add(listener);

            return () => {
                listeners.delete(listener);
            };
        },

        dispose() {
            disposed = true;

            if (timer !== undefined) {
                clearTimeout(timer);
                timer = undefined;
            }

            if (running) {
                running.controller.abort();
            }

            listeners.clear();
        },
    };
}

/** How often a chat switch may trigger an orphan sweep. */
const SWEEP_THROTTLE_MS = 60_000;

export type OrphanSweeperDeps = {
    storage: StorageLike;
    listChatIds(): Promise<string[]>;
    trace: Trace;
    now?(): number;
    minIntervalMs?: number;
};

export type OrphanSweeper = {
    /** Sweeps unless a real sweep already ran inside the throttle window. */
    maybeSweep(): Promise<void>;
    /** Always sweeps, throttle or not. Used once at activation. */
    sweep(): Promise<void>;
};

/**
 * Removes index files of chats that no longer exist.
 *
 * The app has no "chat deleted" event, so this runs at activation and whenever
 * the active chat changes, throttled so flipping through the sidebar does not
 * list every chat on each click. It lives next to the indexer because it is
 * index-storage maintenance and shares the trace.
 *
 * A listing that comes back empty is treated as a failed listing: a user with
 * chats always has at least one, and wiping every index because the action
 * failed would silently lose all embeddings.
 */
export function createOrphanSweeper(deps: OrphanSweeperDeps): OrphanSweeper {
    const now = deps.now ?? (() => Date.now());
    const minIntervalMs = deps.minIntervalMs ?? SWEEP_THROTTLE_MS;
    let lastSweptAt = Number.NEGATIVE_INFINITY;
    let inflight: Promise<void> | null = null;

    async function sweep(): Promise<void> {
        if (inflight) {
            return inflight;
        }

        const run = (async () => {
            try {
                const chatIds = await deps.listChatIds();

                if (chatIds.length === 0) {
                    deps.trace.log("debug", "index", "index: orphan sweep skipped (no chats listed)");

                    return;
                }

                const removed = await sweepOrphans(deps.storage, new Set(chatIds));

                // Only a completed sweep closes the window; a failed listing
                // must stay free to retry on the next chat switch.
                lastSweptAt = now();

                if (removed.length > 0) {
                    deps.trace.log("info", "index", `index: removed ${removed.length} orphaned indexes`, {
                        ids: removed,
                    });
                }
            } catch (error) {
                deps.trace.log("debug", "index", `index: orphan sweep skipped (${describeError(error)})`);
            }
        })();

        inflight = run;

        try {
            await run;
        } finally {
            if (inflight === run) {
                inflight = null;
            }
        }
    }

    return {
        sweep,
        maybeSweep(): Promise<void> {
            if (inflight) {
                return inflight;
            }

            if (now() - lastSweptAt < minIntervalMs) {
                return Promise.resolve();
            }

            return sweep();
        },
    };
}

/** State precedence is the one the contract lists, top to bottom. */
function deriveState(
    settings: PluginSettings,
    input: {
        running: boolean;
        loadError?: string;
        mismatch?: string;
        failure: Failure | null;
        index: ChatIndex | null;
        pending: number;
        /** False while no provider is registered or the one that is cannot embed yet. */
        providerReady: boolean;
    },
): IndexState {
    if (!settings.enabled) {
        return "disabled";
    }

    // Before a run can do anything it needs vectors, so a missing or starting
    // provider outranks every other state: "Error" would blame the index for a
    // plugin that is simply not enabled yet.
    if (!input.providerReady) {
        return "paused";
    }

    if (input.running) {
        return "indexing";
    }

    if (input.failure) {
        // An embedding failure or a dimension surprise is sticky until the next
        // trigger clears it; without this the chat would look up to date while
        // half of it is missing.
        return input.failure.kind;
    }

    if (input.loadError) {
        return "error";
    }

    if (input.mismatch) {
        return "model-mismatch";
    }

    // A chat that was never indexed has no chunks *and* no message entries.
    // That is `empty` ("Not indexed yet") even with messages waiting: `stale`
    // is reserved for an index that exists and is behind, which is what the
    // chip has to say — a fresh chat reported as "Stale" reads as a broken
    // index rather than as work not done yet. Pending counts stay visible in
    // the panel either way.
    const hasIndex = input.index !== null && (input.index.chunks.length > 0 || Object.keys(input.index.messages).length > 0);

    if (!hasIndex) {
        return "empty";
    }

    if (input.pending > 0) {
        return "stale";
    }

    return "up-to-date";
}

function detailFor(
    state: IndexState,
    input: { mismatch?: string; pending: number; lastError?: string; provider: string; deferred: boolean },
): string | undefined {
    if (state === "model-mismatch") {
        return input.mismatch ?? input.lastError;
    }

    if (state === "stale" || state === "empty") {
        // Same sentence as always, with the reason appended only when the reason
        // exists: a remote provider makes automatic indexing stop at the limit,
        // so a bigger backlog is not broken, it is waiting for the user.
        const waiting = `${input.pending} messages waiting to be indexed`;

        return input.deferred && state === "stale"
            ? `${waiting}; automatic indexing stops at ${REMOTE_AUTO_LIMIT} messages with a remote embeddings provider, so use Index this chat`
            : state === "stale"
              ? waiting
              : undefined;
    }

    if (state === "error") {
        return input.lastError;
    }

    if (state === "paused") {
        return `Paused: ${input.provider}. Indexing resumes as soon as it is ready.`;
    }

    return undefined;
}

function abortError(): EmbeddingError {
    return new EmbeddingError("aborted", "The embedding request was cancelled.", "Nothing to do; the run was cancelled.");
}

function isAbort(error: unknown): boolean {
    if (error instanceof EmbeddingError) {
        return error.code === "aborted";
    }

    return error instanceof Error && error.name === "AbortError";
}

/** `EmbeddingError.hint` is the part the user can act on, so it is kept. */
function describeIndexError(error: unknown): string {
    if (error instanceof EmbeddingError) {
        return error.hint ? `${error.message} ${error.hint}` : error.message;
    }

    return describeError(error);
}

function describeError(error: unknown): string {
    return error instanceof Error ? error.message : String(error);
}
