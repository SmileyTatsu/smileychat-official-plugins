// The seam between the plugin's logic (index.tsx, indexer.ts) and its UI
// (settings-panel.tsx, modal.tsx). The UI only talks to a MemoryController; the logic side builds
// exactly one in activate(). Types only: keep this file free of runtime code.

import type { Embedder, ProviderStatus } from "./embedder";
import type { RetrievalResult } from "./retrieval";
import type { PluginSettings } from "./settings";
import type { Trace } from "./trace";

export type IndexState =
    | "no-chat" // no chat is open
    | "disabled" // the memory switch is off
    | "paused" // no embeddings provider is ready to embed right now
    | "empty" // nothing indexed yet
    | "indexing"
    | "up-to-date"
    | "stale" // there are messages not indexed yet, or edited ones
    | "model-mismatch" // the index was built with another model
    | "error";

export type IndexStatus = {
    chatId: string | null;
    state: IndexState;
    chunks: number;
    messagesIndexed: number;
    /** Messages with indexable text in the open chat. */
    messagesTotal: number;
    /** Messages that reconcile would embed now (new + edited). */
    messagesPending: number;
    /** Model id stored in the index, when there is one. */
    indexModelId?: string;
    /** Active model id from the provider right now (empty while none is registered). */
    activeModelId: string;
    detail?: string;
    lastError?: string;
};

export type IndexerProgress = {
    running: boolean;
    cancelling: boolean;
    chatId: string | null;
    /** Messages embedded so far / to embed in this run. */
    done: number;
    total: number;
    chunks: number;
    startedAt?: string;
};

export type MemoryController = {
    // settings
    settings(): PluginSettings;
    updateSettings(patch: Partial<PluginSettings>): void;
    subscribe(listener: () => void): () => void; // fires on settings, index, indexer, trace and provider changes

    // observability
    trace: Trace;
    embedder(): Embedder;
    /** The embeddings provider's state and model, read at call time. */
    provider(): ProviderStatus;

    // current chat
    activeChatId(): string | null;
    /** The composer draft when the app snapshot exposes it, otherwise null (the viewer then shows a text box). */
    currentDraft(): string | null;

    // indexing
    indexStatus(): Promise<IndexStatus>;
    progress(): IndexerProgress;
    /** Index every message of the open chat that is not indexed yet. Resolves when finished or cancelled. */
    indexAll(): Promise<void>;
    /** Wipe the open chat's index and rebuild it with the active model. */
    reindex(): Promise<void>;
    cancelIndexing(): void;
    /** Delete the open chat's index. */
    purge(): Promise<void>;

    // probes
    /** Embeds a short text through the provider; rejects with EmbeddingError (message + hint). */
    test(): Promise<{ dim: number; latencyMs: number }>;
    /** What would be retrieved right now for `draft`, without sending anything or touching the last-injection record. */
    dryRun(draft: string): Promise<RetrievalResult>;
};
