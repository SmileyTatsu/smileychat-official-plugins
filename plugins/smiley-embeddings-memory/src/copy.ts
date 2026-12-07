/**
 * Where the text goes, in words.
 *
 * This plugin no longer has a source setting: the embeddings provider decides
 * whether vectors are computed on this device or fetched from an API, and it
 * says so with `info().remote`. Three places have to tell the user which one it
 * is (the Status facts, the automatic-indexing switch and the Privacy note), so
 * the wording lives here instead of inside the preact tree, where it can be
 * tested. Nothing here invents an endpoint: with a remote provider the endpoint
 * is configured in the provider, which in the official setup is Local Engine.
 */

import { REMOTE_AUTO_LIMIT } from "./indexer";

/**
 * The only two fields this module reads. `id` empty means no provider is
 * registered, which is a different sentence from "a provider that keeps the
 * text"; `ActiveModel` satisfies this shape.
 */
export type CopyModel = { id?: string; remote?: boolean };

/** Absent `remote` means the provider keeps the text; only `true` claims a trip. */
export function isRemoteProvider(model: CopyModel | null | undefined): boolean {
    return Boolean(model?.remote);
}

/** No provider means no model id, so there is no destination to describe. */
function hasProvider(model: CopyModel | null | undefined): boolean {
    return Boolean(model?.id);
}

/** The one-line answer for the Status facts. */
export function textDestination(model: CopyModel | null | undefined): string {
    if (!hasProvider(model)) {
        return "No provider is ready, so nothing is embedded.";
    }

    return isRemoteProvider(model)
        ? "Chat text is sent to the endpoint configured in Local Engine to be embedded."
        : "Chat text stays on this device and is embedded here.";
}

/** Short form for the status modal's provider table. */
export function destinationShort(model: CopyModel | null | undefined): string {
    if (!hasProvider(model)) {
        return "Nothing is embedded";
    }

    return isRemoteProvider(model) ? "Sent to the endpoint configured in Local Engine" : "Stays on this device";
}

/**
 * The switch is the only cost control left in memory, so it has to explain the
 * cap: automatic runs against a remote provider stop at the same 20 messages
 * they did in 0.1.x, and a bigger backlog waits for "Index this chat".
 */
export function autoIndexHelp(model: CopyModel | null | undefined): string {
    return isRemoteProvider(model)
        ? `Indexes the backlog of the open chat in the background, up to ${REMOTE_AUTO_LIMIT} messages at a time: a remote embeddings provider is charged for every message, so a bigger backlog waits for "Index this chat".`
        : "Indexes the backlog of the open chat in the background. The provider computes on this device, so this can stay on.";
}

/** The Privacy note. It says what memory does, then what the provider does. */
export function privacyNote(model: CopyModel | null | undefined): string {
    const head =
        "Memory itself sends nothing anywhere: it asks the embeddings provider to turn text into vectors, and keeps those vectors in this plugin's local data.";

    if (!hasProvider(model)) {
        return `${head} No provider is ready, so nothing is embedded and no chat text is sent anywhere. Downloads, if any, belong to the provider.`;
    }

    return isRemoteProvider(model)
        ? `${head} The provider you have enabled sends text to an API endpoint, so every indexed message and every retrieval query is sent to the endpoint configured in Local Engine. Downloads, if any, belong to the provider.`
        : `${head} The enabled provider computes the vectors on this device, so chat text never leaves it. Downloads, if any, belong to the provider.`;
}
