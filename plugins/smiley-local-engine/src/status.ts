/**
 * What consumers see through `api.services`: the engine's service status.
 *
 * The rules, in one place so they can be tested and so the panel and the provision agree:
 *
 *   ready        API source with a base URL AND the user's consent to send text there, or local
 *                source with a build AND a model installed (a stopped llama-server counts: the
 *                next embed cold-starts it).
 *   starting     a download is running, or llama-server is coming up.
 *   unavailable  anything else, with a sentence the user can act on.
 *
 * The consent rule moved here from Semantic Memory 0.1.x: that plugin used to ask before it sent
 * a chat to an embedding API, and a provider that stayed `ready` without asking would let a
 * consumer ship the user's text somewhere they never agreed to. Local source needs no such gate —
 * its notice covers downloads, and an install adopted from the old plugin must keep working.
 *
 * Never `ready` on a guess: a consumer that trusts this and calls `embed()` would otherwise
 * paint an error in its own UI for a misconfiguration the user has not seen yet.
 */

import type { ServiceStatus } from "../types/smileychat-plugin-api";

import type { InstallerStatus, ProcessStatus } from "./server/types";
import { hostLabel } from "./settings";
import type { PluginSettings } from "./settings";

/** The approval the app requires before a server module may start a program. */
export const APPROVAL_SENTENCE =
    "Approve Run programs on your computer in Options > Plugins > Approvals, and make sure Local Engine is enabled.";

/** What is left to do before any text may be sent to the configured endpoint. */
export const API_NOTICE_HINT =
    "Confirm in Local Engine settings that your text will be sent to the endpoint you configured.";

/**
 * The sentence both the status and `embed()` use for the API consent gate.
 *
 * One function so a consumer showing the status message and a user reading the error see the
 * same host name, spelled the same way as the panel.
 */
export function apiNoticeMessage(baseUrl: string): string {
    return `Confirm in Local Engine settings that your text will be sent to ${hostLabel(baseUrl)}.`;
}

export type EngineSnapshot = {
    installer: InstallerStatus;
    process: ProcessStatus;
};

export type EngineStatusInput = {
    settings: PluginSettings;
    /** `null` until the first successful `/status`. */
    server: EngineSnapshot | null;
    /** The last failure of the `/status` call, if any. */
    serverError: Error | null;
};

export function deriveServiceStatus({ settings, server, serverError }: EngineStatusInput): ServiceStatus {
    if (settings.source === "api") {
        if (!settings.api.baseUrl.trim()) {
            return {
                state: "unavailable",
                message:
                    "No embedding API is configured. Set the base URL in Local Engine settings (Options > Plugins > Local Engine).",
            };
        }

        if (!settings.apiNoticeAccepted) {
            return { state: "unavailable", message: apiNoticeMessage(settings.api.baseUrl) };
        }

        return { state: "ready" };
    }

    if (!server) {
        // Before the first `/status` there is nothing to judge: say "starting" rather than
        // pointing at Approvals for a module that may simply not have been asked yet.
        return serverError
            ? {
                  state: "unavailable",
                  message: `The local engine's server module is not answering. ${APPROVAL_SENTENCE}`,
              }
            : { state: "starting", message: "Checking the local engine…" };
    }

    const { installer, process } = server;

    const download = runningTask(installer);

    if (download) {
        return { state: "starting", message: download };
    }

    if (process.state === "starting") {
        return { state: "starting", message: "Starting the local embedding server…" };
    }

    const failed = failedTask(installer);

    if (failed) {
        return { state: "unavailable", message: failed };
    }

    if (!installer.binary.installed || !installer.model.installed) {
        // A manual path that points at nothing looks exactly like "not installed"; naming it
        // saves the user from downloading 176 MB over a typo.
        if (
            (settings.binaryPath !== "" && !installer.binary.installed) ||
            (settings.modelPath !== "" && !installer.model.installed)
        ) {
            return {
                state: "unavailable",
                message:
                    "The binary or model path in Local Engine settings does not point at a file. Fix the path, or clear it to download the files instead.",
            };
        }

        return {
            state: "unavailable",
            message: `${missingText(installer)} Open Local Engine settings (Options > Plugins) and press Install and test.`,
        };
    }

    if (process.state === "error") {
        return {
            state: "unavailable",
            message: `The local embedding server failed to start${
                process.lastError ? `: ${process.lastError}` : "."
            } Check Device in Local Engine settings, or press Test to try again.`,
        };
    }

    return { state: "ready" };
}

/** One sentence for a download in flight, using the installer's own progress text. */
function runningTask(installer: InstallerStatus): string | null {
    if (installer.binary.task.state === "running") {
        return installer.binary.task.message || "Downloading llama.cpp…";
    }

    if (installer.model.task.state === "running") {
        return installer.model.task.message || "Downloading the embedding model…";
    }

    return null;
}

function failedTask(installer: InstallerStatus): string | null {
    for (const [label, task] of [
        ["The llama.cpp download", installer.binary.task],
        ["The model download", installer.model.task],
    ] as const) {
        if (task.state === "error") {
            return `${label} failed: ${task.error ?? "the download stopped"}. Open Local Engine settings and try again.`;
        }
    }

    return null;
}

function missingText(installer: InstallerStatus): string {
    if (!installer.binary.installed && !installer.model.installed) {
        return "llama.cpp and the embedding model are not installed yet.";
    }

    if (!installer.binary.installed) {
        return "llama.cpp is not installed yet.";
    }

    return "The embedding model is not installed yet.";
}
