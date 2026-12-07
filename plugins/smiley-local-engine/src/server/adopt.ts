// Adopts the files a previous install of the memory plugin downloaded.
//
// Before this plugin existed, `smiley-embeddings-memory` bundled the whole local engine, so its
// data folder holds the llama.cpp builds and the GGUF model that this plugin now needs. Users
// should not download 176 MB - 3 GB again, so the first start moves those two folders over.
//
// Rules:
//   * Only `bin/` and `models/` move. The sibling folder, its config.json and its settings.json
//     stay exactly where they are: the memory plugin still reads them, and a failed move must
//     never leave the user worse off.
//   * Nothing is copied. A multi-GB copy would block activate() and double the disk use.
//   * A rename that fails (EPERM/EBUSY because the old llama-server still has the binary open on
//     Windows, or EXDEV if the two folders somehow live on different volumes) is rolled back, so
//     the old install stays complete and the button in the settings panel can retry.
//   * An existing install here is never overwritten.

import { readdir, rename, rm, stat } from "node:fs/promises";
import { join, resolve } from "node:path";

/** Folder name the memory plugin is installed under, next to this plugin's folder. */
export const LEGACY_PLUGIN_FOLDER = "smiley-embeddings-memory";

export type LegacyInstall = {
    /** The sibling plugin still holds files this plugin could use. */
    found: boolean;
    /** They now live in this plugin's data folder. */
    adopted: boolean;
    error?: string;
};

export type AdoptDeps = {
    rename?: typeof rename;
    readdir?: typeof readdir;
    rm?: typeof rm;
    stat?: typeof stat;
};

/** `<this dataDir>/../../smiley-embeddings-memory/data` (dataDir is `<plugins>/<id>/data`). */
export function legacyDataDirOf(dataDir: string): string {
    return resolve(dataDir, "..", "..", LEGACY_PLUGIN_FOLDER, "data");
}

function errorText(error: unknown): string {
    return error instanceof Error ? error.message : String(error);
}

async function entryCount(dir: string, deps: AdoptDeps): Promise<number> {
    try {
        return (await (deps.readdir ?? readdir)(dir)).length;
    } catch {
        // A missing or unreadable folder has nothing to offer; the caller treats it as empty.
        return 0;
    }
}

async function pathExists(path: string, deps: AdoptDeps): Promise<boolean> {
    try {
        await (deps.stat ?? stat)(path);

        return true;
    } catch {
        return false;
    }
}

/**
 * Whether the sibling plugin holds a build or a model this plugin could take.
 *
 * False as soon as this plugin has files of its own: those win, and the old ones stay put.
 */
export async function legacyInstallFound(dataDir: string, deps: AdoptDeps = {}): Promise<boolean> {
    if ((await entryCount(join(dataDir, "bin"), deps)) > 0) {
        return false;
    }

    if ((await entryCount(join(dataDir, "models"), deps)) > 0) {
        return false;
    }

    const legacy = legacyDataDirOf(dataDir);

    // Defensive: a hand-built dataDir that points at the sibling must not be compared with itself.
    if (legacy === resolve(dataDir)) {
        return false;
    }

    return (
        (await entryCount(join(legacy, "bin"), deps)) > 0 ||
        (await entryCount(join(legacy, "models"), deps)) > 0
    );
}

/**
 * Moves `bin/` and `models/` from the memory plugin's data folder into this one.
 *
 * Never throws: every failure comes back as `{ found: true, adopted: false, error }` so the
 * server module can report it in `/status` and the settings panel can offer a retry.
 */
export async function adoptLegacyInstall(dataDir: string, deps: AdoptDeps = {}): Promise<LegacyInstall> {
    if (!(await legacyInstallFound(dataDir, deps))) {
        return { found: false, adopted: false };
    }

    const legacy = legacyDataDirOf(dataDir);
    const moved: { from: string; to: string }[] = [];

    for (const folder of ["bin", "models"]) {
        const from = join(legacy, folder);
        const to = join(dataDir, folder);

        if ((await entryCount(from, deps)) === 0) {
            continue;
        }

        if (await pathExists(to, deps)) {
            if ((await entryCount(to, deps)) > 0) {
                return {
                    found: true,
                    adopted: false,
                    error: `Local Engine already has its own ${folder} folder, so the files in Semantic Memory were left alone.`,
                };
            }

            // An empty leftover folder would make the rename fail; it holds nothing to keep.
            await (deps.rm ?? rm)(to, { recursive: true, force: true }).catch(() => undefined);
        }

        try {
            await (deps.rename ?? rename)(from, to);
            moved.push({ from, to });
        } catch (error) {
            // Put back what was already moved, so the old install stays usable as a whole.
            for (const move of moved.reverse()) {
                await (deps.rename ?? rename)(move.to, move.from).catch(() => undefined);
            }

            return {
                found: true,
                adopted: false,
                error:
                    `Could not move the ${folder} folder from Semantic Memory: ${errorText(error)}. ` +
                    "Stop anything still using those files (the old plugin's llama-server) and try again.",
            };
        }
    }

    return { found: true, adopted: true };
}
