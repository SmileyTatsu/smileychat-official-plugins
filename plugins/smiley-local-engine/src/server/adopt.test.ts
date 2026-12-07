import { describe, expect, test } from "bun:test";
import { mkdir, mkdtemp, readdir, rename, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { adoptLegacyInstall, legacyDataDirOf, legacyInstallFound, LEGACY_PLUGIN_FOLDER } from "./adopt";

/**
 * Layout a real install has:
 *   <root>/plugins/smiley-embeddings-memory/data/{bin,models,config.json,settings.json}
 *   <root>/plugins/smiley-local-engine/data
 */
async function makeRoot(): Promise<{ root: string; dataDir: string; legacyDataDir: string }> {
    const root = await mkdtemp(join(tmpdir(), "sole-adopt-"));
    const plugins = join(root, "plugins");
    const dataDir = join(plugins, "smiley-local-engine", "data");
    const legacyDataDir = join(plugins, LEGACY_PLUGIN_FOLDER, "data");

    await mkdir(dataDir, { recursive: true });
    await mkdir(legacyDataDir, { recursive: true });

    return { root, dataDir, legacyDataDir };
}

async function seedLegacy(legacyDataDir: string): Promise<void> {
    await mkdir(join(legacyDataDir, "bin", "cpu"), { recursive: true });
    await writeFile(join(legacyDataDir, "bin", "cpu", "llama-server.exe"), "binary");
    await mkdir(join(legacyDataDir, "models"), { recursive: true });
    await writeFile(join(legacyDataDir, "models", "model.gguf"), "weights");
    await writeFile(join(legacyDataDir, "config.json"), "{}");
    await writeFile(join(legacyDataDir, "settings.json"), "{}");
}

describe("legacyDataDirOf", () => {
    test("is the sibling plugin's folder next to this one", async () => {
        const { root, dataDir } = await makeRoot();

        expect(legacyDataDirOf(dataDir)).toBe(join(root, "plugins", LEGACY_PLUGIN_FOLDER, "data"));
        expect(legacyDataDirOf(dataDir)).not.toBe(dataDir);
    });
});

describe("adoptLegacyInstall", () => {
    test("does nothing when the sibling plugin has no files", async () => {
        const { root, dataDir } = await makeRoot();

        expect(await adoptLegacyInstall(dataDir)).toEqual({ found: false, adopted: false });
        expect(await legacyInstallFound(dataDir)).toBe(false);

        await rm(root, { recursive: true, force: true });
    });

    test("moves bin and models over and leaves the sibling's own files alone", async () => {
        const { root, dataDir, legacyDataDir } = await makeRoot();
        await seedLegacy(legacyDataDir);

        const result = await adoptLegacyInstall(dataDir);

        expect(result).toEqual({ found: true, adopted: true });
        expect(await readdir(join(dataDir, "bin"))).toEqual(["cpu"]);
        expect(await readdir(join(dataDir, "models"))).toEqual(["model.gguf"]);

        // The move is a rename: the old copies are gone...
        expect(await listOrEmpty(join(legacyDataDir, "bin"))).toEqual([]);
        expect(await listOrEmpty(join(legacyDataDir, "models"))).toEqual([]);

        // ...but the folder the memory plugin still reads keeps its config and settings.
        expect(await readdir(legacyDataDir)).toEqual(["config.json", "settings.json"]);

        await rm(root, { recursive: true, force: true });
    });

    test("adopting twice is a no-op the second time", async () => {
        const { root, dataDir, legacyDataDir } = await makeRoot();
        await seedLegacy(legacyDataDir);

        await adoptLegacyInstall(dataDir);

        expect(await adoptLegacyInstall(dataDir)).toEqual({ found: false, adopted: false });

        await rm(root, { recursive: true, force: true });
    });

    test("never overwrites an install this plugin already has", async () => {
        const { root, dataDir, legacyDataDir } = await makeRoot();
        await seedLegacy(legacyDataDir);
        await mkdir(join(dataDir, "bin"), { recursive: true });
        await writeFile(join(dataDir, "bin", "llama-server.exe"), "mine");

        expect(await adoptLegacyInstall(dataDir)).toEqual({ found: false, adopted: false });
        expect(await readdir(join(dataDir, "bin"))).toEqual(["llama-server.exe"]);

        // The old files are untouched, so a user who deletes the new build can still adopt.
        expect(await readdir(join(legacyDataDir, "bin", "cpu"))).toEqual(["llama-server.exe"]);

        await rm(root, { recursive: true, force: true });
    });

    test("rolls back the first folder when the second move fails", async () => {
        const { root, dataDir, legacyDataDir } = await makeRoot();
        await seedLegacy(legacyDataDir);

        let calls = 0;

        const result = await adoptLegacyInstall(dataDir, {
            rename: (async (from: string, to: string) => {
                calls += 1;

                // bin succeeds, models fails the way a locked file does on Windows.
                if (calls === 2) {
                    throw Object.assign(new Error("EPERM: operation not permitted"), { code: "EPERM" });
                }

                await rename(from, to);
            }) as typeof import("node:fs/promises").rename,
        });

        expect(result.found).toBe(true);
        expect(result.adopted).toBe(false);
        expect(result.error).toContain("Could not move the models folder");
        expect(result.error).toContain("EPERM");

        // Everything is back where it was, so the old install still works as a whole.
        expect(await readdir(join(legacyDataDir, "bin", "cpu"))).toEqual(["llama-server.exe"]);
        expect(await readdir(join(legacyDataDir, "models"))).toEqual(["model.gguf"]);
        expect(await listOrEmpty(join(dataDir, "bin"))).toEqual([]);

        await rm(root, { recursive: true, force: true });
    });

    test("reports a failure without throwing when the whole move is impossible", async () => {
        const { root, dataDir, legacyDataDir } = await makeRoot();
        await seedLegacy(legacyDataDir);

        const result = await adoptLegacyInstall(dataDir, {
            rename: async () => {
                throw new Error("EXDEV: cross-device link not permitted");
            },
        });

        expect(result).toEqual({
            found: true,
            adopted: false,
            error: expect.stringContaining("EXDEV"),
        } as never);

        await rm(root, { recursive: true, force: true });
    });

    test("replaces an empty leftover folder instead of failing on it", async () => {
        const { root, dataDir, legacyDataDir } = await makeRoot();
        await seedLegacy(legacyDataDir);
        await mkdir(join(dataDir, "bin"), { recursive: true });

        const result = await adoptLegacyInstall(dataDir);

        expect(result.adopted).toBe(true);
        expect(await readdir(join(dataDir, "bin"))).toEqual(["cpu"]);

        await rm(root, { recursive: true, force: true });
    });
});

async function listOrEmpty(path: string): Promise<string[]> {
    try {
        return await readdir(path);
    } catch {
        return [];
    }
}
