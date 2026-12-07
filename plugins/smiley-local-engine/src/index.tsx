/**
 * Plugin entry point: the browser half of Local Engine.
 *
 * The plugin has one job — turn text into vectors — and exposes it as the app-level capability
 * `embeddings@1`. Everything a memory or search feature needs (chunking, cut-offs, top-K,
 * injection) belongs to whoever consumes it.
 *
 * `activate()` therefore does four things:
 *   1. Registers the engine settings and, on the very first activation only, imports the ones
 *      Semantic Memory saved when it still owned this engine.
 *   2. Builds the controller that owns the settings, the `/status` snapshot and the service.
 *   3. Registers the capability with an honest initial status, then refreshes it.
 *   4. Registers the Options panel and the stylesheet.
 */

import type { ServiceProvision, SmileyPluginApi } from "../types/smileychat-plugin-api";

import { createLocalEngineController } from "./controller";
import { LEGACY_PLUGIN_ID, readLegacySettings } from "./import-settings";
import type { LegacySettingsImport } from "./import-settings";
import { DEFAULT_SETTINGS, SETTINGS_KEY, normalizeSettings } from "./settings";
import type { PluginSettings } from "./settings";
import { LocalEngineSettingsPanel } from "./settings-panel";
// `with { type: "text" }` is what hands over the stylesheet itself; a plain CSS
// import would make Bun emit a separate asset and give `styles` its module
// object instead of the text `api.ui.addStyles` needs.
import styles from "./styles.css" with { type: "text" };

/** Set once the first-activation import has been attempted, whatever came of it. */
const FIRST_RUN_KEY = "firstRunChecked";

/** Set when the user dismisses "Imported your setup from Semantic Memory". */
const IMPORT_DISMISSED_KEY = "importNoteDismissed";

export async function activate(api: SmileyPluginApi) {
    // Read before registering: `register()` fills storage with the defaults, and the import is
    // only allowed while nothing of ours is stored.
    const storedSettings = await api.storage.getJson<unknown>(SETTINGS_KEY, null);
    const firstRun =
        !(await api.storage.getJson<boolean>(FIRST_RUN_KEY, false)) && storedSettings === null;

    const imported: LegacySettingsImport = firstRun
        ? await readLegacySettings(fetch.bind(globalThis))
        : { found: false, settings: null };

    if (firstRun) {
        if (imported.found) {
            api.logger.info(`imported the engine settings from Semantic Memory (${LEGACY_PLUGIN_ID})`);
        } else {
            api.logger.debug(`no settings imported from Semantic Memory: ${imported.reason ?? "nothing to import"}`);
        }
    }

    // The embedding API key lives in these settings, which the app stores as
    // plain local JSON (`api.settings`). `connections:secrets` is not used: this
    // key is not a chat-provider key.
    const handle = await api.settings.register<PluginSettings>({
        key: SETTINGS_KEY,
        defaultValues: DEFAULT_SETTINGS,
        normalize: normalizeSettings,
    });

    let settings = normalizeSettings(handle.get() ?? DEFAULT_SETTINGS);

    if (imported.found && imported.settings) {
        settings = imported.settings;

        // Persisted straight away, so the wizard opens already filled in and a
        // reload does not depend on the import succeeding twice.
        await handle.set(settings).catch((error: unknown) => {
            api.logger.warn("could not save the imported settings", { error: describe(error) });
        });
    }

    if (firstRun) {
        await api.storage.setJson(FIRST_RUN_KEY, true).catch(() => undefined);
    }

    let importNote =
        imported.found && !(await api.storage.getJson<boolean>(IMPORT_DISMISSED_KEY, false));

    // The provision only exists after `provide()` runs, but the controller is
    // built first because it owns the service implementation. Forwarding keeps
    // both orders legal; calls before `provide` are dropped.
    let provision: ServiceProvision | undefined;

    const controller = createLocalEngineController({
        initialSettings: settings,
        saveSettings: (next) => handle.set(next),
        hostFetch: api.host.fetch,
        provision: {
            setStatus: (status) => provision?.setStatus(status),
            notifyChanged: () => provision?.notifyChanged(),
            dispose: () => provision?.dispose(),
        },
        importNote,
        clearImportNote() {
            importNote = false;
            void api.storage.setJson(IMPORT_DISMISSED_KEY, true).catch(() => undefined);
        },
        log(level, message, detail) {
            // `api.logger` takes an optional record; the app prefixes the plugin id itself.
            api.logger[level](message, detail === undefined ? undefined : { detail });
        },
    });

    provision = api.services.provide("embeddings", controller.service, {
        // Honest from the first frame: the settings say where embeddings come
        // from, but nothing has been probed yet.
        status: controller.status(),
    });

    // Reads `/status` (and pushes the server config for the local source). Not
    // awaited: activation is time-boxed and the panel polls anyway.
    controller.start();

    api.ui.addStyles(styles);

    api.ui.registerSettingsPanel({
        id: "settings",
        label: "Local Engine",
        settingsKey: SETTINGS_KEY,
        render: () => <LocalEngineSettingsPanel controller={controller} />,
    });

    const unsubscribeSettings = handle.subscribe((next) => {
        controller.replaceSettings(normalizeSettings(next));
    });

    return () => {
        unsubscribeSettings();
        controller.dispose();
    };
}

function describe(error: unknown): string {
    return error instanceof Error ? error.message : String(error);
}
