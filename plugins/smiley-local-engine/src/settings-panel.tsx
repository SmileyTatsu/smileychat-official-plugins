/**
 * Options > Plugins > Local Engine.
 *
 * Three steps a beginner can finish without reading anything else (where embeddings run, which
 * model and device, install and test), a status block that says exactly what consumers see
 * through `api.services`, and every remaining knob behind Advanced.
 *
 * The panel owns no state the plugin needs: settings live in the controller, server state is
 * polled from it, and the only local state is transient UI (which stage is running, the last
 * failure, the last test result).
 */

import type { ComponentChildren } from "preact";
import { useRef, useState } from "preact/hooks";

import type { LocalEngineController } from "./controller";
import { DEFAULT_QWEN3_TASK, LOCAL_MODELS } from "./models";
import type { PrefixProfile } from "./models";
import { hostLabel, serverConfigOf } from "./settings";
import type { PluginSettings } from "./settings";
import type { DeviceChoice, GpuBackendChoice, ModelProfileChoice } from "./server/types";
import {
    Button,
    ConfirmButton,
    ErrorBox,
    Metric,
    Note,
    NumberField,
    PasswordField,
    ProgressBar,
    Section,
    Segmented,
    SelectField,
    StatusChip,
    TextAreaField,
    TextField,
    formatBytes,
    formatClock,
    describeProcessState,
    errorParts,
    useController,
    usePoll,
    type ErrorParts,
    type Tone,
} from "./ui-kit";

/** One press of "Install and test" walks these stages in order. */
const STAGES = ["config", "binary", "model", "start", "test"] as const;
type Stage = (typeof STAGES)[number];

const STAGE_TEXT: Record<Stage, string> = {
    config: "Saving the connection",
    binary: "Installing llama.cpp for this device",
    model: "Downloading the model",
    start: "Starting the local server",
    test: "Embedding a test sentence",
};

const POLL_BUSY_MS = 800;
const POLL_IDLE_MS = 15_000;
const TASK_TIMEOUT_MS = 30 * 60_000;
const START_TIMEOUT_MS = 150_000;

/** The user pressed the button again or the tab went away; not a failure. */
class ChainCancelled extends Error {}

/** A stage failed for a reason this file can explain, with the fix in `hint`. */
class ChainError extends Error {
    readonly hint: string;

    constructor(message: string, hint: string) {
        super(message);
        this.hint = hint;
    }
}

const pause = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

function chainParts(error: unknown): ErrorParts {
    return error instanceof ChainError ? { message: error.message, hint: error.hint } : errorParts(error);
}

const PREFIX_OPTIONS: Array<{ value: PrefixProfile; label: string }> = [
    { value: "none", label: "None (plain text)" },
    { value: "qwen3", label: "Qwen3 (Instruct / Query)" },
    { value: "gemma", label: "Gemma (task / query)" },
];

const DEVICE_OPTIONS: Array<{ value: DeviceChoice; label: string }> = [
    { value: "auto", label: "Automatic (use the GPU when it works)" },
    { value: "gpu", label: "GPU only" },
    { value: "cpu", label: "CPU only" },
];

const BACKEND_OPTIONS: Array<{ value: GpuBackendChoice; label: string }> = [
    { value: "auto", label: "Automatic" },
    { value: "cuda", label: "CUDA (NVIDIA)" },
    { value: "vulkan", label: "Vulkan (AMD, Intel, NVIDIA)" },
];

export function LocalEngineSettingsPanel({ controller }: { controller: LocalEngineController }) {
    useController(controller);

    const settings = controller.settings();
    const status = controller.status();
    const info = controller.info();
    const server = controller.server();
    const local = settings.source === "local";

    const [busy, setBusy] = useState<{ stage: Stage } | null>(null);
    const cancelRef = useRef(false);
    const [failure, setFailure] = useState<ErrorParts | null>(null);
    const [result, setResult] = useState<{ dim: number; latencyMs: number } | null>(null);

    // Only the local source needs `/status`; an API-only setup would just log
    // "not approved" errors. Faster while a download runs so the bar moves.
    const poll = usePoll(
        async () => controller.refresh(),
        busy ? POLL_BUSY_MS : POLL_IDLE_MS,
        local,
    );

    const model = activeModelLabel(settings);
    const capability = describeService(status.state);

    /**
     * Waits for an install task to report `installed`, refreshing `/status` between polls.
     * A task error is the server's own message; a missing module already surfaced as a
     * rejection from `refresh()`, which the caller shows with its approval hint.
     */
    async function waitInstalled(kind: "binary" | "model", label: string): Promise<void> {
        const startedAt = Date.now();

        for (;;) {
            if (cancelRef.current) {
                throw new ChainCancelled();
            }

            const current = controller.server()?.installer[kind];

            if (current?.installed) {
                return;
            }

            if (current?.task.state === "error") {
                throw new ChainError(
                    current.task.error ?? `${label} failed.`,
                    "Check the connection to GitHub and Hugging Face, then press Install and test again.",
                );
            }

            if (Date.now() - startedAt > TASK_TIMEOUT_MS) {
                throw new ChainError(
                    `${label} did not finish.`,
                    "The download may still be running in the background; press Install and test again to continue.",
                );
            }

            await pause(POLL_BUSY_MS);
            await refreshOrThrow();
        }
    }

    /** A `/status` read that fails is the user's approval problem; it must not look like a stall. */
    async function refreshOrThrow(): Promise<void> {
        try {
            await controller.refresh();
        } catch (error) {
            const parts = errorParts(error);
            throw new ChainError(parts.message, parts.hint);
        }
    }

    async function runChain(): Promise<void> {
        setFailure(null);
        setResult(null);
        cancelRef.current = false;

        try {
            // The server reads the config from disk to choose the build, so this
            // has to land before the install starts.
            setBusy({ stage: "config" });
            await controller.host.saveConfig(serverConfigOf(settings));

            setBusy({ stage: "binary" });

            if (!controller.server()?.installer.binary.installed) {
                await controller.host.installBinary();
                await waitInstalled("binary", "Installing llama.cpp");
            }

            setBusy({ stage: "model" });

            if (!controller.server()?.installer.model.installed) {
                await controller.host.downloadModel();
                await waitInstalled("model", "Downloading the model");
            }

            setBusy({ stage: "start" });
            await startServer();

            setBusy({ stage: "test" });
            const measured = await controller.test();

            setResult(measured);
            controller.updateSettings({ setupComplete: true });
        } catch (error) {
            if (!(error instanceof ChainCancelled)) {
                setFailure(chainParts(error));
            }
        } finally {
            cancelRef.current = false;
            setBusy(null);
            poll.reload();
        }
    }

    /**
     * `POST /start` waits for llama-server itself, so the first call is the one that does the
     * work; the loop only covers the rare case where the module answers before the model is up.
     */
    async function startServer(): Promise<void> {
        const started = await controller.host.start();

        if (started.state === "ready") {
            return;
        }

        const startedAt = Date.now();

        for (;;) {
            const current = controller.server()?.process ?? started;

            if (current.state === "ready") {
                return;
            }

            if (current.state === "error") {
                throw new ChainError(
                    current.lastError ?? "The local server did not start.",
                    "Try CPU-only in Device, or check the server log. A GPU build that cannot load its driver is the usual cause.",
                );
            }

            if (Date.now() - startedAt > START_TIMEOUT_MS) {
                throw new ChainError(
                    "The local server did not become ready in time.",
                    "Try CPU-only in Device, then press Install and test again.",
                );
            }

            await pause(POLL_BUSY_MS);
            await refreshOrThrow();
        }
    }

    async function runTest(): Promise<void> {
        setFailure(null);

        try {
            setBusy({ stage: "test" });
            const measured = await controller.test();
            setResult(measured);
            controller.updateSettings({ setupComplete: true });
        } catch (error) {
            setFailure(chainParts(error));
        } finally {
            setBusy(null);
            poll.reload();
        }
    }

    async function runAdopt(): Promise<void> {
        setFailure(null);

        try {
            const legacy = await controller.adopt();

            if (!legacy.adopted && legacy.error) {
                setFailure({
                    message: "The files from Semantic Memory could not be moved.",
                    hint: `${legacy.error} Close SmileyChat completely, reopen it, and press the button again.`,
                });
            }
        } catch (error) {
            setFailure(errorParts(error));
        } finally {
            poll.reload();
        }
    }

    async function removeInstalled(kind: "binary" | "model"): Promise<void> {
        setFailure(null);

        try {
            if (kind === "binary") {
                await controller.host.removeBinary();
            } else {
                await controller.host.removeModels();
            }

            await controller.refresh().catch(() => undefined);
        } catch (error) {
            setFailure(errorParts(error));
        } finally {
            poll.reload();
        }
    }

    const noticeAccepted = local ? settings.downloadNoticeAccepted : settings.apiNoticeAccepted;
    const canInstall = local && !busy && noticeAccepted;

    return (
        <div className="sole-settings">
            <div className="sole-intro">
                <div className="sole-intro-text">
                    <strong>Local Engine</strong>
                    <small>Provides embeddings to other plugins, such as Semantic Memory.</small>
                </div>
                <StatusChip tone={capability.tone}>{capability.label}</StatusChip>
            </div>

            {controller.importedFromMemory() ? (
                <Note>
                    Imported your setup from Semantic Memory.{" "}
                    <button type="button" className="sole-link" onClick={() => controller.dismissImportNote()}>
                        Dismiss
                    </button>
                </Note>
            ) : null}

            <Section
                title="Status"
                description={`Capability embeddings@1 · ${model}${info.dimensions ? ` · ${info.dimensions} dimensions` : ""}`}
                actions={
                    <>
                        <Button onClick={() => void runTest()} disabled={busy !== null}>
                            {busy?.stage === "test" ? "Testing…" : "Test"}
                        </Button>
                        {local ? (
                            <Button
                                variant="primary"
                                onClick={() => void runChain()}
                                disabled={busy !== null || !noticeAccepted}
                                title={noticeAccepted ? undefined : "Accept the download notice in step 3 first."}
                            >
                                {busy ? STAGE_TEXT[busy.stage] : settings.setupComplete ? "Install and test again" : "Install and test"}
                            </Button>
                        ) : null}
                    </>
                }
            >
                {status.state !== "ready" && status.message ? (
                    <Note tone="warn">{status.message}</Note>
                ) : null}

                <div className="sole-metrics">
                    <Metric label="Embeddings" value={describeSource(settings)} />
                    <Metric label="Model" value={info.label} />
                    <Metric label="Dimensions" value={info.dimensions ?? "after the first embed"} />
                    {local ? (
                        <Metric
                            label="Server"
                            value={server ? describeProcessState(server.process.state).label : "unknown"}
                            tone={server ? describeProcessState(server.process.state).tone : "neutral"}
                        />
                    ) : null}
                    {local && server?.process.device ? (
                        <Metric label="Device" value={server.process.device} />
                    ) : null}
                    {info.family ? <Metric label="Family" value={info.family} /> : null}
                </div>

                {controller.lastTest() ? (
                    <small className="sole-muted">
                        Last test: {controller.lastTest()?.dim} dimensions in {controller.lastTest()?.latencyMs} ms at{" "}
                        {formatClock(controller.lastTest()?.at)}.
                    </small>
                ) : null}

                {result ? (
                    <small className="sole-muted">
                        Test sentence embedded in {result.latencyMs} ms: {result.dim} dimensions.
                    </small>
                ) : null}

                {failure ? <ErrorBox message={failure.message} hint={failure.hint} onDismiss={() => setFailure(null)} /> : null}

                {server?.legacyInstall.found && !server.legacyInstall.adopted ? (
                    <Note tone="warn">
                        Semantic Memory still holds the llama.cpp and model files this plugin can use.{" "}
                        <button type="button" className="sole-link" onClick={() => void runAdopt()}>
                            Use the files from Semantic Memory
                        </button>
                        {server.legacyInstall.error ? <small> ({server.legacyInstall.error})</small> : null}
                    </Note>
                ) : null}
            </Section>

            <Step
                n={1}
                title="Where embeddings run"
                hint="Local keeps your text on this computer. An API sends it to the provider you configure."
            >
                <Segmented
                    ariaLabel="Where embeddings run"
                    value={settings.source}
                    options={[
                        { value: "local", label: "On this computer" },
                        { value: "api", label: "Embedding API" },
                    ]}
                    onChange={(source) => controller.updateSettings({ source })}
                />

                {local ? (
                    <small className="sole-muted">
                        llama.cpp runs a small model on this machine. The first run downloads about{" "}
                        {formatBytes(LOCAL_MODELS[settings.profile === "custom" ? "default" : settings.profile].bytes)} for the
                        default model; nothing else leaves the computer.
                    </small>
                ) : (
                    <small className="sole-muted">
                        Any OpenAI-compatible <code>/embeddings</code> endpoint works: OpenAI, LM Studio, Ollama, vLLM.
                    </small>
                )}
            </Step>

            {local ? (
                <Step n={2} title="Model and device" hint="The default model is the light one; the strong model needs a capable GPU.">
                    <SelectField
                        label="Model"
                        value={settings.profile}
                        options={[
                            { value: "default" as ModelProfileChoice, label: LOCAL_MODELS.default.label },
                            { value: "strong" as ModelProfileChoice, label: LOCAL_MODELS.strong.label },
                            { value: "custom" as ModelProfileChoice, label: "Custom GGUF from Hugging Face" },
                        ]}
                        onChange={(profile) => controller.updateSettings({ profile })}
                    />
                    <small className="sole-muted">{describeProfile(settings)}</small>

                    {settings.profile === "custom" ? (
                        <>
                            <TextField
                                label="Hugging Face repo"
                                value={settings.customModel.repo}
                                placeholder="user/repo-GGUF"
                                onCommit={(repo) => controller.updateSettings({ customModel: { ...settings.customModel, repo } })}
                                mono
                            />
                            <TextField
                                label="File in the repo"
                                value={settings.customModel.file}
                                placeholder="model-Q4_K_M.gguf"
                                onCommit={(file) => controller.updateSettings({ customModel: { ...settings.customModel, file } })}
                                mono
                            />
                            <SelectField
                                label="Pooling"
                                help="Must match the model card: embedding models are trained with one of these."
                                value={settings.customModel.pooling}
                                options={[
                                    { value: "mean" as const, label: "Mean" },
                                    { value: "last" as const, label: "Last token" },
                                ]}
                                onChange={(pooling) => controller.updateSettings({ customModel: { ...settings.customModel, pooling } })}
                            />
                            <SelectField
                                label="Text prefixes"
                                help="The prefixes the model was trained with. Wrong prefixes still produce vectors, just worse ones."
                                value={settings.customModel.prefixProfile}
                                options={PREFIX_OPTIONS}
                                onChange={(prefixProfile) =>
                                    controller.updateSettings({ customModel: { ...settings.customModel, prefixProfile } })
                                }
                            />
                        </>
                    ) : null}

                    <SelectField
                        label="Device"
                        help={deviceHelp(settings.device)}
                        value={settings.device}
                        options={DEVICE_OPTIONS}
                        onChange={(device) => controller.updateSettings({ device })}
                    />

                    {settings.device !== "cpu" ? (
                        <SelectField
                            label="GPU backend"
                            help="Automatic tries the build that matches the driver it finds. CUDA needs an NVIDIA driver; Vulkan works on AMD, Intel and NVIDIA."
                            value={settings.gpuBackend}
                            options={BACKEND_OPTIONS}
                            onChange={(gpuBackend) => controller.updateSettings({ gpuBackend })}
                        />
                    ) : null}
                </Step>
            ) : (
                <Step n={2} title="Embedding API" hint="The key is stored in these settings, in the app's local user data.">
                    <TextField
                        label="Base URL"
                        help="The endpoint's /v1 root; this plugin appends /embeddings."
                        value={settings.api.baseUrl}
                        placeholder="https://api.openai.com/v1"
                        onCommit={(baseUrl) => controller.updateSettings({ api: { ...settings.api, baseUrl } })}
                        mono
                    />
                    <PasswordField
                        label="API key"
                        help="Optional for a local endpoint that does not check keys."
                        value={settings.api.apiKey}
                        placeholder="sk-…"
                        onCommit={(apiKey) => controller.updateSettings({ api: { ...settings.api, apiKey } })}
                    />
                    <TextField
                        label="Model"
                        value={settings.api.model}
                        placeholder="text-embedding-3-small"
                        onCommit={(modelId) => controller.updateSettings({ api: { ...settings.api, model: modelId } })}
                        mono
                    />
                    <SelectField
                        label="Text prefixes"
                        help="Only for instruction-tuned models that expect prefixes; OpenAI models take none."
                        value={settings.api.prefixProfile}
                        options={PREFIX_OPTIONS}
                        onChange={(prefixProfile) => controller.updateSettings({ api: { ...settings.api, prefixProfile } })}
                    />

                    <label className="sole-check">
                        <input
                            checked={settings.apiNoticeAccepted}
                            type="checkbox"
                            onChange={(event) => controller.updateSettings({ apiNoticeAccepted: event.currentTarget.checked })}
                        />
                        <span>
                            I understand that the text other plugins embed is sent to{" "}
                            <strong>{hostLabel(settings.api.baseUrl)}</strong>.
                        </span>
                    </label>
                </Step>
            )}

            <Step
                n={3}
                title="Finish setup"
                hint="One press installs what is missing, starts the server and embeds a test sentence."
            >
                {local ? (
                    <>
                        <label className="sole-check">
                            <input
                                checked={settings.downloadNoticeAccepted}
                                type="checkbox"
                                onChange={(event) =>
                                    controller.updateSettings({ downloadNoticeAccepted: event.currentTarget.checked })
                                }
                            />
                            <span>
                                I understand that this downloads llama.cpp from GitHub and{" "}
                                {LOCAL_MODELS[settings.profile === "custom" ? "default" : settings.profile].label} from
                                Hugging Face into SmileyChat's user data.
                            </span>
                        </label>

                        <ThirdPartyNotice profile={settings.profile} />

                        <div className="sole-actions">
                            <Button variant="primary" onClick={() => void runChain()} disabled={!canInstall}>
                                {busy ? STAGE_TEXT[busy.stage] : settings.setupComplete ? "Install and test again" : "Install and test"}
                            </Button>
                            {busy ? (
                                <Button
                                    onClick={() => {
                                        cancelRef.current = true;
                                        void (busy.stage === "binary"
                                            ? controller.host.cancelBinary()
                                            : busy.stage === "model"
                                              ? controller.host.cancelModel()
                                              : Promise.resolve()
                                        ).catch(() => undefined);
                                        setBusy(null);
                                    }}
                                >
                                    Cancel
                                </Button>
                            ) : null}
                        </div>

                        {busy ? (
                            <ProgressBar
                                value={progressOf(controller, busy.stage)}
                                max={100}
                                label={STAGE_TEXT[busy.stage]}
                                detail={progressDetail(controller)}
                            />
                        ) : null}
                    </>
                ) : (
                    <div className="sole-actions">
                        <Button
                            variant="primary"
                            onClick={() => void runTest()}
                            disabled={busy !== null || !settings.apiNoticeAccepted}
                            title={
                                settings.apiNoticeAccepted
                                    ? undefined
                                    : "Tick the notice above before sending any text to the endpoint."
                            }
                        >
                            {busy?.stage === "test" ? "Testing…" : "Test the API"}
                        </Button>
                    </div>
                )}
            </Step>

            <Section title="Advanced" description="Everything else the engine can be told. The defaults are the tested ones.">
                {local ? (
                    <>
                        <TextField
                            label="llama.cpp release"
                            help="A tag from github.com/ggml-org/llama.cpp/releases, such as b12686, or latest."
                            value={settings.releaseTag}
                            onCommit={(releaseTag) => controller.updateSettings({ releaseTag })}
                            mono
                        />
                        <NumberField
                            label="Context per request"
                            help="Tokens of text llama-server accepts at once. Larger uses more memory."
                            value={settings.ctx}
                            min={512}
                            max={32768}
                            step={512}
                            onCommit={(ctx) => controller.updateSettings({ ctx })}
                        />
                        <NumberField
                            label="Stop the server after"
                            help="Minutes without requests before the server is stopped. 0 keeps it running."
                            value={settings.idleMinutes}
                            min={0}
                            max={1440}
                            suffix="min"
                            onCommit={(idleMinutes) => controller.updateSettings({ idleMinutes })}
                        />
                        <TextField
                            label="llama-server binary"
                            help="Leave empty to use the installed build. A path here wins over it."
                            value={settings.binaryPath}
                            placeholder="C:\\path\\to\\llama-server.exe"
                            onCommit={(binaryPath) => controller.updateSettings({ binaryPath })}
                            mono
                            wide
                        />
                        <TextField
                            label="Model file"
                            help="Leave empty to use the downloaded model. A path here wins over it."
                            value={settings.modelPath}
                            placeholder="C:\\path\\to\\model.gguf"
                            onCommit={(modelPath) => controller.updateSettings({ modelPath })}
                            mono
                            wide
                        />
                    </>
                ) : null}

                <TextAreaField
                    label="Default retrieval instruction"
                    help="Used for query prefixes on Qwen3-style models when the consumer passes no instruction of its own."
                    value={settings.qwenTask}
                    placeholder={DEFAULT_QWEN3_TASK}
                    rows={2}
                    onCommit={(qwenTask) =>
                        controller.updateSettings({ qwenTask: qwenTask.trim() === "" ? DEFAULT_QWEN3_TASK : qwenTask })
                    }
                />

                {local ? (
                    <div className="sole-facts">
                        <span>
                            llama.cpp: {server?.installer.binary.installed ? server.installer.binary.backend ?? "installed" : "not installed"}
                            {server?.installer.binary.tag ? ` (${server.installer.binary.tag})` : ""} ·{" "}
                            {formatBytes(server?.installer.binary.bytesOnDisk)} on disk
                        </span>
                        <span>
                            Model: {server?.installer.model.installed ? server.installer.model.file ?? "installed" : "not installed"} ·{" "}
                            {formatBytes(server?.installer.model.bytesOnDisk)} on disk
                        </span>
                        {server?.process.pid ? (
                            <span>
                                Server: pid {server.process.pid} on port {server.process.port ?? "?"}
                                {server.process.startedAt ? `, started ${formatClock(server.process.startedAt)}` : ""}
                            </span>
                        ) : null}
                        {server?.process.lastError ? <span>Last server error: {server.process.lastError}</span> : null}
                        {poll.error ? <span>Status: {poll.error.message}</span> : null}
                    </div>
                ) : null}

                {local ? (
                    <div className="sole-actions">
                        <Button
                            onClick={() =>
                                void controller.host
                                    .start()
                                    .then(() => controller.refresh())
                                    .catch((error: unknown) => setFailure(errorParts(error)))
                            }
                            disabled={busy !== null}
                        >
                            Start the server
                        </Button>
                        <Button
                            onClick={() =>
                                void controller.host
                                    .stop()
                                    .then(() => controller.refresh())
                                    .catch((error: unknown) => setFailure(errorParts(error)))
                            }
                            disabled={busy !== null}
                        >
                            Stop the server
                        </Button>
                        <ConfirmButton
                            label="Delete llama.cpp"
                            confirmLabel="Delete llama.cpp?"
                            onConfirm={() => void removeInstalled("binary")}
                            disabled={busy !== null || !server?.installer.binary.installed}
                        />
                        <ConfirmButton
                            label="Delete the model"
                            confirmLabel="Delete the model?"
                            variant="danger"
                            onConfirm={() => void removeInstalled("model")}
                            disabled={busy !== null || !server?.installer.model.installed}
                        />
                    </div>
                ) : null}
            </Section>
        </div>
    );
}

/* --------------------------------------------------------------------- pieces */

function Step({
    n,
    title,
    hint,
    children,
}: {
    n: number;
    title: string;
    hint?: string;
    children: ComponentChildren;
}) {
    return (
        <section className="sole-step">
            <header className="sole-step-head">
                <span className="sole-step-num">{n}</span>
                <h6>{title}</h6>
            </header>
            {hint ? <small className="sole-muted">{hint}</small> : null}
            {children}
        </section>
    );
}

function ThirdPartyNotice({ profile }: { profile: ModelProfileChoice }) {
    const model = profile === "custom" ? null : LOCAL_MODELS[profile];

    return (
        <Note>
            llama.cpp is built by the ggml-org project and licensed under MIT.{" "}
            {model ? `${model.label} is licensed under ${model.license}.` : "The model you name is licensed by its publisher."}{" "}
            Nothing is downloaded until you press Install and test, and the files stay in SmileyChat's plugin data folder.
        </Note>
    );
}

/* -------------------------------------------------------------------- helpers */

function describeService(state: "ready" | "starting" | "unavailable"): { label: string; tone: Tone } {
    switch (state) {
        case "ready":
            return { label: "Ready", tone: "ok" };
        case "starting":
            return { label: "Starting", tone: "warn" };
        case "unavailable":
        default:
            return { label: "Not ready", tone: "error" };
    }
}

function describeSource(settings: PluginSettings): string {
    return settings.source === "api" ? "Embedding API" : "On this computer";
}

function activeModelLabel(settings: PluginSettings): string {
    if (settings.source === "api") {
        return settings.api.model || "API model";
    }

    if (settings.modelPath) {
        return baseName(settings.modelPath);
    }

    return settings.profile === "custom" ? settings.customModel.file || "Custom model" : LOCAL_MODELS[settings.profile].label;
}

function describeProfile(settings: PluginSettings): string {
    if (settings.profile === "custom") {
        return "Point at a GGUF embedding model you trust; the file is downloaded and its hash is not verified.";
    }

    return LOCAL_MODELS[settings.profile].description;
}

function deviceHelp(device: DeviceChoice): string {
    switch (device) {
        case "cpu":
            return "Slowest, works everywhere. The default model is usable on a CPU.";
        case "gpu":
            return "Fails when no usable GPU build is installed; nothing falls back to CPU.";
        case "auto":
        default:
            return "Tries the GPU and falls back to CPU when the build cannot start.";
    }
}

/** Progress of the running stage: the installer task when it has a total, else the stage. */
function progressOf(controller: LocalEngineController, stage: Stage): number {
    const installer = controller.server()?.installer;

    if (stage === "binary") {
        return percent(installer?.binary.task.received, installer?.binary.task.total);
    }

    if (stage === "model") {
        return percent(installer?.model.task.received, installer?.model.task.total);
    }

    if (stage === "test") {
        return 90;
    }

    return STAGES.indexOf(stage) * 20;
}

function percent(received: number | undefined, total: number | undefined): number {
    if (total === undefined || total <= 0 || received === undefined) {
        return 50;
    }

    return Math.min(100, Math.round((received / total) * 100));
}

function progressDetail(controller: LocalEngineController): string {
    const installer = controller.server()?.installer;
    const task = installer?.binary.task.state === "running" ? installer.binary.task : installer?.model.task;
    const received = task?.received ?? 0;

    if (task?.state !== "running") {
        return "";
    }

    return `${formatBytes(received)} of ${formatBytes(task.total)}`;
}

function baseName(path: string): string {
    const parts = path.split(/[\\/]/);

    return parts[parts.length - 1] || path;
}
