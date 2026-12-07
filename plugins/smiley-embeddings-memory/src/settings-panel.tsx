/**
 * Settings panel: what memory is doing right now, the index controls, and the
 * retrieval/injection knobs.
 *
 * 0.2.0 has no setup wizard. There is nothing to install, download or start
 * here: a separate provider plugin owns the embedding engine and this panel only
 * reads the state of the app's `embeddings@1` capability. When no provider is
 * ready the panel says so once, with the fix in words, instead of offering a
 * button that cannot work.
 *
 * Everything shown comes from the `MemoryController`; this file owns no state
 * that outlives a render except the busy flags, the last failure and the
 * outcome of a test.
 */

import type { ComponentChildren } from "preact";
import { useState } from "preact/hooks";

import type { MemoryController } from "./controller";
import { autoIndexHelp, privacyNote, textDestination } from "./copy";
import { NO_PROVIDER_HINT } from "./embedder";
import { isAutoDeferred } from "./indexer";
import type { PluginSettings } from "./settings";
import { autoThresholdFor } from "./settings";
import type { ErrorParts } from "./ui-kit";
import {
    Button,
    ConfirmButton,
    ErrorBox,
    Note,
    NumberField,
    ProgressBar,
    Section,
    StatusChip,
    Switch,
    TextAreaField,
    TextField,
    describeIndexState,
    describeProviderState,
    errorParts,
    useController,
    usePoll,
} from "./ui-kit";

type Work = "test" | "index" | "maintenance";

type Failure = { at: Work; parts: ErrorParts };

export function MemorySettingsPanel({ controller }: { controller: MemoryController }) {
    useController(controller);

    const settings = controller.settings();
    const provider = controller.provider();
    const model = controller.embedder().model;

    const [busy, setBusy] = useState<Work | null>(null);
    const [failure, setFailure] = useState<Failure | null>(null);
    const [outcome, setOutcome] = useState<{ dim: number; latencyMs: number } | null>(null);

    const indexPoll = usePoll(() => controller.indexStatus(), 3000, true);

    const index = indexPoll.value;
    const progress = controller.progress();
    const providerChip = describeProviderState(provider.state);
    const indexChip = index ? describeIndexState(index.state) : null;
    const ready = provider.state === "ready";
    const autoThreshold = autoThresholdFor(settings, model.family);

    const commit = (patch: Partial<PluginSettings>) => controller.updateSettings(patch);
    const failureAt = (at: Work) => (failure?.at === at ? failure.parts : null);

    function saveTemplate(next: string) {
        if (!next.includes("{{memories}}")) {
            setFailure({
                at: "maintenance",
                parts: {
                    message: "The injection template must contain {{memories}}.",
                    hint: "Put the marker where the retrieved fragments should appear; nothing was saved.",
                },
            });
            return;
        }

        setFailure(null);
        commit({ template: next });
    }

    /**
     * Embeds one probe sentence through the provider. This is the honest check
     * that the whole chain works: a provider that claims to be ready but cannot
     * embed fails here, not on the user's next chat message.
     */
    async function runTest() {
        if (busy) {
            return;
        }

        setBusy("test");
        setFailure(null);
        setOutcome(null);

        try {
            setOutcome(await controller.test());
        } catch (error) {
            setFailure({ at: "test", parts: errorParts(error) });
        } finally {
            setBusy(null);
        }
    }

    async function indexChat() {
        if (busy) {
            return;
        }

        setBusy("index");
        setFailure(null);

        try {
            await controller.indexAll();
        } catch (error) {
            setFailure({ at: "index", parts: errorParts(error) });
        } finally {
            setBusy(null);
            indexPoll.reload();
        }
    }

    async function runMaintenance(action: () => Promise<void>) {
        if (busy) {
            return;
        }

        setBusy("maintenance");
        setFailure(null);

        try {
            await action();
        } catch (error) {
            setFailure({ at: "maintenance", parts: errorParts(error) });
        } finally {
            setBusy(null);
            indexPoll.reload();
        }
    }

    const canIndex =
        settings.enabled && ready && !progress.running && busy === null && (index?.messagesTotal ?? 0) > 0;

    const indexReason = !settings.enabled
        ? "Turn memory on first."
        : !ready
          ? "Needs an embeddings provider."
          : progress.running
            ? "An index run is already in progress."
            : (index?.messagesTotal ?? 0) === 0
              ? "There are no messages in this chat."
              : null;

    return (
        <div className="sem-settings">
            <Section
                title="Status"
                description="What memory is doing for the chat that is open right now."
                actions={indexChip ? <StatusChip tone={indexChip.tone}>{indexChip.label}</StatusChip> : null}
            >
                <Switch
                    label="Memory"
                    help="Indexes chat messages and injects the most relevant old fragments into each prompt."
                    checked={settings.enabled}
                    onChange={(enabled) => commit({ enabled })}
                />

                <div className="sem-facts">
                    <Fact
                        label="Provider"
                        value={
                            <span className="sem-fact-inline">
                                <StatusChip tone={providerChip.tone}>{providerChip.label}</StatusChip>
                                {provider.providerId ? <small>{provider.providerId}</small> : null}
                            </span>
                        }
                    />

                    <Fact
                        label="Model"
                        value={
                            <span className="sem-fact-inline">
                                <span className="sem-strong">{model.label ?? (model.id || "—")}</span>
                                <small>
                                    {model.dim ? `${model.dim} dims` : "dimensions unknown"}
                                    {model.family ? ` · ${model.family}` : ""}
                                </small>
                            </span>
                        }
                    />

                    <Fact
                        label="Text"
                        value={<span className={model.remote ? "sem-tone-warn" : undefined}>{textDestination(model)}</span>}
                    />

                    <Fact
                        label="Index"
                        value={
                            <span className="sem-fact-inline">
                                <span>{index ? `${index.chunks} chunks` : "—"}</span>
                                {index && index.messagesPending > 0 ? (
                                    <small>· {index.messagesPending} pending</small>
                                ) : null}
                                {index && index.state === "model-mismatch" ? (
                                    <small className="sem-tone-warn">
                                        {index.detail ?? "Built with another model; re-index to use this one."}
                                    </small>
                                ) : null}
                                {index && isAutoDeferred(model, index) && index.detail ? (
                                    <small className="sem-tone-warn">{index.detail}</small>
                                ) : null}
                            </span>
                        }
                    />
                </div>

                {!ready ? (
                    <Note tone="warn">
                        {provider.state === "missing"
                            ? `${providerChip.label}: ${NO_PROVIDER_HINT}.`
                            : `${providerChip.label}: ${provider.message ?? "the embeddings provider is not answering yet."}`}
                        {provider.state === "starting"
                            ? " Indexing pauses until it is ready and continues on its own."
                            : ""}
                    </Note>
                ) : null}

                {index?.lastError ? <ErrorBox message={index.lastError} onDismiss={() => undefined} /> : null}
            </Section>

            <Section
                title="Build the index"
                description="Memory only finds what it has already read; this is the backlog for the open chat."
            >
                <div className="sem-button-row">
                    <Button
                        variant="primary"
                        disabled={!canIndex}
                        title={canIndex ? undefined : (indexReason ?? undefined)}
                        onClick={() => void indexChat()}
                    >
                        Index this chat
                    </Button>
                    <ConfirmButton
                        label="Re-index"
                        confirmLabel="Rebuild the index?"
                        disabled={busy !== null || progress.running || !ready || (index?.chunks ?? 0) === 0}
                        onConfirm={() => void runMaintenance(() => controller.reindex())}
                    />
                    <ConfirmButton
                        label="Purge index"
                        confirmLabel="Delete the index?"
                        disabled={busy !== null || progress.running || (index?.chunks ?? 0) === 0}
                        onConfirm={() => void runMaintenance(() => controller.purge())}
                    />
                    {progress.running ? (
                        <Button onClick={() => controller.cancelIndexing()}>Cancel</Button>
                    ) : null}
                </div>

                {indexReason && busy === null ? <small className="sem-reason">{indexReason}</small> : null}

                {progress.running ? (
                    <ProgressBar
                        value={progress.done}
                        max={progress.total}
                        label={`${progress.done} of ${progress.total} messages`}
                        detail={progress.cancelling ? "Cancelling…" : undefined}
                    />
                ) : null}

                {failureAt("index") ? (
                    <ErrorBox
                        message={failureAt("index")!.message}
                        hint={failureAt("index")!.hint}
                        onDismiss={() => setFailure(null)}
                    />
                ) : null}
            </Section>

            <Section
                title="Embeddings"
                description="The provider turns text into vectors; this plugin decides how much of the chat to send and what to do with the result."
                actions={<StatusChip tone={providerChip.tone}>{providerChip.label}</StatusChip>}
            >
                <div className="sem-button-row">
                    <Button disabled={busy !== null || !ready} onClick={() => void runTest()}>
                        Test embeddings
                    </Button>
                    {!ready ? <small className="sem-reason">{NO_PROVIDER_HINT}.</small> : null}
                </div>

                {outcome ? (
                    <div className="sem-ok" role="status">
                        OK: {outcome.dim} dimensions, {Math.round(outcome.latencyMs)} ms
                    </div>
                ) : null}

                {failureAt("test") ? (
                    <ErrorBox
                        message={failureAt("test")!.message}
                        hint={failureAt("test")!.hint}
                        onDismiss={() => setFailure(null)}
                    />
                ) : null}
            </Section>

            <Section title="Retrieval">
                <div className="sem-fields">
                    <NumberField
                        label="Similarity threshold"
                        value={settings.threshold}
                        min={0}
                        max={1}
                        step={0.05}
                        integer={false}
                        autoPlaceholder={`Auto (${autoThreshold.toFixed(2)} for this model)`}
                        help="Higher keeps only closer matches. Auto uses the value calibrated for the active model family."
                        onAuto={() => commit({ threshold: null })}
                        onCommit={(threshold) => commit({ threshold })}
                    />
                    <NumberField
                        label="Top-K memories"
                        value={settings.topK}
                        min={1}
                        max={20}
                        onCommit={(topK) => commit({ topK })}
                    />
                    <NumberField
                        label="Query messages"
                        value={settings.queryMessages}
                        min={1}
                        max={10}
                        help="How many of the newest messages are used as the search query."
                        onCommit={(queryMessages) => commit({ queryMessages })}
                    />
                    <NumberField
                        label="Keep recent messages"
                        value={settings.retain}
                        min={0}
                        max={50}
                        help="Excluded from retrieval; they are already in the prompt."
                        onCommit={(retain) => commit({ retain })}
                    />
                    <NumberField
                        label="Embedding timeout"
                        value={settings.timeoutMs}
                        min={1000}
                        max={60000}
                        step={500}
                        suffix="ms"
                        onCommit={(timeoutMs) => commit({ timeoutMs })}
                    />
                </div>

                <TextField
                    label="Query instruction"
                    value={settings.qwenTask}
                    help="Sent with search text for instruction-tuned models (Qwen3 style). Providers that do not use it ignore it."
                    onCommit={(qwenTask) => commit({ qwenTask })}
                />

                <div className="sem-fields">
                    <NumberField
                        label="Chunk size"
                        value={settings.chunkSize}
                        min={100}
                        max={2000}
                        step={50}
                        help="Characters per stored fragment. Applies to new or re-indexed messages."
                        onCommit={(chunkSize) => commit({ chunkSize })}
                    />
                    <NumberField
                        label="Chunk overlap"
                        value={settings.chunkOverlap}
                        min={0}
                        max={Math.floor(settings.chunkSize / 2)}
                        step={10}
                        onCommit={(chunkOverlap) => commit({ chunkOverlap })}
                    />
                </div>

                <Switch
                    label="Index new messages automatically"
                    help={autoIndexHelp(model)}
                    checked={settings.autoIndexBacklog}
                    onChange={(autoIndexBacklog) => commit({ autoIndexBacklog })}
                />
            </Section>

            <Section title="Injection">
                <div className="sem-fields">
                    <NumberField
                        label="Injection depth"
                        value={settings.depth}
                        min={0}
                        max={50}
                        help="Messages up from the end where the block is inserted."
                        onCommit={(depth) => commit({ depth })}
                    />
                    <NumberField
                        label="Memory token cap"
                        value={settings.maxMemoryTokens}
                        min={50}
                        max={4000}
                        step={50}
                        onCommit={(maxMemoryTokens) => commit({ maxMemoryTokens })}
                    />
                </div>

                <TextAreaField
                    label="Injection template"
                    value={settings.template}
                    rows={5}
                    help="Must contain {{memories}}; the retrieved fragments replace that marker."
                    onCommit={saveTemplate}
                />

                {failureAt("maintenance") ? (
                    <ErrorBox
                        message={failureAt("maintenance")!.message}
                        hint={failureAt("maintenance")!.hint}
                        onDismiss={() => setFailure(null)}
                    />
                ) : null}
            </Section>

            <Section title="Privacy">
                <p className="sem-privacy">{privacyNote(model)}</p>
            </Section>
        </div>
    );
}

function Fact({ label, value }: { label: string; value: ComponentChildren }) {
    return (
        <div className="sem-fact">
            <small>{label}</small>
            <div>{value}</div>
        </div>
    );
}
