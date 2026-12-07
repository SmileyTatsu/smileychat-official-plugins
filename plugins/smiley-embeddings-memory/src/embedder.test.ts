import { describe, expect, test } from "bun:test";

import type { EmbeddingsEmbedOptions, EmbeddingsInfo, EmbeddingsService, ServiceHandle, ServiceHandleStatus } from "../types/smileychat-plugin-api";
import { EmbeddingError, NO_PROVIDER_HINT, createEmbedder, describeProvider, isProviderReady, testEmbedding } from "./embedder";
import type { ProviderStatus } from "./embedder";

type FakeProvider = {
    handle: ServiceHandle<EmbeddingsService>;
    calls: Array<{ texts: string[]; options: EmbeddingsEmbedOptions }>;
    setState(state: ServiceHandleStatus["state"], message?: string): void;
    setInfo(info: Partial<EmbeddingsInfo>): void;
    setError(error: unknown): void;
    setVectors(vectors: Float32Array[]): void;
};

const INFO: EmbeddingsInfo = {
    modelId: "local:test/model.gguf",
    label: "Test Embedding",
    family: "gemma",
    dimensions: 3,
};

/**
 * A stand-in for the app's service handle, with the two things this plugin
 * depends on: a status that can change, and an implementation whose `info()` can
 * change under it.
 */
function fakeProvider(): FakeProvider {
    let status: ServiceHandleStatus = { state: "ready", providerId: "smiley-local-engine" };
    let info: EmbeddingsInfo = { ...INFO };
    let error: unknown = null;
    let vectors: Float32Array[] | null = null;
    const calls: FakeProvider["calls"] = [];

    const service: EmbeddingsService = {
        info: () => ({ ...info }),
        async embed(texts, options) {
            calls.push({ texts: [...texts], options });

            if (error) {
                throw error;
            }

            return vectors ?? texts.map(() => new Float32Array([1, 0, 0]));
        },
    };

    const handle: ServiceHandle<EmbeddingsService> = {
        capability: "embeddings",
        status: () => status,
        get: () => (status.state === "missing" ? undefined : service),
        require: () => service,
        onChange: () => () => undefined,
    };

    return {
        handle,
        calls,
        setState(state, message) {
            status = { state, providerId: "smiley-local-engine", ...(message ? { message } : {}) };
        },
        setInfo(next) {
            info = { ...info, ...next };
        },
        setError(next) {
            error = next;
        },
        setVectors(next) {
            vectors = next;
        },
    };
}

function make(provider: FakeProvider, qwenTask = "Find the past event") {
    const settings = { qwenTask };

    return {
        embedder: createEmbedder({ service: provider.handle, getSettings: () => settings }),
        settings,
    };
}

describe("createEmbedder", () => {
    test("embeds documents and queries as different roles, with the instruction only on queries", async () => {
        const provider = fakeProvider();
        const { embedder } = make(provider, "Recall earlier events");

        await embedder.embedDocuments(["stored chunk"]);
        await embedder.embedQueries(["search text"]);

        expect(provider.calls).toHaveLength(2);
        expect(provider.calls[0].options).toMatchObject({ role: "document" });
        expect(provider.calls[0].options.instruction).toBeUndefined();
        expect(provider.calls[1].options).toMatchObject({ role: "query", instruction: "Recall earlier events" });
    });

    test("the instruction is read at call time, so a settings change needs no rebuild", async () => {
        const provider = fakeProvider();
        const { embedder, settings } = make(provider, "first");

        await embedder.embedQueries(["a"]);
        settings.qwenTask = "second";
        await embedder.embedQueries(["b"]);

        expect(provider.calls[1].options.instruction).toBe("second");
    });

    test("maps the provider's info onto the model identity the index is keyed by", () => {
        const provider = fakeProvider();
        const { embedder } = make(provider);

        expect(embedder.model).toEqual({
            id: "local:test/model.gguf",
            dim: 3,
            family: "gemma",
            label: "Test Embedding",
        });

        provider.setInfo({ modelId: "local:other.gguf", family: "qwen3", dimensions: 768, label: "Other" });

        expect(embedder.model).toEqual({
            id: "local:other.gguf",
            dim: 768,
            family: "qwen3",
            label: "Other",
        });
    });

    test("carries the provider's remote flag and drops it when it is not set", () => {
        const provider = fakeProvider();
        const { embedder } = make(provider);

        // A provider that says nothing keeps the text; only `true` claims a trip.
        expect(embedder.model.remote).toBeUndefined();

        provider.setInfo({ remote: true });

        expect(embedder.model.remote).toBe(true);

        provider.setInfo({ remote: false });

        expect(embedder.model.remote).toBeUndefined();
    });

    test("an unknown family and dimension stay absent instead of inventing values", () => {
        const provider = fakeProvider();
        const { embedder } = make(provider);

        provider.setInfo({ family: undefined, dimensions: undefined });

        expect(embedder.model).toEqual({ id: "local:test/model.gguf", label: "Test Embedding" });
        expect(embedder.model.family).toBeUndefined();
        expect(embedder.model.dim).toBeUndefined();
        expect(embedder.status.state).toBe("ready");
    });

    test("a missing provider reports missing and never throws from model or status", () => {
        const provider = fakeProvider();
        const { embedder } = make(provider);

        provider.setState("missing");

        expect(embedder.status).toEqual({ state: "missing", providerId: "smiley-local-engine" });
        expect(isProviderReady(embedder.status)).toBe(false);
        expect(embedder.model).toEqual({ id: "" });
        expect(describeProvider(embedder.status)).toBe("no embeddings provider");
    });

    test("a broken info() does not break the embedder", () => {
        const provider = fakeProvider();
        const { embedder } = make(provider);

        provider.handle.get = () => ({
            info() {
                throw new Error("provider bug");
            },
            embed: async () => [],
        });

        expect(embedder.model).toEqual({ id: "" });
        expect(embedder.status.state).toBe("ready");
    });

    test("rejects with no-provider and the hint when nothing is registered", async () => {
        const provider = fakeProvider();
        const { embedder } = make(provider);

        provider.setState("missing");

        const failure = await embedder.embedDocuments(["x"]).catch((error: unknown) => error);

        expect(failure).toBeInstanceOf(EmbeddingError);
        expect((failure as EmbeddingError).code).toBe("no-provider");
        expect((failure as EmbeddingError).hint).toBe(NO_PROVIDER_HINT);
        expect(provider.calls).toEqual([]);
    });

    test("a provider that is still starting is not-ready, not no-provider", async () => {
        const provider = fakeProvider();
        const { embedder } = make(provider);

        provider.setState("starting", "Loading embeddinggemma-2");

        const failure = (await embedder.embedQueries(["x"]).catch((error: unknown) => error)) as EmbeddingError;

        expect(failure.code).toBe("not-ready");
        expect(failure.message).toContain("Loading embeddinggemma-2");
        expect(provider.calls).toEqual([]);
    });

    test("keeps a provider error's code and hint", async () => {
        const provider = fakeProvider();
        const { embedder } = make(provider);

        provider.setError(
            Object.assign(new Error("The provider rejected the API key."), {
                code: "auth",
                hint: "Check the API key in the provider's settings.",
            }),
        );

        const failure = (await embedder.embedDocuments(["x"]).catch((error: unknown) => error)) as EmbeddingError;

        expect(failure).toBeInstanceOf(EmbeddingError);
        expect(failure.code).toBe("auth");
        expect(failure.hint).toBe("Check the API key in the provider's settings.");
    });

    test("an error with no code becomes bad-response, with a hint to look at the provider", async () => {
        const provider = fakeProvider();
        const { embedder } = make(provider);

        provider.setError(new Error("boom"));

        const failure = (await embedder.embedDocuments(["x"]).catch((error: unknown) => error)) as EmbeddingError;

        expect(failure.code).toBe("bad-response");
        expect(failure.message).toBe("boom");
        expect(failure.hint).toContain("Options > Plugins");
    });

    test("an unknown code is not passed through", async () => {
        const provider = fakeProvider();
        const { embedder } = make(provider);

        provider.setError(Object.assign(new Error("weird"), { code: "cosmic-ray" }));

        const failure = (await embedder.embedDocuments(["x"]).catch((error: unknown) => error)) as EmbeddingError;

        expect(failure.code).toBe("bad-response");
    });

    test("an aborted signal fails before the provider is called", async () => {
        const provider = fakeProvider();
        const { embedder } = make(provider);
        const controller = new AbortController();

        controller.abort();

        const failure = (await embedder.embedDocuments(["x"], controller.signal).catch((error: unknown) => error)) as EmbeddingError;

        expect(failure.code).toBe("aborted");
        expect(provider.calls).toEqual([]);
    });

    test("checks the vectors it gets back", async () => {
        const provider = fakeProvider();
        const { embedder } = make(provider);

        provider.setVectors([new Float32Array([1, 0, 0])]);

        // One vector for two texts: the shape surprise must be an error, not a
        // half-built index.
        const short = (await embedder.embedDocuments(["a", "b"]).catch((error: unknown) => error)) as EmbeddingError;

        expect(short.code).toBe("bad-response");

        provider.setVectors([new Float32Array([1, 0, 0]), new Float32Array([1, 0])]);

        const ragged = (await embedder.embedDocuments(["a", "b"]).catch((error: unknown) => error)) as EmbeddingError;

        expect(ragged.code).toBe("bad-response");
        expect(ragged.message).toContain("different sizes");

        provider.setVectors([new Float32Array([1, Number.NaN, 0])]);

        const broken = (await embedder.embedDocuments(["a"]).catch((error: unknown) => error)) as EmbeddingError;

        expect(broken.code).toBe("bad-response");
        expect(broken.message).toContain("non-finite");
    });

    test("normalises the vectors it returns", async () => {
        const provider = fakeProvider();
        const { embedder } = make(provider);

        provider.setVectors([new Float32Array([3, 4, 0])]);

        const [vector] = await embedder.embedDocuments(["a"]);

        expect(vector.length).toBe(3);
        expect(vector[0]).toBeCloseTo(0.6, 6);
        expect(vector[1]).toBeCloseTo(0.8, 6);
    });

    test("an empty batch is answered without calling the provider", async () => {
        const provider = fakeProvider();
        const { embedder } = make(provider);

        expect(await embedder.embedDocuments([])).toEqual([]);
        expect(await embedder.embedQueries([])).toEqual([]);
        expect(provider.calls).toEqual([]);
    });

    test("testEmbedding measures one probe sentence", async () => {
        const provider = fakeProvider();
        const { embedder } = make(provider);

        provider.setVectors([new Float32Array([1, 0, 0, 0, 0])]);

        const result = await testEmbedding(embedder);

        expect(result.dim).toBe(5);
        expect(result.latencyMs).toBeGreaterThanOrEqual(0);
        expect(provider.calls[0].texts).toHaveLength(1);
    });

    test("describeProvider names the provider and its reason", () => {
        const providerStatus: ProviderStatus = {
            state: "unavailable",
            providerId: "smiley-local-engine",
            message: "The model file is missing.",
        };

        expect(describeProvider(providerStatus)).toBe("unavailable (smiley-local-engine): The model file is missing.");
    });
});
