import { describe, expect, test } from "bun:test";

import { EmbeddingError } from "./embedder";
import { LOCAL_MODELS } from "./models";
import { createEmbeddingsService } from "./service";
import type { EmbedOutcome } from "./service";
import { DEFAULT_SETTINGS, normalizeSettings } from "./settings";
import type { PluginSettings } from "./settings";

/** Collects the bodies the embedder sends to the local module and answers with unit vectors. */
function localHarness(options: { dim?: number; respond?: (body: unknown) => Response } = {}) {
    const calls: Array<{ path: string; body: Record<string, unknown> }> = [];
    const dim = options.dim ?? 8;

    const hostFetch = async (path: string, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
        calls.push({ path, body });

        if (options.respond) {
            return options.respond(body);
        }

        const texts = Array.isArray(body.texts) ? (body.texts as string[]) : [];

        return Response.json({
            vectors: texts.map((_, index) => {
                const vector = new Array(dim).fill(0);
                vector[index % dim] = 1;

                return vector;
            }),
        });
    };

    return { calls, hostFetch };
}

function serviceOf(settings: PluginSettings, hostFetch: (path: string, init?: RequestInit) => Promise<Response>) {
    return createEmbeddingsService({ getSettings: () => settings, hostFetch });
}

describe("info", () => {
    test("names a catalog model by the same id the store uses", () => {
        const { hostFetch } = localHarness();
        const info = serviceOf(DEFAULT_SETTINGS, hostFetch).info();

        // Consumers key stored vectors on this string: it must be exactly the
        // identity `activeModelOf` produces for the catalog entry.
        expect(info.modelId).toBe(
            `local:${LOCAL_MODELS.default.repo}/${LOCAL_MODELS.default.file}`,
        );
        expect(info.modelId).toBe("local:unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-UD-Q4_K_XL.gguf");
        expect(info.label).toBe(LOCAL_MODELS.default.label);
        expect(info.family).toBe("gemma");
        expect(info.dimensions).toBe(768);
        expect(info.maxInputChars).toBe(8000);
    });

    test("leaves the family out for a model with no prefixes", () => {
        const settings = normalizeSettings({
            source: "api",
            apiNoticeAccepted: true,
            api: { baseUrl: "https://api.openai.com/v1", model: "text-embedding-3-small" },
        });
        const info = serviceOf(settings, localHarness().hostFetch).info();

        expect(info.modelId).toBe("api:api.openai.com/text-embedding-3-small");
        expect(info.label).toBe("text-embedding-3-small");
        expect(info.family).toBeUndefined();
        expect(info.dimensions).toBeUndefined();
        // An API endpoint sets its own limit; guessing one would make consumers split text.
        expect(info.maxInputChars).toBeUndefined();
    });

    test("flags an API source as remote and keeps a local one without the flag", () => {
        const local = serviceOf(DEFAULT_SETTINGS, localHarness().hostFetch).info();
        const api = serviceOf(
            normalizeSettings({ source: "api", apiNoticeAccepted: true }),
            localHarness().hostFetch,
        ).info();

        // Absent, not `false`, for local: a consumer can treat a missing flag as "stays here".
        expect(local.remote).toBeUndefined();
        expect(api.remote).toBe(true);
    });

    test("labels a manual file by its name and keeps the profile's family", () => {
        const settings = normalizeSettings({ profile: "strong", modelPath: "C:\\models\\mine.gguf" });
        const info = serviceOf(settings, localHarness().hostFetch).info();

        expect(info.modelId).toBe("local-file:mine.gguf");
        expect(info.label).toBe("mine.gguf");
        expect(info.family).toBe("qwen3");
        expect(info.dimensions).toBeUndefined();
    });
});

describe("embed", () => {
    test("applies the document prefix of the model", async () => {
        const { calls, hostFetch } = localHarness();
        const vectors = await serviceOf(DEFAULT_SETTINGS, hostFetch).embed(["hello"], { role: "document" });

        expect(calls).toHaveLength(1);
        expect(calls[0].path).toBe("/embed");
        expect(calls[0].body.texts).toEqual(["title: none | text: hello"]);
        expect(vectors).toHaveLength(1);
        expect(vectors[0]).toBeInstanceOf(Float32Array);
    });

    test("applies the query prefix, with the instruction replacing the stored task", async () => {
        const { calls, hostFetch } = localHarness();
        const settings = normalizeSettings({ profile: "strong" });
        const service = serviceOf(settings, hostFetch);

        await service.embed(["q"], { role: "query" });
        await service.embed(["q"], { role: "query", instruction: "find a character" });

        expect(calls[0].body.texts).toEqual([`Instruct: ${settings.qwenTask}\nQuery:q`]);
        expect(calls[1].body.texts).toEqual(["Instruct: find a character\nQuery:q"]);
    });

    test("sends batches of 16 and returns the vectors in input order", async () => {
        const { calls, hostFetch } = localHarness({ dim: 4 });
        const texts = Array.from({ length: 17 }, (_, index) => `t${index}`);
        const vectors = await serviceOf(DEFAULT_SETTINGS, hostFetch).embed(texts, { role: "document" });

        expect(calls).toHaveLength(2);
        expect((calls[0].body.texts as string[]).length).toBe(16);
        expect((calls[1].body.texts as string[]).length).toBe(1);
        expect(vectors).toHaveLength(17);
    });

    test("returns nothing for an empty input without calling the engine", async () => {
        const { calls, hostFetch } = localHarness();

        expect(await serviceOf(DEFAULT_SETTINGS, hostFetch).embed([], { role: "document" })).toEqual([]);
        expect(calls).toHaveLength(0);
    });

    test("learns the dimension count from the first embed and reports it afterwards", async () => {
        const { hostFetch } = localHarness({ dim: 5 });
        const settings = normalizeSettings({ profile: "custom", customModel: { repo: "org/m", file: "m.gguf" } });
        const service = serviceOf(settings, hostFetch);

        expect(service.info().dimensions).toBeUndefined();

        await service.embed(["x"], { role: "document" });

        expect(service.info().dimensions).toBe(5);
    });

    test("drops the learned dimension when the model changes", async () => {
        const { hostFetch } = localHarness({ dim: 5 });
        let settings = normalizeSettings({ profile: "custom", customModel: { repo: "org/m", file: "m.gguf" } });
        const service = createEmbeddingsService({ getSettings: () => settings, hostFetch });

        await service.embed(["x"], { role: "document" });
        expect(service.info().dimensions).toBe(5);

        settings = normalizeSettings({ profile: "custom", customModel: { repo: "org/other", file: "o.gguf" } });

        expect(service.info().modelId).toBe("local:org/other/o.gguf");
        expect(service.info().dimensions).toBeUndefined();
    });

    test("reports the outcome of a successful embed", async () => {
        const outcomes: EmbedOutcome[] = [];
        const service = createEmbeddingsService({
            getSettings: () => DEFAULT_SETTINGS,
            hostFetch: localHarness({ dim: 3 }).hostFetch,
            onEmbed: (outcome) => outcomes.push(outcome),
        });

        await service.embed(["x"], { role: "document" });

        expect(outcomes).toEqual([{ ok: true, modelId: service.info().modelId, dimensions: 3 }]);
    });
});

describe("errors", () => {
    test("passes the embedder's EmbeddingError through and reports it", async () => {
        const outcomes: EmbedOutcome[] = [];
        const service = createEmbeddingsService({
            getSettings: () => DEFAULT_SETTINGS,
            hostFetch: async () => {
                throw new Error("plugin server is not approved");
            },
            onEmbed: (outcome) => outcomes.push(outcome),
        });

        const error = (await service.embed(["x"], { role: "document" }).catch((caught: unknown) => caught)) as EmbeddingError;

        expect(error).toBeInstanceOf(EmbeddingError);
        expect(error.name).toBe("EmbeddingError");
        expect(error.code).toBe("not-ready");
        expect(error.hint).toContain("Approvals");
        expect(outcomes).toHaveLength(1);
        expect(outcomes[0].ok).toBe(false);
    });

    test("keeps a server error code and message for a consumer", async () => {
        const { hostFetch } = localHarness({
            respond: () => Response.json({ error: { code: "too-long", message: "text is 9000 chars" } }, { status: 413 }),
        });

        const error = (await serviceOf(DEFAULT_SETTINGS, hostFetch)
            .embed(["x"], { role: "document" })
            .catch((caught: unknown) => caught)) as EmbeddingError;

        expect(error.code).toBe("too-long");
        expect(error.hint).toContain("smaller pieces");
    });

    test("every failure reaches the consumer as an EmbeddingError", async () => {
        const { hostFetch } = localHarness({
            respond: () => {
                throw new TypeError("boom");
            },
        });

        const error = (await serviceOf(DEFAULT_SETTINGS, hostFetch)
            .embed(["x"], { role: "document" })
            .catch((caught: unknown) => caught)) as EmbeddingError;

        // A consumer switches on `code`, so a bare TypeError must never escape.
        expect(error).toBeInstanceOf(EmbeddingError);
        expect(error.name).toBe("EmbeddingError");
        expect(error.code).toBe("not-ready");
        expect(typeof error.hint).toBe("string");
    });
});

describe("API consent", () => {
    function apiSettings(accepted: boolean) {
        return normalizeSettings({
            source: "api",
            apiNoticeAccepted: accepted,
            api: { baseUrl: "https://api.example.test/v1", model: "m" },
        });
    }

    test("refuses to send text before the notice is accepted", async () => {
        let requests = 0;
        const outcomes: EmbedOutcome[] = [];
        const service = createEmbeddingsService({
            getSettings: () => apiSettings(false),
            hostFetch: localHarness().hostFetch,
            fetchImpl: (async () => {
                requests += 1;

                return Response.json({ data: [] });
            }) as unknown as typeof fetch,
            onEmbed: (outcome) => outcomes.push(outcome),
        });

        const error = (await service
            .embed(["a private chat line"], { role: "document" })
            .catch((caught: unknown) => caught)) as EmbeddingError;

        // The whole point: nothing was sent, and the caller gets an actionable code.
        expect(requests).toBe(0);
        expect(error.code).toBe("not-ready");
        expect(error.message).toBe(
            "Confirm in Local Engine settings that your text will be sent to api.example.test.",
        );
        expect(error.hint).toContain("Local Engine settings");
        expect(outcomes[0].ok).toBe(false);
    });

    test("sends text once the notice is accepted", async () => {
        const sent: Array<{ url: string; body: Record<string, unknown> }> = [];
        const service = createEmbeddingsService({
            getSettings: () => apiSettings(true),
            hostFetch: localHarness().hostFetch,
            fetchImpl: (async (url: string, init?: RequestInit) => {
                sent.push({ url: String(url), body: JSON.parse(String(init?.body ?? "{}")) });

                return Response.json({ data: [{ index: 0, embedding: [3, 4] }] });
            }) as unknown as typeof fetch,
        });

        const vectors = await service.embed(["hi"], { role: "document" });

        expect(sent).toHaveLength(1);
        expect(sent[0].url).toBe("https://api.example.test/v1/embeddings");
        expect(vectors[0].length).toBe(2);
    });

    test("the local source ignores the API notice entirely", async () => {
        const settings = normalizeSettings({ source: "local", apiNoticeAccepted: false });
        const { calls, hostFetch } = localHarness();

        const vectors = await serviceOf(settings, hostFetch).embed(["x"], { role: "document" });

        // An install adopted from Semantic Memory must keep working without a new answer.
        expect(calls).toHaveLength(1);
        expect(vectors).toHaveLength(1);
    });
});
