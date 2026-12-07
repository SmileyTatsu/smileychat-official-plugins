# Local Engine

A plugin that turns text into vectors and nothing else.

It runs an embedding model locally (llama.cpp, downloaded on demand) or talks to an
OpenAI-compatible `/embeddings` endpoint, and exposes the result to other plugins through the
app-level capability `embeddings@1`. Semantic Memory is the first consumer: it keeps chunks,
similarity cut-offs, top-K and prompt injection; this plugin only produces vectors.

Splitting it this way means one model download serves every consumer, and a consumer never has to
know whether the vectors came from a 176 MB CPU model or a paid API.

## What it provides

`plugin.json` declares `"provides": ["embeddings@1"]` and `activate()` registers:

```ts
api.services.provide("embeddings", { info, embed }, { status })
```

**`info(): EmbeddingsInfo`**

| field | rule |
| --- | --- |
| `modelId` | `activeModelOf(settings).id` — exactly the string the memory plugin already used as its index key: `local:<repo>/<file>`, `local-file:<basename>`, or `api:<host>/<model>`. **Never change these strings**: every stored index is keyed on them. |
| `label` | Human name: the catalog label, the model file name, or the API model name. |
| `family` | The model's prefix profile (`gemma`, `qwen3`) when it has one; absent for `none`, so a consumer never looks `"none"` up in a calibration table. |
| `dimensions` | The catalog size (768 / 2560), else the length of the last successful vector, remembered per `modelId`. Dropped as soon as the model changes. |
| `maxInputChars` | `8000` for the local source (`MAX_TEXT_CHARS` in `server/main.ts`). Absent for an API: the endpoint sets its own limit and guessing would make consumers split text they need not split. |
| `remote` | `true` for the API source, absent for local. A consumer can then warn before bulk or automatic use, which costs money and shares the user's text; a missing flag reads as "stays on this device". |

**`embed(texts, { role, instruction, signal })`**

- `role: "document"` applies the model's document prefix; `"query"` applies the query prefix with
  `instruction` overriding `settings.qwenTask` for that call only.
- Batches of 16, sequential, so a slow CPU model answers before anything times out.
- Returns unit-length `Float32Array`s in input order.
- Every failure is an `EmbeddingError` with `name: "EmbeddingError"`, a `code` from the host's
  exported `EmbeddingsErrorCode` union and a `hint` a user can act on. The class
  `implements EmbeddingsError` from the typings, so a consumer typing its catch against the host
  contract gets what `embed()` throws. A bare `TypeError` never escapes.

**Consent (API source).** Semantic Memory 0.1.x asked before sending a chat to an embedding API;
that gate moved here with the capability. Until `apiNoticeAccepted` is true:

- status is `unavailable` with `Confirm in Local Engine settings that your text will be sent to <host>.`
  (`<host>` from `api.baseUrl`, the same `hostLabel()` the panel uses);
- `embed()` itself rejects with `EmbeddingError("not-ready", <same sentence>, <same setting>`),
  because a consumer may call it without reading the status. Nothing is sent to the endpoint.

Ticking the box in step 2 of the panel flips both. The local source has no such gate: its notice
covers the downloads, and an install migrated from Semantic Memory has to keep working as it was.

**Status** is recomputed from the settings and the last `/status` answer and republished on every
event that can change it (settings save, install, download, start/stop, test, a failed or
successful embed). The panel also refreshes every 15 s while it is mounted — nothing polls in the
background.

| state | when |
| --- | --- |
| `starting` | no `/status` answer yet, a download is running, or llama-server is coming up |
| `ready` | API source with a base URL **and** `apiNoticeAccepted`; or local source with a build **and** a model installed |
| `unavailable` | everything else, with a message naming the fix (confirm the API notice, approve the server module, install, fix a path, fix a failed start) |

A stopped llama-server counts as `ready`: the next `embed()` cold-starts it. A server that failed
to start does not, because a consumer would only paint an error.

## What came from Semantic Memory

Moved (behaviour preserved, including the measured details recorded in the memory plugin's
`DESIGN.md` §1 — explicit `--pooling`, `-c` from settings, no `<|endoftext|>` suffix for Qwen3):

- `src/server/**` — llama.cpp release resolution, downloads, unzip/untar, installer, llama-server
  lifecycle, `/status /config /start /stop /binary/* /models/* /embed`, plus its tests.
- `src/models.ts` — the catalog (EmbeddingGemma 2 as the light default, Qwen3-Embedding 4B as the
  strong profile) and the prefix formatters.
- `src/embedder.ts` — batching, retries, normalisation, error mapping.
- `src/vectors.ts`, `src/settings.ts` (trimmed), `src/ui-kit.tsx` and `src/styles.css` (pruned).

Removed, because it belongs to the consumer: chunking, similarity thresholds and the
`DEFAULT_THRESHOLDS` table, top-K, retain/depth, the memory template and `{{memories}}`
injection, query-message counts, `enabled` / `autoIndexBacklog`, the index store and indexer, the
orphan sweeper, the prompt injector and message middleware, the trace log, the viewer modal and
every chat-facing surface.

Renamed everywhere user-visible: "Semantic Memory" → "Local Engine" (panel title, hints, log
prefixes, `User-Agent` for downloads, install hints).

## Settings

`userData/plugins/smiley-local-engine/data/settings.json` through `api.settings` (key `settings`):

`source` (`local` | `api`), `profile` (`default` | `strong` | `custom`), `customModel`
`{repo, file, pooling, prefixProfile}`, `device`, `gpuBackend`, `releaseTag`, `binaryPath`,
`modelPath`, `ctx`, `idleMinutes`, `api` `{baseUrl, apiKey, model, prefixProfile}`, `qwenTask`,
`apiNoticeAccepted`, `downloadNoticeAccepted`, `setupComplete`.

No similarity cut-off, chunk size, top-K or injection option exists here on purpose: they are the
consumer's business, and putting them in the engine's settings would tie every consumer to one
policy.

The embedding API key stays in these settings (plain local JSON) rather than
`connections:secrets`: the app only exposes provider secrets to plugins declaring that permission,
and this key is not a chat-provider key. The panel says so next to the field.

`serverConfigOf()` sends only the subset `POST /config` accepts, always including both path
fields (an explicit `""` is how the panel clears one).

## Migration from Semantic Memory 0.1.x

Two independent halves, both one-shot and both safe to retry.

**Settings.** On the first activation only (a `firstRunChecked` flag in `api.storage`), when this
plugin has no stored settings, it reads
`GET /api/plugins/smiley-embeddings-memory/storage/settings` (the app answers with the stored JSON,
404 when that plugin is absent), takes `value.legacyEngine` if present and the top level otherwise,
normalizes it and saves it. 404s, network errors and files without engine fields are "nothing to
import". The panel then shows "Imported your setup from Semantic Memory" once. Stored settings are
never overwritten, and `apiNoticeAccepted` comes across as it was: a user who already agreed to a
remote endpoint keeps a `ready` provider, while an API setup without the notice stays
`unavailable` until the box is ticked in the panel.

**Files.** `activate()` calls `adoptLegacyInstall(host.dataDir)`, which moves `bin/` and `models/`
from `<dataDir>/../../smiley-embeddings-memory/data` into this plugin's data folder with
`rename` — instant on one volume, no multi-GB copy. The sibling folder, its `config.json` and its
`settings.json` stay put, so the memory plugin keeps working. A `rename` that fails (EPERM/EBUSY
because the old `llama-server` still holds the binary on Windows, or EXDEV across volumes) is
rolled back so the old install stays complete, and the result surfaces as
`status.legacyInstall = { found, adopted, error? }`. The panel then offers **Use the files from
Semantic Memory**, which calls `POST /adopt` to try again. An existing install here is never
overwritten.

## Development

```bash
bun run typecheck
bun test
bun run build      # dist/index.js + dist/server.js
bun run pack       # release/smiley-local-engine-<version>.zip
```

`pack.ts` refuses to build an artifact whose `main` or `serverMain` is missing or outside `dist/`,
and server-side code must bundle everything it uses (the module cannot resolve npm packages at
runtime; `fflate` is bundled by the build).

App typings in `types/smileychat-plugin-api.d.ts` come from SmileyChat `1b720fa`; refresh them with
`bun run update-types`. The service uses the typings' `EmbeddingsService`, `EmbeddingsInfo`,
`EmbeddingsError` and `EmbeddingsErrorCode` rather than hand-written copies, so a contract change
shows up as a type error here.
