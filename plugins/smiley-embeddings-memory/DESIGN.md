# Smiley Embeddings Memory — design

Status: **approved** (decisions of the review are folded in below: `smiley-` folder prefix, the Gemma profile is named `default`, CPU/GPU is a user choice).
Plugin id: `smiley-embeddings-memory`. Folder: `plugins/smiley-embeddings-memory/` (the other four plugins drop the prefix in their folder name; this one keeps it by request).

## 0.2.0: split from the engine

0.1.x bundled the whole local embedding engine next to the feature that actually
belongs to this plugin (indexing chat messages, injecting the relevant old
fragments). 0.2.0 keeps only the feature and consumes the engine through the
app's plugin capability `embeddings@1`.

What moved, and to where:

| Thing | 0.1.x | 0.2.0 |
|---|---|---|
| llama.cpp installer, model downloader, `llama-server` lifecycle | `src/server/**`, `serverMain` in the manifest, `host-client.ts`, `fflate` | gone from this plugin; the provider owns it (Smiley Local Engine is the official one) |
| Model catalog, sizes, prefix/instruction formatting | `models.ts`, `settings.customModel.prefixProfile`, `api.prefixProfile` | the provider decides; memory sends `role: "document"` / `"query"` and the provider applies the model's own prefix |
| OpenAI-compatible `/embeddings` client | `embedder.ts` (direct browser fetch) | the provider; an API provider is another plugin |
| Setup wizard (source, profile, device, download, start) | `settings-panel.tsx` | gone; the panel shows provider state and a "Test embeddings" button |
| Engine settings (`source`, `profile`, `device`, `gpuBackend`, `releaseTag`, `binaryPath`, `modelPath`, `ctx`, `idleMinutes`, `api.*`, notices, `setupComplete`) | live settings | removed from live settings, preserved once as `legacyEngine` |

What stays here: chunking, the per-chat index and its storage, reconcile, retrieval
and the similarity cut-off, prompt injection, the viewer modal, the trace log.

The dependency is a hard capability requirement, not an npm package:
`"requires": ["embeddings@1"]` in `plugin.json`. The app refuses to enable the
plugin until a provider for `embeddings@1` is enabled, and the plugin's own
`Embedder` is a thin wrapper over `api.services.use("embeddings")`.

`legacyEngine` is how an update keeps the user's setup: on the first
`normalizeSettings` after the update, the old engine keys are copied verbatim
into `settings.legacyEngine`, and the engine plugin imports them by reading this
plugin's stored `settings` key. Memory never reads that object and never uses it
for anything else; a second normalize passes it through unchanged.

Indexes keep working across the update: the index is keyed by the model id, and
the id 0.1.x wrote for a local model (`local:<repo>/<file>`) is the same string
the provider reports as `EmbeddingsInfo.modelId`, so nothing is rekeyed.

The 0.1.x cost guard comes back, keyed on the provider instead of a setting:
`EmbeddingsInfo.remote` (SmileyChat `1b720fa`) is true when the text leaves the
device, and automatic runs then stop at 20 messages. Section 2.4 has the rule and
the one place where it deliberately differs from 0.1.x.

`minAppVersion` is now `0.0.7` (the first build with `api.services`), and the
plugin version is `0.2.0`.

## History: the 0.1.x dependency on the SmileyChat server-module runtime

Nothing in this section applies to 0.2.0; it is kept because the measurements and
the reasoning behind them are still the record of how the engine behaves. That
engine now lives in the provider plugin.

This plugin needs `serverMain`, `api.host` and `host.spawn`, which first ship in SmileyChat **0.0.6** (merged into SmileyChat `main` as `5f7be1c`, version bump `f0f5e10`; the typings in `types/` are identical to what `bun run update-types` fetches from `main`). Consequences:

- `minAppVersion` is `0.0.6`: builds older than that report the plugin as incompatible and the Store disables Install.
- `release.yml` packs every plugin in `plugins/` on any `v*` tag, so each tag attaches this ZIP too.
- The end-to-end checks ran against the branch before it was merged, on a copy whose `package.json` version was raised to 0.0.6.

## 1. What was measured (Windows 11, RTX 5060 Ti 16 GB, llama.cpp `b12686`)

All numbers come from real runs; scratch files live in `%LOCALAPPDATA%\hermes\cache\scratch\{embeddings-spike,index-bench}`.

| Model file | Download | dim / pooling | VRAM (log breakdown) | Start to `/health` | emb/s GPU b32 | emb/s CPU b8 | Retrieval (4 paraphrase queries) |
|---|---|---|---|---|---|---|---|
| `unsloth/embeddinggemma-2-GGUF` `UD-Q4_K_XL` | 175,673,856 B | 768 / mean | 133 MiB | 1.6–3.1 s | 203 | **18.4** | 4/4, margin ≥ 0.19 |
| same repo `Q8_0` | 309,855,520 B | 768 / mean | 197 MiB | 1.5–2.8 s | 217 | 11.0 | 4/4 |
| `Qwen/Qwen3-Embedding-4B-GGUF` `Q4_K_M` | 2,496,703,776 B | 2560 / last | 3612 MiB at `-c 8192`; **2742 MiB at `-c 2048`** | 1.7–5.8 s (18.7 s first load) | 57 | not measured | 4/4, margin ≥ 0.27 |
| same repo `Q8_0` | 4,279,660,224 B | 2560 / last | 5312 MiB | 8.9 s (32–36 s on the first two loads of a fresh file) | 61 | not measured | 4/4, no better than Q4 |
| `Qwen3-Embedding-0.6B` `Q8_0` (spike only) | 639,150,592 B | 1024 / last | — | 1.2 s | 261 | 34 | cos 0.66 similar vs 0.16–0.22 unrelated |

Decisions that follow:

- **`default` profile: EmbeddingGemma-2 `UD-Q4_K_XL`** (176 MB, usable on CPU, about 5.5 s to index 100 chunks); it is what the wizard preselects and suits weak machines and phones. **`strong` profile: Qwen3-Embedding-4B `Q4_K_M`** for powerful machines; Q8_0 costs 1.7 GB more and retrieves no better here. Both repos exist (the prompt's doubt about `embeddinggemma-2` was unfounded); both are Apache-2.0.
- **Pooling is passed explicitly**: `--pooling last` (Qwen3), `--pooling mean` (Gemma). L2 normalisation is already done by `llama-server` (`--embd-normalize 2` default; norm measured 1.000000).
- **Prefixes** (verbatim from the model cards / `config_sentence_transformers.json`):
  - Qwen3 query: `Instruct: {task}\nQuery:{text}`; document: none. Task default: `Given a chat message, retrieve relevant past events from the same conversation`.
  - Gemma-2 query: `task: search result | query: {text}`; document: `title: none | text: {text}`.
- **Qwen3 EOS: the plugin must NOT append `<|endoftext|>`.** One recon report said it was required; I tested it: embedding the text equals embedding the pre-tokenised ids plus EOS (cosine 1.0), so the server already appends it, and a literal suffix adds a second one (cosine 0.990 vs the correct vector).
- **`-c` must be set small.** Qwen 4B reserves 1152 MiB of context at `-c 8192` for nothing. Plan: `-c 4096 -b 4096 -ub 4096 -np 1`, to be verified in the server-manager task (the spike only showed that the *sum* of tokens in one request must fit the context, so batch size and `-c` are coupled).
- **GPU info needs verbosity.** At the default log level `llama-server` prints no device or offload lines. With `-lv 4` it prints `  - CUDA0 : NVIDIA GeForce RTX 5060 Ti (...)` and `load_tensors: offloaded 29/29 layers to GPU`. `host.spawn` drains stdout/stderr into `logger.debug` and exposes no stream, so the plugin passes `--log-file <dataDir>/llama-server.log` and parses that (to verify that `--log-file` honours `-lv 4`).
- **Index weight** (random unit vectors, 768/1024/2560 dims, medians of 5):

  | 20,000 chunks | file | stringify | load (parse+decode) | heap | search one query |
  |---|---|---|---|---|---|
  | 768d JSON number arrays | 451 MB | 735 ms | 814 ms | 1.8 GB | 18 ms |
  | 768d base64 float32 | 88 MB | 46 ms | 139 ms | 343 MB | 20 ms |
  | 2560d JSON number arrays | 1485 MB | 6.7 s | 2.3 s | 6.1 GB | 53 ms |
  | 2560d base64 float32 | 263 MB | 133 ms | 301 ms | 1.0 GB | 63 ms |
  | 2560d base64 int8 | 68 MB | 26 ms | 107 ms | 320 MB | 61 ms (top-10 agreement 0.97–0.98) |

  Server facts: no body-size check in `readJsonBody`, but Bun's default `maxRequestBodySize` (128 MiB) silently drops larger PUTs (no 413); every save is a full, pretty-printed rewrite (+42% on number arrays); reads stream the file untouched.

## 2. Architecture (0.2.0)

```
browser only (Preact, dist/index.js)
  settings panel                                     embedder: api.services.use("embeddings")
  header action -> modal (viewer / status / dry run)   -> provider plugin (Smiley Local Engine,
  indexer (background)                                   or any other embeddings@1 provider)
  injector (registerPromptInjector)                    role: "document" | "query" + instruction
  index store (api.storage)
```

There is no server half any more: no `serverMain`, no `dist/server.js`, no
routes, no spawned process, no downloads. The provider plugin owns all of that,
and this plugin only ever sees an `EmbeddingsService`: `info()` for the model
identity and `embed(texts, { role, instruction, signal })` for vectors.

Browser side (`src/`): `chunking.ts`, `models.ts` (similarity cut-offs per model
family), `embedder.ts` (service wrapper), `copy.ts` (the sentences that say where
the text goes), `index-store.ts`, `indexer.ts`, `reconcile.ts`, `retrieval.ts`,
`injection.ts`, `messages.ts`, `settings.ts`, `settings-panel.tsx`, `modal.tsx`,
`ui-kit.tsx`, `trace.ts`, `index.tsx`.

### 2.1 Embedding providers

Memory has no source setting. Whatever provides `embeddings@1` answers:

- **Smiley Local Engine** (official provider): llama.cpp and the model catalog
  moved there, with the installer and downloader described in section 2.2. Chat
  text never leaves the device.
- **An API provider** (any other plugin providing `embeddings@1`): the text is
  sent to the endpoint that provider configures, under its own settings and its
  own consent handling. Memory only knows that the vectors come back, and whether
  the provider reports `info().remote`.

The plugin passes `role: "document"` for stored chunks and `role: "query"` for
search text, plus `settings.qwenTask` as the query `instruction`; the provider
turns those into whatever prefix or instruction the model was trained with. That
is why `models.ts` no longer has a catalog or prefix formatters.

Model identity comes from `EmbeddingsInfo`: `modelId` keys the index, `family`
(`gemma`, `qwen3`) picks the calibrated cut-off, `dimensions` is the expected
vector length, `label` is what the panel shows, and `remote` is whether the text
leaves the device (see 2.4). `EmbeddingsInfo`, `EmbeddingEmbedOptions` and the
`EmbeddingsError` / `EmbeddingsErrorCode` pair are imported from the app typings
(SmileyChat `1b720fa`); the only local addition is the `no-provider` code, which
the capability never raises because a missing provider has no implementation to
call.

### 2.2 Server module (0.1.x, removed in 0.2.0)

Kept for the record of what the engine did, because the numbers below are still
the measured facts about llama.cpp and the two model families. The code, the
routes, the security rules and the downloads now live in the provider plugin.

Routes (all under `/api/plugins/smiley-embeddings-memory/host`, already protected by auth, CSRF, same-origin):

| Route | Purpose |
|---|---|
| `GET /status` | process state (`stopped/downloading/starting/ready/error`), pid, port, backend, device requested and used, layers offloaded/total, model, last used, last error; binary (tag, asset, bytes, path); models with disk bytes; running downloads with progress |
| `POST /config` | persists `{ binaryPath?, modelPath?, ctx, idleMinutes, device: "auto"|"gpu"|"cpu", gpuBackend: "auto"|"cuda"|"vulkan" }` to `dataDir/config.json` |
| `POST /binary/install`, `POST /binary/cancel`, `DELETE /binary` | llama.cpp download, unzip, delete |
| `POST /models/download`, `POST /models/cancel`, `DELETE /models/:id` | model files |
| `POST /embed` | `{ texts: string[] }` → `{ vectors: number[][] }` (starts the process if needed) |
| `POST /stop` | stop now |

Security rules: the module only ever executes (a) the `llama-server` it extracted under `dataDir/bin/<tag>/`, or (b) the manual path the user saved in config, which must be an existing file whose basename starts with `llama-server`. **Arguments are fixed in code** (`--embedding --pooling <profile> --host 127.0.0.1 --port <free> -ngl <n> -c <n> --no-webui --log-file … -lv 4`); no request field reaches a command line. Bound to `127.0.0.1` only. Downloads are restricted to hosts `api.github.com`, `github.com`, `*.githubusercontent.com`, `huggingface.co`, `*.hf.co`, redirects re-checked hop by hop; HF repo/file for custom models are regex-validated.

Binary selection (`releases.ts`, pure, unit-tested with fixture asset lists):

- Release: default pinned to the tested tag `b12686`; advanced setting accepts `latest` (newest `b####` from `GET /repos/ggml-org/llama.cpp/releases?per_page=30`; **`/releases/latest` is useless**, it returns a `v1.0.0` tag with no binaries).
- Compute device is a user setting, `auto` (default) / `gpu` / `cpu`, independent of the profile. `cpu` selects the `cpu` build (24 MB) and launches with `-ngl 0`; `gpu` selects the best GPU build for the platform and `-ngl 99` and fails with an actionable error if none can start (no silent CPU fallback); `auto` picks GPU when a GPU build starts and otherwise CPU. Binaries are kept per backend (`dataDir/bin/<tag>/<asset>/`), so switching device downloads the other build once and never deletes the first. A manual binary path is used as given and only `-ngl` changes. Status always shows the device actually used.
- Windows x64: NVIDIA (`nvidia-smi` reports CUDA ≥ 13) → `cuda-13.5` + `cudart-llama-bin-win-cuda-13.5` (216 + 407 MB); CUDA 12 → `cuda-12.4`; otherwise or by preference → `vulkan` (37 MB); no GPU → `cpu`. Linux: `ubuntu-cuda-12.8/13.5`, `ubuntu-vulkan-x64`, `ubuntu-x64`, `ubuntu-arm64`. macOS: `macos-arm64` (Metal) / `macos-x64`. Android: `android-arm64` exists; manual path remains the supported route on Termux.
- After install, a start probe. Under `auto`, if the GPU backend fails to start the module falls back CUDA → Vulkan → CPU and says so in status; under `gpu`, it reports the failure and stops.
- Download size is checked against the GitHub asset `size`; sha256 against the asset `digest` when present. Models: `.part` file with `Range` resume (verified: HF answers 206 and a resumed file hashes identically), size check, and sha256 against the `lfs.oid` from the HF tree API.
- ZIP extraction uses a bundled pure-JS unzip (`fflate`) with zip-slip checks; no dependency on `unzip`/`tar` being installed.
- Idle stop: a timer reset by every `/embed`; default 10 min; `0` = keep running. Cold start budget: the first load of a fresh multi-GB file took 32–36 s here (antivirus scan), so the start timeout is 120 s with a visible "starting" state. `activate()` does no I/O beyond reading config (15 s limit); `dispose()` stops the process and cancels downloads (5 s limit). Spawned via `host.spawn`, so the app kills it on disable, update, uninstall and exit. Short probes (`nvidia-smi`) use `Bun.spawn` with a 5 s timeout, since `host.spawn` exposes no output.

### 2.3 Index (per chat, never global)

Storage keys (one namespace per chat): `index-<chatId>` (manifest) and `index-<chatId>-<n>` (shards of ≤ 2000 chunks). **This deviates from "one key per chat" on purpose**: with 2560-d vectors a single key passes the 128 MiB PUT cap at about 2.4k chunks if stored as number arrays, and still means a 263 MB rewrite per saved message at 20k chunks when stored as base64. Sharding keeps appends to ~27 MB (2560d) / 9 MB (768d) and ~17 ms.

```ts
Manifest { version: 1, chatId, model: { id, dim }, shards: number[], counts: number[],
           messages: { [messageId]: { hash: string, chunks: number } }, updatedAt }
Shard    { chunks: { id, messageId, ord, text, vec /* base64 float32 */ }[] }
registry key `index-registry`: { chatIds: string[] }   // lets us sweep orphans without reading every key
```

- Vectors are base64 float32 (5.1–5.7× smaller than JSON arrays, 16× faster to stringify). int8 is a documented `shortcut:` upgrade for ≥ 2560-d beyond ~20k chunks.
- `model.id` + `dim` are written at creation, where `id` is the provider's `EmbeddingsInfo.modelId`. A 0.1.x manifest also carries `source` and `prefixProfile`; both are read and ignored, because the id it wrote for a local model is the id the provider reports now, so an update does not invalidate anything. If the active model differs, retrieval is skipped with `no match: index built with <A>, active <B>`, status says "model mismatch", and the UI offers **Re-index** (wipes then rebuilds). Vectors from different models are never mixed or compared.
- Whole index of the active chat is held decoded in memory (20k × 768d ≈ 343 MB peak while loading, ≈ 61 MB retained); other chats are not cached. `shortcut: whole-chat index in memory, >50k chunks needs ANN or on-disk search`.

### 2.4 Keeping the index coherent without hooks

The app has no chat-deleted, chat-forked or chat-switched events (only `registerMessageUpdateMiddleware` for edit/swipe/update, which does not fire for new or deleted messages). So correctness does not depend on events. A single `reconcile(chat)` compares `chat.messages` (active swipe text, `<msg>` tags stripped, image markers removed) with the manifest by `messageId` + content hash:

- in chat, not in index → embed; hash differs (edit, swipe) → drop its chunks, re-embed; in index, not in chat (deleted, regenerated) → drop.
- It runs on chat switch (`api.state.subscribe` on `activeChat.id`), debounced after message changes, after the message-update middleware fires, and at the start of every retrieval (cheap: hash compare only). Messages still streaming are skipped until complete.
- **Fork** = new chat id = empty index, built by reconcile; nothing is shared or copied. **Delete chat**: the index can't be deleted at that moment, so on activation (and when opening the viewer) the registry is swept against `api.actions.listChats()` and orphaned indexes are removed. Between deletion and the next sweep the orphan is inert (keyed by a chat id that never reappears). Documented, not prevented.
- Backlog of an existing chat is indexed automatically when "Index new messages automatically" is on; with it off, an index that already exists is still kept up to date, and a chat that was never indexed waits for **Index this chat**.
- **Remote providers are capped.** When `info().remote` is true the text is sent away and may be billed, so an automatic run only happens if the plan embeds at most **20** messages (the 0.1.x `API_AUTO_LIMIT`, moved from `settings.source` to the capability's own flag). A bigger backlog is left in `stale` and the status says why: "N messages waiting to be indexed; automatic indexing stops at 20 messages with a remote embeddings provider, so use Index this chat". Manual runs are never limited, and a local provider is never deferred. The rest is the 0.1.x rule for every provider: an already-indexed chat keeps up with new messages, and an unindexed one waits for the automatic switch. (0.1.x let the remote path ignore the switch; now the switch is respected for the first backlog, and the 20-message cap still applies on top.)

### 2.5 Retrieval and injection

On each prompt build (`registerPromptInjector`, awaited, wrapped so it **never throws** — an uncaught injector aborts the whole prompt build — and bounded by a timeout, default 8 s, returning `[]` with `no match: timeout`):

1. Take the last `N` messages (default 1) from `context.messages` and embed each as a query (one batched request); a chunk's score is its max over the queries. The default is 1 because, on three test chats, a second query message (the previous character reply) inherited high scores against repetitive history and made unrelated turns inject memories (4 of 6 with N=2 versus 0 of 6 with N=1); raise it for chats whose context lives in the previous reply.
2. Exclude chunks whose message is among the last `R` messages (default 5), count the exclusions.
3. Keep chunks with cosine ≥ threshold (auto by model family: 0.76 for `gemma`, 0.59 for `qwen3`, 0.3 when the family is unknown so an uncalibrated provider still works; an explicit number always wins), top-K (default 3), merge adjacent chunks of the same message, order chronologically.
4. Render the editable template (default: "Relevant memories of past events in this conversation (they already happened; do not repeat them as new):\n{{memories}}"), cap at the plugin's own token limit (default 600, `api.model.estimateTokens`; lowest-score memories dropped first), also bounded by `getContextBudget`.
5. Return `{ source: "plugin", role: "system", anchor: "at-depth", depth: 2, priority: 10, tokenBudgetBehavior: "counted" }` (priority below the summarizer's 20 so these are trimmed first). Because at-depth `n` lands before the n-th message from the end, only the tail changes and the cached prefix is untouched.

Logs (`api.logger` + an in-memory ring buffer of 200 events shown in the viewer): `match: 3 memories (scores 0.71, 0.58, 0.44) -> 212 tokens`, `no match: <reason>` with reasons `disabled`, `no embeddings provider`, `empty index`, `model mismatch`, `all below threshold (best 0.21)`, `all inside recent window`, `timeout`, `embedding error: <actionable text>`; indexing lines with chunks and ms; one `[provider]` line per provider state or model change (never one per message).

Query embeddings are cached by text hash (last 32) so swipes and regenerations do not re-embed.

### 2.6 UI

- **Settings panel** (0.2.0): **Status** (memory switch; provider state chip with the provider id; model label, dimensions and family; a **Text** row that says whether chat text is sent to the endpoint configured in Local Engine or stays on this device; chunks and pending count; a warning box with the fix when no provider is ready), **Build the index** (Index this chat / Re-index / Purge / Cancel with progress), **Embeddings** (Test embeddings reports dimension and latency through the provider), **Retrieval** (threshold with the auto value shown for the current family, top-K, query messages, keep-recent, timeout, query instruction, chunk size and overlap, auto-index switch whose help states the 20-message cap for a remote provider), **Injection** (depth, token cap, template), **Privacy** (the note switches on `remote`: local text never leaves the device, remote text goes to the endpoint configured in Local Engine). No wizard, no download UI, no engine controls. The sentences live in `copy.ts` so they can be tested without a renderer; nothing anywhere claims memory chooses the source.
- **Degrade quietly**: when the provider is missing, starting or unavailable, the indexer's runs end before reading the index and the status is `paused`; retrieval answers `no-provider` before building a query; the panel and the modal disable the index buttons instead of failing. Nothing throws per chat message. When the provider reports ready, the plugin's `onChange` subscription calls `schedule()` and the paused work resumes on its own.
- **Header action → modal** with: last injection (memories, score, source message and position), status, **dry run** (the current composer draft if the snapshot exposes it, otherwise a prefilled text box — to verify), and the log tail. Layout works at 360 px (single column, 44 px touch targets); verified with measurements and screenshots, not assumed.
- No secret is stored by this plugin any more: keys and endpoints belong to the provider. 0.1.x kept an API key in `api.settings`; it now travels to the engine plugin through `legacyEngine`.

### 2.7 Manifest

```json
{ "id": "smiley-embeddings-memory", "version": "0.2.0", "main": "dist/index.js",
  "minAppVersion": "0.0.7", "apiVersion": 1, "category": "memory-lore", "enabled": false,
  "requires": ["embeddings@1"],
  "permissions": ["state:read","actions","chat:prompt-inject","chat:message-update","ui:settings","ui:header","ui:modals","ui:styles","storage"] }
```

`actions` is needed for `listChats()`. The description states, in plain words, that the plugin needs an embeddings provider, indexes messages and injects the relevant old fragments, downloads nothing itself, and that where the text goes depends on the provider (local provider: never leaves the device; API provider: sent to the endpoint configured there).

Packaging: `build` is `bun build ./src/index.tsx --outdir ./dist --external preact` (one bundle; the CSS is imported with `with { type: "text" }`), `pack.ts` zips `plugin.json` + `dist/` and no longer knows about `serverMain`. No runtime dependency: `fflate` is gone with the unzip path.

## 3. Tests (`bun test`)

Chunking (paragraph → line → space, size, overlap, unicode); cosine and top-K with threshold; recent-window exclusion; reconcile (edit, swipe, delete, fork, new message, streaming skipped); base64 float32 round trip and shard split/append; model mismatch; the service-backed embedder (role and instruction per call, `info()` → model identity including `remote`, family → threshold, provider errors mapped to memory's codes including `no-provider`, model changes, a provider that appears later, vector shape checks); the cost guard (a remote provider defers an automatic run over 20 messages and still runs one at or under the cap, the status explains the deferral, a local provider is never deferred, a manual run always proceeds; both deferral tests fail if the guard is removed); the provider copy (remote says the endpoint in Local Engine, local says the device, no sentence claims memory picks the source); the `legacyEngine` round trip; degrade-quietly (paused indexer resumes, retrieval answers `no-provider` without embedding); injection template and token cap; injector never throws and respects timeout.

204 tests in 12 files at 0.2.0; `bun run typecheck`, `bun test`, `bun run build` and `bun run pack` all pass.

## 4. Open risks

1. `minAppVersion` is `0.0.7` because `api.services` ships with it; a 0.0.6 app reports the plugin as incompatible (correctly — without the capability it cannot embed at all).
2. `-c`/`-b`/`-np` batching and `--log-file` + `-lv 4` are verified only indirectly; the engine plugin's server-manager task measures them first.
3. Only Windows + NVIDIA was run. Linux, macOS, Android/Termux selection is unit-tested against asset names, never executed. Termux: manual path is the supported route.
4. The CUDA path is a 620 MB download; Vulkan (37 MB) is selectable and measured at 192 vs 261 emb/s on the small model.
5. The injector is awaited on every generation: a slow remote embedding endpoint delays sends up to the timeout.
6. The "recent window" is a message count; if the app trims history below `R` messages, the gap between them and the first retrievable memory is not covered.
7. Orphan indexes after chat deletion persist until the next sweep.
8. A 2560-d index of 20k chunks is 263 MB on disk; fine under the 128 MiB-per-key cap only because of sharding.
9. `EmbeddingsInfo.remote` is optional, and memory reads an absent flag as "stays on this device". A provider that sends text away without setting it gets the unlimited local policy: the contract's default is trusted rather than second-guessed, so provider authors have to set it honestly.
10. The provider's engine is not sandboxed and is not this plugin's decision any more: `server:process` plus owner approval is the engine plugin's consent gate, not a boundary.
