# CLAUDE.md

Guidance for working in this repository.

## What this is

**MLXUI** is a native macOS SwiftUI app for Apple Silicon that does two things:

1. **Browse, compare, install and run local MLX models** — a bundled catalog sourced from
   HuggingFace, filtered/sorted by hardware fit (RAM, chip bandwidth), installed by downloading
   files directly from HF, and run locally via MLX (LLM chat, ASR, TTS, VLM, OCR, embeddings,
   diffusion, segmentation, video, upscale).
2. **Run those models as workflows** — **CAT Flow**, reached at *Automate → AI Workflows*. A
   `.cat` file is a numbered list of `Asset → Transform → Asset` rows that a runtime executes top
   to bottom. `MLXUI/FlowKit/` is a Swift port of the `catflow-mlx` Python runtime.

The second half arrived through the CAT Flow merge (`RSI/DelegateMergeBacklog.md`, phases R1…R16)
and is now the larger surface. A change to model support is usually *also* a change to what flows
can run — see "CAT Flow" below.

- Platform: **macOS only**, deployment target **15.0** (raised from 14.0 for the MCP Swift SDK), set in `Config/Shared.xcconfig`.
- Open `MLXUI.xcodeproj` for app development. The repository root also contains the local
  `MLXUIKit` package used by both apps and the sample host. Close `MLXUI.xcodeproj`
  before opening `Samples/HostSample/HostSample.xcodeproj` in Xcode, and close the
  sample before switching back. Keeping both projects open can make the second
  build fail with `Missing package product 'MLXUIKit'`.
- Declare new resource folders in the `resources` list in `Package.swift`. Use
  `RuntimeResources` to look up packaged files, and keep their basenames unique.
  The package forbids `Bundle.main` except for the documented host-version read in
  `ConversationExportPanel`.
- Put code that only Pro may contain in `MLXUIDirect/`.
- **Two editions** (`Design/dual-distribution.md`):

  | Target | Product | Distribution | Sandbox | Flag |
  |---|---|---|---|---|
  | `MLXUI` | "AI Browser" | Mac App Store | **yes** — app-sandbox, network.client, **network.server** (Local Server, loopback only), user-selected read-write, keychain-access-groups | — |
  | `MLXUI-Direct` | "AI Browser Pro" | Developer ID + notarized | **no** — Hardened Runtime only | `DIRECT_BUILD` |

  The Pro shell links `MLXUIKitDirect` and installs its capabilities at launch. The App Store
  shell and embedded hosts link `MLXUIKit`. `FlowKit/CapabilityGate.swift` checks the installed
  Direct capabilities at run time.
- Build settings live in `Config/{Shared,AppStore,Direct}.xcconfig`, wired as each target's
  `baseConfigurationReference`. **A target-level setting in Xcode's editor overrides the
  xcconfig** — check there first when a setting doesn't take.
- **No analytics. The app itself sends nothing, ever** — no telemetry, no phone-home, no
  developer-operated server. It has none.
- **What can leave the machine, and only when a flow or the user asks for it** (revised
  2026-09-12, after the off-machine stream — the old one-line "no data collection" claim is no
  longer accurate on its own):

  | Leaves | Carrying | Under whose account | Since |
  |---|---|---|---|
  | HuggingFace | the model id being fetched; the user's HF token if set | the user's | v1 |
  | `Web Fetch` · `HTTP Get` · `Fetch Feed` · `Download File` | the URL the row names | none | CFM-R12-9 |
  | `Web Search` → Tavily or Brave | the query text | **the user's own API key** | WS |
  | a remote model row → Anthropic / OpenAI / DeepSeek / Together / Groq / OpenRouter / Cohere | **the row's prompt — i.e. the user's document content** | **the user's own API key** | RM |
  | a LAN endpoint (`egress: "lan"`) | the row's prompt | none; the user's own machine | RM |
| Fara1.5's Browse window (`Modules/Fara/FaraBrowser.swift`) → the sites the person lists, and the hosts those pages load from | what any browser sends, and what the model types there; Bing gets a search only if the person adds it | none; a non-persistent web view with no shared sign-ins | FA15-2 |

  Apple Foundation Models runs **on-device** — nothing leaves. Keys live in the macOS Keychain,
  are never written into a `.cat` file, and are never logged. A flow binding any provider must
  declare `offdevice` on line one or fail check with **E120**, whichever the egress.
  **Before any App Store submission with remote enabled, read
  `RSI/RM-6-privacy-disclosure.md`** — the nutrition-label decision lives there.

  The **Local Server** (opt-in, loopback only) *receives* requests from this Mac and replies to the
  caller; it adds no outbound traffic and never serves a remote-provider model.

### Mission

The app supports a **growing list of MLX models**, and a model isn't "done" until it can be
installed and actually run. That now means two things, both required:

- **A Run UI** matched to the modality (chat, ASR, TTS, image Q&A, OCR, embeddings, diffusion, …),
  built from the module template in `Design/aisdk-aiui-architecture.md`.
- **Reachability from AI Workflows** — a `CatalogBridge` row, a curated manifest under
  `Resources/CatFlow/models/`, and a task the executor genuinely serves. This is step **AM-W** of
  `RSI/prompts/add-model.md` (the `/add-mlxui` intake), and it is the step most often forgotten:
  a model can install and run from Browse while every `.cat` row naming it refuses.

When an architecture has no MLX runner, it's flagged in `Core/ModelSupport.swift` and queued for an
iterative port rather than left silently broken.

## The RSI process — read this before starting work

Work is driven from `RSI/`, one reviewable cycle at a time. Not ad hoc.

> **No `RSI/` folder?** It's private and not on GitHub (nor are `Design/` and `scripts/`). Outside contributors
> follow [`docs/contributing/add-a-model.md`](docs/contributing/add-a-model.md) and the GitHub issue for their task;
> `/add-mlxui` picks that guide automatically when `RSI/` is absent.

| File | Role |
|---|---|
| `RSI/policies.md` | **Read first, every cycle.** Current autonomy level (**L2** — one task per cycle, scorecard-first review; promoted from L1 on 2026-09-04, journal `2026-172`) and the standing guardrails. |
| `RSI/backlog.md` | The owner's backlog. `/add-mlxui` appends `AM-*` intake groups here. |
| `RSI/DelegateMergeBacklog.md` | The CAT Flow merge phases (R1…R16), delegated for external implementation. |
| `RSI/DelegateServeBacklog.md` | The Local Server stream (S1…S6): task contracts, implementer rules (rule 14: the hide switch; rule 15: never `git stash`), owner rulings, status table. |
| `RSI/DelegateServeReadme.md` | Measured facts, traps, gates, smoke rows SV-0…SV-10 and the Connect-sheet copy table for the Local Server. |
| `RSI/journal/` | One entry per task — what was done, what the gates said, what was found. |
| `RSI/evals/smoke-checklist.md` | Human-run smoke rows. A model or flow isn't verified until one passes. |
| `RSI/prompts/add-model.md` | The add-a-model intake (`/add-mlxui`), Steps A–D. |
| `Design/RSI.md` | The autonomy ladder (§3) and guardrails (§9) that `policies.md` instantiates. |

The guardrails that bite most often:

- **MLX-first.** New model runtimes execute the MLX build via `mlx-swift` / `mlx-swift-lm` /
  `mlx-audio-swift`, loading the files `InstallManager` already downloaded (the "A2 pattern").
  Catalog entries for runnable models should be `source: mlx`, `mlx-community/...` repos. No new
  CoreML runtimes. A module must never download weights behind the app's back.
- **No adding or upgrading Swift Package dependencies** without explicit approval — recorded in
  `policies.md` with a date. `mlx-swift` has shipped breaking API changes in *patch* releases, so
  a package that hard-pins a different version is a real conflict, not a formality. Precedent:
  `Vendor/PaddleOCRVL` (vendored with pins bumped rather than added as a remote dep).
- **No Combine.** SwiftUI + async/await.
- One revertable git commit per task; hard gates are hard stops; keep changes in scope.
- **Never edit a golden or fixture to make a change pass** — that's a `SPEC_QUESTIONS.md` entry.

`RSI/DelegateMergeBacklog.md` also carries a standing rule worth knowing: **an owner ruling is
only an owner ruling when the owner's own words are quoted with a date.** Anything else is
"implementer's call, pending owner confirmation" — proceed under that label, don't attribute the
decision to someone else.

## Design docs

The specs live in `Design/`:

- `Design/pipedesign7.md` — **current source of truth.** Successor to v6; reconciles the spec with
  the actual code and follows the code where they disagree.
- `Design/pipedesign6.md` — the previous consolidation. Still the best layer/file map, data-coverage
  table, formulas and storage layout.
- `Design/pipedesign5.md` — origin of the v5 JSON schema (4-bit-only variants, `modelType`, the
  1.5× RAM overhead, per-chip speed scaling).
- `Design/aisdk-aiui-architecture.md` — **the per-model module template**: engine + `PipelineStage`
  + `ModelSDK`/`claim` + Run UI. Every new model port follows it.
- `Design/dual-distribution.md` — the two editions and their divergence hazards.
- `Design/CatFlowDesign/`, `CATFlow_AIWorkflows/`, `AI_Workflows_as_a_list/`, `CATFlowGuideUI/` —
  the flow surface.

When the docs and the code disagree, **the code wins** — see "Doc drift" below.

## Architecture

Layered, with a single `@Observable` `AppState` as the hub.

```
Views ─── ContentView · Sidebar · Home · Browse · Detail · Run · Flows · Pipeline
          · Search · Settings · Components
State ─── AppState (@Observable) · InstallManager
Core ──── ModelRegistry · ModelStore · Pipeline/PipelineStage · StageFactory · RunnerKind
          · ModelSupport · Media/Asset/Kind/Shape · Chat · Agent · HFTokenizerLoader
Modules ─ one per model family (see below)
FlowKit ─ the CAT Flow runtime: parser, validator, interpreter, executors, cache, bridge, tools
Services ─ ModelRunner (MLX chat + agent sessions) · KeychainHelper (in InstallManager.swift)
Normalization ─ DataNormalizer (license / architecture / task-tag display strings)
Resources ─ browser.json · Gallery/ (bundled .cat flows) · Workspaces/ (bundled multi-flow workspaces) · CatFlow/{frames,models}
Vendor ─── PaddleOCRVL (internal target in the root Swift package)
```

**Modules** (`MLXUI/Modules/`) — Chat, VLM, OCR, DotsOCR, DeepSeekOCR, PaddleOCR, Whisper,
MLXWhisper, Voxtral, MLXAudioTTS, Kokoro, Embedding, Flux, Flux2Klein, StableDiffusion, MusicGen, AceStep,
SegmentAnything, WanVideo, SeedVR2, Tools, Demo. Each registers itself in `App/ModelModules.swift`;
`ModelRegistry.bestModule(for:)` is what resolves a `ModelEntry` to a runner.

### Key files (`MLXUI/`)

| File | Role |
|---|---|
| `App/MLXUIRootView.swift` | Shared app scene and embeddable root view. The entry point is `MLXUIApp/MLXUIApp.swift`. |
| `App/ModelModules.swift` | Registers every `ModelModule` at launch. A port isn't wired until it's here. |
| `State/AppState.swift` | Hub. Catalog, filters, sort, comparison, install/run wiring, filter persistence, gallery flows, `claimableModelIDs`. Defines `SidebarItem`, `SortOrder`, `InstalledModels`. |
| `State/InstallManager.swift` | HF download engine. File resolution via `/api/models/{id}` siblings, sequential download w/ progress delegate, sharded-model detection, verify, atomic move, `installed.json` registry, Keychain token. |
| `Services/ModelRunner.swift` | Runs models locally: real `MLXLLM`/`MLXLMCommon` inference, streaming chat, agent sessions with tool-call approval (`PendingApproval`). |
| `Core/ModelRegistry.swift` | Module registry + `bestModule(for:)` — the resolution every run path goes through. |
| `Core/ModelStore.swift` | The **one** place `Application Support/AI Browser/…` paths are built. Never rebuild them by hand. |
| `Core/RunnerKind.swift` | `modelType` → `RunnerKind`, plus the known catalog mislabels. **The only place dispatch decisions are made.** |
| `Core/StageFactory.swift` | `StageConfig` (the per-run settings a stage receives) + install/RAM gating before any engine loads. |
| `Core/ModelSupport.swift` | Architectures with no MLX runner yet, keyed on id fragments. Remove an entry when it's ported. |
| `Models/ModelEntry.swift` | Core model struct + `ModelType`, `ModelSource`, `ModelVariant`, `ModelBenchmarks`; `scaledSpeed(bandwidthGBps:)`, `bestVariant`, `qualityScore`. |
| `Models/BrowserData.swift` · `DomainNode.swift` · `SidebarSection.swift` | Catalog root Codable, recursive domain tree (models at leaves), section → domainIds. |
| `Models/SystemInfo.swift` | `detect()` reads `hw.model` via sysctl → chip name → bandwidth table; RAM/disk. |
| `Normalization/DataNormalizer.swift` | Pure display-string mappers for license/architecture/task tags. |
| `Resources/browser.json` | The bundled catalog (**v6.0-mvp, 59 entries**). |

## CAT Flow (`MLXUI/FlowKit/`)

The Python runtime in the sibling **`catflow-mlx`** repo is the **parity reference**. Its path is
`scripts/sync-catflow-fixtures.sh`'s `SRC` (override with `CATFLOW_MLX_DIR`).

- `Fixtures/CatFlow/` holds the Python's conformance corpus, goldens, traces and registry, synced
  by that script, with a `manifest.json` recording the source commit SHA and a per-file sha256.
  `CatFlowFixtureSyncTests` fails on a **stale corpus** *and* on a **hand-edited fixture**.
- **Four tables decide whether a flow row can run.** When a row refuses — or worse, when it
  shouldn't be offered — check all four, in this order:
  1. `TaskCatalog` — does the task exist? What is its `refName` / `refKind` / shape?
  2. `TaskModels.servedRefNamePrefixes` — does `RealExecutor` genuinely have a path for it? This is
     an **opt-in allow-list**: a newly ported task must be added, and a model existing for the
     task's `RunnerKind` is *not* enough.
  3. `TaskModels.taskKinds` + the derived pool — is there a runnable model of that kind, per the
     live catalog, `claimableModelIDs` and `ModelSupport`?
  4. `CatalogBridge.entries` — does the display name the `.cat` **writes** resolve to an installable
     `browser.json` entry? Equivalence (`.same` / `.requantized` / `.sameFamily` / `.substitute`)
     is explicit and reviewable; the last two surface *what actually loads* on the row. Never guess
     a substitution that isn't in the table.
- The **settings authority** is the curated manifest in `Resources/CatFlow/models/`, ported
  verbatim from `catflow-mlx/models/curated/`. **Never edit one to grant a model a task or a
  setting** — that is inventing catalog semantics; file it as a spec question instead (see below).
- **`SPEC_QUESTIONS.md` lives in the `catflow-mlx` repo, not this one.** It is the shared question
  log for both runtimes, and Swift code cross-references its numbers (`SPEC-Q207`…`Q210` in
  `SegmentAnythingStage`, `SPEC-Q55` in `TaskCatalog`, `SPEC-Q71`/`Q117` in `Shape`). Add entries
  there and mark the code `// SPEC-Q<n>`. Don't start a second one here.
- Bundled gallery flows live in `Resources/Gallery/` with `_metadata.json`;
  `AppState.hiddenFlowNumbers` hides individual ones by number.
- **Bundled workspaces** (R17) — a multi-flow directory the app ships — live in
  `Resources/Workspaces/` (files flat, `<id>--` prefixed) and are enumerated by
  `FlowKit/BundledWorkspaces.swift`, which `prepare`s them into `workspaces/<id>/` on first
  use. Two ship: `uses_example` (`AskYourDocs.cat` calls `RagQuery.cat` via `uses:` —
  `UsesResolver` builds the graph the interpreter runs; `canRun` recognises the call) and
  `ask_your_docs` (`Ingest.cat` builds `library.index` from its own `docs/`, `DocChat.cat`
  queries it — the RAG loop, with no prebuilt index). All reachable only through a `FlowScope`
  whose `locationID` is a workspace id (CFM-R17-1). `FlowKit/WorkspaceKnowledge.swift` derives
  the builder/querier pairing that `WorkspaceListView`'s knowledge-base card renders.

## Local Server (`MLXUI/Services/Server/`)

An opt-in, loopback-only OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/models`,
`/health`) so other apps on the same Mac can use the user's local MLX models and Apple Foundation
Models. Built on FlyingFox; six releases — **S1 (0.20), S2 + the prompt cache (0.21) and S3 (Claude Code via
`/v1/messages`, Codex via `/v1/responses`) shipped**; next S4 MCP + served flows, S5 embeddings/audio, S6 LAN. Design and rulings:
`RSI/plan-local-server-2026-09.md` (§0 rulings, §4 security); task contracts:
`RSI/DelegateServeBacklog.md`; measured facts and traps: `RSI/DelegateServeReadme.md`.

- **The hide switch.** `AppState.hideLocalServer` hides every Local Server capability. **Every
  Local Server surface asks `LocalServerGate.isAvailable`, never the flag** (Serve toggle, Connect
  sheet, Settings → Local Server tab, auto-start, stay-running). Persisted serve settings survive
  the flag.
- Binds `127.0.0.1` (required) and `[::1]` (best-effort), port 1212. A request guard rejects any
  non-loopback `Host`, any `Origin`, `OPTIONS`, and bodies over 8 MB, before routing.
  Remote-provider models are never served. **Request and response content is never logged** — the
  in-memory request log (last 200) is metadata only.
- Backends: `MLXChatBackend` (loads weights through `ModelContainerPool`, decodes **raw token ids**
  — TCP-1) and `AFMBackend` (only sees the untagged seam in `FlowKit/AppleFoundationExecutor.swift`;
  history is folded into the prompt, because a constructed `Transcript` is ignored by the model).
  One generation per model, global cap 1, depth 4, `503` + `Retry-After: 2` beyond it. A model
  larger than the shared `MemoryBudget` is refused with `503 model_too_large`.
- A model's directory is `ModelStore.directory(forModelID:)` for a **slug** (`mlx-community--X`);
  from an HF id use `directory(forHFModelID:)` — the unslugged id builds a path that doesn't exist.
- The app stays running (no window) while serving; otherwise closing the last window quits, as before.
- **Tool calls (S2).** `/v1/chat/completions` returns `tool_calls`; **tool calls are returned to
  the client app, MLXUI never runs them.** Formats defer to mlx-swift-lm (`ToolCallFormatTable`);
  calls are framed from the raw text by `ServeToolCallScanner`, and every request goes through
  `ServeMessageAssembly`. Thinking is **off unless the request asks** (R30) and comes back as
  `reasoning_content`. A prompt past the model's window is a `400 context_length_exceeded`
  before the head (`ServePromptCounter`); a template refusal is a `400 template_error`.
  `/v1/models` carries `context_length`. There is **no agent-readiness UI** (owner ruling R51,
  2026-10-10: "just Serve it"); Connect snippets follow the model's tool support, not a rating.
  A new dialect reuses all of this rather than forking it.
- **Dialects (S3).** `/v1/chat/completions`, `/v1/messages` (+ `/count_tokens`) and `/v1/responses` all decode into
  `ServeRequest` and run through `ServePipeline` (prepare → collect/stream); each dialect owns only its wire format, error
  shape and stream encoder. Responses keeps a RAM-only `previous_response_id` store (`ResponseStore`, 64 / 64 MB / 30 min).
  Hosted and `namespace` tools are dropped and flagged; mid-conversation `system` entries in `/v1/messages` stay in place.
- **No request may kill or freeze the app (S3-5).** Before prefill, `ServeMemoryAdmission` estimates need (weights +
  tokens × KV bytes × `overheadFactor` 1.75) and refuses with `400 context_too_large_for_memory` or clamps the reply; the
  backend reserves that need, evicting other resident models first. MLX's buffer cache is capped at 1 GiB per server
  generation. The reply limit is `min(requested, window − prompt, 32768)`. Tool schemas are scrubbed of JSON nulls
  (swift-jinja throws on `NSNull`, readme T16).
- **Serve just serves (R51/R56).** No per-model ratings or badges anywhere; the Connect sheet shows every client's setup
  block for every model, with plain facts only (the usable context on this Mac, whether the model can call tools).
- **Workflows over MCP (S4).** `/mcp` on the same port, after the same request guard. `MCPEndpoint.swift` is the only file that
  imports `MCP`; it serves session clients (Codex) and stateless ones (Claude Code). `FlowKit/FlowCallable.swift` decides
  what can be served (text in, text out, no network, no online model, no code, no person) and says why not.
  `WorkflowRunner` runs a temporary copy with the caller's text in place of the first input file, with its own cache; the
  person's folder is never written. Runs wait in the chat request queue, stop when the client leaves, and are logged as
  `workflow` only. `AppWorkflowHost` is the bridge to `AppState`.
- **Prompt cache (PC-A).** `Services/PromptCache/` keeps KV snapshots at prompt checkpoints so a
  request sharing a prefix prefills only the tail. **The conversation stays in RAM, never on
  disk** (token ids are the prompt). The opening instructions and tool list may be saved by `PromptCacheDiskStore`:
  opt-in, off by default, 4 GB limit, never under 5 GB free (owner, 2026-12-24), and only for the types in
  `PromptCacheDiskAllowlist`. Weights always win memory over snapshots. Gated by `PromptCache.isEnabled`
  (`AppState.disablePromptCache` kill switch + `LocalServerGate`); only `model_type`s in
  `PromptCacheAllowlist` with a passing real-model equivalence test use it. Reused tokens are
  reported as `usage.prompt_tokens_details.cached_tokens`. Backlog:
  `RSI/DelegatePromptCacheBacklog.md`.

## How the data flows

1. `AppState.loadBrowserData()` decodes `browser.json` (in the app bundle) into `BrowserData`.
   Decoding errors are surfaced with precise key paths.
2. The sidebar shows only sections with `modelCount > 0` (`visibleSections`). The catalog ships
   five: `chat-text`, `vision-ocr`, `images-videos`, `audio`, `infrastructure`.
3. `filteredModels` applies section + source + capability filters, then sorts by `SortOrder`
   (default `.mostDownloaded`). `groupedModels` regroups by leaf domain and sorts each section.
4. RAM "fit": models with `ramGB > filterRAMLimitGB` are **dimmed, not removed**. The slider's max
   scales to the machine's RAM.

### Catalog generation

The catalog is generated **in this repo**, by `scripts/`:

- `regenerate_catalog.py` — rebuilds `browser.json`.
- `enrich_descriptions.py` — fills human-facing fields from the HF API.
- `validate_browser_json.py` — schema/consistency gate. Run it after any catalog edit.

`catalog-audit/` keeps the crawl record — earlier catalog revisions, `keepers.csv`,
`quarantine.{csv,json}`, `crawl-skipped.json` — i.e. *why* an entry is or isn't in the catalog.
You normally edit Swift here, not the catalog; when you do edit it, decode must stay green.

## Install & storage

Files land under `Application Support/AI Browser/`, and **where that is depends on the edition**.
`ModelStore.shared` resolves `.applicationSupportDirectory`, so the sandbox decides:

| Edition | Base directory |
|---|---|
| App Store `MLXUI` (sandboxed) | `~/Library/Containers/net.connectcode.mlxui/Data/Library/Application Support/AI Browser/` |
| Direct `MLXUI-Direct` (un-sandboxed) | `~/Library/Application Support/AI Browser/` |

The two are separate stores: a model installed in one edition is not visible to the other. A shell
(or a Claude Code session) cannot read the container — macOS answers "Operation not permitted" —
so to look at an App Store install, have the owner copy it out (`cp -Rc` is a free clone on APFS).
`ModelStore` has no container-adoption behaviour today: its header comment and
`Design/dual-distribution.md` describe the Direct edition adopting the App Store container instead
of re-downloading, but the code only offers the seam — `init(baseDirectory:)` — and only tests use it.

**Owner-run real-load tests point at the Direct path.** Several suites read
`~/Library/Application Support/AI Browser/models/…` directly (e.g. `ServeGrammarMeasurementTests`,
`RealSizesMeasureTests`, the Clef suites), and the opt-in ones take a `TEST_RUNNER_MLXUI_TEST_*_DIR`
environment variable naming a checkpoint folder (e.g. `…_STRUCT_DIR`, `…_PARAKEET_DIR`). A model
installed only through the App Store app is not at those paths; copy it out and point the variable
at the copy. Built **only** via `Core/ModelStore.swift`:

```
installed.json            registry (version + per-model metadata)
models/{model-id}/        config.json, *.safetensors, tokenizer.json, .installed marker
downloads/{model-id}/     temp; deleted on completion or cancel
flows/{flow-id}/          user flows, their .blobs/ and run state — exactly one .cat per folder
workspaces/{workspace-id}/  R17: multi-flow workspaces — sibling .cat files + shared docs/ + index/
agent-index/              the agent's local index
WhisperKit/               legacy CoreML ASR assets (superseded by the MLX path)
```

- `model-id` is the HF id with `/` → `--` (e.g. `mlx-community--Qwen3-4B-4bit`).
- The `.installed` marker is the atomic "install succeeded" signal; the registry is reconciled
  against it on launch (stale entries dropped).
- Gated models: 401/403 → `InstallError.needsAuth`. HF token in the Keychain (service
  `com.ai-browser`, account `huggingface-token`), sent as `Bearer`.
- **Keychain and network-client behavior changes need the owner's approval** (`policies.md`).

## Formulas (see pipedesign6 §10)

- **RAM**: `paramCountB × bitsPerWeight/8 × 1.5` (4-bit ≈ 4.5 bits). This is an **LLM-weights
  heuristic**. It does not describe a diffusion model whose transformer is quantized at load, or one
  that ships a separate text encoder — those entries need measured numbers with their provenance in
  the entry's notes.
- **Speed**: stored `speedTokensPerSec` is an M2 Max baseline; displayed as
  `base × (detectedBandwidth / 400)` via `ModelEntry.scaledSpeed(bandwidthGBps:)`. Tilde prefix =
  estimated. Meaningless for diffusion — leave it null rather than invent one.
- **Quality**: few models have benchmarks; `qualityScore` is `nil` otherwise and renders "—".
  Quality sort puts null-benchmark models last.

## Dependencies

Remote Swift Packages (Xcode-managed):

| Package | Pin | Notes |
|---|---|---|
| `ml-explore/mlx-swift` | 0.33.1 | breaking API changes have shipped in patch releases |
| `ml-explore/mlx-swift-lm` | 3.33.0 | provides `MLX`, `MLXLLM`, `MLXVLM`, `MLXEmbedders` |
| `Misfits-Rebels-Outcasts/mlx-audio-swift` | `0.2.2` (exact) | Fork of `Neywa-Labs/mlx-audio-swift` (formerly `Blaizzy/mlx-audio-swift`). The tag is the same commit as upstream v0.2.2 (`ea001a1`); the fork carries no patches of its own. An update needs the full mlx-audio smoke list and the owner's approval. |
| `argmaxinc/WhisperKit` | 1.0.0 | CoreML ASR, **superseded** by the MLX path; still linked |
| `swhitty/FlyingFox` | 0.26.2 | HTTP server for the Local Server (MIT, no external deps; approved 2026-09-27, see `RSI/policies.md`). Wired into both app targets. |
| `modelcontextprotocol/swift-sdk` | 1.0.0 (exact) | MCP server for the Local Server's `/mcp` (Apache-2.0/MIT; approved 2026-12-24, see `RSI/policies.md`). Brings Yams, swift-nio, swift-log, swift-system and swift-atomics. Its `HTTPRequest`/`HTTPResponse` collide with FlyingFox's, so no file imports both. |

**`Vendor/PaddleOCRVL`** is a vendored MIT target in the root package. It uses
Swift 5 defaults and the root's exact `swift-transformers` 1.4.0 pin. The upstream
package hard-pins conflicting versions (`RSI/journal/2026-42`).

Transitive pins that matter when something conflicts: `swift-jinja` 3.4.0,
`swift-huggingface` 1.0.2, `EventSource` 1.6.1, `swift-asn1` 1.8.1,
`swift-collections` 1.7.8, `swift-crypto` 4.5.2, `swift-numerics`, and `swift-syntax`.

**Adding or upgrading any of these requires explicit owner approval**, recorded in `policies.md`.
MLX requires Apple Silicon to run models.

## Versions and hosts

- Hosts pin an MLXUIKit version and update it deliberately after running their
  own tests. The runtime has no dependency on its hosts.
- Plain semver tags identify the package (`0.1.0`). App tags use
  `app-<version>` (`app-0.35`). Maintainers tag the package from the commit
  shipped on the Mac App Store. Between app releases, cut a patch only for a host
  fix and preserve host-visible behavior.
- Before 1.0, a minor release can break host integrations. Start each release
  note in `RUNTIME_CHANGES.md` with that rule and record the supported `.cat`
  header version, toolchain requirements, and tested pins.
- Run the host fixtures in `Fixtures/Hosts/` before every runtime tag. Publish
  only fixtures the host is willing to share. Business logic and personas belong
  in the host repository.
- For future mlx-audio-swift updates, sync the fork from upstream, tag the
  chosen commit `<next>-mlxui.<n>`, bump the manifest's exact version, then run
  the offline audio workflow and every audio model's smoke test.

## Build & validate

Driven from inside Xcode. Prefer the `xcode-tools` MCP server:

- `BuildProject` — full build (slow but authoritative). Build **both** targets when a change could
  diverge by edition (anything touching capabilities, entitlements, or the agent tools).
- `XcodeRefreshCodeIssuesInFile` — fast per-file diagnostics; use after edits.
- `RunCodeSnippet` — quick experiments in a file's context.
- `XcodeWrite` — use this for new files that must land in the bundle (e.g. a curated manifest under
  `Resources/CatFlow/models/`), so Xcode syncs them into the target.

Tests: **`MLXUITests/`, ~109 files**, using the **Testing** framework (`import Testing`,
`@testable import MLXUIKit`). Most are CAT Flow parity and golden tests. No XCUIAutomation UI tests
yet. `scripts/sync-catflow-fixtures.sh` refreshes the parity corpus.

## Doc drift — code is ahead of / diverges from the docs

Trust the code over `pipedesign5/6.md` on these:

- **The model runner is real and has grown.** `ModelRunner.swift` does actual MLX LLM generation
  with a streaming chat UI *and* agent sessions with tool-call approval — not the v1.1 "stub", and
  not the old hardcoded "Introduce yourself" prompt.
- **`SimpleTokenizer` is gone** (`journal/2026-37`). Tokenization is `Core/HFTokenizerLoader.swift`
  via swift-transformers; the hand-rolled stub produced garbage tokens and broke VLM vision
  placeholders.
- **Filter persistence is implemented** via `UserDefaults` (`saveFilters` / `loadFilters`).
- **`DataNormalizer` runs lazily at display time** inside `ModelDetailView` /
  `ComparisonTableView`, *not* once at load in `loadBrowserData()`.
- `ModelEntry.scaledSpeed` takes `bandwidthGBps: Double`, not a `SystemInfo`.
- **The catalog is ~59 entries, not 435**, and it is generated in-repo by `scripts/`, not by a
  sibling `brainstorm/` directory.

Known inconsistencies in the tree itself — fix or rule on them, don't propagate them:

- **`MLXUITests` carries a target-level `MACOSX_DEPLOYMENT_TARGET = 26.4`** while both app targets
  take **15.0** from `Config/Shared.xcconfig`. A test target with a higher floor than the app can
  compile against APIs the shipping binary cannot use.
- **`AppState.hiddenFlowNumbers` is `[67, 68]`** (owner ruling, Boo, 2026-11-01, which supersedes the 2026-08-25
  hide-60–69 ruling, `CFM-R12-FIX-13`; 62 left the set with MC3, 2026-11-08, and 61 when FLUX.2 Klein learned to edit
  photos, 2026-12-23): the set holds the 6x flows the live gate still refuses (67/68, the latent and checkpoint
  pipelines). Gallery 61's "Z-Image Turbo (4-bit)" row runs on FLUX.2 Klein through the `.substitute` bridge row, and 62's
  "Depth Pro" row on Depth Anything V2 Small. `GalleryHiddenFlowsTests` pins the set to "the bundled 6x flows refused at
  the live gate", so a newly runnable flow is a deliberate change. **But `AppState.hideAdvanceGallery = true` still hides
  every non-basic bundled flow**, so in the app today AI Workflows shows only the 25 Basic flows (shelf numbers 1–25,
  gallery 63–65, 70–76 and 78–94 by `_metadata.json` number) and none of 60/61/62/66/69 is visible (owner, 2026-11-01:
  keep it as is; out of MP7's scope). `hiddenFlowNumbers` takes effect when the Advance Gallery returns.
- **Photo editing** (`Edit Image`, `Instruct Edit`) runs only on FLUX.2 Klein 4B. The photo is run input, not part of
  `StageConfig`: it travels in the task-local `Flux2KleinEditPhoto.current`, set around `stage.run` as `AlignTranscript` is.
- **Flow 17 (Story From a Photo) holds two resident copies of Gemma 4 E4B at once** (`VLMEngine`'s `ModelContainerPool.vlm` and `ModelContainerPool.shared`, separate pools keyed by directory): ~4 GiB extra, so it needs ~12.5 GiB peak (smoke limit 13 GiB). Follow-up item in `RSI/backlog.md`.
- **WhisperKit is still linked** although the MLX-first guardrail superseded it (A2).
- **Qwen3-ASR, the forced aligner and GLM-OCR abort under Xcode with Metal API Validation on** (an MLX bug, fixed in mlx
  0.32.4; GLM-OCR stops in `GlmOcr.getRopeIndex` → `Gather::eval_gpu` with `setBytes … bytes argument cannot be nil`,
  seen 2026-12-08 in the PA smoke run); turn validation off in the scheme (Run → Diagnostics) to debug them, or launch
  the built app outside Xcode. The shared `HostSample` scheme disables Metal API Validation
  for its Run action. The fix in the newer MLX version is untested here. The upgrade
  is its own stream (owner ruling 46, Boo, 2026-11-28: "The mlx-swift 0.33 / mlx-swift-lm upgrade is not approved
  now.").
- **`StageConfig` now carries `seed` / `width` / `height` / `steps`** (CFM-R16-1) and `quantize`
  (MP7-W: `Int?`, `nil` = not set, set only for a FLUX.2 Klein flow row, which resolves it to the
  manifest default 8 at `makeStage`; every other stage ignores it). Diffusion rows' settings are no
  longer dropped, but a stage that cannot honour one must refuse by name (as `FluxSDK`,
  `Flux2KleinSDK` and `RealExecutor.stageConfig` do), never ignore it. `StageConfig` carries **no
  transcript** (owner ruling 17, Boo, 2026-11-27, superseding ruling 5): the `Align` transcript is
  run input, not part of the engine-cache key. It travels in the task-local `AlignTranscript.current`
  (`Modules/ForcedAligner/AlignTranscript.swift`), set with `withValue` around `stage.run` by
  `RealExecutor.runAlign` and `AlignRunModel.start` and read by `ForcedAlignerStage.run`, which
  refuses with `AlignTranscript.Missing` when it is unset; a new `Task {}` or `Task.detached` between
  the two would lose or detach it.

## Conventions (from the project style guide)

- PascalCase types, camelCase members; 4-space indent.
- `@State private var` for view state; `let` for constants; **no force-unwraps**.
- SwiftUI + async/await; **do not** introduce Combine.
- `nonisolated` + `Sendable` for FlowKit types — the runtime crosses actors and is unit-tested off
  the main actor. `SWIFT_DEFAULT_ACTOR_ISOLATION = MainActor` is set project-wide, so opting out is
  explicit.
- Keep changes scoped to the request; don't refactor unrelated code.
- New SwiftUI / Apple APIs may post-date training data — use `DocumentationSearch` (especially for
  Liquid Glass, FoundationModels, latest SwiftUI).
- If the spec is ambiguous, **don't decide it silently**: write it in `catflow-mlx`'s
  `SPEC_QUESTIONS.md` with a recommended answer and a failing-test sketch, mark the code
  `// SPEC-Q<n>`, take the most conservative reading, and continue.
