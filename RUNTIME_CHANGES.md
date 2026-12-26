# MLXUIKit runtime changes

## 0.2.0 (unreleased)

Before 1.0, a minor release may break host integrations. This one needs changes in some hosts: see "Breaking changes"
and "Host requirements".

- **Added** — A local C++ target `SpatialKit` vendors the MIT mesh-export code of
  `appautomaton/mlx-spatial` (`native/spatialkit/`, commit `35b3768`) for TRELLIS.2. It adds no
  remote package, product or pin, links only the C++ standard library and the system Foundation and Metal
  frameworks (the texture bake), and sets the package's C++ standard to C++20. Its licence and provenance are in `Vendor/SpatialKit/`.
- **Added** — `HostOutput.mesh(Data)`: a binary glTF (`.glb`) with embedded textures, from TRELLIS.2. A host
  that switches over `HostOutput` exhaustively needs a new case.
- **Added** — Chronos-2 time-series forecasting and the `Forecast` row (table in, table out). A `.cat` file that uses
  the row needs this version or later; the accepted header version is unchanged.
- **Added** — NuExtract3, and `run(_:input:template:instructions:)` on `MLXUIRuntime`: pass a page image or text and a JSON
  template, and get the filled-in JSON as `HostOutput.text`. The `Extract Structured` row also accepts a page image when its
  model is NuExtract3; a `.cat` file that uses either needs this version or later.
- **Added** — Four more models for existing rows, none of them a default: Real-ESRGAN General (`Upscale`), Granite Docling V2
  500M (`OCR`), Qwen3-VL Reranker 2B (`Rerank`) and Decider Flash (`Classify`, `Gate`, `Score`). Prompt Injection Guard
  answers `Gate` rows only. A `.cat` file that names one of them needs this version or later.
- **Added** — OmniVoice on the `Speak` row, last in the menu and never the default. `voice="female, low pitch"` describes the
  voice and `seed=` repeats it. Its weights are CC BY-NC 4.0 (non-commercial): the row says so, and Home chat doesn't use it.
- **Added** — MOSS Transcribe on the `Transcribe` row, last in the menu and never the default. It writes one line per turn, such as
  `[00:12] Speaker 1: Good morning.`, for recordings of up to 30 minutes. It takes no settings of its own, and Home chat doesn't use it.
- **Added** — Cohere Transcribe 2 Nano on the `Transcribe` row, last in the menu and never the default. It writes plain text in the language
  it hears, one of 14. A `.cat` file that names it needs this version or later.
- **Added** — The `Isolate Vocals` row (audio in, audio out) with HTDemucs v4 Vocals: a song of up to 30 minutes in, only the singing
  out, in stereo. `Save Audio` still writes one channel. A `.cat` file that uses the row needs this version or later.
- **Added** — The `Remove Background` row (image in, image out) with BiRefNet: a PNG of the subject on a see-through background. A `.cat`
  file that uses the row needs this version or later.
- **Added** — The `Remove Silence` row (audio in, audio out) with Silero VAD v6: the recording without its silent parts. A `.cat` file
  that uses the row needs this version or later.
- **Added** — The `Vectorize Image` row (image in, file out) with Unlimited-SVG: the picture redrawn as an SVG file, for `Save File`. A
  `.cat` file that uses the row needs this version or later.
- **Added** — The `Erase Object` row (photo and black and white mask in, photo out) with LaMa Object Eraser: the white part is filled from
  its surroundings. A `.cat` file that uses the row needs this version or later.
- **Added** — The `Colorize Image` row (image in, image out) with DDColor: the same photo with guessed colors. A `.cat` file that uses
  the row needs this version or later.
- **Added** — The `Denoise Photo` row (image in, image out) with SCUNet: the same photo without its camera noise. A `.cat` file that uses
  the row needs this version or later.
- **Added** — The `Detect Objects` row (image in, table out) with Florence-2 Base: one line for each thing in the photo, with its name
  and the left, top, right and bottom of its box in pixels. A `.cat` file that uses the row needs this version or later.
- **Added** — The `Flatten Page` row (image in, image out) with UVDoc: a photo of a curved page comes out flat, for `OCR`. A `.cat` file
  that uses the row needs this version or later.
- **Added** — A Run screen for Fara1.5 4B. No workflow row uses it yet. Fara1.5's browsing window opens the sites the person lists.
- **Changed** — In the workflow editor, a new `Extract Structured` row starts with Ministral 3B instead of
  Ternary-Bonsai-27B, or with NuExtract3 when the row above gives it an image. Existing rows name their model and don't
  change.
- **Changed** — mlx-swift 0.32.3 → 0.33.1, mlx-swift-lm 3.32.3 → 3.33.0, swift-transformers 1.3.3 → 1.4.0 and
  mlx-audio-swift `0.1.6-mlxui.1` → 0.2.2. The lock files follow with swift-huggingface 0.13.0 → 1.0.2,
  swift-jinja 2.5.2 → 3.4.0 and yyjson 0.12.0 → 0.13.0. mlx-audio-swift 0.2.2 adds one transitive package,
  `facebook/zstd` 1.6.0.
- **Added** — The MCP Swift SDK (`modelcontextprotocol/swift-sdk` 1.0.0), for the Local Server's `/mcp` address. It brings
  Yams 6.4.1, swift-log 1.18.0, swift-system 1.9.1, swift-nio 2.106.1 and swift-atomics 1.3.1 into the lock file. No
  existing pin moved.
- **Added** — The Local Server offers text-in, text-out workflows as MCP tools at `/mcp`. Each one is off until the person
  turns on Serve.
- **Changed** — CLM scores move slightly with MLX core 0.32.5; on 24 test questions, the largest shift against the Python
  reference was 0.054.
- **Known issue** — mlx-swift 0.33.1 leaves MLX's debug memory check on, so models can run much slower in Debug builds. Judge speed
  in Release.
- **Breaking changes** — The minimum is now macOS 15 (the MCP Swift SDK needs it); a host that targets macOS 14 must raise
  its own minimum. Building needs Swift 6.3 or later. `HostOutput` gains the `mesh` case (above). A host that
  pins any of these packages itself must allow the new versions. Nothing else in the public runtime API changes.

### Host requirements

- Xcode with Swift 6.3 or later (mlx-swift 0.33 needs swift-tools 6.3) and macOS 15 or later. The first resolve
  downloads about 100 MB of repository history.
- Update your lock file to swift-jinja 3.4.0 or later. swift-transformers still accepts 2.4.2 and later, so an existing
  lock can keep an older version. On 2.5.2, a chat template with comment markers inside quoted text (such as Gemma 4's
  with tools) renders differently from Python.
- The accepted `.cat` header version is 0.8, including the gallery's `mlxflow 0.8` alias.
- An embedding app links `MLXUIKit`. Its entry points include `MLXUIRuntime`,
  `HostTool` and `register(tools:)`, `ChatPanel`, `FlowRunPanel`,
  `MLXUIRootView`, `run(_:input:)`, and `runFlow(at:approvals:)` with
  `FlowReceipt`. `HostTool` supports `requiresApproval`.
- The runtime uses the `Misfits-Rebels-Outcasts/mlx-audio-swift` fork. Adding
  `Neywa-Labs/mlx-audio-swift` (formerly `Blaizzy/mlx-audio-swift`) to the same
  host graph creates a package identity conflict.

### MLXUI's pinned dependencies

These are the app's current lock-file pins.

| Dependency | Version |
| --- | --- |
| `eventsource` | 1.6.1 |
| `flyingfox` | 0.26.2 |
| `mlx-audio-swift` | 0.2.2 (fork, revision `ea001a1`, the same commit as upstream v0.2.2) |
| `mlx-swift` | 0.33.1 |
| `mlx-swift-lm` | 3.33.0 |
| `swift-argument-parser` | 1.8.2 |
| `swift-asn1` | 1.8.1 |
| `swift-atomics` | 1.3.1 |
| `swift-collections` | 1.7.8 |
| `swift-crypto` | 4.5.2 |
| `swift-huggingface` | 1.0.2 |
| `swift-jinja` | 3.4.0 |
| `swift-log` | 1.18.0 |
| `swift-nio` | 2.106.1 |
| `swift-numerics` | 1.1.1 |
| `swift-sdk` (MCP) | 1.0.0 |
| `swift-syntax` | 603.0.2 |
| `swift-system` | 1.9.1 |
| `swift-transformers` | 1.4.0 |
| `whisperkit` | 1.0.0 |
| `yams` | 6.4.1 |
| `yyjson` | 0.13.0 |
| `zstd` | 1.6.0 |

## 0.1.0 / app 0.35 (unreleased)

Before 1.0, a minor release may break host integrations.

- **Added** — Host fixture tests cover registration and workflow execution through
  the public runtime. The AppKit baseline tracks the runtime's macOS-only source.
- **Changed** — The package builds the vendored PaddleOCRVL sources as an internal
  target and pins swift-transformers at 1.3.3. The mlx-audio-swift fork tag
  names the audio revision already used by MLXUI.
- **Changed** — Both Xcode lock files move EventSource 1.4.1 → 1.6.1,
  swift-asn1 1.7.1 → 1.8.1, swift-collections 1.6.0 → 1.7.8,
  swift-crypto 4.5.0 → 4.5.2, swift-huggingface 0.9.0 → 0.13.0, and
  swift-jinja 2.3.6 → 2.5.2. A fresh versioned host matched all 16 shared pins.
- **Fixed** — The chat template sanitizer preserves quoted text such as
  `{#- literal -#}` when Swift Jinja 2.5.2 applies whitespace control to comments.
- **Breaking changes** — None to the public runtime API in this release.

### Host requirements

- Xcode 26 or later, Swift tools 6.2 and macOS 14 or later. The first resolve
  downloads about 100 MB of repository history.
- The accepted `.cat` header version is 0.8, including the gallery's `mlxflow 0.8` alias.
- An embedding app links `MLXUIKit`. Its entry points include `MLXUIRuntime`,
  `HostTool` and `register(tools:)`, `ChatPanel`, `FlowRunPanel`,
  `MLXUIRootView`, `run(_:input:)`, and `runFlow(at:approvals:)` with
  `FlowReceipt`. `HostTool` supports `requiresApproval`.
- The runtime uses the `Misfits-Rebels-Outcasts/mlx-audio-swift` fork. Adding
  `Neywa-Labs/mlx-audio-swift` (formerly `Blaizzy/mlx-audio-swift`) to the same
  host graph creates a package identity conflict.

### MLXUI's pinned dependencies

These are the app's current lock-file pins.

| Dependency | Version |
| --- | --- |
| `eventsource` | 1.6.1 |
| `flyingfox` | 0.26.2 |
| `mlx-audio-swift` | `0.1.6-mlxui.1` (fork, revision `5c4c12b`) |
| `mlx-swift` | 0.32.3 |
| `mlx-swift-lm` | 3.32.3 |
| `swift-argument-parser` | 1.8.2 |
| `swift-asn1` | 1.8.1 |
| `swift-atomics` | 1.3.1 |
| `swift-collections` | 1.7.8 |
| `swift-crypto` | 4.5.2 |
| `swift-huggingface` | 0.13.0 |
| `swift-jinja` | 2.5.2 |
| `swift-nio` | 2.101.2 |
| `swift-numerics` | 1.1.1 |
| `swift-syntax` | 603.0.2 |
| `swift-system` | 1.7.2 |
| `swift-transformers` | 1.3.3 |
| `whisperkit` | 1.0.0 |
| `yyjson` | 0.12.0 |

### Versioned host resolution

On 2026-12-17, a standalone macOS arm64 executable imported `MLXUIKit`
and instantiated `MLXUIRuntime()` from an exact version requirement. The
test tag `0.1.0-lrv3` pointed to `36d117c` in a disposable clone. SwiftPM
resolved the host, and Xcode 27.3 built it with
`-onlyUsePackageVersionsFromResolvedFile` and
`-disableAutomaticPackageResolution`. The host's lock file was unchanged
by the build.

A host resolves its own transitive dependencies. This historical comparison
shows what the scratch host selected at `36d117c` before the six updates above.

| Package | MLXUI app lock | Scratch host lock |
| --- | --- | --- |
| `eventsource` | `1.4.1` | `1.6.1` |
| MLXUIKit (`lrv-clone`) | Absent | `0.1.0-lrv3` |
| `swift-asn1` | `1.7.1` | `1.8.1` |
| `swift-atomics` | `1.3.1` | Absent |
| `swift-collections` | `1.6.0` | `1.7.7` |
| `swift-crypto` | `4.5.0` | `4.5.2` |
| `swift-huggingface` | `0.9.0` | `0.13.0` |
| `swift-jinja` | `2.3.6` | `2.5.2` |
| `swift-nio` | `2.101.2` | Absent |
| `swift-system` | `1.7.2` | Absent |

Both resolved the mlx-audio-swift fork at `0.1.6-mlxui.1`, revision
`5c4c12b699234f55d1816dfdb36f7016086a49bb`. The two locks also spelled
the swift-transformers URL with and without `.git`. Both resolved the
same version and revision.

Before tagging a later release, rerun the LRV-3 scratch-host recipe and
report any drift. Moving the app's pins again requires a new owner ruling.
