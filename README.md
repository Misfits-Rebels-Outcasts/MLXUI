# MLXUI &middot; Local AI Browser

*Run MLX models visually — no terminal, no Python, no command-line flags.*

[![Platform](https://img.shields.io/badge/platform-macOS%2015.0+-blue)](https://developer.apple.com/macos/)
[![Swift](https://img.shields.io/badge/Swift-6.3+-orange)](https://swift.org)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-required-333333)](https://developer.apple.com/macos/)

<a href="https://apps.apple.com/us/app/mlxui-local-llm-ai-browser/id6787626220">
  <img src="https://tools.applemediaservices.com/api/badges/download-on-the-mac-app-store/black/en-us?size=250x83" alt="Download on the Mac App Store" height="60">
</a>

MLXUI is the **SwiftUI user interface layer for MLX models** — a native macOS app built on
[`mlx-swift`](https://github.com/ml-explore/mlx-swift) that lets you browse, install, and
run local AI models on Apple Silicon. It ships a curated catalog of MLX-optimized models
from Hugging Face's [`mlx-community`](https://huggingface.co/mlx-community), downloads
them with one click, and provides a purpose-built Run UI for each model type.

> **The mission:** become the UI layer for every MLX model on Hugging Face — the place
> where anyone on a Mac can discover, download, and try out local AI without ever opening
> a terminal.

---

## What this is

**The ultimate native SwiftUI cockpit for local AI, built exclusively for MLX and Apple Silicon.**

There are thousands of MLX models on Hugging Face. Using them today means finding the
right repo, reading the README, managing Python dependencies, figuring out CLI flags,
and converting formats when things don't match.

MLXUI replaces all of that with a single app. Browse by category (Chat & Text, Vision,
OCR, Speech-to-Text, Text-to-Speech, Embeddings), filter by what fits your hardware,
install with a click, and run each model in a purpose-built interface — chat for LLMs,
a microphone and transcript for ASR, a voice picker for TTS, an image dropwell for OCR.

Under the hood, MLXUI wraps Apple's `mlx-swift` and `mlx-libraries` (MLXLLM, MLXVLM,
MLXWhisper, MLXAudioTTS, etc.) in a modular SwiftUI architecture. Each model type gets
its own isolated module folder — updating Whisper never touches Kokoro, and a
contributor adding image-generation support doesn't need to understand the chat pipeline.

---

## Screenshots

<!-- TODO: add screenshots once you have them -->

| Browse | Model Detail |
|--------|-------------|
| ![Browse](docs/screenshots/MLXUI_Local_AI_Browser.png) | ![Detail](docs/screenshots/MLX_UI.png) | 

---

## 🔀 Run AI Workflows

### What is mlx-workflow?

A readable AI workflow you can run locally — and MLXUI now runs it natively.

```
1. Read Audio   client-call.m4a
2. Transcribe   Whisper Large v3
3. Summarize    Qwen3 8B; "Action items only"
4. Save Text    followups.md
```

*(Note: "Whisper Large v3" and "Qwen3 8B" are AI models.)*

That's an entire AI workflow. You can read it, so you can change it. No developer, no canvas
full of boxes and arrows, no wondering what it did while you weren't looking.

You chain local models together by writing a numbered list, where each row takes one file in
and gives one out. Position is the wiring — by default every row takes whatever the row above
it produced, and you point elsewhere with a number in parens when you need to. Those two rules
give you a full directed acyclic graph written as a plain list you can diff in git or paste
into a chat.

It all runs on your own Mac, so your files stay put and running it costs nothing. Keep using
frontier agents for the thinking and the one-off stuff. When something becomes a weekly habit,
move it here and it becomes a button you press.

MLXUI runs these readable `.cat` workflows through its **Pipeline Runner**, so the models you
install in the catalog are the same models your workflows use — no separate setup.

![AI Workflow](https://www.connectcode.net/neoimages/ai-workflow.png)

<a href="https://www.connectcode.net/mlx-workflow.html">
  <img src="https://img.shields.io/badge/Learn%20more-mlx--workflow-blue?style=for-the-badge" alt="Learn more about mlx-workflow">
</a>

---

## ✨ What's New

<!-- Items marked *(hidden in-app)* are built but switched off behind an in-app flag right
     now — pruning candidates if you don't want to announce them before they're switched on. -->

### TRELLIS.2 — turn a photo into a 3D model

- **TRELLIS.2** turns a photo of one object into a textured 3D mesh, saved as a GLB file that opens in
  Blender, Reality Composer and game engines. It runs natively in Swift/MLX, takes several minutes per
  object and is a 7.1 GB download. A clear photo of a single object works best.
- **In chat:** attach a photo in Home and ask for a 3D model. The result appears in the reply, and you can
  drag to turn it around. **Save as workflow** works here too.
- **In AI Workflows:** the new **Reconstruct Mesh** row takes an image and gives a GLB file.

### Chronos-2 — forecast a column of numbers

- **Chronos-2** (Amazon) reads one column of past values, such as monthly sales, and predicts the next ones,
  each with a low, a middle and a high estimate. It needs no training on your data. It runs natively in
  Swift/MLX and is a 0.48 GB download. A forecast is an estimate, not a promise.
- **Run screen:** open a CSV, pick the column, how far ahead and the band, and get a chart and a table you can
  export as CSV.
- **In AI Workflows:** the new **Forecast** row takes a table and gives the forecast as a table, ready for
  **Chart** or **Table to Text**: `Forecast  Chronos-2; target=sales; time=month; horizon=6`.

### More new models

- **NuExtract3** (NuMind) reads a page image or text into the fields you name and gives them as JSON, from its Run screen.
  In AI Workflows it fills the **Extract Structured** row, and it is the one model there that also reads a page image.
- **TripoSplat** rebuilds the object in a photo as a 3D Gaussian splat and exports a `.splat` file, from its
  Run screen or the **Reconstruct Splat** row.
- **Qwen3.5 0.8B Vision** answers simple questions about one image, in a 0.65 GB download.
- **VoxCPM2 4-bit** is a multilingual text-to-speech model that exports 48 kHz WAV.
- **Inkling 2 Mini** is a 26B mixture-of-experts model at 2-bit, listed once for chat and once for image
  questions (one shared 9.8 GB download). It is for short chats: up to 2,048 prompt tokens and 256 generated.

### Pictures, sound and safety: 15 more models

Each has its own Run screen. The ones marked with a row also work in AI Workflows.

- **Pictures:** **Real-ESRGAN General** makes a small picture up to four times larger and sharper, in a 5 MB download
  (**Upscale** row). **LaMa Object Eraser** removes what you paint over (**Erase Object** row). **BiRefNet** cuts out the subject of a photo
  (**Remove Background** row). **DDColor** puts colors on a black and white photo (**Colorize Image** row); the colors are guesses.
  **SCUNet** takes the noise out of a photo taken in low light (**Denoise Photo** row).
  **Florence-2 Base** lists the things in a photo with a box around each (**Detect Objects** row).
  **UVDoc** flattens a photo of a curved page, so that its text can be read (**Flatten Page** row).
  **Unlimited-SVG** redraws a logo, chart or diagram as an SVG file you can edit
  (**Vectorize Image** row); check its words against the original.
- **Sound:** **HTDemucs v4 Vocals** splits a song into the singing and the music (**Isolate Vocals** row: the singing
  only). **Silero VAD v6** finds where people speak in a long recording (**Remove Silence** row). **MOSS Transcribe** writes
  down who said what, with times (**Transcribe** row). **Cohere Transcribe 2 Nano** turns speech in 14 languages into text
  and times every word, in a 0.6 GB download (**Transcribe** row: the text only). **OmniVoice** speaks 646 languages and can clone or design a voice (**Speak** row; non-commercial
  license).
- **Documents and search:** **Granite Docling V2** turns a page into Markdown (**OCR** row). **Qwen3-VL Reranker 2B**
  ranks text and images by how well they answer a question (**Rerank** row).
- **Decisions:** **Decider Flash** answers a choice, a score or a yes/no question with a percentage for each option
  (**Classify**, **Gate** and **Score** rows). **Prompt Injection Guard** checks text for planted instructions (**Gate**
  row); it is one layer of protection, not a guarantee.
- **Web pages:** **Fara1.5 4B** marks the next step on a screenshot, or browses the sites you list in a window inside the app.

### Updated MLX libraries

- Moved to **mlx-swift 0.33.1**, **mlx-swift-lm 3.33.0**, **swift-transformers 1.4.0** and
  **mlx-audio-swift 0.2.2**. Building from source now needs Swift 6.3 or later; the app needs macOS 15 or later.
  [`RUNTIME_CHANGES.md`](RUNTIME_CHANGES.md) lists every package version.
- Models can run slower in Debug builds with this mlx-swift version. Use the Release configuration to judge speed.

### Redact and Align — two new models, each with a Run screen and a workflow row

- **Redact (OpenAI Privacy Filter).** Paste or open text and get it back with personal data
  replaced by placeholders such as `<PRIVATE_PERSON>`. It finds eight kinds: person, email,
  phone, URL, address, date, account number and secret. The Run screen shows the original and the
  redacted text side by side, with a checkbox per kind, and copy, save and export. In AI Workflows,
  the **Redact** row does the same (text → redacted text); `only=email,phone` limits it to the kinds
  you name. It's a from-scratch Swift/MLX port of `openai/privacy-filter` (Apache-2.0, 2.8 GB
  download), handles inputs up to 128,000 tokens, and is mainly English. Treat it as a redaction
  aid, not an anonymisation or compliance guarantee.
- **Align (Qwen3-ForcedAligner 0.6B).** Give it audio and the transcript you already have, and it
  tells you when each word is said. The Run screen exports CSV, SRT and WebVTT, so it doubles as a
  subtitle maker. In AI Workflows, the **Align** row takes audio and text and gives a table with
  `text, start, end` (seconds). `lang=` picks the language: `en` (default), `de`, `fr`, `es`,
  `it`, `pt`, `ru`, `ja`, `ko`, `zh` or `yue`. Up to about five minutes per clip; runs on
  `mlx-community/Qwen3-ForcedAligner-0.6B-8bit` (1.3 GB download) through mlx-audio-swift.

### AI Workflows — eight new rows for where work arrives and leaves

| Row | What it does |
|---|---|
| **Replace** | Exact find-and-replace: `find=` for literal text or `pattern=` for a regex (or `emails`, `dates`, `urls`), with `with=` |
| **Save File** | Saves a file where `to=` says, inside the flow's folder |
| **Make PDF** | Text, a table or images → a PDF (`page=a4` or `letter`, `title=`) |
| **Read Barcode** | Every barcode or QR code in an image, one per line |
| **Make Barcode** | Text → a QR code or Code 128 PNG (`type=`, `scale=`) |
| **Stage Print** | Queues a PDF or image for printing; nothing prints until you approve it in the outbox |
| **Identify Speakers** | Audio → a table of who spoke when (Sortformer) |
| **Clean Audio** | Removes background noise from speech (DeepFilterNet 3) |

### AI Workflows — "Add a setting…" now works on every row

In the Step tab, **Add a setting…** shows a field for the setting you pick straight away, and offers
exactly the settings that row reads: Replace's `find`/`pattern`/`with`, Redact's `only`, Align's
`lang`, HTTP Get's `url`/`headers`/`timeout`, and so on. A model row offers its model's own
settings, and asks you to choose a model first. An empty `with=""` on Replace (delete the match)
is kept, and Replace's fields keep typographic quotes like „Müller“ as typed. Tests now fail if the
menu and the rows drift apart.

### AI Workflows — two more Basic flows (20 in all)

**Shipping Label** (Template → Make Barcode → Make PDF → Stage Print) and **Redact a Document**
(Read Text → Redact → Save Text).

### Chat is now Home — and chat can use your other models

- **Chat is the front door.** Home opens on the Chat page: a capability grid shows what you can ask
  for, the model menu says which tools each model brings, and the composer invites files. With no
  chat model installed, a plain screen explains what to download and shows a **Your Mac** footer
  (chip, RAM, free disk). Opening or asking in Chat from anywhere lands on Home.
- **Model tools in Chat.** A chat model can call your installed specialist models as tools:
  transcribe audio, OCR or describe an image, speak, translate, generate or upscale an image,
  segment, estimate depth, generate music, and read attached files. Each call shows as a chip with
  inline players and previews, and a tool that needs a model you haven't installed offers to
  install it and then continues the same turn. Tools are offered only when the prompt calls for
  them, and every tool path stays inside the chat's own folder scope.
- **Apple Intelligence in Chat.** Apple's on-device model appears in the model menu and acts as the
  default router where available. Oversized prompts surface as a clear "context exceeded", and
  **Continue** only offers a model whose window fits the unanswered message.
- **Save as workflow.** Turn what a chat just did into an unsaved AI Workflow in the editor, with
  attachments copied in and a banner listing anything left out.
- **Open in Chat / Ask in Chat** from the Run screens carries the conversation across.
- **Chat polish.** A resizable conversations column and Run sheet, a text-size setting, **Delete all
  conversations**, per-answer model names, and a chat reopens on the model it last used.

### AI Workflows — five more Basic flows (18 in all)

The Basic gallery grows from 13 to **18** ready-to-run flows, each with sample inputs:
**Translate a Letter** (TranslateGemma), **Depth Map** (Depth Anything V2), **Ask a Document**
(PDF + question → answer), **Story From a Photo** (describe → draft → Kokoro speech; needs about
12.5 GiB at peak) and **Chart a Spreadsheet** (CSV → bar chart plus a two-sentence summary).

### Catalog

Download sizes and RAM floors were corrected across the catalog (including Qwen3-TTS, Ministral 3B
and SeedVR2), and guard tests now fail if an entry's size or RAM figure drifts out of range, so
"fits your Mac" in Browse stays honest. Long model names truncate, and a Download button with no
model installed shows progress and opens a fresh chat on first install.

### Three new models — translation, sound isolation and depth

- **TranslateGemma 4B** — Google's translation-only Gemma 3 fine-tune, with its own **Translate**
  screen: *From* (Auto-detect or any language) → *To*, a swap button, Copy, and a live token count
  against the model's 2K-token limit (an over-long input is refused before any work starts).
  Evaluated on 55 languages; text only. In AI Workflows it serves the **Translate** row
  (`to=` sets the target, the source is detected). About 4.1 GB RAM, measured.
- **SAM-Audio Base** — Meta's sound isolation model. Give it a recording and a short
  description of what to keep ("speech", "music", "dog barking") and it returns two tracks: that
  sound on its own, and everything else. Unlike DeepFilterNet's noise cleanup, it pulls out *one*
  named sound. Long files are processed in 30-second windows, up to 30 minutes. Its T5-base text
  encoder is installed alongside it, so nothing downloads at run time. About 14.2 GB RAM, measured.
- **Depth Anything V2 Small** — monocular depth estimation on a native Swift/MLX port (DINOv2
  backbone + DPT head): one photo in, a grayscale depth map out (near is bright, far is dark;
  relative depth, not metres). It has its own Run screen and serves the **Estimate Depth** row in
  AI Workflows, where a sample flow's "Depth Pro" row now runs on it as a clearly labelled
  substitute. About 3 GB RAM, measured.

### AI Workflows — five more Basic flows

The Basic gallery grew from 8 to **13** ready-to-run flows, each with sample inputs:
**Read It Aloud** (text → Kokoro speech), **Describe a Photo** (LFM2-VL), **Picture From Words**
(FLUX.2 Klein 4B, with a prompt you can change before it runs), **Invoice to Spreadsheet** (PDF →
structured fields → CSV) and **Sort an Email** (Laya decides "reply today" or "later" and
branches). The **Speak** row now honours `seed=` and `trim_silence=`.

### Steadier memory, and Kokoro works offline

- **MLX's buffer cache is capped at 1 GiB** for flow rows, Run windows, and in-app chat and agent
  turns, and is released when a model is done, so long sessions no longer grow memory that MLX
  was merely holding on to.
- **Kokoro runs fully offline.** Its English pronunciation (G2P) files are now installed with the
  model instead of being fetched on first use. An older install says plainly that a reinstall is
  needed.

### For contributors

A new guide, [`docs/contributing/add-a-model.md`](docs/contributing/add-a-model.md), walks through
adding a model end to end — catalog entry, module, Run UI and AI Workflows wiring — and includes
a prompt you can hand to an AI coding agent.

### Earlier: new models since the last release

- **FLUX.2 Klein 4B** — text-to-image on a native MLX port (Qwen3 text encoder → DiT → VAE, one
  stage resident at a time to keep memory low). It is now the default *Generate Image* model, the
  Run UI only offers sizes that fit your RAM, and it runs from AI Workflows (it also stands in for
  the Z-Image Turbo row in the sample gallery).
- **RIFE 4.25** — video frame interpolation, 2× or 4×, with a Scale control, preview and save.
  Clips up to **30 minutes** with a time estimate, scene-cut handling (the earlier frame is repeated
  at a hard cut), and the Mac is kept awake during a run.
- **LFM2.5-Audio 1.5B** — voice chat, speech-to-text and text-to-speech in one model, with
  microphone input. Reachable from AI Workflows as **Transcribe** and **Speak** rows.
- **DeepFilterNet 3** — audio cleanup (noise suppression) with its own Run UI; long files are
  processed in chunks.
- **Sortformer 4spk v2.1** — speaker diarization: who spoke when, up to four speakers, with
  speaker labels.
- **Parakeet TDT 0.6B v3** and **Qwen3-ASR 1.7B** — two more speech-to-text engines, in Browse and
  in AI Workflows.
- **Gemma 4 E4B Vision** is back, now that `mlx-swift-lm` 3.32.3 handles its KV-shared layers.

### Local Server — structured output and a Swift snippet

`response_format` (chat completions) and `text.format` (Responses) now accept a JSON schema and
return output that conforms to it, via grammar-constrained decoding. Requests the schema can't
express get a clear `400`. `/v1/models` and the Connect sheet state plainly whether a model
supports it, and the Connect sheet gained a Swift (Foundation Models) block.

### Under the hood

- Moved to **mlx-swift 0.32.3** / **mlx-swift-lm 3.32.3**, with thread-safety fixes for MLX audio
  and long-running engines so heavy work stays off the main actor.
- Measured RAM figures replace estimates for Parakeet, Qwen3-ASR, DeepFilterNet, Sortformer,
  LFM2.5-Audio and RIFE, so the "fits your Mac" dimming in Browse is honest.
- Sample-gallery flows the runtime can't yet run (Edit Image, Depth Pro, the latent/checkpoint
  pipelines) are hidden rather than offered and refused; refusals now name the offending row.

### Chat workspace — give a chat a folder, files and a side panel

Chats can now work on real files. Each conversation gets its own granted folder, a **+** menu to
attach files (drag-and-drop works too), and a right sidebar with **Context** (what the model
was told) and **Session** (what it did). Attachments are read inline within a budget, and images
go through OCR when the model can't see them. **Files in this chat** lists everything touched,
with previews, a **diff** for every edit, and a marker on anything still waiting for approval.
One click turns an available file into one that is in this chat.

- **`edit_file` tools** — the agent can make exact-string edits to files in granted folders (CRLF
  and symlink aware). The approval sheet shows precisely what will change before you accept.
- **Export a chat** — Markdown (reasoning folded away, tool calls quoted) or full-fidelity JSON,
  from the chat header or the conversation list. Works for every chat model.

### Four new models

- **Qwen3.8 27B** — a 27B hybrid model: a 3-bit build (~12.7 GB, suits 18–24 GB Macs)
  and an official 4-bit build. Text-only; usable in Browse, chat and AI Workflows.
- **MiMo V2.6 9B** — a 9B model (OptiQ 4/8-bit), text-only, in Browse, chat,
  AI Workflows and the Local Server.
- **Gemma 4 E4B** — chat first; the vision build has since been restored (see above).
- **Clef Flash** — a 9B **decision model** on the same seam as Laya and CLM, with a joint
  schema head, a native Swift/MLX port of its backbone, and its own Run UI. It joins the
  **Classify**, **Gate** and **Score** rows. Decision models now have their own **Deciders**
  section in Browse (Laya 0.4B, CLM 8B, Clef Flash).

### AI Workflows — kind rail, smarter row defaults and a basic gallery

- **Kind rail** — an optional strip showing what kind of file flows between rows (text, image,
  audio, …). It shows where a row's input comes from, outlines a mismatch, and previews each
  row's result as it finishes.
- **Rows that start a flow now help you.** The empty-flow picker is driven by what a row can
  accept, new rows get sensible defaults, and warnings name exactly what is missing. Generate
  Image / Video / Sound rows have a **Use my prompt** checkbox, and picking a non-adjacent input
  row sets the wiring for you in a single undo step.
- **Upscale is a real step** — with `scale=` honoured (1–4×) and SeedVR2 3B as its model.
- **Basic gallery** — new beginner-friendly sample flows ship with sample inputs.
- **Import Flow** is on, and models that share a repo now show their own names in row menus.

### Sturdier runtime

An MLX error inside a Run window or a chat turn no longer takes the app down — it stops the turn
and says what happened. Served and in-flow models share one memory budget with real-size
accounting, so a load can't be freed while something is still using it, and refusals name who
holds the model.

### Import a chat model you already have

**Browse → Import…** takes a folder with an MLX chat model, such as one another app downloaded to your Hugging Face cache.
MLXUI checks the folder first and says why if it can't use it, then copies the model into its own storage; your folder
stays as it was. An imported model works in Chat and with the Local Server. It isn't available in AI Workflows yet.

### Local Server — let other apps on your Mac use your models

Turn on **Serve** on any installed chat model's page and other apps on the same Mac can talk to
it at `http://127.0.0.1:1212`. Three wire formats share one pipeline, so the tools you already
use work unchanged:

| Endpoint | For |
|---|---|
| `/v1/chat/completions` · `/v1/models` · `/health` | OpenAI-compatible clients — Xcode's locally hosted provider, OpenCode, Continue, Python, plain `curl` |
| `/v1/messages` (+ `/count_tokens`) | **Claude Code** (Anthropic Messages dialect) |
| `/v1/responses` | **Codex** (OpenAI Responses dialect, including `previous_response_id`) |
| `/mcp` | AI apps that use MCP tools: your served **workflows** |

The **Connect your app** sheet gives a copy-paste setup block for every client, with plain facts
about the model (usable context on this Mac, whether it can call tools). **Settings → Local
Server** has the on/off switch, the port, the served models, and a metadata-only request log.

- **Tool calling for coding agents.** Tool calls are returned to the client app — MLXUI never
  runs them. Streaming, reasoning (`reasoning_content`, off unless the request asks) and
  `cached_tokens` usage work across the three dialects.
- **Prompt cache.** Requests that share a prefix (a system prompt, a growing agent
  conversation) only prefill the new tail. Snapshots live in RAM and always yield memory to
  model weights. An option, off by default, also saves the instructions and tool list an app sends
  (never the conversation) to this Mac's disk, so its first reply after a restart starts sooner.
- **No request can freeze your Mac.** Before prefill, a memory-admission check estimates what a
  request needs and either refuses it (`context_too_large_for_memory`), clamps the reply, or
  evicts other idle models first. A prompt past the model's window is a clean `400`.
- **Workflows as tools (MCP).** Turn on **Serve** on a workflow and Claude Code, Codex and other MCP apps on this Mac can
  run it: they send text and get text back. The text stands in for the workflow's input file in a temporary copy, so your
  own files aren't touched. Workflows that use the internet, an online model, code, a person's answer, or anything other
  than text can't be served, and the switch says why.
- **Dedicated server mode.** Raise the memory budget, preload and pin every served model so
  the first request doesn't wait for a load. A new **Local Server screen** and Home status card
  show what is loaded, what is pinned and how requests are doing. Starting a flow or chat that
  would push out a served model asks first.
- **Loopback only, opt-in.** It listens on `127.0.0.1` / `[::1]` and rejects any request that
  isn't addressed to localhost, any `Origin`, and bodies over 8 MB. It adds no outbound traffic.
- **Your local models only.** Installed MLX chat models, plus Apple Foundation Models where
  available. A remote-provider model (Claude, GPT, …) is never served, so your API keys are
  never exposed through localhost.
- **Content is never logged.** The request log keeps time, status, model, token counts and
  duration — not prompts or replies.
- **Keeps running with the window closed** while it is serving; un-serve everything and the
  app quits as usual.

### Keychain — fewer prompts, clearer consent

Provider keys and your HuggingFace token now live in the **data-protection keychain**, so
rebuilding or updating the app no longer re-prompts for access, and an old login-keychain item
is migrated once the first time it is read. Checking whether a key exists never reads the
secret, which ends the burst of Keychain prompts when opening Settings. **Settings** has
a one-row HuggingFace token (Set Up… / Change… / Remove) and **Providers** is split into
*Search Providers* and *AI Model Providers*, listing only the ones you have configured. Before a
key for a third-party provider is saved you are asked to **Agree and Save** to a plain sentence
saying what will be sent, to whom, and under whose account; Remove deletes the key and stops it.

### CLM 8B — a bigger decision model for long, varied text

CLM 8B is Laya's big sibling: an 8B **decision encoder** (a frozen Qwen3-8B encoder with two small
heads) that answers typed multiple-choice, scored, or yes/no questions about a block of text, with
a probability per option and a confidence score — and never generates text. Where Laya 0.4B tops
out at 512 tokens, CLM takes 2048 per text with no cap on the number of options, which suits an
invoice with its line items, a contract clause, or an email thread. It has its own Run UI and
joins the **Classify**, **Gate**, and **Score** rows in AI Workflows (Laya stays the default).
About 9 GB peak RAM; English only; Apache-2.0.

### Laya 0.4B — a decision model, not a chat model

A new model category. Laya answers typed multiple-choice, scored, or yes/no questions about
a piece of text — ticket/email routing, intent, moderation, "does this need a human?" — in
about 13ms per question, with no generated text and a confidence score on every answer. It's
a from-reference Swift/MLX port of Laya's ModernBERT-large encoder (including the
sliding-window attention the existing ModernBERT embedder doesn't have), plus its decision
head, per-option `[MASK]` prompt builder, and temperature calibration. Dedicated Browse + Run
UI now; AI Workflows wiring is next.

### AI Workflows — output viewer, workspace flows, and human-input polish

A batch of fixes and additions across the Flow surface: a proper output viewer (Quick Look,
"Open in <your app>", Export a Copy), workspace flows that resume automatically after an
install they asked for and can be stopped mid-run, a Flow tab in the row inspector with
capability flags and Reveal in Finder, better Human Input / Ask Human rows (prefilled
defaults, never a blank question), a Frame view for image-region tasks, an honest Row-text
editor with a real Template pattern editor, and a concurrency-safety pass across
FlowKit/Core/Modules.

### AI Workflows — automate your models with a visual, numbered flow

A brand-new way to chain your installed models together. Reached from **Automate → AI
Workflows**, a flow is a simple numbered list — each row picks a task (and a model, if it
needs one) — that runs top to bottom, with live progress dots and cancel. Comes with a
gallery of ready-made sample flows, plus save, open, import and export for your own.

- **~40 built-in row types** — text tools (split, filter, dedupe, template), image tools
  (resize, crop, convert, watermark), record/table tools, document retrieval (build and
  search an index), OCR and image-description rows, and more
- **Per-row output caching** — re-running a flow only redoes the rows that actually changed
- **Human-in-the-loop rows** — a flow can pause and wait for you to type an answer before
  continuing, with an optional timeout
- **Remote model providers** — a row can call Claude, GPT, DeepSeek, or a LAN endpoint using
  your own API key (stored in Keychain), or run certain tasks fully on-device via Apple
  Intelligence; every remote row is clearly marked before it can send anything off-device
- **Web Search row** — search the web from inside a flow with your own Tavily or Brave key
- **Workspaces** — group related flows in one folder that share files; pair a "build" flow
  (indexes your documents) with an "ask" flow (queries them) for a one-card document-Q&A
  setup, with a bundled "Ask Your Docs" starter
- **Missing-file warnings** — a flow now tells you up front if a file a row needs isn't
  there, instead of failing partway through the run
- **In-flow file picker** — reuse a file already in the flow, add a new one, or create a
  folder, instead of a bare system file dialog
- **A real Settings window** — tabs for Models (storage usage, clear cache), Providers,
  Tools (every agent capability, with an audit log), and Privacy (a plain-language summary
  of what can leave your Mac), plus **Local Server**

### SAM3 — image segmentation

Click points on an image and SAM3 produces a mask you can save as a PNG. Also usable as a
"Segment" step inside AI Workflows.

### WAN 2.1 — text-to-video generation *(hidden in-app)*

Type a prompt, get a short generated video, exported to MP4 with a built-in player.

### SeedVR2 — image upscaling *(rolling out)*

A 3B-parameter upscaling model, added as a new Browse entry.

### New models in the catalog

- **GLM-OCR** — a new OCR model, usable in Browse and in AI Workflows
- **Qwen3.5-9B** and **Qwen3.5-9B Vision** — new chat and vision models
- **Rerank / Qwen3-Reranker-0.6B** *(hidden in-app)* — reorders search results inside
  retrieval flows for better relevance
- **Faster, cheaper installs** — if two catalog entries share the same underlying model
  files, installing one no longer re-downloads it for the other

### ACE-Step 1.5 and Qwen3-VL Embedding 2B

**ACE-Step 1.5** is now the default for Generate Sound. Describe the music you want and it makes
48 kHz stereo audio on your Mac with MLX, instrumental by default (vocals are an experimental
option; lyrics can be German, French and a few other languages). It is a 6.3 GB download and needs
about 11 GB of RAM while generating. MIT licence, with the audio VAE under the Stability AI
Community License (the model page shows the notice). Ask for it in Chat ("make a sound of guitar in
rain", "rain sounds", "ambient audio for studying") or run it from AI Workflows. A chat or flow
makes a fixed ~30 second clip for now, and Chat says so when you ask for a different length.
MusicGen-small stays in the catalog, labelled non-commercial.

**Qwen3-VL Embedding 2B** turns text, an image, or an image plus text into one 2048-dimension
vector in a shared space, so a sentence can find a photo or a page screenshot without OCR first.
4-bit, 1.8 GB download, Apache-2.0. Its vectors don't mix with other embedders, so an index built
with it has to be rebuilt when you switch away and back.

Also fixed: a Metal API Validation assertion at the last step of music generation, and the same
single-index pattern in several image, OCR and audio models.

### MusicGen — type a description, get music back

MusicGen-small is now in the catalog. Type a musical description (e.g. "happy rock with drums"),
pick Short / Medium / Long, and the model generates a WAV file entirely on-device using Apple
Silicon. Playback is inline; you can also Save WAV to keep the file.

The engine is a bespoke Swift/MLX port of the MusicGen autoregressive pipeline: a T5-base text
encoder conditions a 24-layer causal transformer that predicts 4 interleaved EnCodec codebook
streams, which are then decoded by a GPU-accelerated EnCodec decoder back to 32 kHz mono audio.
The whole run — weights, encode, decode loop, audio decode — stays on-device.

Model: [`jasonvassallo/mlx-musicgen-small`](https://huggingface.co/jasonvassallo/mlx-musicgen-small)
(≈ 2.5 GB install including the bundled 32 kHz EnCodec weights, CC-BY-NC-4.0,
non-commercial use only).

### SDXL-Turbo — a second image-generation engine, 4-step on-device diffusion

Stability AI's SDXL-Turbo joins FLUX.1 in the Image Generation category. It's a from-reference
Swift/MLX port of the SDXL UNet, dual CLIP text encoders (CLIP-L + OpenCLIP ViT-G/14), and the
AutoencoderKL VAE, driven by a 4-step DDIM sampler with no classifier-free guidance — a text
prompt becomes a 512×512 image in seconds, entirely on-device. Like Flux, it lives in its own
isolated module folder (`Modules/StableDiffusion/`) so it can evolve independently of every
other model type.

### FLUX.1 Image Generation — text prompt → on-device image, no Python

FLUX.1-Lite-8B (8-bit) is now in the catalog with a full native Run UI. Type a prompt,
hit **Generate**, and watch a 512×512 image appear — CLIP + T5 text encoding, a native
Flux transformer, and VAE decode all running on Apple Silicon via MLX. No Python
environment, no API keys, no round-trips to the cloud.

The image module follows the same isolated-module pattern as Whisper and Kokoro: the
Flux folder is self-contained and can be updated independently of every other model type.

### Cancel Install — mid-download cancel now reliably cleans up

Canceling a model install while it was downloading could leave stale files in the
temp `downloads/` folder. That's fixed: canceling now atomically removes the partial
download so disk space is always reclaimed correctly.

### Agentic Chat — Local AI that can actually *do* things

Chat models can now call tools mid-conversation. A single local model can browse the web,
run calculations, transcribe audio, read images, and work with files you grant — all on-device,
all private. Every tool call is shown transparently; anything with side-effects waits for
your explicit approval before it runs.

| Tool | What it does | Requires approval |
|------|-------------|:-----------------:|
| `fetch_url` | Fetch any webpage and return its text | — |
| `calculator` · `datetime` · `run_javascript` | Math, dates, and JS evaluation | — |
| `embed_text` · `summarize` · `semantic_search` | Use your installed embedding and LLM models as tools | — |
| `transcribe_audio` | Transcribe an audio URL with any installed Whisper model | — |
| `ocr_image` | Extract text from an image URL using any installed OCR model | — |
| `read_file` · `list_directory` · `search_files` | Browse and read inside folders you explicitly grant | — |
| `write_file` · `edit_file` | Write or exact-string edit files inside granted folders (diff shown) | ✅ |
| `write_clipboard` | Copy text to the clipboard | ✅ |
| `run_shell` *(Direct build only)* | Run any shell command on your Mac | ✅ |

### Ternary-Bonsai-27B — 27B parameters in ~8.4 GB

Prism ML's [Ternary-Bonsai-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-27B-mlx-2bit) — a
2-bit hybrid GatedDeltaNet model — is now in the catalog. Download it in one click and run a full
27B-parameter chat model in roughly 8.4 GB of RAM.

### Two builds, one codebase

| | App Store | Direct Distribution |
|---|---|---|
| **Distribution** | Mac App Store | Notarized standalone `.app` |
| **Sandbox** | ✅ Full sandbox | — |
| **File tools** | Scoped to folders you grant | Full filesystem (denylist-guarded) |
| **Shell tool** | — | ✅ `run_shell`, approval-gated |

---

## Features

- **Browse models** organized by category — Chat & Text, Vision, OCR, Speech, Embeddings
- **Hardware-aware filtering** — see which models fit your Mac's RAM and chip bandwidth
  before you install
- **One-click install** — downloads model files directly from Hugging Face with progress
  tracking and atomic install markers
- **Comparison mode** — compare models side-by-side by RAM, speed, and quality
- **Dedicated Run UIs** — each model type gets a purpose-built interface, not a generic
  wrapper:
  - LLMs → chat, with your other installed models available as tools
  - ASR (Whisper, Voxtral) → microphone + live transcript
  - TTS (Kokoro, MLXAudioTTS, Qwen3-TTS, Chatterbox, Orpheus) → voice picker + audio player
  - Vision (VLM) → image upload + Q&A
  - OCR (PaddleOCR, DeepSeek-OCR, dots.ocr, olmOCR) → image dropwell + extracted text
  - Embeddings → text input + vector output
  - Image generation (Flux, SDXL-Turbo) → text prompt + on-device generated image
  - Music generation (MusicGen) → text description + on-device generated WAV
  - Decision (Laya, CLM, Clef Flash) → typed question + confidence-scored answer, no generated text
  - Translation (TranslateGemma) → From/To pickers with auto-detect + translated text
  - Sound isolation (SAM-Audio) → audio + a description of the sound → two tracks
  - Depth (Depth Anything V2) → photo in, depth map out
  - Redaction (OpenAI Privacy Filter) → text in, personal data replaced, side by side
  - Alignment (Qwen3-ForcedAligner) → audio + transcript → word timings, CSV/SRT/VTT export
  - Forecasting (Chronos-2) → a CSV column in, a chart and a table of the next values out
  - Extraction (NuExtract3) → a page image or text + a JSON template → the filled-in JSON
- **Pipeline runner** — chain models together (transcribe → summarize → speak) in a
  single workflow
- **Command palette (⌘K)** — find and run any model instantly
- **100% local** — everything runs on-device. No data leaves your machine.
- **No API keys, no per-token pricing** — models download once and run forever

---

## Supported Models

### browser.json — MVP catalog

The app ships `browser.json`, a hand-curated set of models across these categories.
Every model listed here is downloadable and has a working Run UI.

| Category | Models | Sizes |
|----------|--------|-------|
| **Chat & Text** | Gemma 2 / 3 / 4, Ministral 3, Qwen2.5 / 3 / 3.5 / 3.8, Llama 3.1, GPT-OSS, Devstral-Small 2, MiMo V2.6, **Ternary-Bonsai-27B**, **Inkling 2 Mini** | 1B – 27B |
| **Vision** | LFM2-VL, Gemma 3 / 4, Qwen3-VL, Qwen3.5 (**0.8B** and 9B), **Inkling 2 Mini VQA**, **NuExtract3** (documents into fields), **Fara1.5 4B** (next step on a web page) | 0.8B – 26B |
| **OCR** (6) | PaddleOCR-VL, DeepSeek-OCR-2, dots.ocr, olmOCR 2, GLM-OCR, **Granite Docling V2** (page to Markdown) | 255M – 7B |
| **Speech-to-Text** | Whisper tiny/small/large-v3, Voxtral-Mini, **Parakeet TDT 0.6B v3**, **Qwen3-ASR 1.7B**, **MOSS Transcribe** (who said what), **Cohere Transcribe 2 Nano** (word times) | 37M – 1.7B |
| **Text-to-Speech** (6) | Kokoro, Qwen3-TTS, Chatterbox, Orpheus, **VoxCPM2**, **OmniVoice** (646 languages, non-commercial) | 82M – 3B |
| **Embeddings** (5) | all-MiniLM-L6, embeddinggemma, ModernBERT-embed, bge-m3, **Qwen3-VL Embedding 2B** (text + images) | 18M – 2B |
| **Image Generation** | FLUX.1-Lite-8B, SDXL-Turbo, **FLUX.2 Klein 4B** | 3.5B – 8B |
| **Image Upscaling** (2) | SeedVR2 3B, **Real-ESRGAN General** | 1.2M – 3B |
| **Picture editing** (6) | **BiRefNet** (background removal), **LaMa Object Eraser**, **DDColor** (photo coloring), **SCUNet** (photo noise removal), **UVDoc** (page flattening), **Unlimited-SVG** (picture to SVG) | 7.9M – 3.3B |
| **Image to 3D** (2) | **TRELLIS.2** (textured GLB mesh), **TripoSplat** (Gaussian splat) | 7.1 GB / 3.6 GB download |
| **Audio** | **LFM2.5-Audio 1.5B** (voice), **DeepFilterNet 3** (cleanup), **Sortformer 4spk v2.1** (diarization), **SAM-Audio Base** (sound isolation), **HTDemucs v4 Vocals** (singing and music), **Silero VAD v6** (speech detection) | — |
| **Translation** (1) | **TranslateGemma 4B** | 4B |
| **Depth** (1) | **Depth Anything V2 Small** | small |
| **Object detection** (1) | **Florence-2 Base** | 271M |
| **Redaction** (1) | **OpenAI Privacy Filter** (PII redaction, 8 categories) | 1.5B |
| **Alignment** (1) | **Qwen3-ForcedAligner 0.6B** (word timestamps) | 0.6B |
| **Forecasting** (1) | **Chronos-2** (time series) | 0.12B |
| **Video** | **RIFE 4.25** (frame interpolation) | small |
| **Music Generation** (2) | **ACE-Step 1.5** (default, 48 kHz stereo), MusicGen-small (non-commercial) | 6.3 GB / ~2.5 GB download |
| **Decision** (5) | **Laya 0.4B**, **CLM 8B**, **Clef Flash**, **Decider Flash**, **Prompt Injection Guard** | 0.14B – 9B |
| **Rerank** | **Qwen3-VL Reranker 2B** (text + images) | 2B |

The bundled `browser.json` catalog currently lists **87 models**. New models
and Run UIs are added with every release.

### Engine coverage

| Category | Type | Browse | Install | Run UI | Engine |
|----------|------|:---:|:---:|:---:|--------|
| Text | LLM (Llama, Qwen, Gemma, Phi, ...) | ✅ | ✅ | ✅ | MLXLLM |
| Speech | ASR — WhisperKit | ✅ | ✅ | ✅ | WhisperKit |
| Speech | ASR — MLX Whisper | ✅ | ✅ | ✅ | MLXWhisper |
| Speech | ASR — Voxtral | ✅ | ✅ | ✅ | Voxtral |
| Speech | TTS — Kokoro | ✅ | ✅ | ✅ | kokoro-swift |
| Speech | TTS — MLXAudioTTS (Qwen3-TTS, Chatterbox, Orpheus) | ✅ | ✅ | ✅ | mlx-audio-swift |
| Vision | VLM (Gemma, Qwen VL, LFM2-VL) | ✅ | ✅ | ✅ | MLXVLM |
| Vision | OCR (PaddleOCR, DeepSeek-OCR, dots.ocr, olmOCR) | ✅ | ✅ | ✅ | MLXVLM + native |
| Embeddings | Text embeddings | ✅ | ✅ | ✅ | MLX + ModernBERT |
| Embeddings | Multimodal (Qwen3-VL Embedding 2B: text, image, or both) | ✅ | ✅ | ✅ | Native MLX |
| Image | Diffusion (Flux) | ✅ | ✅ | ✅ | Flux (native MLX) |
| Image | Diffusion (SDXL-Turbo) | ✅ | ✅ | ✅ | SDXL-Turbo (native MLX) |
| Audio | Music generation (MusicGen) | ✅ | ✅ | ✅ | MusicGen (native MLX) |
| Audio | Music generation (ACE-Step 1.5) | ✅ | ✅ | ✅ | Native MLX (DiT + VAE) |
| Speech | ASR — Parakeet, Qwen3-ASR | ✅ | ✅ | ✅ | Native MLX |
| Speech | Voice chat / STT / TTS — LFM2.5-Audio | ✅ | ✅ | ✅ | Native MLX |
| Audio | Cleanup (DeepFilterNet 3) · diarization (Sortformer) | ✅ | ✅ | ✅ | mlx-audio-swift |
| Image | Diffusion (FLUX.2 Klein 4B) | ✅ | ✅ | ✅ | Native MLX |
| Video | Frame interpolation (RIFE 4.25) | ✅ | ✅ | ✅ | Native MLX + AVFoundation |
| Text | Decision / classification (Laya, CLM, Clef Flash) | ✅ | ✅ | ✅ | Native MLX encoders + decision heads |
| Text | Translation (TranslateGemma 4B) | ✅ | ✅ | ✅ | MLXLLM |
| Audio | Sound isolation (SAM-Audio Base) | ✅ | ✅ | ✅ | Native MLX + T5-base encoder |
| Image | Depth estimation (Depth Anything V2 Small) | ✅ | ✅ | ✅ | Native MLX (DINOv2 + DPT) |
| Image | Object detection (Florence-2 Base) | ✅ | ✅ | ✅ | Native MLX (DaViT + BART) |
| Text | PII redaction (OpenAI Privacy Filter) | ✅ | ✅ | ✅ | Native MLX (MoE token classifier + Viterbi decoder) |
| Speech | Forced alignment (Qwen3-ForcedAligner 0.6B) | ✅ | ✅ | ✅ | mlx-audio-swift |
| Speech | TTS — VoxCPM2 | ✅ | ✅ | ✅ | mlx-audio-swift |
| 3D | Image to textured mesh (TRELLIS.2) | ✅ | ✅ | ✅ | Native MLX + SpatialKit |
| 3D | Image to Gaussian splat (TripoSplat) | ✅ | ✅ | ✅ | Native MLX |
| Table | Time-series forecasting (Chronos-2) | ✅ | ✅ | ✅ | Native MLX |
| Image / Text | Fields from a document (NuExtract3) | ✅ | ✅ | ✅ | MLXVLM |
| Image | Enlarging (Real-ESRGAN), object removal (LaMa), background removal (BiRefNet), photo coloring (DDColor), photo noise removal (SCUNet), page flattening (UVDoc), picture to SVG (Unlimited-SVG) | ✅ | ✅ | ✅ | Native MLX |
| Vision | Page to Markdown (Granite Docling V2) · next step on a web page (Fara1.5 4B) | ✅ | ✅ | ✅ | MLX |
| Audio | Singing and music (HTDemucs v4) · speech detection (Silero VAD v6) | ✅ | ✅ | ✅ | Native MLX |
| Speech | Who said what (MOSS Transcribe) · word times (Cohere Transcribe 2 Nano) · voice cloning and design (OmniVoice) | ✅ | ✅ | ✅ | MLX |
| Text / Image | Reranking (Qwen3-VL Reranker 2B) | ✅ | ✅ | ✅ | MLX |
| Text | Decisions (Decider Flash) · planted instructions (Prompt Injection Guard) | ✅ | ✅ | ✅ | MLX |

✅ = built &emsp; ⬜ = available for contribution

---

## Architecture

MLXUI uses a **module system** where each model type lives in its own isolated folder.
Adding a new model type touches only that model's folder — updating Whisper never
touches Kokoro, and a contributor adding image-generation support doesn't need to
understand the chat pipeline.

```
Modules/
  Whisper/              ← one model type, one folder
    WhisperModule.swift   registers the module with the ModelRegistry
    WhisperEngine.swift   wraps the MLX inference
    WhisperSDK.swift      factory that creates the pipeline stage
    WhisperUI.swift       the SwiftUI Run view
    WhisperStage.swift    pipeline stage (input/output types for chaining)
```

**The rule:** each module may import `Core` (shared types, protocols) and its own
external package — never another model's module. All cross-model knowledge lives in
`Core` + the `ModelRegistry`, which are small and rarely change.

Full spec: [`Design/aisdk-aiui-architecture.md`](Design/aisdk-aiui-architecture.md)

See also: [`StandAloneRunner.md`](StandAloneRunner.md) for per-model file isolation,
storage layout, and engine-to-model dispatch.

---

## Getting Started

### Requirements

- macOS 15.0 (Sequoia) or later
- Apple Silicon (M1 or later)
- Xcode with Swift 6.3 or later (tested with Xcode 27.3)

### Build

```bash
git clone https://github.com/Misfits-Rebels-Outcasts/MLXUI.git
cd MLXUI
open MLXUI.xcodeproj
```

Two schemes are available:

| Scheme | Distribution | Sandbox |
|--------|-------------|:-------:|
| **MLXUI** | Mac App Store | ✅ sandboxed |
| **MLXUI-Direct** | Notarized standalone | — |

Select your preferred scheme, pick **My Mac**, and press ⌘R.

If you’re trying the embedded sample in `Samples/HostSample/HostSample.xcodeproj`,
close `MLXUI.xcodeproj` before opening it. Close the sample project before switching
back. Keeping both projects open in Xcode can make the second build fail with
`Missing package product 'MLXUIKit'`.

### First run

1. The app opens with a catalog of 68 models organized by category
2. Browse or search with ⌘K
3. Click **Install** on any model — it downloads from Hugging Face
4. Once installed, click **Run** to open the model's dedicated interface
5. Installed models live under `~/Library/Application Support/AI Browser/models/`

---

## Contributing

The core contribution path: **add a Run UI for a model type that doesn't have one yet.**
Every model in the catalog should eventually have a working Run button.

### How to add a new model type

The full walkthrough is in [`docs/contributing/add-a-model.md`](docs/contributing/add-a-model.md).
In short:

1. Pick an unsupported row from the [Engine coverage](#engine-coverage) table
   above (the ⬜ rows)
2. Read the module architecture spec:
   [`Design/aisdk-aiui-architecture.md`](Design/aisdk-aiui-architecture.md)
3. Use an existing module as a template — Whisper is the simplest complete example
4. Create a new folder under `Modules/` with these files:

   | File | What it does |
   |------|-------------|
   | `XModule.swift` | Registers the module: declares model family, provides SDK + UI |
   | `XEngine.swift` | Wraps the MLX inference — loads model, runs it, returns output |
   | `XSDK.swift` | Factory that creates a `PipelineStage` for pipeline chaining |
   | `XUI.swift` | The SwiftUI Run view — what the user sees when they click Run |
   | `XStage.swift` | Pipeline stage — declares input/output types for chaining |

5. Register your module in [`App/ModelModules.swift`](PipelineStudio/App/ModelModules.swift)
6. Open a PR

### Good first issues

- **Image generation Run UI** (SD 2.1, etc.) — Flux and SDXL-Turbo are now done; other
  diffusion architectures still need a prompt → image Run view
- **More music generation models** — ACE-Step 1.5 and MusicGen-small are done; a duration setting
  for ACE-Step waits on a spec ruling (SPEC-Q251)
- **Pipeline stages** — wire up existing modules into longer chains (e.g. OCR →
  summarize)
- **Model architecture ports** — PaddleOCR, DeepSeek-OCR, dots.ocr (see
  [`ModelSupport.swift`](MLXUI/Core/ModelSupport.swift))
- **Add catalog entries** — pick an architecture from the [To be supported](#to-be-supported--architectures-in-mlx-swift-lm-not-yet-in-browser2json)
  table above. 54 of 68 architectures already have ready-to-download 4-bit quants
  (marked ✅) and 2 more have bf16 uploads (marked 🟡). Find the model on
  [Hugging Face](https://huggingface.co/mlx-community), add it to `browser2.json`,
  and open a PR.

### Project conventions

- SwiftUI + `async/await` — no Combine
- `@Observable` macro for state
- 4-space indent, PascalCase types, camelCase members
- Keep changes scoped — one model type per PR
- Build must stay green: open the project in Xcode and use Product → Build (⌘B)

---

## Roadmap

### Done
- [x] Browse, filter, and compare 68 models
- [x] Hardware-aware RAM/bandwidth filtering
- [x] One-click install from Hugging Face with progress tracking
- [x] Gated-repo auth flow (Hugging Face token via Keychain)
- [x] LLM chat Run UI
- [x] ASR Run UI (WhisperKit + MLX Whisper + Voxtral)
- [x] TTS Run UI (Kokoro + MLXAudioTTS — Qwen3-TTS, Chatterbox, Orpheus)
- [x] VLM Run UI (image Q&A — Gemma, Qwen VL, LFM2-VL)
- [x] OCR Run UI (PaddleOCR, DeepSeek-OCR, dots.ocr, olmOCR)
- [x] Embeddings Run UI (including ModernBERT standalone)
- [x] Pipeline runner (audio → transcribe → summarize → speak)
- [x] Command palette (⌘K) and keyboard shortcuts
- [x] Agentic chat — 10 local tools (web fetch, compute, MLX model calls, file access, shell)
- [x] Ternary-Bonsai-27B — 27B 2-bit hybrid attention model in ~8.4 GB RAM
- [x] Dual build targets — App Store (sandboxed) + Direct Distribution (notarized standalone)
- [x] Image generation Run UI — FLUX.1-Lite-8B: text prompt → on-device image via native MLX Flux module
- [x] Fixed cancel-install mid-download leaving stale files in `downloads/`
- [x] SDXL-Turbo Run UI — a second image-generation engine: SDXL UNet + dual CLIP encoders +
      4-step DDIM sampler, native MLX
- [x] MusicGen Run UI — text description → on-device WAV; T5-base encoder + 24-layer causal
      transformer + GPU-accelerated EnCodec decoder, native MLX port
- [x] Laya 0.4B Run UI — typed decision/classification questions answered with a confidence
      score, no generated text; native MLX ModernBERT-large encoder + decision head port
- [x] Local Server — OpenAI-compatible, loopback-only endpoint for your installed chat models
      and Apple Foundation Models, with a Connect-your-app sheet and a metadata-only request log
- [x] Keychain: data-protection keychain with lazy migration, no secret reads for existence
      checks, and explicit consent before a provider key is saved
- [x] CLM 8B — a second, larger decision-encoder model; answers Classify / Gate / Score rows
- [x] AI Workflows: output viewer (Quick Look, Open in app, Export a Copy), workspace-flow
      auto-resume after install, Flow inspector tab, Human Input/Ask Human polish, Row-text
      Template editor, and a concurrency-safety pass across FlowKit/Core/Modules

- [x] Local Server: tool calling, Claude Code (`/v1/messages`) and Codex (`/v1/responses`)
      dialects, prompt cache, memory admission and dedicated server mode
- [x] Chat workspace: per-chat folders, attachments with OCR, Context/Session sidebar, file
      previews and diffs, `edit_file`, and Markdown/JSON chat export
- [x] Clef Flash decision model, Qwen3.8 27B, MiMo V2.6 9B and Gemma 4 E4B (chat) in the catalog
- [x] AI Workflows: kind rail, row-source defaults, Upscale step and a basic sample gallery
- [x] FLUX.2 Klein 4B text-to-image, in the Run UI and AI Workflows
- [x] RIFE 4.25 video frame interpolation (clips up to 30 minutes)
- [x] LFM2.5-Audio 1.5B voice chat / STT / TTS; DeepFilterNet 3 cleanup; Sortformer diarization
- [x] Parakeet TDT 0.6B v3 and Qwen3-ASR 1.7B speech-to-text; Gemma 4 E4B Vision restored
- [x] Local Server: structured output (`response_format` / `text.format`) via grammar-constrained decoding
- [x] mlx-swift 0.32.3 / mlx-swift-lm 3.32.3
- [x] TranslateGemma 4B (Translate screen + Translate row), SAM-Audio Base sound isolation,
      Depth Anything V2 Small (Run screen + Estimate Depth row)
- [x] Five more Basic gallery flows (13 in all); Kokoro fully offline; 1 GiB MLX buffer-cache cap
- [x] Contributor guide for adding a model
- [x] Chat as the Home screen, with model tools (transcribe, OCR, speak, translate, image, depth,
      music), Apple Intelligence routing and Save as workflow
- [x] Five more Basic gallery flows (18 in all); corrected catalog sizes with guard tests
- [x] ACE-Step 1.5 (default music generation) and Qwen3-VL Embedding 2B (text + image embeddings)
- [x] OpenAI Privacy Filter (Redact screen + Redact row) and Qwen3-ForcedAligner 0.6B (Align screen + Align row)
- [x] Eight edge rows: Replace, Save File, Make PDF, Read/Make Barcode, Stage Print, Identify Speakers, Clean Audio
- [x] "Add a setting…" offers each row's own settings; two more Basic flows (20 in all)
- [x] TRELLIS.2 photo to 3D mesh (Run screen, Home chat and Reconstruct Mesh row) and TripoSplat (Reconstruct Splat row)
- [x] Chronos-2 time-series forecasting (Run screen + Forecast row)
- [x] NuExtract3 document extraction (Run screen + Extract Structured row)
- [x] 18 more models: Real-ESRGAN, LaMa, BiRefNet, DDColor, SCUNet, Florence-2, UVDoc, Unlimited-SVG, HTDemucs, Silero VAD, MOSS Transcribe, Cohere Transcribe 2 Nano, OmniVoice, Granite
      Docling V2, Qwen3-VL Reranker 2B, Decider Flash, Prompt Injection Guard and Fara1.5 4B
- [x] Qwen3.5 0.8B Vision, VoxCPM2 4-bit and Inkling 2 Mini
- [x] mlx-swift 0.33.1 / mlx-swift-lm 3.33.0 / mlx-audio-swift 0.2.2
- [x] Import an MLX chat model from a folder (Chat and Local Server)
- [x] Local Server: text workflows as MCP tools (`/mcp`)

### In progress
- [ ] Local Server: files and receipts for served workflows, then embeddings/audio endpoints and LAN access
- [ ] Visual pipeline builder UI
- [ ] Improved gated-model auth flow

### Up for grabs
- [ ] Image generation Run UI (SD 2.1, etc.)
- [ ] ACE-Step clip length setting (waits on SPEC-Q251); MusicGen-medium and large
- [ ] Model comparison benchmark runner
- [ ] Export pipeline as standalone app
- [ ] Architecture ports (PaddleOCR, DeepSeek-OCR, dots.ocr — flagged in
      [`ModelSupport.swift`](MLXUI/Core/ModelSupport.swift))
- [ ] Populate `browser2.json` with entries for the 68 unsupported mlx-swift-lm
      architectures (54 with existing 4-bit quants, 2 bf16-only, 12 need model conversion).
      See the [reconciliation table](#to-be-supported--architectures-in-mlx-swift-lm-not-yet-in-browser2json) above.

---

## License

MIT — see [LICENSE](LICENSE).
