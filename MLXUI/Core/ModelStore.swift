//
//  ModelStore.swift
//  MLXUI — the single source of truth for on-disk locations.
//
//  Seventeen call sites used to rebuild `Application Support/AI Browser/…` by
//  hand, each with its own `first!` force-unwrap and its own spelling of the
//  layout. That was survivable while there was one app; it isn't now, because
//  the expression resolves to *different places* in the two editions:
//
//    App Store (sandboxed) …/Library/Containers/net.connectcode.mlxui/Data/
//                             Library/Application Support/AI Browser/
//    Direct (un-sandboxed)  ~/Library/Application Support/AI Browser/
//
//  One type means every path is built in one place. The Direct edition does NOT
//  adopt the App Store container today: the two editions keep separate stores, and
//  a user with both downloads every model twice. Design/dual-distribution.md §2
//  and §6 describe an adoption override that was never built; the only seam for
//  one is `init(baseDirectory:)`, which only tests use. See RSI/backlog.md,
//  "Direct edition doesn't adopt the App Store container's models".
//
//  Layout (unchanged — see CLAUDE.md § "Install & storage"):
//
//    installed.json            registry
//    models/{model-id}/        config.json, *.safetensors, tokenizer.json, .installed
//    downloads/{model-id}/     temp, deleted on completion or cancel
//    WhisperKit/               WhisperKit's own CoreML + tokenizer download home
//    agent-index/index.json    semantic_search embedding index
//

import Foundation

nonisolated struct ModelStore: Sendable {

    /// The app-wide instance. Injectable via `init(baseDirectory:)` for tests and
    /// for the direct edition's container-adoption override.
    static let shared = ModelStore()

    static let folderName = "AI Browser"

    /// `…/Application Support/AI Browser`.
    let baseDirectory: URL

    init(baseDirectory: URL? = nil) {
        if let baseDirectory {
            self.baseDirectory = baseDirectory
            return
        }
        // `.first` rather than `first!`: an empty result is vanishingly unlikely
        // but a crash on launch is not a proportionate response to it.
        let appSupport = FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        self.baseDirectory = appSupport.appendingPathComponent(
            Self.folderName,
            isDirectory: true
        )
    }

    // MARK: - Well-known locations

    /// The Local Server's saved instructions (PC-4). In Caches: they can always be rebuilt, and Time Machine skips them. One
    /// folder per app, because un-sandboxed hosts share Caches and each clears its own.
    static var promptCacheDirectory: URL {
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return caches.appendingPathComponent(folderName, isDirectory: true)
            .appendingPathComponent("PromptCache", isDirectory: true)
            .appendingPathComponent(ProcessInfo.processInfo.processName, isDirectory: true)
    }

    var modelsDirectory: URL {
        baseDirectory.appendingPathComponent("models", isDirectory: true)
    }

    var downloadsDirectory: URL {
        baseDirectory.appendingPathComponent("downloads", isDirectory: true)
    }

    var installedRegistryURL: URL {
        baseDirectory.appendingPathComponent("installed.json")
    }

    /// WhisperKit insists on its own writable home for the CoreML model *and* the
    /// tokenizer config — see the note in `WhisperEngine`.
    var whisperKitDirectory: URL {
        baseDirectory.appendingPathComponent("WhisperKit", isDirectory: true)
    }

    /// Persisted embedding index for the `semantic_search` agent tool.
    var agentIndexDirectory: URL {
        baseDirectory.appendingPathComponent("agent-index", isDirectory: true)
    }

    /// Working directory for CAT Flow gallery flows (`…/flows/`). Each flow gets its own
    /// subdirectory here; every unqualified path in a `.cat` resolves against that flow
    /// directory (`FlowWorkspace.resolve`). See `DelegateMergeBacklog.md` standing rule 3.
    var flowsDirectory: URL {
        baseDirectory.appendingPathComponent("flows", isDirectory: true)
    }

    /// CFM-R17-2 — the workspaces root (`…/workspaces/`), beside `flowsDirectory`. A
    /// workspace is a directory here holding **one or more** `.cat` files side by side plus
    /// the files they share; every flow in it resolves its paths against the one workspace
    /// directory (`FlowWorkspace(root: workspacesDirectory)` + the workspace id). The
    /// "one flow, one folder" rule of `flows/` is untouched — this is a second, additive root.
    var workspacesDirectory: URL {
        baseDirectory.appendingPathComponent("workspaces", isDirectory: true)
    }

    // MARK: - Per-model

    /// Where `InstallManager` places a model's files. `id` is the catalog id with
    /// `/` already replaced by `--` (e.g. `mlx-community--Qwen3-4B-4bit`).
    func directory(forModelID id: String) -> URL {
        modelsDirectory.appendingPathComponent(id, isDirectory: true)
    }

    /// MoC-5-1 (`RSI/DelegateMoCBacklog.md`): the directory a repo's files live in, keyed by
    /// the HF repo itself rather than by whichever catalog card asked for it — two cards
    /// naming the same repo (the future MoC-6 case: a `.cat` display resolves through
    /// `CatalogBridge` to one `hfModelId`, and `RunnerKind` decides which tower of it runs)
    /// resolve to the same directory. Every shipping catalog entry already has `id ==
    /// repoSlug(hfModelId)` (verified for all 38, `ModelStoreRepoKeyingTests`), so this
    /// produces byte-identical paths to `directory(forModelID:)` for every model today —
    /// the repo-keying only matters once two entries actually share an `hfModelId`.
    func directory(forHFModelID hfModelId: String) -> URL {
        directory(forModelID: Self.repoSlug(for: hfModelId))
    }

    /// `hfModelId` with `/` → `--` (e.g. `mlx-community/Qwen3-4B-4bit` →
    /// `mlx-community--Qwen3-4B-4bit`). The one place this transform is computed — do not
    /// reintroduce it elsewhere (`CLAUDE.md`: `ModelStore` is the one place these paths are
    /// built).
    static func repoSlug(for hfModelId: String) -> String {
        hfModelId.replacingOccurrences(of: "/", with: "--")
    }

    /// Scratch directory a download writes into before the atomic move.
    func downloadDirectory(forModelID id: String) -> URL {
        downloadsDirectory.appendingPathComponent(id, isDirectory: true)
    }

    /// MoC-5-2: the repo-keyed counterpart of `downloadDirectory(forModelID:)`.
    func downloadDirectory(forHFModelID hfModelId: String) -> URL {
        downloadDirectory(forModelID: Self.repoSlug(for: hfModelId))
    }

    /// The `.installed` marker — the atomic "install succeeded" signal the launch
    /// reconciliation checks the registry against.
    func installedMarker(forModelID id: String) -> URL {
        directory(forModelID: id).appendingPathComponent(".installed")
    }

    /// MoC-5-2: the repo-keyed counterpart of `installedMarker(forModelID:)`.
    func installedMarker(forHFModelID hfModelId: String) -> URL {
        directory(forHFModelID: hfModelId).appendingPathComponent(".installed")
    }

    /// A loose file directly under the base directory (demo output and similar).
    func file(named name: String) -> URL {
        baseDirectory.appendingPathComponent(name)
    }

    // MARK: - Storage usage (SET-6)

    /// SET-6's G2 seam (`RSI/DelegateSettingsBacklog.md`) — total bytes under `url`,
    /// recursing into subdirectories. Unlike `InstallManager.saveRegistry`'s flat per-model
    /// sum (one model's files are never nested), the Models pane's storage row sums the
    /// whole `models/` tree — one subdirectory per installed model. An unreadable child is
    /// skipped rather than aborting the whole count: a partial total beats a blank pane.
    /// `nonisolated` and does no main-actor work, so a caller runs it off the main actor.
    nonisolated static func directorySize(at url: URL) -> Int {
        var total = 0
        guard let enumerator = FileManager.default.enumerator(
            at: url,
            includingPropertiesForKeys: [.fileSizeKey, .isDirectoryKey],
            options: [.skipsHiddenFiles],
            errorHandler: { _, _ in true }
        ) else { return 0 }
        for case let fileURL as URL in enumerator {
            guard let values = try? fileURL.resourceValues(forKeys: [.fileSizeKey, .isDirectoryKey]),
                  values.isDirectory != true else { continue }
            total += values.fileSize ?? 0
        }
        return total
    }
}
