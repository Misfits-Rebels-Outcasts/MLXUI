import Foundation
import Observation
import os

enum InstallState: Equatable {
    case idle
    case resolving
    case downloading(progress: Double, downloaded: Int64, total: Int64)
    case verifying
    case installed
    case error(String, canRetry: Bool)
    /// Install was refused because the model is gated and no valid HF token is set.
    /// Distinct from `.error` so the UI can route the user to the token entry in Settings.
    case needsAuth(String)

    var isActive: Bool {
        switch self {
        case .idle, .installed, .error, .needsAuth: false
        default: true
        }
    }
}

@Observable
final class InstallManager {
    /// MoC-5-1: injectable so tests can point storage at a temp directory rather than the
    /// real `Application Support/AI Browser/`. `ModelStore` stays the one place per-model
    /// paths are built — every path below routes through it, never hand-rolled here.
    private let store: ModelStore
    private let modelsDir: URL
    private let downloadsDir: URL
    private let installedURL: URL
    private let session: URLSession
    /// KG-1: the session the file-listing API calls (`resolveFiles`) use. `URLSession.shared` in the app; a test hands in one
    /// with a stub `URLProtocol` so an install can be driven end to end with no network.
    private let apiSession: URLSession
    private let pinnedComponents: (String) -> [PinnedComponent]?
    /// MoC-5-4: download tracking is keyed by **repo** slug, not card id — one physical
    /// download per repo, however many cards are watching it. `modelStates` (below) stays
    /// card-keyed for the UI; `setState(_:forRepo:)` fans a repo-level update out to every
    /// card in `cardIDsByRepo[repo]`.
    private var downloadTasksByRepo: [String: Task<Void, Never>] = [:]
    /// Every catalog card id currently interested in a repo — refreshed on each `install`
    /// call. Lets one download's progress reach every card naming the same repo, and lets a
    /// second `install` for a sibling card join an in-flight download instead of starting a
    /// duplicate.
    private var cardIDsByRepo: [String: Set<String>] = [:]

    var modelStates: [String: InstallState] = [:]
    var onInstallComplete: ((String) -> Void)?

    init(store: ModelStore = .shared, session: URLSession? = nil, apiSession: URLSession = .shared,
         pinnedComponents: @escaping (String) -> [PinnedComponent]? = ModelFileSelector.pinnedComponents(for:)) {
        self.store = store
        self.apiSession = apiSession
        self.pinnedComponents = pinnedComponents
        modelsDir = store.modelsDirectory
        downloadsDir = store.downloadsDirectory
        installedURL = store.installedRegistryURL

        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 30
        config.timeoutIntervalForResource = 3600
        self.session = session ?? URLSession(configuration: config)

        do {
            try FileManager.default.createDirectory(at: modelsDir, withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: downloadsDir, withIntermediateDirectories: true)
            print("[Install] Storage ready: \(modelsDir.path)")
        } catch {
            print("[Install] Storage init failed: \(error.localizedDescription)")
        }
    }

    // MARK: - Public

    func install(_ model: ModelEntry, onComplete: @escaping (String) -> Void = { _ in }) {
        // A model held back from Install (a `ModelSupport` gap) may still install here only through its pinned components,
        // never by listing the whole repository. TRELLIS.2 is no longer held back (AM5); its pins are what keep RMBG-2.0
        // out (`Trellis2CatalogTests.thePinnedInstallNeverIncludesRMBG`).
        guard ModelSupport.installationUnavailableReason(for: model) == nil || pinnedComponents(model.hfModelId) != nil
        else { return }
        if pinnedComponents(model.hfModelId) != nil,
           modelStates[model.id] == .installed, !hasCompleteInstall(model.hfModelId) {
            modelStates[model.id] = .idle
        }
        guard !modelStates.keys.contains(model.id) || modelStates[model.id] == .idle
                || isError(model.id) || isNeedsAuth(model.id) else { return }

        let repo = ModelStore.repoSlug(for: model.hfModelId)
        cardIDsByRepo[repo, default: []].insert(model.id)

        // MoC-5-FIX-2: the repo's files are already on disk — a sibling card sharing this
        // download installed them (MoC-6), or this card did in an earlier session and the
        // in-memory state was lost. Mark installed and fire completion; never re-fetch bytes
        // that are already present. Defence in depth: independent of how the read path
        // resolves the marker, so it holds even if that path regresses again.
        if hasCompleteInstall(model.hfModelId) {
            modelStates[model.id] = .installed
            onComplete(model.id)
            return
        }

        // MoC-5-4: another card is already downloading this repo — join it rather than
        // starting a duplicate. Mirror whichever state that download is currently in;
        // every future update for `repo` fans out to every id in `cardIDsByRepo[repo]`,
        // this one now included.
        if downloadTasksByRepo[repo] != nil {
            if let watcherState = cardIDsByRepo[repo]?
                .first(where: { $0 != model.id })
                .flatMap({ modelStates[$0] }) {
                modelStates[model.id] = watcherState
            }
            return
        }

        // Pre-flight: refuse to start a download that can't fit on disk, rather than
        // failing partway through after writing gigabytes of temp files.
        if let diskError = DiskSpace.preflightError(
            downloadSizeGB: model.downloadSizeGB,
            availableDiskGB: currentAvailableDiskGB()
        ) {
            setState(.error(diskError, canRetry: true), forRepo: repo)
            return
        }

        setState(.resolving, forRepo: repo)
        let token = UUID()
        downloadTokens[repo] = token
        let task = Task { await downloadModel(model, repo: repo, token: token, onComplete: onComplete) }
        downloadTasksByRepo[repo] = task
    }

    /// Free space (GB) on the volume that holds the models directory. Measured fresh at
    /// install time so the check reflects current conditions, not a stale launch reading.
    private func currentAvailableDiskGB() -> Double {
        let free = try? modelsDir.resourceValues(forKeys: [.volumeAvailableCapacityKey])
            .volumeAvailableCapacity
        return Double(free ?? 0) / 1_000_000_000.0
    }

    /// MoC-5-4: writes `state` into every card currently watching `repo` — one download's
    /// progress reaching every card that shares it.
    private func setState(_ state: InstallState, forRepo repo: String, token: UUID? = nil) {
        // MT4-7-FIX-4 (D): a progress update queued by a download that was since cancelled (or replaced) must not overwrite the
        // state `cancel` set: it used to leave Browse showing the model downloading, frozen at the last byte count.
        if let token, !isCurrent(repo: repo, token: token) { return }
        for cardID in cardIDsByRepo[repo] ?? [] {
            modelStates[cardID] = state
        }
    }

    /// The token of the download now running for each repo; a download whose token is no longer here was cancelled or replaced.
    private var downloadTokens: [String: UUID] = [:]

    private func isCurrent(repo: String, token: UUID) -> Bool { downloadTokens[repo] == token }

    /// Forget the download's task, but only if it is still the current one (a stale task must not clear a newer download).
    private func clearTask(forRepo repo: String, token: UUID) {
        guard isCurrent(repo: repo, token: token) else { return }
        downloadTasksByRepo[repo] = nil
        downloadTokens[repo] = nil
    }

    func cancel(_ model: ModelEntry) {
        let repo = ModelStore.repoSlug(for: model.hfModelId)
        downloadTasksByRepo[repo]?.cancel()
        downloadTasksByRepo[repo] = nil
        downloadTokens[repo] = nil
        setState(.idle, forRepo: repo)
        // MoC-5-2: the download's scratch directory is repo-keyed (see `downloadModel`),
        // matching where it was actually written.
        let downloadDir = store.downloadDirectory(forHFModelID: model.hfModelId)
        try? FileManager.default.removeItem(at: downloadDir)
    }

    /// MoC-5-2: reference-counted uninstall. `catalog` + `installedModelIDs` (both readily
    /// available at every real call site — `AppState` always has the live catalog and its
    /// own installed-ids set) are what let this be answered from the catalog alone, per the
    /// backlog's own bar: deleting the repo directory because *this* card was removed would
    /// break every other still-installed card naming the same repo.
    func uninstall(_ model: ModelEntry, catalog: [ModelEntry], installedModelIDs: Set<String>) {
        modelStates[model.id] = .idle
        let repo = ModelStore.repoSlug(for: model.hfModelId)
        let anotherInstalledCardSharesThisRepo = catalog.contains { other in
            other.id != model.id
                && installedModelIDs.contains(other.id)
                && ModelStore.repoSlug(for: other.hfModelId) == repo
        }
        guard !anotherInstalledCardSharesThisRepo else {
            print("[Install] Uninstall \(model.id): another installed card shares \(repo) — directory kept")
            return
        }
        let modelDir = store.directory(forHFModelID: model.hfModelId)
        try? FileManager.default.removeItem(at: modelDir)
        // A loaded Qwen3-VL embedding session for this directory must not outlive its files.
        Task { await Qwen3VLEmbeddingSessions.shared.evict(modelDir) }
        Task { await Qwen3VLRerankEngineCache.shared.evict(directory: modelDir) }
        Task { await DeciderFlashEngineCache.shared.evict(directory: modelDir) }
    }

    /// IM-2: an imported model has no catalog entry and shares its folder with nothing.
    func uninstallImported(_ id: String) {
        guard id.hasPrefix(ModelImporter.idPrefix), !id.contains("/") else { return }
        modelStates[id] = nil
        try? FileManager.default.removeItem(at: store.directory(forModelID: id))
    }

    func isError(_ modelId: String) -> Bool {
        if case .error = modelStates[modelId] { return true }
        return false
    }

    func isNeedsAuth(_ modelId: String) -> Bool {
        if case .needsAuth = modelStates[modelId] { return true }
        return false
    }

    /// MoC-5-FIX-1 (`RSI/DelegateMoCBacklog.md`): the `.installed` marker is *written*
    /// repo-keyed (`downloadModel` → `installedMarker(forHFModelID:)`), so it must be *read*
    /// the same way. `isInstalled` therefore takes the whole `ModelEntry` — for a card whose
    /// id equals its repo slug (38 of 39 shipping entries) this is byte-identical to the old
    /// `forModelID:` lookup; for MoC-6's `Qwen3.5 9B Vision`, whose id deliberately diverges
    /// from the repo slug it shares with the `llm` card, it is the difference between the
    /// card reading "Installed" and it offering a 6 GB re-download of files already on disk.
    func isInstalled(_ model: ModelEntry) -> Bool {
        if pinnedComponents(model.hfModelId) == nil, modelStates[model.id] == .installed {
            return true
        }
        return hasCompleteInstall(model.hfModelId)
    }

    private func hasCompleteInstall(_ repo: String) -> Bool {
        guard FileManager.default.fileExists(atPath: store.installedMarker(forHFModelID: repo).path) else { return false }
        if let components = pinnedComponents(repo) {
            do { try ModelFileSelector.validatePinnedLayout(components, in: store.directory(forHFModelID: repo)) }
            catch { return false }
        }
        return true
    }

    /// MoC-5-FIX-1: resolve each registry id to its HF repo via `catalog` before checking the
    /// marker, matching where `downloadModel` wrote it. `catalog` can be empty — at launch
    /// this runs from `AppState.init()` before `browser.json` is decoded, and
    /// `AppState.loadBrowserData()` re-runs the reconciliation once the catalog exists. An id
    /// absent from the catalog (pulled from `browser.json` in a later release, still on disk)
    /// falls back to the card-keyed path, which is also its repo path since a single-card
    /// entry always has `id == repoSlug(hfModelId)`.
    func loadInstalled(modelIDs: Set<String>, catalog: [ModelEntry]) -> Set<String> {
        let hfModelIDByCardID = Dictionary(
            catalog.map { ($0.id, $0.hfModelId) }, uniquingKeysWith: { first, _ in first })
        var installed = Set<String>()
        for id in modelIDs {
            let complete = hfModelIDByCardID[id].map(hasCompleteInstall)
                ?? FileManager.default.fileExists(atPath: store.installedMarker(forModelID: id).path)
            if complete {
                installed.insert(id)
                modelStates[id] = .installed
            } else {
                print("[Registry] Stale entry \(id): install missing or incomplete")
            }
        }
        print("[Registry] loadInstalled: \(installed.count)/\(modelIDs.count) verified")
        return installed
    }

    /// WW3-1-FIX-1: the ids a **flow** may treat as installed — the one rule, so flows agree with Browse
    /// (`isInstalled`). A cataloged card is ready when it is registered *or* its repo's `.installed` marker exists,
    /// whichever card installed it. Two catalog cards can share one download (`Gemma 4 E4B` / `…-vision`,
    /// `Qwen3.5-9B-MLX-4bit` / `…-vision`, MoC-5) but `installed.json` registers only the card that was installed, so
    /// asking the registry alone left the sibling `.needsDownload` ("Install Required Models") beside a Browse card
    /// reading "Installed".
    ///
    /// **Read-only, and not what `uninstall` consults.** `AppState.installedModelIDs` (the registry) stays the
    /// reference count (MoC-5-2): putting a marker-derived sibling in *that* set would make a shared download
    /// undeletable. This returns a new set for the readers (preflight, executor) and never writes one.
    func readyModelIDs(registered: Set<String>, catalog: [ModelEntry]) -> Set<String> {
        var ready = registered
        for card in catalog {
            if pinnedComponents(card.hfModelId) != nil && !hasCompleteInstall(card.hfModelId) {
                ready.remove(card.id)
            } else if !ready.contains(card.id) && hasCompleteInstall(card.hfModelId) {
                ready.insert(card.id)
            }
        }
        return ready
    }

    // MARK: - Download Logic

    /// `repo` is the slug `install` already computed — threaded through rather than
    /// recomputed, and used for every `modelStates` update (`setState(_:forRepo:)`) so a
    /// download started by one card reaches every card watching the same repo (MoC-5-4).
    private func downloadModel(_ model: ModelEntry, repo: String, token: UUID, onComplete: @escaping (String) -> Void) async {
        let modelId = model.id
        let hfModelId = model.hfModelId
        let variant = model.variants?.first?.hfModelId ?? hfModelId

        print("[Install] Starting download for \(model.displayName) → \(variant)")

        do {
            let plan = try await downloadPlan(for: variant, modelID: hfModelId)
            guard !plan.isEmpty else {
                await MainActor.run {
                    setState(.error("No downloadable files found", canRetry: false), forRepo: repo, token: token)
                    clearTask(forRepo: repo, token: token)
                }
                return
            }

            // MT4-7-FIX-4 (D): a download cancelled while its files were being resolved must not come back.
            guard !Task.isCancelled, await MainActor.run(body: { isCurrent(repo: repo, token: token) }) else { return }
            await MainActor.run {
                setState(.downloading(progress: 0, downloaded: 0, total: 1), forRepo: repo, token: token)
            }

            // 2. Create download directory. MoC-5-2: repo-keyed (not card-keyed) so two
            // cards naming the same repo (MoC-6) land in the same place.
            let downloadDir = store.downloadDirectory(forHFModelID: hfModelId)
            if FileManager.default.fileExists(atPath: downloadDir.path) {
                try FileManager.default.removeItem(at: downloadDir)
            }
            try FileManager.default.createDirectory(at: downloadDir, withIntermediateDirectories: true)
            print("[Install] Download dir: \(downloadDir.path)")

            var downloadedSoFar: Int64 = 0
            var totalExpectedSoFar: Int64 = 0
            var tempFiles: [(file: HFRemoteFile, localURL: URL)] = []

            for (entryIndex, entry) in plan.enumerated() {
                guard !Task.isCancelled else { return }
                let file = entry.file
                let localName = entry.subdir + file.filename
                guard let downloadURL = buildDownloadURL(model: entry.repo, filename: file.filename, revision: entry.component?.revision ?? "main") else {
                    await MainActor.run {
                        setState(.error("Invalid URL for \(file.filename)", canRetry: false), forRepo: repo, token: token)
                        clearTask(forRepo: repo, token: token)
                    }
                    return
                }
                print("[Install] Downloading \(file.filename) from \(downloadURL.absoluteString)")
                let localURL = downloadDir.appendingPathComponent(localName)

                // Track this file's bytes separately
                var fileBytesExpected: Int64 = file.size
                // Catalog sizes of files not yet started, so the total denominator stays stable.
                let remainingCatalogSize = plan.dropFirst(entryIndex + 1).reduce(0) { $0 + $1.file.size }

                do {
                    let (tempURL, response) = try await session.download(from: downloadURL) { bytesWritten, totalExpected in
                        if totalExpected > 0 { fileBytesExpected = totalExpected }
                        let total = totalExpectedSoFar + max(fileBytesExpected, totalExpected) + remainingCatalogSize
                        let downloaded = downloadedSoFar + bytesWritten
                        Task { @MainActor in
                            self.setState(.downloading(
                                progress: DownloadProgress.fraction(downloaded: downloaded, total: total),
                                downloaded: downloaded,
                                total: max(total, 1)
                            ), forRepo: repo, token: token)
                        }
                    }
                    if let component = entry.component {
                        do {
                            try await component.verify(at: tempURL)
                        } catch {
                            try? FileManager.default.removeItem(at: tempURL)
                            throw error
                        }
                    }
                    // Get actual file size from response if API didn't provide it
                    let actualSize: Int64 = {
                        if file.size > 0 { return file.size }
                        if let httpResponse = response as? HTTPURLResponse,
                           let contentLength = httpResponse.value(forHTTPHeaderField: "Content-Length"),
                           let size = Int64(contentLength) { return size }
                        return (try? FileManager.default.attributesOfItem(atPath: tempURL.path)[.size] as? Int64) ?? file.size
                    }()
                    // Ensure the destination directory exists, including nested paths for
                    // files in subfolders (e.g. Kokoro's `voices/af_heart.safetensors`).
                    try FileManager.default.createDirectory(
                        at: localURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                    if FileManager.default.fileExists(atPath: localURL.path) {
                        try FileManager.default.removeItem(at: localURL)
                    }
                    // Copy from temp to destination (moveItem can fail across sandbox boundaries)
                    try FileManager.default.copyItem(at: tempURL, to: localURL)
                    try FileManager.default.removeItem(at: tempURL)
                    downloadedSoFar += actualSize
                    totalExpectedSoFar += fileBytesExpected > 0 ? fileBytesExpected : actualSize
                    tempFiles.append((HFRemoteFile(filename: file.filename, size: actualSize), localURL))
                } catch {
                    if Task.isCancelled { return }
                    let msg = error.localizedDescription
                    print("[Install] Download failed: \(msg)")
                    await MainActor.run {
                        setState(.error(msg, canRetry: true), forRepo: repo, token: token)
                        clearTask(forRepo: repo, token: token)
                    }
                    return
                }
            }

            // 4. Verify
            await MainActor.run { setState(.verifying, forRepo: repo, token: token) }
            guard verifyFiles(tempFiles) else {
                await MainActor.run {
                    setState(.error("File verification failed", canRetry: true), forRepo: repo, token: token)
                    clearTask(forRepo: repo, token: token)
                }
                return
            }

            if let components = pinnedComponents(hfModelId) {
                try ModelFileSelector.validatePinnedLayout(components, in: downloadDir)
                for name in ModelFileSelector.bundledNotices(for: hfModelId) {
                    guard let source = RuntimeResources.url(forResource: name + "-LICENSE", withExtension: "txt") else {
                        throw InstallError.downloadFailed("Missing bundled license for " + name)
                    }
                    try FileManager.default.copyItem(at: source, to: downloadDir.appendingPathComponent(source.lastPathComponent))
                }
            }
            try Task.checkCancellation()

            // 5. Atomic move. MoC-5-2: repo-keyed final directory and marker — this is the
            // one place a model's actual weights land, so it must match `isInstalled`/
            // `uninstall`'s repo-path resolution.
            let modelDir = store.directory(forHFModelID: hfModelId)
            if FileManager.default.fileExists(atPath: modelDir.path) {
                try FileManager.default.removeItem(at: modelDir)
            }
            try FileManager.default.copyItem(at: downloadDir, to: modelDir)
            try FileManager.default.removeItem(at: downloadDir)
            FileManager.default.createFile(atPath: store.installedMarker(forHFModelID: hfModelId).path, contents: nil)

            print("[Install] Success: \(model.displayName)")
            await MainActor.run {
                setState(.installed, forRepo: repo, token: token)
                clearTask(forRepo: repo, token: token)
                // MoC-5-4: one `onComplete` closure exists per repo-download (the
                // originating `install` call's) — invoke it once per card watching this
                // repo, so every sibling's `AppState.installedModelIDs` picks it up, not
                // only the card that happened to start the download.
                for cardID in cardIDsByRepo[repo] ?? [modelId] {
                    onComplete(cardID)
                }
            }

        } catch InstallError.needsAuth {
            print("[Install] Gated model — needs HF token: \(modelId)")
            await MainActor.run {
                setState(.needsAuth(
                    "This model is gated. Add a HuggingFace token in Settings, then retry."), forRepo: repo, token: token)
                clearTask(forRepo: repo, token: token)
            }
        } catch {
            if Task.isCancelled { return }
            print("[Install] Error: \(error.localizedDescription)")
            await MainActor.run {
                setState(.error(error.localizedDescription, canRetry: true), forRepo: repo, token: token)
                clearTask(forRepo: repo, token: token)
            }
        }
    }

    private struct DownloadPlanEntry {
        let file: HFRemoteFile
        let repo: String
        let subdir: String
        var component: PinnedComponent? = nil
    }

    private func downloadPlan(for variant: String, modelID: String) async throws -> [DownloadPlanEntry] {
        if let components = pinnedComponents(modelID) {
            return components.map { component in
                DownloadPlanEntry(file: HFRemoteFile(filename: component.path, size: component.bytes),
                                  repo: component.repository, subdir: "", component: component)
            }
        }
        let files = try await resolveFiles(for: variant)
        guard !files.isEmpty else { return [] }
        var plan = files.map { DownloadPlanEntry(file: $0, repo: variant, subdir: "") }
        for companion in ModelFileSelector.companionRepos(for: modelID) {
            let files = try await resolveFiles(for: companion.repository, only: companion.only)
            plan += files.map { DownloadPlanEntry(file: $0, repo: companion.repository, subdir: companion.subfolder) }
        }
        return plan
    }

    private func buildDownloadURL(model: String, filename: String, revision: String) -> URL? {
        var components = URLComponents()
        components.scheme = "https"
        components.host = "huggingface.co"
        components.path = "/\(model)/resolve/\(revision)/\(filename)"
        return components.url
    }

    // MARK: - HF API

    private func resolveFiles(for modelId: String, only: [String]? = nil) async throws -> [HFRemoteFile] {
        var components = URLComponents()
        components.scheme = "https"
        components.host = "huggingface.co"
        components.path = "/api/models/\(modelId)"
        guard let apiURL = components.url else {
            throw InstallError.downloadFailed("Invalid API URL for \(modelId)")
        }
        print("[Install] Resolving files from \(apiURL.absoluteString)")
        var request = URLRequest(url: apiURL)
        request.setValue("ai-browser/1.0", forHTTPHeaderField: "User-Agent")

        if let token = KeychainHelper.getToken() {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }

        let (data, response) = try await apiSession.data(for: request)

        if let httpResponse = response as? HTTPURLResponse,
           let statusError = InstallError.fromHTTPStatus(httpResponse.statusCode, modelId: modelId) {
            throw statusError
        }

        struct SiblingInfo: Codable {
            let rfilename: String
            let size: Int64?
        }
        struct ModelInfoResponse: Codable {
            let siblings: [SiblingInfo]
        }

        let info = try JSONDecoder().decode(ModelInfoResponse.self, from: data)

        // Which files to download is pure, unit-tested logic (see `ModelFileSelector`).
        let sizeByName = Dictionary(
            info.siblings.map { ($0.rfilename, $0.size ?? 0) }, uniquingKeysWith: { first, _ in first })
        let selected: [String]
        if let only {
            // KG-1: an exact-name companion. A missing file fails the install by name rather than installing a partial companion.
            let missing = only.filter { sizeByName[$0] == nil }
            guard missing.isEmpty else {
                throw InstallError.downloadFailed("\(modelId) is missing \(missing.joined(separator: ", "))")
            }
            selected = only
        } else {
            selected = ModelFileSelector.filesToDownload(siblings: info.siblings.map(\.rfilename), forModel: modelId)
        }
        var files = selected.map { HFRemoteFile(filename: $0, size: sizeByName[$0] ?? 0) }

        // Sort: small metadata first, large weights (.safetensors) last.
        files.sort { f1, f2 in
            let w1 = f1.filename.lowercased().hasSuffix(".safetensors")
            let w2 = f2.filename.lowercased().hasSuffix(".safetensors")
            if w1 != w2 { return !w1 }
            return f1.size < f2.size
        }

        return files
    }

    private func verifyFiles(_ files: [(file: HFRemoteFile, localURL: URL)]) -> Bool {
        for (file, localURL) in files {
            guard FileManager.default.fileExists(atPath: localURL.path) else { return false }
            let attrs = try? FileManager.default.attributesOfItem(atPath: localURL.path)
            let actualSize = (attrs?[.size] as? Int64) ?? 0
            if file.size > 0 && abs(actualSize - file.size) > 1024 { return false }
        }
        return true
    }

    // MARK: - Installed Registry

    /// `imported` records are written back as they are: nothing else holds an imported model's name and origin.
    func saveRegistry(installedIDs: Set<String>, browserData: BrowserData?, imported: [String: InstalledModel] = [:]) {
        let catalog = browserData?.domains.flatMap { $0.allModels } ?? []
        let entryByID = Dictionary(catalog.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        var models: [String: InstalledModel] = [:]
        var found = 0
        for id in installedIDs {
            // MoC-5-FIX-1: the marker, the model directory and the recorded `path` all resolve
            // by repo — the slug the files were actually written under. `id` itself for a card
            // not in the catalog (which is also its own repo path).
            let repoID = entryByID[id].map { ModelStore.repoSlug(for: $0.hfModelId) } ?? id
            let marker = store.installedMarker(forModelID: repoID)
            guard FileManager.default.fileExists(atPath: marker.path) else {
                print("[Registry] Marker not found for \(id) at \(marker.path)")
                continue
            }
            found += 1
            if let record = imported[id] {
                models[id] = record
                continue
            }
            let modelDir = store.directory(forModelID: repoID)
            let totalSize = (try? FileManager.default.contentsOfDirectory(at: modelDir, includingPropertiesForKeys: [.fileSizeKey], options: .skipsHiddenFiles))?
                .compactMap { try? $0.resourceValues(forKeys: [.fileSizeKey]).fileSize }
                .reduce(0, +) ?? 0

            let entry = entryByID[id]
            models[id] = InstalledModel(
                installedAt: ISO8601DateFormatter().string(from: Date()),
                variant: entry?.variants?.first?.hfModelId ?? entry?.hfModelId ?? id,
                path: "models/\(repoID)",
                sizeBytes: totalSize
            )
        }

        let registry = InstalledModels(version: 1, models: models)
        do {
            let data = try JSONEncoder().encode(registry)
            try data.write(to: installedURL)
            print("[Registry] Saved \(found)/\(installedIDs.count) models to \(installedURL.path)")
        } catch {
            print("[Registry] Failed to save: \(error.localizedDescription)")
        }
    }
}

// MARK: - Supporting Types

struct HFRemoteFile {
    let filename: String
    let size: Int64
}

/// Pure disk-space pre-flight logic. Kept free of any I/O so it can be unit-tested
/// directly (see RSI/evals/eval-plan.md, gate G2).
enum DiskSpace {
    /// Installing copies the downloaded files from the temp `downloads/` dir into the
    /// `models/` dir before deleting the temp copy, so peak usage is ~2× the download size.
    static let installOverheadMultiplier = 2.0
    /// Extra headroom so we never fill the volume to the brim.
    static let safetyBufferGB = 2.0

    /// Total free space (GB) needed to install a model of the given download size.
    static func requiredGB(downloadSizeGB: Double) -> Double {
        downloadSizeGB * installOverheadMultiplier + safetyBufferGB
    }

    /// Returns a user-facing error message if `availableDiskGB` is insufficient, else `nil`.
    static func preflightError(downloadSizeGB: Double, availableDiskGB: Double) -> String? {
        let required = requiredGB(downloadSizeGB: downloadSizeGB)
        guard availableDiskGB < required else { return nil }
        return String(
            format: "Not enough disk space — this model needs about %.1f GB free (%.1f GB to download), but only %.1f GB is available.",
            required, downloadSizeGB, availableDiskGB
        )
    }
}

/// Pure progress-fraction math for the download UI. `downloaded` can transiently exceed
/// `total` because `total` is estimated and revised mid-download, so the ratio is clamped
/// into the 0...1 range SwiftUI's `ProgressView(value:)` requires (avoids an out-of-bounds
/// runtime warning). Kept I/O-free for unit testing (see RSI/evals/eval-plan.md, gate G2).
enum DownloadProgress {
    static func fraction(downloaded: Int64, total: Int64) -> Double {
        guard total > 0 else { return 0 }
        return min(max(Double(downloaded) / Double(total), 0), 1)
    }
}

enum InstallError: LocalizedError {
    case needsAuth
    case modelNotFound(String)
    case downloadFailed(String)

    var errorDescription: String? {
        switch self {
        case .needsAuth:
            return "This model requires a HuggingFace token."
        case .modelNotFound(let id):
            return "Model not found: \(id)"
        case .downloadFailed(let msg):
            return "Download failed: \(msg)"
        }
    }

    /// Maps an HF API HTTP status code to the install error it represents, or `nil` if the
    /// status isn't one we special-case. Pure (no I/O) so it can be unit-tested directly
    /// (see RSI/evals/eval-plan.md, gate G2). 401/403 → gated model needs a token.
    static func fromHTTPStatus(_ code: Int, modelId: String) -> InstallError? {
        switch code {
        case 401, 403: return .needsAuth
        case 404: return .modelNotFound(modelId)
        default: return nil
        }
    }
}

// MARK: - URLSession + Progress

extension URLSession {
    func download(from url: URL, progress: @escaping (Int64, Int64) -> Void) async throws -> (URL, URLResponse) {
        var request = URLRequest(url: url)
        request.setValue("ai-browser/1.0", forHTTPHeaderField: "User-Agent")
        if let token = KeychainHelper.getToken() {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }

        // Create a safe temp directory that won't be cleaned up
        let safeDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: safeDir, withIntermediateDirectories: true)

        let delegate = ProgressDelegate(onProgress: progress, safeDir: safeDir)
        // KG-1: this builds its own session (the delegate carries the progress), so it must carry the receiver's `protocolClasses`
        // or a test's stub `URLProtocol` would be bypassed and the install would reach the real network. `nil` in the app.
        let downloadConfiguration = URLSessionConfiguration.default
        downloadConfiguration.protocolClasses = configuration.protocolClasses
        let downloadSession = URLSession(configuration: downloadConfiguration, delegate: delegate, delegateQueue: nil)
        let task = downloadSession.downloadTask(with: request)

        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                delegate.onComplete = { location, response in
                    continuation.resume(returning: (location, response))
                }
                delegate.onError = { error in
                    try? FileManager.default.removeItem(at: safeDir)
                    continuation.resume(throwing: error)
                }
                task.resume()
            }
        } onCancel: {
            task.cancel()
        }
    }
}

private final class ProgressDelegate: NSObject, URLSessionDownloadDelegate {
    let onProgress: (Int64, Int64) -> Void
    let safeDir: URL
    var onComplete: ((URL, URLResponse) -> Void)?
    var onError: ((Error) -> Void)?

    init(onProgress: @escaping (Int64, Int64) -> Void, safeDir: URL) {
        self.onProgress = onProgress
        self.safeDir = safeDir
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didWriteData bytesWritten: Int64, totalBytesWritten: Int64,
                    totalBytesExpectedToWrite: Int64) {
        onProgress(totalBytesWritten, totalBytesExpectedToWrite)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didFinishDownloadingTo location: URL) {
        // Copy to safe location before URLSession deletes the temp file
        let dest = safeDir.appendingPathComponent(location.lastPathComponent)
        do {
            try FileManager.default.copyItem(at: location, to: dest)
            onComplete?(dest, downloadTask.response ?? URLResponse())
        } catch {
            onError?(error)
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask,
                    didCompleteWithError error: Error?) {
        if let error = error {
            onError?(error)
        }
    }
}

// MARK: - Keychain Helper

/// KEY-1 (`RSI/DelegateOffMachineBacklog.md` §0 is the owner approval for this Keychain
/// change, cited per `policies.md`) — generalized from one hardcoded HF-token account to
/// `account:`-parameterized `get`/`save`/`delete`, so Phase RM's provider keys (Registry §7 /
/// decision M6: a manifest names its key **by reference**, the key lives in machine config,
/// never in a manifest and never in a flow) use the same three functions under
/// `account: providerAccount(name)`. The three original functions are now thin wrappers —
/// every existing call site (`InstallManager`) is unchanged.
///
/// `nonisolated` (KEY-3): Security framework calls are thread-safe C APIs with no
/// main-actor affinity of their own — the project's default `MainActor` isolation was
/// never load-bearing here, just the ambient default. Making it explicit lets
/// `ProviderCredential.readiness` (FlowKit, itself `nonisolated`) call straight through
/// without an actor hop; every existing call site (`SettingsView`, `MainActor`) still
/// compiles unchanged, since a `MainActor` context can always call a `nonisolated` func.
nonisolated enum KeychainHelper {
    private static let service = "com.ai-browser"
    /// Internal (not private) so a test can pin the wrappers' default account without ever
    /// reading the developer's real token.
    static let hfAccount = "huggingface-token"

    /// Registry §7 / M6's Swift equivalent of `$CATFLOW_KEY_<NAME>`: the Keychain account a
    /// provider manifest's `"credentials": "<name>"` reference resolves to.
    static func providerAccount(_ name: String) -> String { "provider-\(name)" }

    // MARK: - Data-protection keychain (KC-3)

    /// `errSecMissingEntitlement`: the binary isn't signed with what the data-protection
    /// keychain needs (an ad-hoc "Sign to Run Locally" build hits this).
    static let missingEntitlementStatus: OSStatus = -34018
    private static let sawMissingEntitlement = OSAllocatedUnfairLock(initialState: false)

    /// True once any query has failed with `errSecMissingEntitlement` this launch. Settings
    /// surfaces it once — it must never read as "no key set".
    static var hasEntitlementFailure: Bool { sawMissingEntitlement.withLock { $0 } }

    private static func note(_ status: OSStatus) {
        if status == missingEntitlementStatus { sawMissingEntitlement.withLock { $0 = true } }
    }

    /// The item's identity in the data-protection keychain (no per-item ACL, so no prompt and
    /// nothing for a rebuild to invalidate).
    private static func dpQuery(_ account: String) -> [String: Any] {
        [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecUseDataProtectionKeychain as String: true,
        ]
    }

    /// The same item in the legacy file-based login keychain — read only to migrate. The flag
    /// must be an explicit `false`: a query that omits it also matches data-protection items,
    /// so "delete the legacy copy" would delete the item we just stored.
    private static func legacyQuery(_ account: String) -> [String: Any] {
        [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecUseDataProtectionKeychain as String: false,
        ]
    }

    // Per-account "legacy lookup is finished" flag (G-KC-A (a): lazy migration).
    private static func migratedKey(_ account: String) -> String { "keychain.migrated.\(account)" }
    private static func isMigrated(_ account: String) -> Bool {
        UserDefaults.standard.bool(forKey: migratedKey(account))
    }
    private static func markMigrated(_ account: String) {
        UserDefaults.standard.set(true, forKey: migratedKey(account))
    }

    /// Reads the secret. This is the only call that can raise a prompt, and only once per
    /// account: on a data-protection miss it checks the legacy keychain, moves the value across
    /// and deletes the legacy item.
    static func get(account: String) -> String? {
        var query = dpQuery(account)
        query[kSecReturnData as String] = true
        query[kSecMatchLimit as String] = kSecMatchLimitOne
        var item: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &item)
        note(status)
        if status == errSecSuccess, let data = item as? Data {
            return String(data: data, encoding: .utf8)
        }
        guard status == errSecItemNotFound, !isMigrated(account) else { return nil }
        return migrateFromLegacy(account)
    }

    private static func migrateFromLegacy(_ account: String) -> String? {
        var query = legacyQuery(account)
        query[kSecReturnData as String] = true
        query[kSecMatchLimit as String] = kSecMatchLimitOne
        var item: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &item)
        if status == errSecItemNotFound { markMigrated(account); return nil }
        guard status == errSecSuccess, let data = item as? Data,
              let value = String(data: data, encoding: .utf8) else { return nil }   // denied: retry next time
        guard store(data, account: account) else { return value }   // keep the legacy copy if the move failed
        SecItemDelete(legacyQuery(account) as CFDictionary)
        markMigrated(account)
        CredentialPresence.shared.record(account: account, present: true)
        return value
    }

    /// KC-1: presence check that never reads the secret, so it can never raise the ACL prompt
    /// (`RSI/DelegateKeychainBacklog.md` §0). Use this for every "is a key set?" question;
    /// reserve `get` for the moment the secret is actually sent somewhere. Before an account
    /// is migrated, a data-protection miss also asks the legacy keychain — without data — so
    /// the UI still shows "key set".
    static func exists(account: String) -> Bool {
        var query = dpQuery(account)
        query[kSecMatchLimit as String] = kSecMatchLimitOne
        let status = SecItemCopyMatching(query as CFDictionary, nil)
        note(status)
        if status == errSecSuccess { return true }
        guard status == errSecItemNotFound, !isMigrated(account) else { return false }
        var legacy = legacyQuery(account)
        legacy[kSecMatchLimit as String] = kSecMatchLimitOne
        return SecItemCopyMatching(legacy as CFDictionary, nil) == errSecSuccess
    }

    /// Update-then-add, so an existing item is overwritten in place (no delete in between).
    private static func store(_ data: Data, account: String) -> Bool {
        let update = SecItemUpdate(dpQuery(account) as CFDictionary,
                                   [kSecValueData as String: data] as CFDictionary)
        note(update)
        if update == errSecSuccess { return true }
        guard update == errSecItemNotFound else { return false }
        var add = dpQuery(account)
        add[kSecValueData as String] = data
        let status = SecItemAdd(add as CFDictionary, nil)
        note(status)
        return status == errSecSuccess
    }

    static func save(_ value: String, account: String) {
        // No force-unwrap on the UTF-8 conversion (project convention) — a value that
        // somehow fails to encode is simply not saved, rather than crashing.
        guard let data = value.data(using: .utf8) else { return }
        let stored = store(data, account: account)
        if stored, !isMigrated(account) {
            // The new value supersedes any legacy copy; drop it so it can't resurface.
            SecItemDelete(legacyQuery(account) as CFDictionary)
            markMigrated(account)
        }
        CredentialPresence.shared.record(account: account, present: stored)
    }

    static func delete(account: String) {
        let status = SecItemDelete(dpQuery(account) as CFDictionary)
        note(status)
        if !isMigrated(account) {
            SecItemDelete(legacyQuery(account) as CFDictionary)
            markMigrated(account)
        }
        CredentialPresence.shared.record(account: account, present: false)
    }

    // MARK: - Back-compat wrappers — every existing call site is unchanged

    // `account:` defaults to the HF item; it exists so tests can exercise the wrappers
    // against a throwaway account (KC-1.3).
    static func getToken(account: String = hfAccount) -> String? { get(account: account) }
    static func hasToken(account: String = hfAccount) -> Bool { CredentialPresence.shared.isPresent(account: account) }
    static func saveToken(_ token: String, account: String = hfAccount) { save(token, account: account) }
    static func deleteToken(account: String = hfAccount) { delete(account: account) }
}

// MARK: - Credential presence cache

/// KC-2 (`RSI/DelegateKeychainBacklog.md`): an in-memory answer to "is a key set?", so render
/// paths (`TaskModels.providerModels` → `ProviderCredential.readiness`, `WebSearchProvider.resolve`,
/// the Settings rows) cost a set lookup instead of a Keychain call on every evaluation.
///
/// Populated lazily per account via `KeychainHelper.exists` (never reads the secret), and kept
/// current by `KeychainHelper.save`/`delete` — the only writers — so a key added mid-session
/// still flips the model picker. A key changed outside the app (Keychain Access) is not seen
/// until relaunch or `invalidate`.
nonisolated final class CredentialPresence: Sendable {
    static let shared = CredentialPresence(probe: { KeychainHelper.exists(account: $0) })

    private let probe: @Sendable (String) -> Bool
    private let known = OSAllocatedUnfairLock<[String: Bool]>(initialState: [:])

    /// `probe` is the Keychain query; injectable so a test can count how often it is hit.
    init(probe: @escaping @Sendable (String) -> Bool) { self.probe = probe }

    func isPresent(account: String) -> Bool {
        if let cached = known.withLock({ $0[account] }) { return cached }
        let present = probe(account)
        known.withLock { $0[account] = present }
        return present
    }

    func record(account: String, present: Bool) {
        known.withLock { $0[account] = present }
    }

    /// Forget one account (or all) so the next `isPresent` re-queries.
    func invalidate(account: String? = nil) {
        known.withLock { state in
            if let account { state[account] = nil } else { state.removeAll() }
        }
    }
}
