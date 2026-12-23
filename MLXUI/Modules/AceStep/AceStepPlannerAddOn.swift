import Foundation
import Observation

// MC6-3: the optional planner language model (`ACE-Step/acestep-5Hz-lm-0.6B`). It is not part of the ACE-Step install: the Run screen's Vocals section offers it
// with an explicit button, and nothing here runs without that button. The three files a run reads go into `<ACE-Step folder>/acestep-5Hz-lm-0.6B/`, so removing
// ACE-Step removes them too. Each file is pinned by commit, size and sha256.

nonisolated enum AceStepPlannerAddOn {
    static let repository = "ACE-Step/acestep-5Hz-lm-0.6B"
    static let revision = "148d8ea0225bdab342ee1ae3a354275ccd60ca80"
    /// The subfolder of the ACE-Step install.
    static let folderName = "acestep-5Hz-lm-0.6B"

    /// What a run reads. The repo's other tokenizer files repeat what `tokenizer.json` holds, and the prompt is plain ChatML, so the template is not needed.
    static let components = [
        PinnedComponent("config.json", bytes: 1_386,
                        sha256: "873ca63808b74e1e008ab950114765553b898b489b9e077e80db83348a118384", repository: repository, revision: revision),
        PinnedComponent("tokenizer.json", bytes: 24_321_939,
                        sha256: "35af56c3f5cb3ea2cc578aa28a8937770981d504f183ac5c8c38baf4bbd4af4d", repository: repository, revision: revision),
        PinnedComponent("model.safetensors", bytes: 1_325_804_024,
                        sha256: "5d92a60806e2e88c04de58ddc6dde93f2bc8f1336162b3ad5853886c9bcc6b82", repository: repository, revision: revision),
    ]

    static var downloadBytes: Int64 { components.reduce(0) { $0 + $1.bytes } }
    static var downloadGB: Double { Double(downloadBytes) / 1e9 }

    static func folder(in modelDirectory: URL) -> URL { modelDirectory.appendingPathComponent(folderName, isDirectory: true) }

    /// Every file is there at its pinned size. The hashes were checked before the folder was moved into place.
    static func isInstalled(in modelDirectory: URL, components: [PinnedComponent] = components) -> Bool {
        let folder = folder(in: modelDirectory)
        return components.allSatisfy { component in
            let path = folder.appendingPathComponent(component.path).path
            return (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? Int64) == component.bytes
        }
    }

    static func downloadURL(_ component: PinnedComponent) -> URL? {
        URL(string: "https://huggingface.co/\(component.repository)/resolve/\(component.revision)/\(component.path)")
    }
}

/// The planner's download state, shared by every ACE-Step Run window: closing the window does not lose a running download. `install` is called by the button only.
@MainActor
@Observable
final class AceStepPlannerInstaller {
    enum State: Equatable {
        case notInstalled
        case downloading(downloaded: Int64, total: Int64)
        case verifying
        case installed
        case failed(String)
    }

    /// The installed ACE-Step model's planner.
    static let shared = AceStepPlannerInstaller()

    private(set) var state: State = .notInstalled
    var isInstalled: Bool { state == .installed }
    var isBusy: Bool {
        switch state {
        case .downloading, .verifying: return true
        default: return false
        }
    }

    private let store: ModelStore
    private let session: URLSession
    private let components: [PinnedComponent]
    private let availableDiskGB: @Sendable (URL) -> Double
    private let hfModelID = "ACE-Step/Ace-Step1.5"
    private var task: Task<Void, Never>?
    private var token = UUID()

    init(store: ModelStore = .shared, session: URLSession = .shared, components: [PinnedComponent] = AceStepPlannerAddOn.components,
         availableDiskGB: @escaping @Sendable (URL) -> Double = AceStepPlannerInstaller.freeDiskGB) {
        self.store = store
        self.session = session
        self.components = components
        self.availableDiskGB = availableDiskGB
        refresh()
    }

    private var modelDirectory: URL { store.directory(forHFModelID: hfModelID) }
    private var scratch: URL { store.downloadDirectory(forModelID: ModelStore.repoSlug(for: AceStepPlannerAddOn.repository)) }

    /// Reads the disk: the folder may have gone with ACE-Step since the last look. A running download and a shown error are left alone.
    func refresh() {
        guard !isBusy else { return }
        if AceStepPlannerAddOn.isInstalled(in: modelDirectory, components: components) {
            state = .installed
        } else if case .failed = state {
            return
        } else {
            state = .notInstalled
        }
    }

    /// The button. Downloads the pinned files, checks each one, then moves the finished folder into the ACE-Step install in one step.
    func install() {
        guard !isBusy, !isInstalled else { return }
        let total = components.reduce(Int64(0)) { $0 + $1.bytes }
        if let problem = DiskSpace.preflightError(downloadSizeGB: Double(total) / 1e9, availableDiskGB: availableDiskGB(store.modelsDirectory)) {
            state = .failed(problem)
            return
        }
        state = .downloading(downloaded: 0, total: total)
        let mine = UUID()
        token = mine
        task = Task { [weak self] in
            do {
                try await self?.download(total: total, token: mine)
                self?.end(.installed, token: mine)
            } catch {
                self?.end(.failed(error.localizedDescription), token: mine)
            }
        }
    }

    func cancel() {
        guard isBusy else { return }
        token = UUID()   // anything the old task still reports is ignored
        task?.cancel()
        task = nil
        state = .notInstalled
        try? FileManager.default.removeItem(at: scratch)
    }

    /// Waits for the running download to end (tests).
    func finished() async { await task?.value }

    private func end(_ final: State, token mine: UUID) {
        guard token == mine else { return }
        try? FileManager.default.removeItem(at: scratch)
        state = final
        task = nil
    }

    private func check(_ mine: UUID) throws {
        try Task.checkCancellation()
        guard token == mine else { throw CancellationError() }
    }

    private func download(total: Int64, token mine: UUID) async throws {
        let fm = FileManager.default
        let scratch = self.scratch
        if fm.fileExists(atPath: scratch.path) { try fm.removeItem(at: scratch) }
        try fm.createDirectory(at: scratch, withIntermediateDirectories: true)
        var done: Int64 = 0
        for component in components {
            guard let url = AceStepPlannerAddOn.downloadURL(component) else { throw InstallError.downloadFailed("Invalid URL for \(component.path)") }
            let before = done
            let (temporary, response) = try await session.download(from: url) { written, _ in
                Task { @MainActor [weak self] in
                    guard let self, self.token == mine, case .downloading = self.state else { return }
                    self.state = .downloading(downloaded: min(before + written, total), total: total)
                }
            }
            defer { try? fm.removeItem(at: temporary.deletingLastPathComponent()) }   // `download` hands over a folder of its own
            try check(mine)
            if let status = (response as? HTTPURLResponse)?.statusCode, !(200 ..< 300).contains(status) {
                throw InstallError.fromHTTPStatus(status, modelId: component.repository) ?? .downloadFailed("the server answered \(status) for \(component.path)")
            }
            try await component.verify(at: temporary)
            try check(mine)
            try fm.moveOrCopy(temporary, to: scratch.appendingPathComponent(component.path))
            done += component.bytes
        }
        state = .verifying
        // ACE-Step may have been removed while this ran; a planner folder on its own would be an orphan.
        guard fm.fileExists(atPath: store.installedMarker(forHFModelID: hfModelID).path) else {
            throw InstallError.downloadFailed("ACE-Step 1.5 is no longer installed.")
        }
        let destination = AceStepPlannerAddOn.folder(in: modelDirectory)
        if fm.fileExists(atPath: destination.path) { try fm.removeItem(at: destination) }
        try fm.moveItem(at: scratch, to: destination)
    }

    nonisolated static func freeDiskGB(_ url: URL) -> Double {
        let free = try? url.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity
        return Double(free ?? 0) / 1_000_000_000
    }
}

private extension FileManager {
    /// A move, or a copy when the temporary folder is on another volume or outside the sandbox container.
    func moveOrCopy(_ source: URL, to destination: URL) throws {
        do { try moveItem(at: source, to: destination) } catch { try copyItem(at: source, to: destination) }
    }
}
