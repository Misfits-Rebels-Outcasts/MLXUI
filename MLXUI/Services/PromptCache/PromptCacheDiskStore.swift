import CryptoKit
import Foundation

// PC-4 — the prompt cache's disk half: one file per set of opening instructions (system text and tool list).
//
// **Only the system-boundary snapshot is ever saved, never the conversation** (gate F, Boo, 2026-12-24). The owner's limits:
// opt-in and off by default, 4 GB in all, and no write that leaves less than 5 GB free (gate G).
//
// Layout: `ModelStore.promptCacheDirectory/<sha256(model directory)>/<version>-<length>-<sha256(tokens)>.safetensors`.
// The name is the whole index: no text, no token ids. A snapshot is still derived from the instructions, so treat the
// files as private.

/// The user's choice. Off unless they turn it on.
nonisolated enum PromptCacheDiskOption {
    /// Tests swap in an isolated suite.
    nonisolated(unsafe) static var store: UserDefaults = .standard
    static let key = "promptCacheSavesInstructions"

    static var isOn: Bool { store.bool(forKey: key) }
    static func set(_ on: Bool) { store.set(on, forKey: key) }
}

/// The checkpoint `model_type`s that may use the disk (gate H: `qwen3_5` first, each other after its own real-model test).
nonisolated enum PromptCacheDiskAllowlist {
    /// Tests substitute a table to try a family that hasn't earned its place yet.
    nonisolated(unsafe) static var overrideForTesting: Set<String>?
    /// `mistral3`: Ministral 3 3B passed the restore test on 2026-12-24 (journal 2026-902).
    static let allowed: Set<String> = ["qwen3_5", "mistral3"]
    static func allows(_ modelType: String) -> Bool { (overrideForTesting ?? allowed).contains(modelType) }
}

nonisolated enum PromptCacheDiskDefaults {
    static let limitBytes: Int64 = 4_000_000_000
    static let freeFloorBytes: Int64 = 5_000_000_000
    /// Below this, reading the instructions again takes about as long as it is worth (implementer's call).
    static let minimumTokens = 1024
    /// A client whose instructions differ on every request (a clock in them) would write a file each time. After this many
    /// files that nothing asked for again, saving stops until one is reused or the app restarts (implementer's call).
    static let maxUnusedWrites = 3
}

/// Every method is synchronous and serialized: MLX's safetensors writer is not thread-safe.
nonisolated final class PromptCacheDiskStore: @unchecked Sendable {
    struct Match: Equatable, Sendable {
        let url: URL
        let length: Int
    }

    let root: URL
    private let limitBytes: Int64
    private let freeFloorBytes: Int64
    private let minimumTokens: Int
    private let isOn: @Sendable () -> Bool
    private let freeBytes: @Sendable (URL) -> Int64?
    private let lock = NSLock()
    private var unusedWrites: Set<String> = []

    init(root: URL, limitBytes: Int64 = PromptCacheDiskDefaults.limitBytes,
         freeFloorBytes: Int64 = PromptCacheDiskDefaults.freeFloorBytes,
         minimumTokens: Int = PromptCacheDiskDefaults.minimumTokens,
         isOn: @escaping @Sendable () -> Bool = { PromptCacheDiskOption.isOn },
         freeBytes: @escaping @Sendable (URL) -> Int64? = PromptCacheDiskStore.volumeFreeBytes) {
        self.root = root
        self.limitBytes = limitBytes
        self.freeFloorBytes = freeFloorBytes
        self.minimumTokens = minimumTokens
        self.isOn = isOn
        self.freeBytes = freeBytes
    }

    // MARK: Lookup

    /// The longest saved prefix of `prompt` that is longer than `position` and leaves at least one token to process.
    func match(key: PromptCacheModelKey, prompt: [Int], longerThan position: Int) -> Match? {
        lock.lock(); defer { lock.unlock() }
        guard isOn() else { return nil }
        let version = Self.version(of: key)
        var best: Match?
        for file in files(in: folder(for: key.directory)) {
            guard let name = Name(file.url), name.version == version, name.length < prompt.count,
                  Self.digest(prompt[0..<name.length]) == name.digest else { continue }
            // Seen again, whether or not RAM already has it: recent, and worth having written.
            unusedWrites.remove(file.url.lastPathComponent)
            try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: file.url.path)
            if name.length > position, name.length > (best?.length ?? 0) { best = Match(url: file.url, length: name.length) }
        }
        return best
    }

    /// Drops a file that would not load.
    func discard(_ match: Match) {
        lock.lock(); defer { lock.unlock() }
        try? FileManager.default.removeItem(at: match.url)
    }

    // MARK: Save

    /// Saves the snapshot covering exactly `tokens` unless it is there already or a limit says no. `write` gets a temporary
    /// URL; the file appears under its real name only when complete. Never throws: a request does not fail over its cache.
    @discardableResult
    func save(key: PromptCacheModelKey, tokens: ArraySlice<Int>, bytes: Int64, write: (URL) throws -> Void) -> Bool {
        lock.lock(); defer { lock.unlock() }
        guard isOn(), tokens.count >= minimumTokens, bytes > 0, bytes <= limitBytes,
              unusedWrites.count < PromptCacheDiskDefaults.maxUnusedWrites else { return false }
        let fm = FileManager.default
        let folder = folder(for: key.directory)
        let name = Name(version: Self.version(of: key), length: tokens.count, digest: Self.digest(tokens))
        let url = folder.appendingPathComponent(name.fileName)
        guard !fm.fileExists(atPath: url.path) else { return false }
        do {
            try fm.createDirectory(at: folder, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        } catch { return false }
        // Files of this model from other weights or another library version can never match again.
        for file in files(in: folder) where Name(file.url)?.version != name.version { try? fm.removeItem(at: file.url) }
        guard let free = freeBytes(folder), free - bytes >= freeFloorBytes else { return false }
        trim(to: limitBytes - bytes)
        let partial = folder.appendingPathComponent("partial-\(UUID().uuidString).safetensors")
        do {
            try write(partial)
            try fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: partial.path)
            try fm.moveItem(at: partial, to: url)
        } catch {
            try? fm.removeItem(at: partial)
            return false
        }
        unusedWrites.insert(name.fileName)
        trim(to: limitBytes)
        return true
    }

    // MARK: Removal

    func clear() {
        lock.lock(); defer { lock.unlock() }
        try? FileManager.default.removeItem(at: root)
        unusedWrites = []
    }

    /// Uninstall hook. `directory` is `ModelContainerPool.key(for:)`.
    func evict(directory: String) {
        lock.lock(); defer { lock.unlock() }
        try? FileManager.default.removeItem(at: folder(for: directory))
    }

    /// Launch clean-up: everything when the option is off or the disk is short; otherwise the folders of models that are gone,
    /// files a crash left half written, and whatever is over the limit.
    func sweep(installedDirectories: [String]) {
        guard FileManager.default.fileExists(atPath: root.path) else { return }
        guard isOn(), let free = freeBytes(root), free >= freeFloorBytes else { return clear() }
        lock.lock(); defer { lock.unlock() }
        let keep = Set(installedDirectories.map { folder(for: $0).lastPathComponent })
        for folder in contents(of: root) where !keep.contains(folder.lastPathComponent) {
            try? FileManager.default.removeItem(at: folder)
        }
        for file in allFiles() where Name(file.url) == nil { try? FileManager.default.removeItem(at: file.url) }
        trim(to: limitBytes)
    }

    // MARK: Inspection

    /// Reads the folder without the lock, so a pane never waits for a write.
    var totalBytes: Int64 { allFiles().reduce(0) { $0 + $1.bytes } }

    // MARK: Private

    private struct Name {
        let version: String
        let length: Int
        let digest: String
        var fileName: String { "\(version)-\(length)-\(digest).safetensors" }

        init(version: String, length: Int, digest: String) {
            self.version = version
            self.length = length
            self.digest = digest
        }

        init?(_ url: URL) {
            let parts = url.deletingPathExtension().lastPathComponent.split(separator: "-")
            guard parts.count == 3, let length = Int(parts[1]), length > 0 else { return nil }
            self.init(version: String(parts[0]), length: length, digest: String(parts[2]))
        }
    }

    private struct File {
        let url: URL
        let bytes: Int64
        let used: Date
    }

    private func folder(for directory: String) -> URL {
        root.appendingPathComponent(PromptCacheModelKey.sha256(Data(directory.utf8)), isDirectory: true)
    }

    private func contents(of folder: URL) -> [URL] {
        (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
    }

    private func files(in folder: URL) -> [File] {
        contents(of: folder).map { url in
            let attributes = try? FileManager.default.attributesOfItem(atPath: url.path)
            return File(url: url, bytes: (attributes?[.size] as? NSNumber)?.int64Value ?? 0,
                        used: attributes?[.modificationDate] as? Date ?? .distantPast)
        }
    }

    private func allFiles() -> [File] { contents(of: root).flatMap { files(in: $0) } }

    /// Removes the least recently used files until the rest fit in `limit`.
    private func trim(to limit: Int64) {
        var kept = allFiles().sorted { $0.used < $1.used }
        var total = kept.reduce(0) { $0 + $1.bytes }
        while total > limit, !kept.isEmpty {
            let oldest = kept.removeFirst()
            try? FileManager.default.removeItem(at: oldest.url)
            total -= oldest.bytes
        }
    }

    /// Everything that must be the same for a snapshot to be usable, the weight files' sizes and dates included: a model
    /// replaced in place keeps its folder and its `config.json`.
    private static func version(of key: PromptCacheModelKey) -> String {
        let directory = URL(fileURLWithPath: key.directory, isDirectory: true)
        let names = ((try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? [])
            .filter { $0.hasSuffix(".safetensors") }.sorted()
        let weights = names.map { name -> String in
            let path = directory.appendingPathComponent(name).resolvingSymlinksInPath().path
            let attributes = try? FileManager.default.attributesOfItem(atPath: path)
            let date = (attributes?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
            return "\(name):\((attributes?[.size] as? NSNumber)?.int64Value ?? 0):\(date)"
        }
        let parts = [key.directory, key.configSHA256, key.parameters, key.libraryVersion] + weights
        return String(PromptCacheModelKey.sha256(Data(parts.joined(separator: "\n").utf8)).prefix(16))
    }

    private static func digest(_ tokens: ArraySlice<Int>) -> String {
        var hasher = SHA256()
        tokens.withUnsafeBytes { hasher.update(bufferPointer: $0) }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    static func volumeFreeBytes(_ url: URL) -> Int64? {
        let attributes = try? FileManager.default.attributesOfFileSystem(forPath: url.path)
        return (attributes?[.systemFreeSize] as? NSNumber)?.int64Value
    }
}

nonisolated extension PromptCacheShared {
    /// Tests put their own store here, so they never touch the user's files or depend on this Mac's free space.
    nonisolated(unsafe) static var diskOverrideForTesting: PromptCacheDiskStore?
    private static let appDisk = PromptCacheDiskStore(root: ModelStore.promptCacheDirectory)
    static var disk: PromptCacheDiskStore { diskOverrideForTesting ?? appDisk }

    /// Launch clean-up against the models installed now.
    static func sweepDisk(modelStore: ModelStore = .shared) {
        let folders = (try? FileManager.default.contentsOfDirectory(at: modelStore.modelsDirectory,
                                                                    includingPropertiesForKeys: nil)) ?? []
        disk.sweep(installedDirectories: folders.map { ModelContainerPool.key(for: $0) })
    }
}

/// What Settings and launch ask for, off the main thread: a write in progress holds the store for a second or two.
nonisolated enum SavedInstructions {
    static let caption = "After a restart, apps like Claude Code get their first reply sooner. This saves the instructions and tool "
        + "list an app sends, in a form only the model reads, but they could be worked out from it. Your conversation isn't "
        + "saved. Works with the Qwen3.5 and Ministral families and uses up to 4 GB. Turning this off deletes what was saved."

    /// Instructions are saved only while they are being read, so turning this on, and `clear`, also drop the copies in
    /// memory: the next request reads its instructions once more and saves them. Without that, an app already in memory
    /// would not be saved until the app restarts. The cost is one slower reply per open conversation.
    @concurrent static func setOn(_ on: Bool) async {
        await setOn(on, disk: PromptCacheShared.disk, memory: PromptCacheShared.store)
    }
    @concurrent static func clear() async {
        await clear(disk: PromptCacheShared.disk, memory: PromptCacheShared.store)
    }

    @concurrent static func setOn<Snapshot: Sendable>(_ on: Bool, disk: PromptCacheDiskStore,
                                                      memory: PromptCacheStore<Snapshot>) async {
        PromptCacheDiskOption.set(on)
        if on { _ = await memory.clear() } else { disk.clear() }
    }
    /// The files go first: a request in between then finds nothing to restore into memory again.
    @concurrent static func clear<Snapshot: Sendable>(disk: PromptCacheDiskStore, memory: PromptCacheStore<Snapshot>) async {
        disk.clear()
        _ = await memory.clear()
    }
    @concurrent static func size() async -> Int64 { PromptCacheShared.disk.totalBytes }
    @concurrent static func sweep() async { PromptCacheShared.sweepDisk() }
}
