import Foundation

// IM-2 — copies a checked model folder into the app's own storage. The files land in `downloads/` first, are checked again,
// then move into `models/` in one step, and the `.installed` marker is written last, so a stopped import never looks
// installed. The original folder is only read.

/// What an import would do, worked out before anything is written.
nonisolated struct ModelImportPlan: Sendable {
    struct File: Equatable, Sendable {
        /// Relative to the model folder.
        let path: String
        /// Links followed: a Hugging Face cache holds links, and the copy needs the real files.
        let source: URL
        let bytes: Int64
    }

    let report: ModelFolderReport
    let name: String
    /// What the person chose; shown later as "Imported from …", never read again.
    let chosenFolder: URL
    let files: [File]
    /// macOS can share the bytes with the original, so the copy takes no extra room (APFS, same disk).
    let sharesDisk: Bool
    /// Why there isn't room, or `nil`.
    let diskProblem: String?

    var totalBytes: Int64 { files.reduce(0) { $0 + $1.bytes } }
    var canImport: Bool { report.canImport && diskProblem == nil }
}

/// The result of an import: what `installed.json` keeps about it.
nonisolated struct ImportedModel: Equatable, Sendable {
    /// The registry id and the folder name under `models/`, `imported--<name>`.
    let id: String
    let displayName: String
    let originalPath: String
    let sizeBytes: Int

    var hfModelID: String { "imported/" + id.dropFirst(ModelImporter.idPrefix.count) }
}

nonisolated enum ModelImportError: LocalizedError, Equatable {
    case notImportable
    case diskFull(String)
    case changedWhileCopying

    var errorDescription: String? {
        switch self {
        case .notImportable: "This folder can't be imported."
        case .diskFull(let message): message
        case .changedWhileCopying: "The model's files changed while they were being copied. Nothing was imported. Try again."
        }
    }
}

nonisolated struct ModelImporter: Sendable {
    static let idPrefix = "imported--"
    /// Room to leave free, as for a download.
    static let safetyBytes: Int64 = 2_000_000_000

    var store: ModelStore = .shared
    /// Tests turn this off to take the byte-by-byte path on one disk.
    var allowsSharing = true
    var availableBytes: @Sendable (URL) -> Int64 = { url in
        Int64((try? url.resourceValues(forKeys: [.volumeAvailableCapacityKey]))?.volumeAvailableCapacity ?? 0)
    }
    var supportsModelType: @Sendable (String) async -> Bool = ModelFolderValidator.registrySupports

    // MARK: Plan

    @concurrent func plan(folder: URL) async -> ModelImportPlan {
        let report = await ModelFolderValidator.validate(folder: folder, supportsModelType: supportsModelType)
        let files = report.canImport ? Self.files(for: report) : []
        try? FileManager.default.createDirectory(at: store.modelsDirectory, withIntermediateDirectories: true)
        let shares = allowsSharing && files.allSatisfy { Self.canShare($0.source, with: store.modelsDirectory) }
        let bytes = files.reduce(0) { $0 + $1.bytes }
        return ModelImportPlan(
            report: report, name: Self.name(chosen: folder, modelFolder: report.modelFolder), chosenFolder: folder,
            files: files, sharesDisk: shares,
            diskProblem: files.isEmpty || shares ? nil : diskProblem(needing: bytes))
    }

    private func diskProblem(needing bytes: Int64) -> String? {
        let available = availableBytes(store.modelsDirectory)
        guard available < bytes + Self.safetyBytes else { return nil }
        return "Not enough disk space. Importing this model needs \(Self.size(bytes + Self.safetyBytes)) free, and "
            + "\(Self.size(available)) is available."
    }

    static func size(_ bytes: Int64) -> String { ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file) }

    /// The weight files the loader reads plus the small text files beside them. Other tools' weights, scripts and
    /// subfolders stay behind.
    private static func files(for report: ModelFolderReport) -> [ModelImportPlan.File] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: report.modelFolder.path)) ?? []
        let small = names.filter { name in
            guard !name.hasPrefix(".") else { return false }
            return ["json", "jinja", "txt", "model", "tiktoken", "md"].contains((name as NSString).pathExtension.lowercased())
                || name.uppercased().hasPrefix("LICENSE") || name.uppercased().hasPrefix("NOTICE")
        }
        return (small.sorted() + report.weightFiles).compactMap { path in
            let source = report.modelFolder.appendingPathComponent(path).resolvingSymlinksInPath()
            guard let values = try? source.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  values.isRegularFile == true else { return nil }
            return ModelImportPlan.File(path: path, source: source, bytes: Int64(values.fileSize ?? 0))
        }
    }

    private static func canShare(_ file: URL, with directory: URL) -> Bool {
        let keys: Set<URLResourceKey> = [.volumeIdentifierKey, .volumeSupportsFileCloningKey]
        guard let a = try? file.resourceValues(forKeys: keys), let b = try? directory.resourceValues(forKeys: keys),
              a.volumeSupportsFileCloning == true, let one = a.volumeIdentifier, let two = b.volumeIdentifier else { return false }
        return one.isEqual(two)
    }

    /// The folder's own name, or the repository's for a Hugging Face cache folder, whose snapshots are named by commit.
    static func name(chosen: URL, modelFolder: URL) -> String {
        for folder in [chosen, modelFolder.deletingLastPathComponent().deletingLastPathComponent()] {
            let parts = folder.lastPathComponent.components(separatedBy: "--")
            if parts.count >= 3, parts[0] == "models" { return parts.dropFirst(2).joined(separator: "--") }
        }
        return chosen.lastPathComponent
    }

    /// The part of the id after `imported--`. Other apps see it as the served model's name, so it stays to plain characters.
    static func slug(_ name: String) -> String {
        let plain = String(name.map { $0.isASCII && ($0.isLetter || $0.isNumber || "._-".contains($0)) ? $0 : "-" })
        let trimmed = plain.trimmingCharacters(in: CharacterSet(charactersIn: ".-"))
        return trimmed.isEmpty ? "model" : String(trimmed.prefix(100))
    }

    // MARK: Run

    /// Copies the files and returns the record to register. On any failure or cancellation nothing is left behind.
    @concurrent func run(_ plan: ModelImportPlan,
                         progress: @escaping @Sendable (Double) -> Void = { _ in }) async throws -> ImportedModel {
        guard plan.canImport else { throw ModelImportError.notImportable }
        let fm = FileManager.default
        let staging = store.downloadsDirectory.appendingPathComponent("import-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: staging) }

        let total = max(plan.totalBytes, 1)
        var done: Int64 = 0
        for file in plan.files {
            try Task.checkCancellation()
            let target = staging.appendingPathComponent(file.path)
            try fm.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            if !(allowsSharing && clonefile(file.source.path, target.path, 0) == 0) {
                if let problem = diskProblem(needing: file.bytes) { throw ModelImportError.diskFull(problem) }
                let before = done
                try Self.copy(file.source, to: target) { progress(min(Double(before + $0) / Double(total), 1)) }
            }
            done += file.bytes
            progress(min(Double(done) / Double(total), 1))
        }
        guard await ModelFolderValidator.validate(folder: staging, supportsModelType: supportsModelType).canImport else {
            throw ModelImportError.changedWhileCopying
        }
        try Task.checkCancellation()

        let (id, displayName) = freeID(for: plan.name)
        let target = store.directory(forModelID: id)
        try fm.createDirectory(at: store.modelsDirectory, withIntermediateDirectories: true)
        // Fails, and replaces nothing, if the folder appeared since `freeID` looked.
        try fm.moveItem(at: staging, to: target)
        do {
            try Data().write(to: store.installedMarker(forModelID: id))
        } catch {
            try? fm.removeItem(at: target)
            throw error
        }
        return ImportedModel(id: id, displayName: displayName, originalPath: plan.chosenFolder.path,
                             sizeBytes: Int(plan.totalBytes))
    }

    /// The first of `name`, `name-2`, `name-3`… with no folder yet. Never a catalog id: none starts with `imported--`.
    private func freeID(for name: String) -> (id: String, displayName: String) {
        let base = Self.idPrefix + Self.slug(name)
        var number = 1
        var id = base
        while FileManager.default.fileExists(atPath: store.directory(forModelID: id).path) {
            number += 1
            id = "\(base)-\(number)"
        }
        return (id, number == 1 ? name : "\(name) (\(number))")
    }

    /// A plain copy in pieces, so it can report progress and stop part-way.
    private static func copy(_ source: URL, to target: URL, progress: (Int64) -> Void) throws {
        let input = try FileHandle(forReadingFrom: source)
        defer { try? input.close() }
        try Data().write(to: target, options: .withoutOverwriting)
        let output = try FileHandle(forWritingTo: target)
        defer { try? output.close() }
        var copied: Int64 = 0
        while true {
            try Task.checkCancellation()
            // Foundation's buffers are autoreleased; without a pool they pile up for the whole file.
            let count = try autoreleasepool {
                guard let piece = try input.read(upToCount: 8_388_608), !piece.isEmpty else { return 0 }
                try output.write(contentsOf: piece)
                return piece.count
            }
            guard count > 0 else { return }
            copied += Int64(count)
            progress(copied)
        }
    }
}
