import Foundation
import ImageIO
import UniformTypeIdentifiers

/// CFM-R12-5 — the `Save Image` / `Save Images` / `Save Video` tools (the Python
/// `files.py::_save_any` / `save_images`), the port that unblocks every image flow: the
/// gallery can generate an image but could never write it to disk.
///
/// Path resolution and status-asset shape follow the established `SaveTextTool`/
/// `SaveAudioTool` (`SpokenSummaryTools.swift`): every path resolves through
/// `FlowWorkspace.resolve` (the CFM-R1-4 boundary) and the status sentence matches the
/// Python byte for byte (`saved to {dest}` / `saved {n} image(s) to {folder}`). Writes are
/// copy-to-temp-then-replace, so a failed copy never leaves a half-written file.

/// `Save Image` (any → status): write the input's file-backed image to the resolved path.
nonisolated struct SaveImageTool: AssetStage {
    let workspace: FlowWorkspace
    let flowID: String
    let settings: String

    var accepts: Shape { .anyKind }
    var produces: Shape { .single(.status) }

    func run(_ input: Asset, progress: @Sendable @escaping (Double) -> Void) async throws -> Asset {
        guard let src = input.items.first?.path else {
            throw FlowError.missingInlineValue(row: "Save Image", kind: .image)
        }
        guard let rawPath = FlowSettings(settings).pathValue() else {
            throw FlowError.missingInlineValue(row: "Save Image", kind: .file)
        }
        return try SaveCopy.copy(src: src, rawPath: rawPath, row: "Save Image",
                                 workspace: workspace, flowID: flowID, progress: progress)
    }
}

/// The one copy-to-workspace write `Save Image` and `Save File` (SPEC-Q253) share: path
/// resolution through `FlowWorkspace.resolve` (the CFM-R1-4 confinement), copy-to-temp-then-
/// replace, and the overwrite-through-the-trash policy. Extracted from `SaveImageTool` so
/// `Save File` calls the same code rather than copying it.
nonisolated enum SaveCopy {
    static func copy(src: URL, rawPath: String, row: String, workspace: FlowWorkspace, flowID: String,
                     progress: @Sendable (Double) -> Void) throws -> Asset {
        // ER-CLOSE-2: the ONE confinement refusal for both rows (one error type, the row's name first); the runner adds "Row N failed:" once.
        let dest: URL
        do { dest = try workspace.resolve(rawPath, flowID: flowID) } catch is FlowWorkspaceError {
            throw FlowError.stageFailure(row: row, message: "\(row) can't write to `\(rawPath)` -- it is outside the folder the flow runs in; use a path inside that folder, e.g. `out/report.pdf`")
        }
        let fm = FileManager.default
        guard fm.fileExists(atPath: src.path) else {
            throw FlowError.fileReadFailed(row: row, path: src.lastPathComponent)
        }
        try fm.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
        let tmp = dest.deletingLastPathComponent()
            .appendingPathComponent(".\(dest.lastPathComponent).tmp\(UUID().uuidString)")
        try fm.copyItem(at: src, to: tmp)
        // FIX-11: an overwrite moves the previous file to trash, never deletes (Spec §14.1).
        try FlowParity.moveToTrash(dest)
        try fm.moveItem(at: tmp, to: dest)
        progress(1.0)
        return Asset(items: [Item(kind: .status, value: "saved to \(normalizedSavePath(rawPath))",
                                  path: nil, sourceText: nil)])
    }
}

/// `Save Video` (any → status): the same copy for a file-backed video item.
nonisolated struct SaveVideoTool: AssetStage {
    let workspace: FlowWorkspace
    let flowID: String
    let settings: String

    var accepts: Shape { .anyKind }
    var produces: Shape { .single(.status) }

    func run(_ input: Asset, progress: @Sendable @escaping (Double) -> Void) async throws -> Asset {
        guard let src = input.items.first?.path else {
            throw FlowError.missingInlineValue(row: "Save Video", kind: .video)
        }
        guard let path = FlowSettings(settings).pathValue() else {
            throw FlowError.missingInlineValue(row: "Save Video", kind: .file)
        }
        let dest = try workspace.resolve(path, flowID: flowID)
        let fm = FileManager.default
        guard fm.fileExists(atPath: src.path) else {
            throw FlowError.fileReadFailed(row: "Save Video", path: src.lastPathComponent)
        }
        try fm.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
        let tmp = dest.deletingLastPathComponent()
            .appendingPathComponent(".\(dest.lastPathComponent).tmp\(UUID().uuidString)")
        try fm.copyItem(at: src, to: tmp)
        // FIX-11: trash, never delete.
        try FlowParity.moveToTrash(dest)
        try fm.moveItem(at: tmp, to: dest)
        progress(1.0)
        return Asset(items: [Item(kind: .status, value: "saved to \(normalizedSavePath(path))",
                                  path: nil, sourceText: nil)])
    }
}

/// `Save Images` (list of image → status): write every item into `folder=` (or the first
/// bare token, else `.`) under `naming=` (default `item_{n}{ext}`; `{n}` = 1-based index,
/// `{ext}` = the source extension, `{name}` = the source stem).
nonisolated struct SaveImagesTool: AssetStage {
    let workspace: FlowWorkspace
    let flowID: String
    let settings: String

    var accepts: Shape { .listOf(.image) }
    var produces: Shape { .single(.status) }

    func run(_ input: Asset, progress: @Sendable @escaping (Double) -> Void) async throws -> Asset {
        let s = FlowSettings(settings)
        let folderRaw = s.value(for: "folder") ?? s.firstBare() ?? Self.defaultFolder
        let naming = s.value(for: "naming") ?? Self.defaultNaming
        let folder = try workspace.resolve(folderRaw, flowID: flowID)
        // SPEC-Q265: every name is checked before anything is created, copied or trashed. A name that isn't one plain
        // file name would write, and trash, somewhere other than a file in `folder`.
        for (i, item) in input.items.enumerated() {
            guard let src = item.path else { continue }  // refused by the loop below, in its turn
            let name = Self.fileName(naming, number: i + 1, item: item, source: src)
            guard Self.isPlainFileName(name) else {
                throw FlowError.invalidSettings(
                    row: "Save Images", setting: "naming",
                    detail: "\"\(name)\" isn't allowed: it must be a plain file name, e.g. `bild_{n}{ext}`")
            }
        }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)

        var saved = 0
        for (i, item) in input.items.enumerated() {
            guard let src = item.path else {
                throw FlowError.missingInlineValue(row: "Save Images", kind: .image)
            }
            // FIX-11: a missing source is an error, not a silently-lowered success count.
            guard FileManager.default.fileExists(atPath: src.path) else {
                throw FlowError.fileReadFailed(row: "Save Images", path: src.lastPathComponent)
            }
            let name = Self.fileName(naming, number: i + 1, item: item, source: src)
            let dest = folder.appendingPathComponent(name)
            let fm = FileManager.default
            let tmp = folder.appendingPathComponent(".\(name).tmp\(UUID().uuidString)")
            try fm.copyItem(at: src, to: tmp)
            try FlowParity.moveToTrash(dest)
            try fm.moveItem(at: tmp, to: dest)
            saved += 1
        }
        progress(1.0)
        return Asset(items: [Item(kind: .status, value: "saved \(saved) image(s) to \(normalizedSavePath(folderRaw))",
                                  path: nil, sourceText: nil)])
    }

    /// The name picture `number` (1-based) is saved under: `naming` with `{n}`, `{ext}` and `{name}` filled in.
    ///
    /// SPEC-Q269: a flow row served from the run cache is handed a copy named `<row>.<i>.<kind>.<hash>.bin`, so the path alone gives
    /// `.bin` and a hashed name. An item that carries its `originalName` (set only by `FlowCacheStore.get`) gives `{name}` and
    /// `{ext}` from it; a `.bin` copy without one gives `{ext}` from the picture's real type and keeps `{name}` as the path's stem.
    /// If ImageIO can't tell the type, the extension stays the path's. Any other item is named from its path, as before.
    private static func fileName(_ naming: String, number: Int, item: Item, source: URL) -> String {
        var stem = source.deletingPathExtension().lastPathComponent
        var ext = source.pathExtension
        if let original = item.originalName, !original.isEmpty {
            let named = original as NSString
            stem = named.deletingPathExtension
            ext = named.pathExtension
            if ext.isEmpty { ext = realExtension(of: source) ?? source.pathExtension }
        } else if ext == "bin" {
            ext = realExtension(of: source) ?? ext
        }
        return naming
            .replacingOccurrences(of: "{n}", with: String(number))
            .replacingOccurrences(of: "{ext}", with: ext.isEmpty ? "" : ".\(ext)")
            .replacingOccurrences(of: "{name}", with: stem)
    }

    /// The extension of the picture's real type (`png`, `jpg`, …) as ImageIO reads it from the bytes, or nil.
    /// JPEG is `.jpg`, as in Python's `_FORMAT_EXT` (UTType prefers `jpeg`, and the image tools write `img-<uuid>.jpeg`). The one place this
    /// mapping lives: `ImageTools.carriedName` uses it too.
    static func jpgSpelling(_ ext: String) -> String { ext.lowercased() == "jpeg" ? "jpg" : ext }

    private static func realExtension(of url: URL) -> String? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let type = CGImageSourceGetType(source),
              let ext = UTType(type as String)?.preferredFilenameExtension, !ext.isEmpty else { return nil }
        return jpgSpelling(ext)
    }

    /// Whether `name` is one file inside the folder: not empty, not `.` or `..`, and no `/`. The `/` test reads scalars:
    /// a `/` followed by a combining mark is one `Character` that isn't `"/"`, and the file system still splits there.
    private static func isPlainFileName(_ name: String) -> Bool {
        !name.isEmpty && name != "." && name != ".." && !name.unicodeScalars.contains("/")
    }
}

/// FIX-11: Python's `Path(raw)` normalisation — `./out.png` → `out.png`.
nonisolated func normalizedSavePath(_ raw: String) -> String {
    var s = raw
    if s.hasPrefix("./") { s = String(s.dropFirst(2)) }
    while s.hasSuffix("/") { s.removeLast() }
    return s
}

// MARK: - AS-2: the keys *Add a setting…* offers (menu order), read through `RowSettingKeys`

nonisolated extension SaveImagesTool {
    /// `folder` SaveImageTools.swift:112, `naming` :113.
    static let settingKeys = ["folder", "naming"]

    /// SH-3 (SH-Q10): the folder when the row names none, read at :112.
    static let defaultFolder = "."
    /// The file name pattern when `naming` is absent, read at :113.
    static let defaultNaming = "item_{n}{ext}"
}
