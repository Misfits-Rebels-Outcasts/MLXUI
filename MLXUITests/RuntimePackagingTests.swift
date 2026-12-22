import Foundation
import Testing
@testable import MLXUIKit

struct RuntimePackagingTests {
    @Test func packageDoesNotReadTheMainBundleForResources() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("MLXUI", isDirectory: true)
        let files = try #require(FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil))
        let mainBundle = try NSRegularExpression(pattern: #"\bBundle\s*\.\s*main\b"#)
        let exportPath = "Views/Run/ConversationExportPanel.swift"
        var allowedReads = 0
        var unexpected: [String] = []

        for case let file as URL in files where file.pathExtension == "swift" {
            let path = file.pathComponents.dropFirst(root.pathComponents.count).joined(separator: "/")
            let source = try String(contentsOf: file, encoding: .utf8)
            let lines = source.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
            let matches = mainBundle.matches(in: source, range: NSRange(source.startIndex..., in: source))
            for match in matches {
                let range = try #require(Range(match.range, in: source))
                let prefix = source[..<range.lowerBound]
                let offset = prefix.filter(\.isNewline).count
                if path == exportPath, offset > 0,
                   lines[offset].trimmingCharacters(in: .whitespaces) == "let info = Bundle.main.infoDictionary" {
                    #expect(lines[offset - 1].trimmingCharacters(in: .whitespaces)
                        .hasPrefix("// Read the host app's version for the export header."))
                    allowedReads += 1
                } else {
                    unexpected.append("\(path):\(offset + 1)")
                }
            }
        }

        #expect(unexpected.isEmpty, "Use RuntimeResources instead of the host bundle: \(unexpected.sorted())")
        #expect(allowedReads == 1, "Conversation export must report the host app's version.")
    }

    @Test func packagedResourceBasenamesAreUnique() throws {
        let root = try #require(RuntimeResources.resourceURL)
        #expect(RuntimeResources.url(forResource: "browser", withExtension: "json") != nil)
        #expect(RuntimeResources.duplicateFileNames.isEmpty,
                "Duplicate filenames in \(root.lastPathComponent): \(RuntimeResources.duplicateFileNames)")
    }

    @Test func duplicateBasenamesDoNotResolve() throws {
        let manager = FileManager.default
        let root = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? manager.removeItem(at: root) }
        let subdirectory = root.appendingPathComponent("nested", isDirectory: true)
        try manager.createDirectory(at: subdirectory, withIntermediateDirectories: true)
        try Data().write(to: root.appendingPathComponent("duplicate.txt"))
        try Data().write(to: subdirectory.appendingPathComponent("duplicate.txt"))
        let unique = subdirectory.appendingPathComponent("unique.txt")
        try Data().write(to: unique)

        let index = RuntimeResources.FileIndex(root: root)
        #expect(index.duplicates == ["duplicate.txt"])
        #expect(index["duplicate.txt"] == nil)
        #expect(index["unique.txt"]?.lastPathComponent == unique.lastPathComponent)
    }

    @MainActor
    @Test func runtimesShareTheProcessAppState() {
        #expect(MLXUIRuntime().appState === MLXUIRuntime().appState)
    }
}
