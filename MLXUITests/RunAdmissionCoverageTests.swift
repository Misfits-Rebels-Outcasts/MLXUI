import Foundation
import Testing
@testable import MLXUIKit

/// Dedicated server mode (gate F, Boo 2026-12-24) must stop every Run window. Most run through the sheet's `LeasingStage`,
/// which asks `RunAdmission`; a window that calls its engine itself has to ask on its own, and seven once didn't.
/// This reads the source, so a new window that does neither fails here instead of slipping through.
struct RunAdmissionCoverageTests {
    private static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("MLXUI")

    /// Swift files under `folders`, by path from `MLXUI/`, with line comments removed.
    private static func sources(_ folders: [String]) throws -> [(path: String, text: String)] {
        try folders.flatMap { folder -> [(path: String, text: String)] in
            let base = root.appendingPathComponent(folder)
            let files = try #require(FileManager.default.enumerator(at: base, includingPropertiesForKeys: nil))
            return try files.compactMap { $0 as? URL }.filter { $0.pathExtension == "swift" }.map { url in
                let text = try String(contentsOf: url, encoding: .utf8)
                    .replacingOccurrences(of: "//.*", with: "", options: .regularExpression)
                return (String(url.path.dropFirst(root.path.count + 1)), text)
            }
        }
    }

    private static func has(_ pattern: String, _ text: String) -> Bool {
        text.range(of: pattern, options: .regularExpression) != nil
    }

    /// `RunAdmission` is asked in the file, or the call sits in a stage the sheet's `LeasingStage` runs.
    private static func asks(_ text: String) -> Bool {
        text.contains("RunAdmission.") || text.contains("LeasingStage.perRun(")
    }

    /// Files whose engine call is asked for somewhere else. Each needs its reason.
    private static let askedElsewhere = [
        "Modules/Fara/FaraBrowseView.swift": "FaraBrowseModel.start (FaraBrowse.swift) asks before a page opens and at every step",
    ]

    @Test func everyWindowThatCallsItsEngineItselfAsksFirst() throws {
        let call = #"await\s+[A-Z]\w*(Engine|EngineCache|Sessions)\b(\.shared)?\.[a-z]\w*|stage\.generate\("#
        let windows = try Self.sources(["Views/Run", "Modules"])
            .filter { Self.has(#":\s*View\s*\{|@Observable"#, $0.text) && Self.has(call, $0.text) }
        #expect(windows.count >= 13)                                        // the scan still finds what it is for
        for window in windows where Self.askedElsewhere[window.path] == nil {
            #expect(Self.asks(window.text), "\(window.path) calls its engine without asking RunAdmission.check(.runWindow)")
        }
        let browse = try #require(try Self.sources(["Modules/Fara"]).first { $0.path.hasSuffix("/FaraBrowse.swift") })
        #expect(browse.text.contains("RunAdmission.check(.runWindow)"))
    }

    /// A module that drops the sheet's stage when it makes its window loses the stage's check too, so the window must ask.
    @Test func everyWindowMadeWithoutTheSheetsStageAsksFirst() throws {
        /// Windows that need no check of their own.
        let reviewed = [
            "RunChatView": "sends through ModelRunner.send, which asks",
            "RerankRunView": "explains how to use the model in a workflow and runs nothing",
        ]
        let files = try Self.sources(["Views", "Modules"])
        let make = try NSRegularExpression(pattern: #"func makeRunView\([^{]*\{(.*?)\n    \}"#, options: .dotMatchesLineSeparators)
        var checked = 0
        for file in files {
            let whole = NSRange(file.text.startIndex..., in: file.text)
            for match in make.matches(in: file.text, range: whole) {
                let body = String(file.text[try #require(Range(match.range(at: 1), in: file.text))])
                guard !Self.has(#"\bstage\b"#, body) else { continue }
                let name = try #require(body.range(of: #"[A-Z]\w*View(?=\()"#, options: .regularExpression)
                    .map { body[$0] }.flatMap { $0 == "AnyView" ? nil : String($0) }
                    ?? body.range(of: #"(?<=AnyView\()\s*[A-Z]\w*View"#, options: .regularExpression)
                    .map { body[$0].trimmingCharacters(in: .whitespacesAndNewlines) }, "\(file.path)")
                checked += 1
                guard reviewed[name] == nil else { continue }
                let view = try #require(files.first { $0.text.contains("struct \(name):") }, "\(name)")
                #expect(Self.asks(view.text), "\(name) is made without the sheet's stage and never asks RunAdmission")
            }
        }
        #expect(checked >= 12)
    }
}
