import AppKit
import Foundation
import SwiftUI
import Testing
@testable import MLXUIKit

/// The two display problems Boo asked to have fixed (2026-12-24): the sample-file message, and rows cut off by their badges.
@MainActor struct FlowRowLayoutTests {

    private func height(_ row: FlowSerializedRow, width: CGFloat) -> CGFloat {
        let host = NSHostingView(rootView: row.frame(width: width))
        host.layoutSubtreeIfNeeded()
        return host.fittingSize.height
    }

    private func row(_ lines: [String], preview: RailPreview? = nil, rail: Bool = true) -> FlowSerializedRow {
        FlowSerializedRow(lines: lines, status: .succeeded, onSelect: {},
                          signature: rail ? (accepts: .listOf(.text), gives: .single(.text)) : nil, preview: preview)
    }

    /// Who Spoke When, row 5: beside the badges before a run, above them once the result preview makes them too wide.
    @Test func badgesMoveUnderALongLineInsteadOfCuttingItOff() {
        let long = ["5. Template          (3,4)   \"WHO SPOKE WHEN (times in", "                             seconds)\\n\\n{1}\\n\\nWHAT WAS SAID\\n\\n{2}\\n\""]
        let preview = RailPreview.text("WHO SPOKE WHEN (times in…")
        let wide = height(row(long, preview: preview), width: 1600)
        #expect(height(row(long, preview: preview), width: 640) > wide + 10, "the badges take their own line")
        #expect(abs(height(row(long), width: 1600) - wide) <= 2, "a wide window keeps one block")
    }

    @Test func aShortRowKeepsItsBadgesBeside() {
        let short = ["3. Table to Text      format=markdown"]
        let plain = height(row(short), width: 850)
        #expect(abs(height(row(short, preview: .text("| speaker | start | end …")), width: 850) - plain) <= 2)
        #expect(abs(height(row(short, rail: false), width: 850) - plain) <= 6)
    }

    /// A line wider than the window still scrolls sideways: the row never grows past the width it is given.
    @Test func aVeryLongLineStaysInsideTheRow() {
        let host = NSHostingView(rootView: row([String(repeating: "x", count: 400)], preview: .text("y")).frame(width: 500))
        host.layoutSubtreeIfNeeded()
        #expect(host.fittingSize.width <= 501)
    }

    // MARK: - The sample-file message

    @Test func openingABasicFlowNeverSaysItsOwnSampleIsMissing() throws {
        let basics = GalleryLoader.loadMetadata().filter(\.isBasic)
        #expect(basics.count == 25)
        for meta in basics {
            let root = FileManager.default.temporaryDirectory.appendingPathComponent("row-layout-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: root) }
            let scope = FlowScope(identity: meta.flowID, workspace: FlowWorkspace(root: root), locationID: meta.flowID)
            let advisory = FlowInputAdvisory.seedingSamples(for: try GalleryLoader.loadDocument(flowID: meta.flowID),
                                                            flowID: meta.flowID, scope: scope,
                                                            sourceDir: GalleryLoader.resourcesDirectory)
            #expect(advisory == nil, "\(meta.flowID): \(advisory?.reason ?? "")")
        }
    }

    /// The message still appears when a file really is missing.
    @Test func aFileThatIsNotASampleIsStillReported() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("row-layout-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Text   mine.txt\n2. Save Text   out.txt\n")
        let scope = FlowScope(identity: "23-FindThePassage", workspace: FlowWorkspace(root: root), locationID: "23-FindThePassage")
        let advisory = FlowInputAdvisory.seedingSamples(for: doc, flowID: "23-FindThePassage", scope: scope,
                                                        sourceDir: GalleryLoader.resourcesDirectory)
        #expect(advisory?.reason == "Read Text needs 'mine.txt', which isn't in the flow's folder yet.")
    }
}
