import Foundation
import SwiftUI
import AppKit
import Testing
@testable import MLXUIKit

/// CH-9 — the AI Workflows Before/After evidence: the step picker (the real view, unchanged) over the task catalog.
///
/// Set `MLXUI_TEST_CHRONOS_SHOTS` (or `TEST_RUNNER_MLXUI_TEST_CHRONOS_SHOTS`) to have the PNGs written there; the
/// sandboxed test host falls back to its own temporary directory, from which the caller copies them out. Nothing here
/// is committed as an image.
///
/// **Before** (rendered from `origin/main` in a scratch worktree by a copy of this test, `before-flow-step-picker.png`):
/// `main`'s `TaskCatalog` has no `Forecast` task, so it cannot appear in the list. **After**: the same picker over this
/// branch's catalog offers `Forecast` among the table → table steps.
@MainActor
struct Chronos2WorkflowScreenRenderTests {

    nonisolated static var shotDirectory: String? {
        ProcessInfo.processInfo.environment["MLXUI_TEST_CHRONOS_SHOTS"]
            ?? ProcessInfo.processInfo.environment["TEST_RUNNER_MLXUI_TEST_CHRONOS_SHOTS"]
    }

    /// Render through AppKit's own drawing path (`NSHostingView.cacheDisplay`, the repo's `*ScreenRenderTests`
    /// method): no window, no screen capture, no `ImageRenderer` placeholders.
    private func render<V: View>(_ view: V, width: CGFloat, height: CGFloat) -> NSImage? {
        let host = NSHostingView(rootView:
            view
                .frame(width: width, height: height)
                .background(Color(nsColor: .windowBackgroundColor))
                .environment(\.colorScheme, .light))
        host.frame = NSRect(x: 0, y: 0, width: width, height: height)
        host.layoutSubtreeIfNeeded()
        guard let rep = host.bitmapImageRepForCachingDisplay(in: host.bounds) else { return nil }
        host.cacheDisplay(in: host.bounds, to: rep)
        let image = NSImage(size: host.bounds.size)
        image.addRepresentation(rep)
        return image
    }

    @discardableResult
    private func save(_ image: NSImage?, _ name: String) -> Bool {
        guard let image,
              let tiff = image.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),
              let png = rep.representation(using: .png, properties: [:]) else { return false }
        for directory in [Self.shotDirectory, NSTemporaryDirectory()] {
            guard let directory else { continue }
            if (try? png.write(to: URL(fileURLWithPath: directory).appendingPathComponent("\(name).png"))) != nil {
                return true
            }
        }
        return false
    }

    /// The catalog entries and claimable ids the picker's availability markers need, from the bundled catalog.
    private func catalog() throws -> (entries: [ModelEntry], claimable: Set<String>) {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()   // MLXUITests
            .deletingLastPathComponent()   // repo
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        let entries = try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
        return (entries, Set(entries.map(\.id)))
    }

    /// After: the picker over this branch's table → table tasks offers `Forecast`.
    @Test func theFlowStepPickerOffersTheForecastTask() throws {
        let (entries, claimable) = try catalog()
        let steps = TaskCatalog.allTasks().filter { $0.accepts == .single(.table) && $0.gives == .single(.table) }
        #expect(steps.contains { $0.name == "Forecast" }, "the catalog adds the Forecast row (CH-9)")
        let view = FlowStepPickerView(steps: steps, showFullCatalog: .constant(true), onPick: { _ in },
                                      catalog: entries, claimableModelIDs: claimable)
        let image = render(view, width: 440, height: 640)
        #expect(image != nil)
        #expect(save(image, "after-flow-step-picker"))
        #expect(TaskCatalog.get("Forecast")?.refName == "engines.forecast.forecast")
    }
}
