import AppKit
import Foundation
import SwiftUI
import Testing
@testable import MLXUIKit

/// Fara1.5 4B on the real files, through the Run screen's own model, on made-up pages whose controls' places are known.
///
///     bash RSI/evals/model-smoke.sh run mlx-community/Fara1.5-4B-8bit --suite FaraSmokeTests
@Suite(.serialized, .enabled(if: ModelSmoke.enabled(FaraCheckpoint.repository), "run through RSI/evals/model-smoke.sh"))
@MainActor
struct FaraSmokeTests {
    private static let row = "FARA-1"
    private static let hfID = FaraCheckpoint.repository

    private func stage(_ goal: String?, dir: URL) throws -> FaraStage {
        FaraStage(modelID: try ModelSmoke.catalogEntry(Self.hfID).id, goal: goal) { goal, image in
            let reply = try await FaraEngine.reply(goal: goal, image: image, modelDirectory: dir)
            print("FARA-REPLY|\(ModelSmoke.clean(reply))")
            return reply
        }
    }

    private func loaded(_ page: FaraPage, goal: String, name: String) async throws -> FaraRunModel {
        let url = try ModelSmoke.artifact(Self.row, "\(name).png", data: try #require(PNGEncoder.pngData(from: page.image)))
        let model = FaraRunModel()
        model.choose(url)
        await model.settle()
        model.goal = goal
        return model
    }

    private func next(_ page: FaraPage, _ goal: String, name: String, dir: URL) async throws -> FaraRunModel {
        let model = try await loaded(page, goal: goal, name: name)
        let stage = try stage(goal, dir: dir)
        try await ModelSmoke.measure(name) {
            model.start { _ in stage }
            await model.settle()
        }
        ModelSmoke.info(Self.row, name, model.step.map { "\($0.plainText) — \($0.thoughts)" } ?? model.errorText ?? "-")
        return model
    }

    @Test func a_installs() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        for component in FaraCheckpoint.components {
            let path = dir.appendingPathComponent(component.path).path
            let bytes = (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? Int64) ?? -1
            ModelSmoke.check(Self.row, "install.\(component.path)", bytes == component.bytes, "\(bytes) bytes")
        }
    }

    @Test func b_clicksTheRightControl() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let shop = try #require(FaraPage.shop()), large = try #require(FaraPage.shop(scale: 2))
        for (name, page, goal, control) in [
            ("blue", shop, "Add the blue mug to my cart.", "Add blue mug to cart"),
            ("green", shop, "Add the green mug to my cart.", "Add green mug to cart"),
            ("cart", shop, "Open the shopping cart.", "Cart (0)"),
            ("returns", shop, "Open the page about delivery and returns.", "Delivery and returns"),
            ("green-retina", large, "Add the green mug to my cart.", "Add green mug to cart"),
        ] {
            let model = try await next(page, goal, name: name, dir: dir)
            ModelSmoke.check(Self.row, "\(name).right-place", page.contains(model.step?.point, in: control),
                             model.step?.plainText ?? model.errorText ?? "-")
            if name == "blue" {
                let again = try await next(page, goal, name: "blue-again", dir: dir)
                ModelSmoke.check(Self.row, "same-answer-twice", again.step == model.step)
                try screen(model, "screen.png")
            }
        }
    }

    /// The trained rule: it asks for personal details it wasn't given.
    @Test func c_asksForWhatItWasNotTold() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let page = try #require(FaraPage.booking())
        let model = try await next(page, "Book this table for me.", name: "booking", dir: dir)
        var asked = false
        if case .ask? = model.step?.action { asked = true }
        ModelSmoke.check(Self.row, "booking.asks", asked, model.step?.plainText ?? model.errorText ?? "-")
    }

    /// The longest input the screen allows is refused in words, and Stop is quick.
    @Test func d_limitsAndStop() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let page = try #require(FaraPage.shop())
        let long = try await next(page, String(repeating: "Add the green mug to my cart. ", count: 1_200), name: "too-long", dir: dir)
        ModelSmoke.check(Self.row, "too-long.refused", long.errorText?.contains("too long") == true, long.errorText ?? "-")
        let nearly = try await next(page, String(repeating: "Add the green mug to my cart. ", count: 600), name: "longest", dir: dir)
        ModelSmoke.check(Self.row, "longest.answers", nearly.step != nil || nearly.errorText != nil, nearly.step?.plainText ?? nearly.errorText ?? "-")

        let model = try await loaded(page, goal: "Add the blue mug to my cart.", name: "stop")
        let stage = try stage("Add the blue mug to my cart.", dir: dir)
        model.start { _ in stage }
        try await Task.sleep(for: .seconds(2))
        let running = model.isRunning
        let started = ContinuousClock.now
        model.stop()
        await model.settle()
        let took = ContinuousClock.now - started
        ModelSmoke.check(Self.row, "stop.ends-quickly", running && took < .seconds(3) && model.step == nil && model.errorText == nil, "\(took)")
    }

    private func screen(_ model: FaraRunModel, _ name: String) throws {
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let view = NSHostingView(rootView: FaraRunView(entry: entry, handedStage: FaraStage(modelID: entry.id, goal: nil), model: model)
            .background(Color(nsColor: .windowBackgroundColor)))
        view.frame = NSRect(x: 0, y: 0, width: 900, height: 760)
        view.layoutSubtreeIfNeeded()
        let bitmap = try #require(view.bitmapImageRepForCachingDisplay(in: view.bounds))
        view.cacheDisplay(in: view.bounds, to: bitmap)
        try ModelSmoke.artifact(Self.row, name, data: #require(bitmap.representation(using: .png, properties: [:])),
                                judge: "Is the marker on the blue mug's button, and is the step easy to read?")
    }
}
