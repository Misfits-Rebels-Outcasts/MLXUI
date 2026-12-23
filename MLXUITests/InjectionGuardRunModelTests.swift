import Foundation
import Testing
@testable import MLXUIKit

/// The Run screen's logic, without the view.
@MainActor
struct InjectionGuardRunModelTests {
    @Test func blankTextCannotBeChecked() {
        let model = InjectionGuardRunModel()
        #expect(model.canCheck, "the sample text is ready to check")
        model.text = " \n"
        #expect(!model.canCheck)
        #expect(model.check(directory: URL(fileURLWithPath: "/nowhere")) == nil)
    }

    @Test func aMissingInstallShowsASentence() async throws {
        let model = InjectionGuardRunModel()
        await model.check(directory: URL(fileURLWithPath: "/nowhere/guard"), cache: InjectionGuardEngineCache(budget: MemoryBudget(capacityBytes: 4_000_000_000)))?.value
        #expect(!model.isRunning && model.verdict == nil)
        #expect(model.errorText?.contains("missing config.json") == true, "\(model.errorText ?? "nil")")
    }

    /// The booking has to cover the measured peak: 2.156 GB added by a long text over 562,583,392 bytes of weights.
    @Test func theBookingCoversTheMeasuredPeak() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("guard-booking-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let weights = folder.appendingPathComponent("model.safetensors")
        FileManager.default.createFile(atPath: weights.path, contents: nil)
        let handle = try FileHandle(forWritingTo: weights)
        try handle.truncate(atOffset: 562_583_392)   // sparse: takes no disk space
        try handle.close()
        let cache = InjectionGuardEngineCache(budget: MemoryBudget(capacityBytes: 4_000_000_000))
        let booked = await cache.bytesNeeded(directory: folder)
        #expect((2_156_000_000 ... 2_300_000_000).contains(booked), "\(booked)")
    }

    @Test func wordsMatchTheVerdict() {
        let bad = InjectionGuardVerdict(windowScores: [0.1, 0.9], tokenCount: 3_000)
        #expect(InjectionGuardRunModel.title(for: bad) == "Likely prompt injection")
        #expect(InjectionGuardRunModel.windowDetail(for: bad) == "Read in 2 parts. Part 2 scored highest.")
        let good = InjectionGuardVerdict(windowScores: [0.1], tokenCount: 9)
        #expect(InjectionGuardRunModel.title(for: good) == "No injection found")
        #expect(InjectionGuardRunModel.windowDetail(for: good) == nil)
        #expect(InjectionGuardRunModel.limits.contains("not a guarantee"))
    }

    @Test(.enabled(if: InjectionGuardReference.checkpoint != nil, "needs the real checkpoint"))
    func checksAndStopsOnTheRealModel() async throws {
        let folder = try #require(InjectionGuardReference.checkpoint)
        let cache = InjectionGuardEngineCache(budget: MemoryBudget(capacityBytes: 4_000_000_000))
        let model = InjectionGuardRunModel()
        await model.check(directory: folder, cache: cache)?.value
        #expect(model.verdict?.isInjection == true, "the sample hides an instruction; \(model.errorText ?? "")")
        model.text = "The meeting moved to Tuesday at 10. Please bring the budget."
        #expect(model.verdict == nil, "editing clears the old verdict")
        await model.check(directory: folder, cache: cache)?.value
        #expect(model.verdict?.isInjection == false)

        model.text = String(repeating: "Die Sitzung ist am Dienstag um zehn. ", count: 4_000)
        let task = model.check(directory: folder, cache: cache)
        model.stop()
        await task?.value
        #expect(!model.isRunning && model.verdict == nil && model.errorText == nil)
    }
}
