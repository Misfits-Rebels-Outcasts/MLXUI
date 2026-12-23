import CoreGraphics
import Foundation
import MLX
import MLXNN
import Testing
@testable import MLXUIKit

// Image editing with FLUX.2 Klein on the tiny modules: the VAE encoder and the reference-photo denoise against diffusers 0.37.1 (g4_edit.safetensors), the redraw
// schedule against mflux's rule, the size rules, and the stage's contract. No real weights; `Flux2KleinEditSmokeTests` has those.

enum KleinEdit {
    static func golden() throws -> [String: MLXArray] { try loadArrays(url: Klein3d.fixtures.appendingPathComponent("g4_edit.safetensors")) }
    static func glue() throws -> [String: MLXArray] { try loadArrays(url: Klein3d.fixtures.appendingPathComponent("g3g_glue.safetensors")) }

    /// A photo whose left half is red and right half is blue, with a green top strip.
    static func photo(_ width: Int, _ height: Int) throws -> CGImage {
        let space = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        let context = try #require(CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                                             bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        func fill(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ rect: CGRect) {
            context.setFillColor(CGColor(srgbRed: r, green: g, blue: b, alpha: 1)); context.fill(rect)
        }
        fill(1, 0, 0, CGRect(x: 0, y: 0, width: width / 2, height: height))
        fill(0, 0, 1, CGRect(x: width / 2, y: 0, width: width - width / 2, height: height))
        fill(0, 1, 0, CGRect(x: 0, y: height - height / 4, width: width, height: height / 4))     // CGContext's y runs up: this is the top
        return try #require(context.makeImage())
    }

    static func engine(_ stages: Klein3hTinyStages) -> Flux2KleinEngine {
        Flux2KleinEngine(stages: stages, budgetBytes: { 40_000_000_000 }, observer: { e in
            stages.log.record(e); if case let .released(c) = e { stages.checkReleased(c) }
        })
    }

    static func request(_ edit: Flux2KleinEditMode?, steps: Int = 2, seed: UInt64 = 7) -> Flux2KleinRequest {
        Flux2KleinRequest(prompt: "make the sky darker", width: 32, height: 32, steps: steps, seed: seed, edit: edit)
    }
}

@Suite(.serialized) struct Flux2KleinEditGoldenTests {
    @Test func theEncoderMatchesDiffusers() throws {
        let tiny = try Klein3gFix.tiny(), golden = try KleinEdit.golden()
        let encoder = try Flux2KleinVAEEncoder.load(shape: tiny.shape, tensors: tiny.weights)
        for (image, want) in [(tiny.io["in.image"], tiny.io["out.latent_mean"]), (golden["in.image"], golden["out.mean"])] {
            let mean = try encoder.mean(pixels: try #require(image))
            #expect(try Klein3fTiny.maxAbs(mean, try #require(want)) < 1e-5)
        }
        let packed = try encoder.packedLatents(pixels: try #require(golden["in.image"]))
        #expect(try Klein3fTiny.maxAbs(packed, try #require(golden["out.ref"])) < 1e-5)
    }

    @Test func theReferenceTokensHaveDiffusersPositions() throws {
        let want = try #require(KleinEdit.golden()["out.ref_ids"])
        let mine = Flux2KleinLatents.imageIDs(gridHeight: 2, gridWidth: 3, time: 10)
        #expect(try Klein3gFix.floats(mine) == Klein3gFix.floats(want))
        #expect(mine.dtype == .int32)
    }

    @Test func anInstructionEditMatchesDiffusersStepByStep() async throws {
        let golden = try KleinEdit.golden(), glue = try KleinEdit.glue()
        let collector = Flux2KleinEngineGoldenTests.StepCollector()
        let stages = Klein3hTinyStages()
        var injection = Flux2KleinInjection(noise: try #require(glue["in.latents"]), embeddings: try #require(glue["in.txt"]))
        injection.photoPixels = golden["in.image"]
        injection.stepProbe = { collector.add($0, $1) }
        let result = try await KleinEdit.engine(stages).generate(KleinEdit.request(.instruct), injection: injection)
        #expect(collector.all.count == 2)
        for (i, x) in collector.all {
            #expect(try Klein3fTiny.maxAbs(x, try #require(golden["step\(i).latents"])) < 2e-5, "step \(i)")
        }
        // The photo changes the run (otherwise the check above proves nothing about it).
        #expect(try Klein3fTiny.maxAbs(try #require(golden["step1.latents"]), try #require(glue["step1.latents"])) > 1e-3)
        #expect(result.image.width == 32 && result.image.height == 32)
        #expect(stages.log.residentAtMake.map(\.0) == [.vaeEncoder, .transformer, .vae])
    }

    @Test func aRedrawStartsFromThePhotoMixedWithNoise() async throws {
        let golden = try KleinEdit.golden(), glue = try KleinEdit.glue()
        let photo = try #require(Klein3gFix.tiny().io["in.image"]), noise = try #require(glue["in.latents"])
        let tiny = try Klein3gFix.tiny()
        let clean = try Flux2KleinVAEEncoder.load(shape: tiny.shape, tensors: tiny.weights).packedLatents(pixels: photo)
        func run(_ strength: Double) async throws -> [(Int, MLXArray)] {
            let collector = Flux2KleinEngineGoldenTests.StepCollector()
            var injection = Flux2KleinInjection(noise: noise, embeddings: try #require(glue["in.txt"]))
            injection.photoPixels = photo
            injection.stepProbe = { collector.add($0, $1) }
            _ = try await KleinEdit.engine(Klein3hTinyStages()).generate(KleinEdit.request(.redraw(strength: strength)), injection: injection)
            return collector.all
        }
        // Half strength of 2 steps skips the first one; the step it takes starts at (1 - sigma) x photo + sigma x noise.
        let half = try await run(0.5)
        #expect(half.map(\.0) == [1])
        let sigma = Flux2KleinSampler.sigmas(steps: 2, imageSeqLen: 4)[1]
        let start = Flux2KleinLatents.packToSequence((1 - sigma) * clean + sigma * noise)
        let dit = try Klein3hTinyStages().makeTransformer(quantize: 8)
        let velocity = try dit(hidden: start, encoder: try #require(glue["in.txt"]), sigma: MLXArray([sigma]),
                               imgIDs: Flux2KleinLatents.imageIDs(gridHeight: 2, gridWidth: 2), txtIDs: Flux2KleinLatents.textIDs(count: 8))
        #expect(try Klein3fTiny.maxAbs(half[0].1, start - sigma * velocity) < 1e-5)
        // Strength 0 ignores the photo: exactly the text-to-image run.
        let none = try await run(0)
        #expect(none.map(\.0) == [0, 1])
        #expect(try Klein3fTiny.maxAbs(none[1].1, try #require(glue["step1.latents"])) < 1e-5)
        // Strength 1 takes no step.
        #expect(try await run(1).isEmpty)
        #expect(golden.isEmpty == false)
    }
}

@Suite(.serialized) struct Flux2KleinEditRunTests {
    @Test func onlyOneComponentIsEverLoadedAndAllAreReleased() async throws {
        let stages = Klein3hTinyStages()
        let result = try await KleinEdit.engine(stages).generate(KleinEdit.request(.instruct), photo: ImageMedia(cgImage: KleinEdit.photo(96, 64)))
        #expect(result.stages.map(\.component) == [.textEncoder, .vaeEncoder, .transformer, .vae])
        #expect(stages.log.residentAtMake.map(\.1) == [0, 0, 0, 0])
        #expect(stages.log.aliveAtRelease.count == 4 && stages.log.aliveAtRelease.allSatisfy { !$0.1 })
    }

    @Test func aTextRunNeverLoadsThePhotoReader() async throws {
        let stages = Klein3hTinyStages()
        _ = try await KleinEdit.engine(stages).generate(KleinEdit.request(nil), photo: ImageMedia(cgImage: KleinEdit.photo(96, 64)))
        #expect(stages.log.residentAtMake.map(\.0) == [.textEncoder, .transformer, .vae])
    }

    @Test func stoppingWhileThePhotoIsReadReleasesEverything() async throws {
        let stages = Klein3hTinyStages()
        let engine = Flux2KleinEngine(stages: stages, budgetBytes: { 40_000_000_000 }, observer: { e in
            stages.log.record(e)
            if case let .released(c) = e { stages.checkReleased(c) }
            if e == .loaded(.vaeEncoder) { withUnsafeCurrentTask { $0?.cancel() } }
        })
        let photo = ImageMedia(cgImage: try KleinEdit.photo(96, 64))
        await #expect(throws: CancellationError.self) { _ = try await engine.generate(KleinEdit.request(.instruct), photo: photo) }
        #expect(stages.log.aliveAtRelease.last?.0 == .vaeEncoder && stages.log.aliveAtRelease.last?.1 == false)
        #expect(!stages.log.events.contains(.loaded(.transformer)))
    }

    @Test func whatCanNotRunIsRefusedBeforeAnythingLoads() async throws {
        let stages = Klein3hTinyStages()
        let engine = KleinEdit.engine(stages)
        func refusal(_ edit: Flux2KleinEditMode, _ photo: CGImage?) async -> Flux2KleinEditError? {
            do { _ = try await engine.generate(KleinEdit.request(edit), photo: photo.map(ImageMedia.init(cgImage:))); return nil } catch { return error as? Flux2KleinEditError }
        }
        #expect(await refusal(.instruct, nil) == .missingPhoto)
        #expect(await refusal(.instruct, try KleinEdit.photo(63, 200)) == .tooSmall(width: 63, height: 200))
        #expect(await refusal(.redraw(strength: 0.5), try KleinEdit.photo(64, 600)) == .tooLong(width: 64, height: 600))
        #expect(await refusal(.redraw(strength: 1.5), try KleinEdit.photo(96, 64)) == .badStrength(1.5))
        #expect(await refusal(.redraw(strength: .nan), try KleinEdit.photo(96, 64)) != nil)
        #expect(stages.log.residentAtMake.isEmpty)
    }

    @Test func theStageTakesItsPhotoFromTheRunAndRefusesWithoutOne() async throws {
        let settings = Flux2KleinRunSettings(width: 32, height: 32, steps: 2, seed: 3, edit: .instruct)
        let stage = Flux2KleinStage(id: "t", name: "t", settings: settings) { _ in
            Flux2KleinEngine(stages: Klein3hTinyStages(), budgetBytes: { 40_000_000_000 })
        }
        await #expect(throws: Flux2KleinEditError.missingPhoto) { _ = try await stage.run(.text("make it blue")) { _ in } }
        let photo = ImageMedia(cgImage: try KleinEdit.photo(96, 64))
        let out = try await Flux2KleinEditPhoto.$current.withValue(photo) { try await stage.run(.text("make it blue")) { _ in } }
        guard case let .image(image) = out else { Issue.record("expected a picture"); return }
        #expect(image.cgImage.width == 32)
    }
}

@Suite struct Flux2KleinPhotoTests {
    @Test func theFirstStepFollowsStrength() {
        let cases: [(Double, Int, Int)] = [(0, 4, 0), (0.1, 4, 1), (0.5, 4, 2), (0.6, 4, 2), (0.75, 4, 3), (1, 4, 4), (0.5, 1, 1), (0.3, 10, 3)]
        for (strength, steps, first) in cases {
            #expect(Flux2KleinEditMode.redraw(strength: strength).firstStep(of: steps) == first, "\(strength) of \(steps)")
        }
        #expect(Flux2KleinEditMode.instruct.firstStep(of: 4) == 0)
    }

    @Test func aPhotoIsReadInItsOwnShapeWithinOneMegapixel() {
        #expect(Flux2KleinPhoto.fitted(width: 1000, height: 700) == .init(width: 992, height: 688))
        #expect(Flux2KleinPhoto.fitted(width: 4032, height: 3024) == .init(width: 1168, height: 880))
        for (w, h) in [(4032, 3024), (3024, 4032), (65, 512), (8000, 1000), (1024, 1024)] {
            let size = Flux2KleinPhoto.fitted(width: w, height: h)
            #expect(size.width % 16 == 0 && size.height % 16 == 0 && size.pixels <= Flux2KleinPhoto.maximumPixels && min(size.width, size.height) >= 16)
        }
        let small = Flux2KleinPhoto.Size(width: 512, height: 512)
        #expect(Flux2KleinPhoto.referenceSize(width: 4032, height: 3024, output: small).pixels <= small.pixels)
    }

    @Test func theResultShrinksOnASmallMacAndTheRefusalStaysForANamedSize() throws {
        let small = Flux2KleinMemoryPlan.budgetBytes(physicalMemory: 8 * 1_073_741_824), large: Int64 = 40_000_000_000
        #expect(Flux2KleinPhoto.outputSize(width: 4032, height: 3024, mode: .instruct, quantize: 8, budgetBytes: large) == .init(width: 1168, height: 880))
        let fitted = Flux2KleinPhoto.outputSize(width: 4032, height: 3024, mode: .instruct, quantize: 4, budgetBytes: small)
        #expect(fitted.pixels < 1168 * 880)
        #expect(Flux2KleinMemoryPlan.fits(width: fitted.width, height: fitted.height, quantize: 4, budgetBytes: small, edit: .instruct))
    }

    @Test func anInstructionEditIsPlannedForThePhotosTokensToo() {
        let plain = Flux2KleinMemoryPlan.peaks(width: 1024, height: 1024, quantize: 8)
        let edit = Flux2KleinMemoryPlan.peaks(width: 1024, height: 1024, quantize: 8, edit: .instruct)
        #expect(edit.transformer > plain.transformer && edit.vae == plain.vae && edit.encoder == plain.encoder)
        #expect(Flux2KleinMemoryPlan.peaks(width: 1024, height: 1024, quantize: 8, edit: .redraw(strength: 0.5)) == plain)
        let config = StageConfig(width: 1024, height: 1024, flowTask: "Instruct Edit")
        #expect(Flux2KleinSDK.editMode(for: config) == .instruct)
        #expect(Flux2KleinSDK.editMode(for: StageConfig(flowTask: "Edit Image", strength: 0.25)) == .redraw(strength: 0.25))
        #expect(Flux2KleinSDK.editMode(for: StageConfig(flowTask: "Edit Image")) == .redraw(strength: 0.5))
        #expect(Flux2KleinSDK.editMode(for: StageConfig()) == nil)
    }

    @Test func pixelsKeepTheirPlaceColourAndRange() throws {
        let size = Flux2KleinPhoto.Size(width: 96, height: 64)
        let pixels = try Flux2KleinPhoto.pixels(KleinEdit.photo(96, 64), size: size, fill: false)
        #expect(pixels.shape == [1, 3, 64, 96])
        let v = try Klein3gFix.floats(pixels)
        func rgb(_ x: Int, _ y: Int) -> [Float] { (0 ..< 3).map { v[$0 * 64 * 96 + y * 96 + x].rounded() } }
        #expect(rgb(10, 5) == [-1, 1, -1])       // the green strip is at the top
        #expect(rgb(10, 50) == [1, -1, -1])
        #expect(rgb(85, 50) == [-1, -1, 1])
        // Filling a square from a wide photo crops the sides evenly instead of squeezing it.
        let square = try Klein3gFix.floats(Flux2KleinPhoto.pixels(KleinEdit.photo(96, 64), size: .init(width: 64, height: 64), fill: true))
        #expect(square[50 * 64 + 28].rounded() == 1 && square[50 * 64 + 36].rounded() == -1)
    }
}

@Suite(.serialized) struct Flux2KleinVAEEncoderLoaderTests {
    @Test func theFullModelsKeysAreTheHalfTheDecoderIgnores() throws {
        let keys = Set(Flux2KleinVAEEncoder(.klein4B).parameters().flattened().map { $0.0 })
        #expect(keys.allSatisfy { Flux2KleinVAE.isIgnoredName($0) || $0.hasPrefix("bn.running_") })
        #expect(keys.contains("encoder.down_blocks.2.downsamplers.0.conv.weight") && !keys.contains("encoder.down_blocks.3.downsamplers.0.conv.weight"))
    }

    @Test func aMissingOrUnknownTensorIsNamed() throws {
        let tiny = try Klein3gFix.tiny()
        var missing = tiny.weights; missing["quant_conv.weight"] = nil
        #expect(throws: Flux2KleinVAEError.missingWeight("quant_conv.weight")) { _ = try Flux2KleinVAEEncoder.load(shape: tiny.shape, tensors: missing) }
        var extra = tiny.weights; extra["encoder.surprise"] = MLXArray(1)
        #expect(throws: Flux2KleinVAEError.unexpectedWeight("encoder.surprise")) { _ = try Flux2KleinVAEEncoder.load(shape: tiny.shape, tensors: extra) }
        let encoder = try Flux2KleinVAEEncoder.load(shape: tiny.shape, tensors: tiny.weights)
        #expect(throws: Flux2KleinVAEError.self) { _ = try encoder.mean(pixels: MLXArray.zeros([1, 3, 40, 32])) }
    }
}

@MainActor @Suite(.serialized) struct Flux2KleinEditRunModelTests {
    private func model() -> Flux2KleinRunModel { Flux2KleinRunModel(budgetBytes: { 40_000_000_000 }) }

    @Test func aPhotoSetsTheSizeToItsShapeAndRemovingItPutsTheDefaultBack() throws {
        let m = model()
        #expect(m.editMode == nil)
        m.setPhoto(try KleinEdit.photo(800, 600))
        #expect(m.widthText == "800" && m.heightText == "592")
        #expect(m.editMode == .instruct)
        m.editChoice = .redraw; m.strength = 0.25
        #expect(try m.resolve().get().edit == .redraw(strength: 0.25))
        m.removePhoto()
        #expect(m.editMode == nil && m.widthText == "1024" && m.heightText == "1024")
        #expect(try m.resolve().get().edit == nil)
    }

    @Test func aPhotoThatCanNotBeEditedIsRefusedInOneSentenceAndTheOldOneStays() throws {
        let m = model()
        m.setPhoto(try KleinEdit.photo(20, 20))
        #expect(m.photo == nil && m.errorText?.contains("at least 64 pixels") == true)
        m.setPhoto(try KleinEdit.photo(96, 64))
        m.setPhoto(try KleinEdit.photo(20, 20))
        #expect(m.photo?.width == 96)
    }

    @Test func theRunHandsThePhotoToTheStage() async throws {
        let m = model()
        m.setPhoto(try KleinEdit.photo(96, 64))
        m.widthText = "32"; m.heightText = "32"; m.stepsText = "2"; m.seedText = "7"; m.prompt = "make it blue"
        let log = Klein3hLog()
        let build: Flux2KleinRunModel.StageBuilder = { settings, onPhase in
            Flux2KleinStage(id: "t", name: "t", settings: settings, onPhase: onPhase) { _ in
                Flux2KleinEngine(stages: Klein3hTinyStages(log: log), budgetBytes: { 40_000_000_000 })
            }
        }
        m.start(modelID: "t", handedStage: build(try m.resolve().get(), { _ in }), makeStage: build)
        await m.waitForRun()
        #expect(m.errorText == nil && m.image != nil)
        #expect(log.residentAtMake.map(\.0).contains(.vaeEncoder))
    }
}
