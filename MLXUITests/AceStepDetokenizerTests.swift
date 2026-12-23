import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// MC6-6: planner codes to source latents against upstream's own classes (`Fixtures/MC6/mc6_detok_tiny.safetensors`).
@Suite(.serialized)
struct AceStepDetokenizerTests {
    static var fixtureURL: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Fixtures/MC6/mc6_detok_tiny.safetensors")
    }

    /// The tiny weights under the turbo file's names, the config and the reference tensors.
    static func load() throws -> (weights: [String: MLXArray], config: Data, reference: [String: MLXArray]) {
        let index = try SafetensorsIndex(url: fixtureURL)
        let all = try index.read(index.names)
        var weights: [String: MLXArray] = [:], reference: [String: MLXArray] = [:]
        for (k, v) in all { if k.hasPrefix("w.") { weights[String(k.dropFirst(2))] = v } else { reference[k] = v } }
        return (weights, Data(try #require(index.metadata["config"]).utf8), reference)
    }

    static func maxDiff(_ a: MLXArray, _ b: MLXArray) throws -> Float {
        try #require(a.shape == b.shape, "\(a.shape) vs \(b.shape)")
        return abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    @Test func codesToLatentsMatchUpstream() throws {
        let (weights, config, reference) = try Self.load()
        let codes = try #require(reference["in.codes"]).asArray(Int32.self).map(Int.init)
        #expect(codes.first == 0 && codes.last == 63_999 && codes.count == 14)
        let values = MLXArray(try AceStepDetokenizer.values(codes), [1, codes.count, 6])
        #expect(try Self.maxDiff(values, #require(reference["out.codes"])) <= 1e-6)
        let detokenizer = try AceStepDetokenizer(configJSON: config, weights: weights)
        #expect(try Self.maxDiff(detokenizer.quantized(codes), #require(reference["out.quantized"])) <= 1e-5)
        let latents = try Self.maxDiff(detokenizer.latents(codes), #require(reference["out.latents"]))
        print("ACESTEP-DETOK maxAbs=\(latents)")
        #expect(latents <= 1e-5)
    }

    @Test func aCodeOutsideTheCodebookIsRefused() {
        #expect(throws: AceStepPlannerError.badCode(64_000)) { try AceStepDetokenizer.values([64_000]) }
        #expect(throws: AceStepPlannerError.badCode(-1)) { try AceStepDetokenizer.values([-1]) }
    }

    @Test func aMissingWeightIsNamed() throws {
        var (weights, config, _) = try Self.load()
        weights["detokenizer.norm.weight"] = nil
        #expect(throws: AceStepWeightsError.self) { try AceStepDetokenizer(configJSON: config, weights: weights) }
    }

    @Test func latentsAreCutOrContinuedWithSilence() throws {
        let latents = MLXArray((0 ..< 20).map(Float.init), [1, 10, 2]), silence = MLXArray((100 ..< 120).map(Float.init), [10, 2])
        #expect(AceStepDetokenizer.fit(latents, frames: 4, silence: silence).asArray(Float.self) == (0 ..< 8).map(Float.init))
        #expect(AceStepDetokenizer.fit(latents, frames: 12, silence: silence).asArray(Float.self) == (0 ..< 20).map(Float.init) + [100, 101, 102, 103])
    }
}
