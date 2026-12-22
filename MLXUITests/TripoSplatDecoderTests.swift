import Foundation
import MLX
import Testing
@testable import MLXUIKit

extension SplitMix64: RandomNumberGenerator {}

struct TripoSplatDecoderTests {
    private struct Golden: Decodable {
        let points: [Float]
        let logits: [Float]
        let features: [Float]
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["TRIPOSPLAT_WEIGHTS"] != nil))
    func fixedCoordinatesMatchReferenceDecoder() throws {
        let path = try #require(ProcessInfo.processInfo.environment["TRIPOSPLAT_WEIGHTS"])
        let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Fixtures/TripoSplat")
        let golden = try JSONDecoder().decode(Golden.self, from: Data(contentsOf: fixtures.appendingPathComponent("decoder-golden.json")))
        let latent = try MLX.loadArray(url: fixtures.appendingPathComponent("cube-latent.npy"))
        let decoder = try TripoSplatDecoder(directory: URL(fileURLWithPath: path))
        let points = MLXArray(golden.points).reshaped(1, 3, 3)
        let reference = try Data(contentsOf: fixtures.appendingPathComponent("fixed-points.splat"))
        let exported = try decoder.splatData(points: points, features: MLXArray(golden.features).reshaped(1, 3, 480))
        try #require(exported.count == 96 * 32 && exported.count == reference.count)
        for start in stride(from: 0, to: exported.count, by: 32) {
            for axis in 0..<6 {
                let offset = start + 4 * axis
                let actual = exported.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: offset, as: Float.self) }
                let expected = reference.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: offset, as: Float.self) }
                #expect(abs(actual - expected) < 0.00001)
            }
            for offset in 24..<28 {
                #expect(abs(Int(exported[start + offset]) - Int(reference[start + offset])) <= 1)
            }
            // q and -q represent the same rotation. Compare the signed components together.
            let q = (28..<32).map { Int(exported[start + $0]) - 128 }
            let target = (28..<32).map { Int(reference[start + $0]) - 128 }
            #expect([1, -1].contains { sign in zip(q, target).allSatisfy { abs($0 - sign * $1) <= 2 } })
        }
        let logits = try decoder.octreeLogits(points: points, resolution: 2, latent: latent)
        let features = try decoder.gaussianFeatures(points: points, latent: latent)
        for (actual, expected) in [(logits, golden.logits), (features, golden.features)] {
            let predicted = actual.asType(.float32).asArray(Float.self)
            try #require(predicted.count == expected.count)
            let squaredError = zip(predicted, expected).reduce(0.0) { $0 + pow(Double($1.0 - $1.1), 2) }
            let energy = expected.reduce(0.0) { $0 + Double($1 * $1) }
            let relativeRMS = sqrt(squaredError / energy)
            print("TripoSplat decoder relative RMS:", relativeRMS, "values:", predicted.count)
            #expect(relativeRMS < 0.02)
        }
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["TRIPOSPLAT_WEIGHTS"] != nil))
    func samplesCubeAcrossEightOctreeLevels() throws {
        let path = try #require(ProcessInfo.processInfo.environment["TRIPOSPLAT_WEIGHTS"])
        let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Fixtures/TripoSplat")
        let latent = try MLX.loadArray(url: fixtures.appendingPathComponent("cube-latent.npy"))
        let decoder = try TripoSplatDecoder(directory: URL(fileURLWithPath: path))
        var rng = SplitMix64(seed: 42)
        let points = try decoder.samplePoints(latent: latent, count: 32, using: &rng)
        #expect(points.shape == [1, 32, 3])
        let values = points.asArray(Float.self)
        #expect(values.allSatisfy { $0.isFinite && (0...1).contains($0) })
        for axis in 0..<3 {
            let coordinates = (0..<32).map { values[$0 * 3 + axis] }
            #expect(Set(coordinates).count > 1)
        }
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["TRIPOSPLAT_FULL_DECODER"] == "1"))
    func decodesFullCubeLatent() throws {
        let env = ProcessInfo.processInfo.environment
        let path = try #require(env["TRIPOSPLAT_WEIGHTS"])
        let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Fixtures/TripoSplat")
        Memory.clearCache()
        Memory.peakMemory = 0
        let start = ContinuousClock.now
        let decoder = try TripoSplatDecoder(directory: URL(fileURLWithPath: path))
        let latent = try MLX.loadArray(url: fixtures.appendingPathComponent("cube-latent.npy"))
        var rng = SplitMix64(seed: 42)
        let data = try decoder.decode(latent: latent, using: &rng)
        try #require(data.count == 262144 * 32)
        var low = Array(repeating: Float.infinity, count: 3)
        var high = Array(repeating: -Float.infinity, count: 3)
        var visible = 0
        var finiteGeometry = true
        data.withUnsafeBytes { raw in
            for start in stride(from: 0, to: data.count, by: 32) {
                for axis in 0..<3 {
                    let pos = raw.loadUnaligned(fromByteOffset: start + axis * 4, as: Float.self)
                    let scale = raw.loadUnaligned(fromByteOffset: start + 12 + axis * 4, as: Float.self)
                    finiteGeometry = finiteGeometry && pos.isFinite && scale.isFinite && scale > 0
                    low[axis] = min(low[axis], pos)
                    high[axis] = max(high[axis], pos)
                }
                if raw[start + 27] > 0 { visible += 1 }
            }
        }
        let spans = zip(high, low).map(-)
        #expect(finiteGeometry)
        #expect(visible > 240000)
        for (span, reference) in zip(spans, [Float(0.8171), 0.5388, 0.8008]) {
            #expect(abs(span - reference) < 0.12)
        }
        Attachment.record(data, named: "triposplat-native-decoder-cube.splat")
        print("Full cube decoder elapsed", start.duration(to: .now), "peak MLX bytes", Memory.peakMemory,
              "visible records", visible, "spans", spans)
    }
}
