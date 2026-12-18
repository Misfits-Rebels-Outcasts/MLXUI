import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// TRELLIS.2 AM4a: the packed-int8 loader and the DINOv3 ViT-L/16 conditioner.
struct Trellis2WeightsTests {
    /// A synthetic checkpoint with one packed `[out, in]` matrix (8-bit, group 64) and one dense bias.
    static func packed(out: Int = 8, in inputs: Int = 128, seed: UInt64 = 7) -> (MLXArray, [String: MLXArray], [String: String]) {
        let w = MLXRandom.normal([out, inputs], key: MLXRandom.key(seed))
        let (q, s, b) = quantized(w, groupSize: 64, bits: 8)
        let physical = ["proj.weight.__mlx_qweight__": q, "proj.weight.__mlx_scales__": s,
                        "proj.weight.__mlx_biases__": b!, "proj.bias": MLXArray.zeros([out])]
        let spec = #"{"format":"mlx-spatial-trellis2-runtime-affine-v1","policy":"selective-internal-linear-v1","mode":"affine","bits":8,"group_size":64,"checkpoint":"x","tensors":{"proj.weight":{"shape":[OUT,IN],"dtype":"F32"}}}"#
            .replacingOccurrences(of: "OUT", with: String(out)).replacingOccurrences(of: "IN", with: String(inputs))
        return (dequantized(q, scales: s, biases: b, groupSize: 64, bits: 8), physical,
                [Trellis2Weights.metadataKey: spec])
    }

    @Test func packedLinearMatchesItsDequantizedMatrix() throws {
        let (reference, physical, metadata) = Self.packed()
        let weights = try Trellis2Weights(name: "synthetic", physical: physical, metadata: metadata)
        #expect(weights.names == ["proj.weight", "proj.bias"])
        let x = MLXRandom.normal([2, 3, 128], key: MLXRandom.key(1))
        let y = try weights.linear(x, "proj")
        #expect(y.shape == [2, 3, 8])
        let error = try MLXErrorGuard.item(abs(y - matmul(x, reference.T)).max(), as: Float.self)
        #expect(error < 1e-3)
    }

    @Test func plainCheckpointLoadsDense() throws {
        let weights = try Trellis2Weights(name: "plain", physical: ["a.weight": MLXArray.ones([2, 64])], metadata: [:])
        #expect(try weights.dense("a.weight").shape == [2, 64])
    }

    @Test func malformedPackingIsRefusedByName() throws {
        let (_, physical, metadata) = Self.packed()
        func refuses(_ physical: [String: MLXArray], _ metadata: [String: String], _ needle: String) {
            do {
                _ = try Trellis2Weights(name: "bad", physical: physical, metadata: metadata)
                Issue.record("accepted a checkpoint that should fail with \(needle)")
            } catch {
                #expect(error.localizedDescription.contains(needle), "\(error.localizedDescription)")
            }
        }
        var missing = physical; missing["proj.weight.__mlx_scales__"] = nil
        refuses(missing, metadata, "incomplete")
        var both = physical; both["proj.weight"] = MLXArray.zeros([8, 128])
        refuses(both, metadata, "both packed and full precision")
        var orphan = physical; orphan["other.weight.__mlx_qweight__"] = MLXArray.zeros([1, 1], dtype: .uint32)
        refuses(orphan, metadata, "orphaned")
        let key = Trellis2Weights.metadataKey
        refuses(physical, [key: metadata[key]!.replacingOccurrences(of: "affine-v1", with: "affine-v9")], "format")
        refuses(physical, [key: metadata[key]!.replacingOccurrences(of: "linear-v1", with: "linear-v9")], "policy")
        refuses(physical, [key: metadata[key]!.replacingOccurrences(of: "[8,128]", with: "[8,64]")], "does not match")
    }
}

struct Trellis2DINOTests {
    static var weights: URL? {
        ProcessInfo.processInfo.environment["TRELLIS2_WEIGHTS"].map { URL(fileURLWithPath: $0) }
    }

    static func relativeRMS(_ a: MLXArray, _ b: MLXArray) throws -> Float {
        try MLXErrorGuard.item(sqrt(square(a - b).mean() / square(b).mean()), as: Float.self)
    }

    @Test func configIsCheckedFieldByField() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        var json: [String: Any] = ["model_type": "dinov3_vit", "hidden_size": 1024, "num_attention_heads": 16,
                                   "num_hidden_layers": 24, "num_register_tokens": 4, "patch_size": 16,
                                   "rope_theta": 100.0, "use_gated_mlp": false, "hidden_act": "gelu",
                                   "key_bias": false, "layer_norm_eps": 1e-05]
        let url = folder.appendingPathComponent("config.json")
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        #expect(try Trellis2DINOEncoder.config(at: url) == .trellis2ViTL)
        json["use_gated_mlp"] = true
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        #expect(throws: Trellis2Weights.InvalidCheckpoint.self) { try Trellis2DINOEncoder.config(at: url) }
    }

    @Test(.enabled(if: weights != nil))
    func smallImageMatchesReference() throws {
        let encoder = try Trellis2DINOEncoder(directory: #require(Self.weights))
        let pixels = (0..<(32 * 48 * 3)).map { Float($0 % 251) / 250 }
        let features = try encoder.encode(rgb: MLXArray(pixels).reshaped(1, 32, 48, 3))
        try #require(features.shape == [1, 11, 1024])
        let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Fixtures/Trellis2/dino-l16-golden.npy")
        let error = try Self.relativeRMS(features, MLX.loadArray(url: fixture))
        print("TRELLIS2-DINO small relative RMS", error)
        #expect(error < 0.01)
    }

    @Test(.enabled(if: weights != nil && ProcessInfo.processInfo.environment["TRELLIS2_DINO_REFERENCE"] != nil))
    func cond512MatchesReferenceOnTheCar() throws {
        let reference = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["TRELLIS2_DINO_REFERENCE"]))
        let encoder = try Trellis2DINOEncoder(directory: #require(Self.weights))
        let rgb = try MLX.loadArray(url: reference.appendingPathComponent("car-rgb-512.npy"))
        let clock = ContinuousClock.now
        let cond = try encoder.encode(rgb: rgb)
        try MLXErrorGuard.evaluate(cond)
        try #require(cond.shape == [1, 1029, 1024])
        let error = try Self.relativeRMS(cond, MLX.loadArray(url: reference.appendingPathComponent("car-cond-512.npy")))
        print("TRELLIS2-DINO cond_512 relative RMS", error, "seconds", clock.duration(to: .now),
              "peak GB", Double(GPU.peakMemory) / 1e9)
        #expect(error < 0.01)
    }
}
