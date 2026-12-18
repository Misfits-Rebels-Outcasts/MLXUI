import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// TRELLIS.2 AM4c1: the voxel helpers behind the decoders.
struct Trellis2VoxelTests {
    /// On a fully occupied grid a submanifold conv is a zero-padded dense conv3d.
    @Test func sparseConvMatchesDenseConvOnAFullGrid() throws {
        let d = 4, cin = 3, cout = 5
        var zyx: [Int32] = []
        for z in 0..<d { for y in 0..<d { for x in 0..<d { zyx += [Int32(z), Int32(y), Int32(x)] } } }
        let voxels = Trellis2Voxels(zyx: zyx)
        MLXRandom.seed(7)
        let features = MLXRandom.normal([d * d * d, cin])
        let weight = MLXRandom.normal([cout, 3, 3, 3, cin])
        let bias = MLXRandom.normal([cout])
        let sparse = try Trellis2SparseConv.apply(features, neighbours: voxels.neighbours(), weight: weight, bias: bias)
        let dense = conv3d(features.reshaped(1, d, d, d, cin), weight, padding: 1).reshaped(d * d * d, cout) + bias
        #expect(try MLXErrorGuard.item(abs(sparse - dense).max(), as: Float.self) < 1e-4)
    }

    @Test func neighboursSkipEmptyCellsAndKeepKernelOrder() {
        // (0,0,0) and (0,0,1): offset (0,0,+1) is kernel 14, (0,0,−1) is kernel 12, the centre is 13.
        let table = Trellis2Voxels(zyx: [0, 0, 0, 0, 0, 1]).neighbours()
        #expect(table[13] == 0 && table[14] == 1 && table[27 + 12] == 0 && table[27 + 13] == 1)
        #expect(table.filter { $0 == 2 }.count == 54 - 4)
    }

    /// `_channel_to_spatial`: children in source order then child index, child bit 0 → z, 1 → y, 2 → x.
    @Test func subdivisionOrdersChildrenAsTheReference() throws {
        var mask = [Bool](repeating: false, count: 16)
        mask[1] = true; mask[6] = true; mask[8] = true
        let (children, rows) = try Trellis2Voxels(zyx: [1, 2, 3, 0, 0, 0]).subdivided(by: mask)
        #expect(children.zyx == [3, 4, 6, 2, 5, 7, 0, 0, 0])
        #expect(rows == [1, 6, 8])
        #expect(throws: Trellis2Weights.InvalidCheckpoint.self) {
            try Trellis2Voxels(zyx: [0, 0, 0]).subdivided(by: [Bool](repeating: false, count: 8))
        }
    }

    /// Logits > 0, max-pooled 2×2×2, scan-line order.
    @Test func occupancyPoolsAndThresholds() throws {
        var logits = [Float](repeating: -1, count: 64)
        logits[0] = 0.5                         // (0,0,0) → (0,0,0)
        logits[3 * 16 + 3 * 4 + 2] = 2          // (3,3,2) → (1,1,1)
        logits[1 * 16 + 0 * 4 + 3] = 0          // not > 0
        let voxels = try Trellis2Decoders.occupied(logits: MLXArray(logits).reshaped(1, 4, 4, 4, 1), resolution: 2)
        #expect(voxels.zyx == [0, 0, 0, 1, 1, 1])
    }
}

/// Real-weight parity against `RSI/trellis2-reference/decoders/` (dumped by `dump_decoders.py` from the AM4b car
/// outputs, journal 2026-869). Set `TEST_RUNNER_TRELLIS2_WEIGHTS`, `TEST_RUNNER_TRELLIS2_FLOW_REFERENCE` (the inputs) and
/// `TEST_RUNNER_TRELLIS2_DECODER_REFERENCE`.
struct Trellis2DecoderTests {
    static let env = ProcessInfo.processInfo.environment
    static var weights: URL? { env["TRELLIS2_WEIGHTS"].map { URL(fileURLWithPath: $0) } }
    static var flows: URL? { env["TRELLIS2_FLOW_REFERENCE"].map { URL(fileURLWithPath: $0) } }
    static var reference: URL? { env["TRELLIS2_DECODER_REFERENCE"].map { URL(fileURLWithPath: $0) } }
    static var ready: Bool { weights != nil && flows != nil && reference != nil }

    static func load(_ folder: URL?, _ name: String) throws -> MLXArray {
        try MLX.loadArray(url: #require(folder).appendingPathComponent(name))
    }

    static func ints(_ a: MLXArray) throws -> [Int32] { try MLXErrorGuard.read(a.asType(.int32).reshaped(-1), as: Int32.self) }

    static func rms(_ a: MLXArray, _ b: MLXArray) throws -> Float {
        try MLXErrorGuard.item(sqrt(square(a.asType(.float32) - b).mean() / square(b).mean()), as: Float.self)
    }

    static func peak() -> String { String(format: "%.2f GB", Double(GPU.peakMemory) / 1e9) }

    @Test(.enabled(if: ready))
    func sparseStructureDecoderGivesTheReferenceVoxels() throws {
        GPU.resetPeakMemory()
        let start = Date()
        let voxels = try Trellis2Decoders.sparseStructure(directory: #require(Self.weights),
                                                          latent: Self.load(Self.flows, "ss-latent.npy"))
        let expected = try Trellis2Voxels(Self.load(Self.flows, "coords.npy"))
        print("TRELLIS2-DEC sparse", voxels.count, "voxels", String(format: "%.1fs", Date().timeIntervalSince(start)), Self.peak())
        #expect(voxels.zyx == expected.zyx)
    }

    @Test(.enabled(if: ready))
    func shapeAndTextureDecodersMatch() throws {
        let directory = try #require(Self.weights)
        let voxels = try Trellis2Voxels(Self.load(Self.flows, "coords.npy"))
        GPU.resetPeakMemory()
        var start = Date()
        let shape = try Trellis2Decoders.shape(directory: directory, voxels: voxels,
                                               features: Self.load(Self.flows, "shape-slat.npy"))
        let shapeError = try Self.rms(shape.fields, Self.load(Self.reference, "shape-fields.npy"))
        print("TRELLIS2-DEC shape", shape.voxels.count, "voxels rms", shapeError,
              String(format: "%.1fs", Date().timeIntervalSince(start)), Self.peak())
        #expect(try shape.voxels.zyx == Trellis2Voxels(Self.load(Self.reference, "shape-coords.npy")).zyx)
        for (level, mask) in shape.subdivisions.enumerated() {
            let expected = try Self.ints(Self.load(Self.reference, "shape-subdiv-\(level).npy")).map { $0 != 0 }
            #expect(mask == expected, "subdivision \(level)")
        }
        #expect(shapeError < 1e-3)

        GPU.resetPeakMemory()
        start = Date()
        let (texVoxels, attributes) = try Trellis2Decoders.texture(directory: directory, voxels: voxels,
            features: Self.load(Self.flows, "texture-slat.npy"), guide: shape.subdivisions)
        let texError = try Self.rms(attributes, Self.load(Self.reference, "tex-attributes.npy"))
        print("TRELLIS2-DEC texture rms", texError, String(format: "%.1fs", Date().timeIntervalSince(start)), Self.peak())
        #expect(texVoxels.zyx == shape.voxels.zyx)
        #expect(texError < 1e-3)
    }
}
