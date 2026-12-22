import CoreGraphics
import Foundation
import MLX

nonisolated enum TripoSplatEngine {
    /// Each set of checkpoint weights goes out of scope before the next stage starts.
    static func generate(image url: URL, directory: URL, seed: UInt64 = 42,
                         progress: (Int, Int) -> Void = { _, _ in }) throws -> Data {
        try generate(image: TripoSplatImage.readImage(url), directory: directory, seed: seed, progress: progress)
    }

    static func generate(image: CGImage, directory: URL, seed: UInt64,
                         progress: (Int, Int) -> Void) throws -> Data {
        let pixels = try TripoSplatImage.prepare(image, matteDirectory: directory)
        let image = try TripoSplatDINOEncoder(directory: directory).encode(rgb: pixels)
        try MLXErrorGuard.evaluate(image)
        Memory.clearCache()
        try Task.checkCancellation()
        let noise = MLXRandom.normal([1, 32, pixels.dim(1) / 8, pixels.dim(2) / 8],
                                     key: MLXRandom.RandomState(seed: seed))
        let patches = try TripoSplatVAEEncoder(directory: directory).encode(rgb: pixels, noise: noise)
        let conditioning = concatenated([MLXArray.zeros([1, 5, 128]), patches], axis: 1)
        try MLXErrorGuard.evaluate(conditioning)
        Memory.clearCache()
        try Task.checkCancellation()
        let latent = try TripoSplatFlow(directory: directory).sample(image: image, vae: conditioning,
                                                                     seed: seed, progress: progress)
        Memory.clearCache()
        try Task.checkCancellation()
        var random = SamplingRandom(seed: seed)
        return try TripoSplatDecoder(directory: directory).decode(latent: latent, using: &random)
    }

    /// SplitMix64 supplies a repeatable, per-run sequence for systematic octree draws.
    private struct SamplingRandom: RandomNumberGenerator {
        var seed: UInt64
        mutating func next() -> UInt64 {
            seed &+= 0x9E3779B97F4A7C15
            var value = seed
            value = (value ^ (value >> 30)) &* 0xBF58476D1CE4E5B9
            value = (value ^ (value >> 27)) &* 0x94D049BB133111EB
            return value ^ (value >> 31)
        }
    }
}
