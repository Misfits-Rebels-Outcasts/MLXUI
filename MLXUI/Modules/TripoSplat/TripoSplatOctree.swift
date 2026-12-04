import MLX

extension TripoSplatDecoder {
    private struct Cell {
        let xyz: SIMD3<Int32>
        let count: Int
    }

    /// Systematic resampling assigns every draw to a child, retaining reference XYZ bit order.
    nonisolated func samplePoints<R: RandomNumberGenerator>(
        latent: MLXArray, count: Int = 8192, using random: inout R
    ) throws -> MLXArray {
        guard (1...8192).contains(count) else {
            throw InvalidInput(message: "Expected between 1 and 8192 octree points")
        }
        var cells = [Cell(xyz: .zero, count: count)]
        for level in 1...8 {
            try Task.checkCancellation()
            let resolution = 1 << level
            var coordinates: [Float] = []
            coordinates.reserveCapacity(cells.count * 3)
            for cell in cells {
                for axis in 0..<3 {
                    coordinates.append((Float(cell.xyz[axis]) + 0.5) / Float(resolution / 2))
                }
            }
            let points = MLXArray(coordinates).reshaped(1, cells.count, 3)
            let logits = try octreeLogits(points: points, resolution: resolution, latent: latent)
            let probabilities = try MLXErrorGuard.read(softmax(logits, axis: -1).asType(.float32), as: Float.self)
            var next: [Cell] = []
            next.reserveCapacity(min(count, 8 * cells.count))
            for (index, cell) in cells.enumerated() {
                let row = probabilities[(8 * index)..<(8 * index + 8)]
                let total = row.reduce(0, +)
                guard total.isFinite, total > 0 else {
                    throw InvalidInput(message: "Invalid octree probabilities at level " + String(level))
                }
                let offset = Float.random(in: 0..<1, using: &random)
                var cumulative: Float = 0
                var draw = 0
                for (child, probability) in row.enumerated() {
                    cumulative += probability / max(1, total)
                    let first = draw
                    while draw < cell.count && (child == 7 || (Float(draw) + offset) / Float(cell.count) <= cumulative) {
                        draw += 1
                    }
                    if draw > first {
                        let bits = SIMD3<Int32>(Int32(child & 1), Int32((child >> 1) & 1), Int32(child >> 2))
                        next.append(Cell(xyz: (cell.xyz &* 2) &+ bits, count: draw - first))
                    }
                }
            }
            cells = next
        }
        var output: [Float] = []
        output.reserveCapacity(count * 3)
        for cell in cells {
            for _ in 0..<cell.count {
                for axis in 0..<3 {
                    output.append((Float(cell.xyz[axis]) + Float.random(in: 0..<1, using: &random)) / 256)
                }
            }
        }
        return MLXArray(output).reshaped(1, count, 3)
    }
}
