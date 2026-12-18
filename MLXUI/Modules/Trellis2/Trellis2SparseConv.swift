import Foundation
import MLX

/// Voxel coordinates on the CPU, `(z, y, x)` per voxel (batch is always 0 here), with the 3×3×3 submanifold
/// neighbourhood the sparse convolutions use (AM4c1). Ported from the reference `sparse_conv_map_vectorized` /
/// `weighted_sparse_conv_chunked`: output voxels are the input voxels; kernel offsets are lexicographic (dz, dy, dx)
/// from −1 to +1, matching a `[out, kz, ky, kx, in]` weight.
nonisolated struct Trellis2Voxels: Sendable {
    /// Flat `[z0, y0, x0, z1, …]`.
    let zyx: [Int32]
    var count: Int { zyx.count / 3 }

    init(zyx: [Int32]) { self.zyx = zyx }

    /// From `[N, 4]` (batch, z, y, x) or `[N, 3]` coordinates.
    init(_ coordinates: MLXArray) throws {
        let columns = coordinates.dim(1)
        let values = try MLXErrorGuard.read(coordinates.asType(.int32).reshaped(-1), as: Int32.self)
        var zyx: [Int32] = []
        zyx.reserveCapacity(coordinates.dim(0) * 3)
        for row in 0..<coordinates.dim(0) {
            let base = row * columns + (columns == 4 ? 1 : 0)
            zyx += [values[base], values[base + 1], values[base + 2]]
        }
        self.zyx = zyx
    }

    /// `[N, 4]` with batch 0, for comparisons and the mesh stage.
    var coordinates: MLXArray {
        var rows: [Int32] = []
        rows.reserveCapacity(count * 4)
        for i in 0..<count { rows += [0, zyx[3 * i], zyx[3 * i + 1], zyx[3 * i + 2]] }
        return MLXArray(rows).reshaped(count, 4)
    }

    /// `[N, 27]` source rows for each voxel and kernel offset; `count` (a zero row the caller appends) where empty.
    func neighbours() -> [Int32] {
        let n = count
        guard n > 0 else { return [] }
        var dims = (Int64(1), Int64(1), Int64(1))
        for i in 0..<n {
            dims.0 = max(dims.0, Int64(zyx[3 * i]) + 1)
            dims.1 = max(dims.1, Int64(zyx[3 * i + 1]) + 1)
            dims.2 = max(dims.2, Int64(zyx[3 * i + 2]) + 1)
        }
        let flat = (0..<n).map { Int64(zyx[3 * $0]) * dims.1 * dims.2 + Int64(zyx[3 * $0 + 1]) * dims.2 + Int64(zyx[3 * $0 + 2]) }
        let order = (0..<n).sorted { flat[$0] < flat[$1] }
        let sorted = order.map { flat[$0] }
        var table = [Int32](repeating: Int32(n), count: n * 27)
        let workers = max(1, ProcessInfo.processInfo.activeProcessorCount)
        let chunk = (n + workers - 1) / workers
        table.withUnsafeMutableBufferPointer { out in
            let out = out
            DispatchQueue.concurrentPerform(iterations: workers) { worker in
                let start = worker * chunk, end = min(n, start + chunk)
                guard start < end else { return }
                for target in start..<end {
                    let z = Int64(zyx[3 * target]), y = Int64(zyx[3 * target + 1]), x = Int64(zyx[3 * target + 2])
                    var k = 0
                    for dz in -1...1 { for dy in -1...1 { for dx in -1...1 {
                        defer { k += 1 }
                        let (cz, cy, cx) = (z + Int64(dz), y + Int64(dy), x + Int64(dx))
                        guard cz >= 0, cy >= 0, cx >= 0, cz < dims.0, cy < dims.1, cx < dims.2 else { continue }
                        let key = cz * dims.1 * dims.2 + cy * dims.2 + cx
                        var lo = 0, hi = n
                        while lo < hi { let mid = (lo + hi) / 2; if sorted[mid] < key { lo = mid + 1 } else { hi = mid } }
                        if lo < n, sorted[lo] == key { out[target * 27 + k] = Int32(order[lo]) }
                    } } }
                }
            }
        }
        return table
    }

    /// Channel-to-spatial (`_channel_to_spatial`): each voxel splits into the children its `[N, 8]` mask selects, child
    /// `c` at `2·(z, y, x) + (c & 1, c >> 1 & 1, c >> 2 & 1)`. Returns the child voxels and, per child, the row of the
    /// `[N·8, C/8]` feature view to gather (`8·source + c`).
    func subdivided(by mask: [Bool]) throws -> (Trellis2Voxels, [Int32]) {
        precondition(mask.count == count * 8)
        var children: [Int32] = [], rows: [Int32] = []
        for source in 0..<count {
            for child in 0..<8 where mask[source * 8 + child] {
                children += [2 * zyx[3 * source] + Int32(child & 1),
                             2 * zyx[3 * source + 1] + Int32(child >> 1 & 1),
                             2 * zyx[3 * source + 2] + Int32(child >> 2 & 1)]
                rows.append(Int32(source * 8 + child))
            }
        }
        guard !rows.isEmpty else {
            throw Trellis2Weights.InvalidCheckpoint(message: "TRELLIS.2 decoder subdivision selected no voxels")
        }
        return (Trellis2Voxels(zyx: children), rows)
    }
}

nonisolated enum Trellis2SparseConv {
    static let rowBlock = 65_536

    /// Submanifold 3×3×3 convolution: `features` `[N, Cin]`, `weight` `[Cout, 3, 3, 3, Cin]`, float32, accumulated in
    /// kernel order as the reference.
    static func apply(_ features: MLXArray, neighbours: [Int32], weight: MLXArray, bias: MLXArray) throws -> MLXArray {
        let n = features.dim(0), cin = features.dim(1), cout = weight.dim(0)
        let kernels = weight.asType(.float32).transposed(1, 2, 3, 4, 0).reshaped(27, cin, cout)
        let padded = concatenated([features.asType(.float32), MLXArray.zeros([1, cin])], axis: 0)
        let table = MLXArray(neighbours).reshaped(n, 27)
        var blocks: [MLXArray] = []
        for start in stride(from: 0, to: n, by: rowBlock) {
            try Task.checkCancellation()
            let rows = table[start..<min(start + rowBlock, n)]
            var sum = MLXArray.zeros([rows.dim(0), cout])
            for k in 0..<27 {
                sum = sum + matmul(padded.take(rows[0..., k], axis: 0), kernels[k])
            }
            try MLXErrorGuard.evaluate(sum)
            blocks.append(sum)
        }
        return concatenated(blocks, axis: 0) + bias.asType(.float32)
    }
}
