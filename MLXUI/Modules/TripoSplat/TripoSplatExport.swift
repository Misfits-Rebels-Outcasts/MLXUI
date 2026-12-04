import Foundation
import MLX
import simd

extension TripoSplatDecoder {
    /// Decode one compact flow latent into the little-endian, 32-byte Gaussian splat format.
    nonisolated func decode<R: RandomNumberGenerator>(latent: MLXArray, count: Int = 8192,
                                                       using random: inout R) throws -> Data {
        let points = try samplePoints(latent: latent, count: count, using: &random)
        let features = try gaussianFeatures(points: points, latent: latent)
        return try splatData(points: points, features: features)
    }

    nonisolated func splatData(points: MLXArray, features: MLXArray) throws -> Data {
        guard points.ndim == 3, points.dim(0) == 1, points.dim(2) == 3,
              (1...8192).contains(points.dim(1)), features.shape == [1, points.dim(1), 480] else {
            throw InvalidInput(message: "Unexpected Gaussian point or feature dimensions")
        }
        let origins = try MLXErrorGuard.read(points.asType(.float32), as: Float.self)
        let values = try MLXErrorGuard.read(features.asType(.float32), as: Float.self)
        let perturbation = try MLXErrorGuard.read(parameter("gs.points_offset_perturbation").asType(.float32), as: Float.self)
        let base = try MLXErrorGuard.read(parameter("gs.base_offset_scale").asType(.float32), as: Float.self)
        guard perturbation.count == 96, base.count == 1,
              values.allSatisfy(\.isFinite), origins.allSatisfy(\.isFinite) else {
            throw InvalidInput(message: "Invalid Gaussian decoder parameters")
        }

        func softplus(_ x: Float) -> Float { max(x, 0) + log1p(exp(-abs(x))) }
        func byte(_ x: Float) -> UInt8 { UInt8(min(max(x, 0), 255)) }
        let scaleBias = log(expm1(Float(0.004)))
        let opacityBias = log(Float(0.1 / 0.9))
        let rotateX = simd_quatf(angle: .pi / 2, axis: SIMD3<Float>(1, 0, 0))
        let recordCount = points.dim(1) * 32
        var words: [UInt32] = []
        var importance: [Float] = []
        words.reserveCapacity(recordCount * 8)
        importance.reserveCapacity(recordCount)

        for point in 0..<points.dim(1) {
            if point.isMultiple(of: 32) { try Task.checkCancellation() }
            let start = point * 480
            for child in 0..<32 {
                var xyz = SIMD3<Float>.zero
                var scale = SIMD3<Float>.zero
                var rgba: UInt32 = 0
                let offsetScale = softplus(values[start + 448 + child] + base[0])
                let index = start + 3 * child
                for axis in 0..<3 {
                    let offset = tanh(values[index + axis] + perturbation[3 * child + axis])
                    xyz[axis] = origins[3 * point + axis] + offset * 0.75 * offsetScale - 0.5
                    scale[axis] = hypot(softplus(values[index + 192 + axis] + scaleBias), 0.0009)
                    let channel = byte((values[index + 96 + axis] * 0.2820948 + 0.5) * 255)
                    rgba |= UInt32(channel) << (8 * axis)
                }
                let alpha = 1 / (1 + exp(-(values[start + 416 + child] + opacityBias)))
                rgba |= UInt32(byte(alpha * 255)) << 24
                let r = start + 288 + 4 * child
                let q = simd_quatf(ix: values[r+1] * 0.1, iy: values[r+2] * 0.1,
                                   iz: values[r+3] * 0.1, r: 1 + values[r] * 0.1)
                guard q.length > 0 else { throw InvalidInput(message: "Degenerate Gaussian rotation") }
                let rotation = rotateX * q.normalized
                var packedRotation: UInt32 = 0
                for (axis, v) in [rotation.real, rotation.imag.x, rotation.imag.y, rotation.imag.z].enumerated() {
                    packedRotation |= UInt32(byte(v * 128 + 128)) << (8 * axis)
                }
                for v in [xyz.x, -xyz.z, xyz.y, scale.x, scale.y, scale.z] {
                    words.append(v.bitPattern.littleEndian)
                }
                words.append(rgba.littleEndian)
                words.append(packedRotation.littleEndian)
                importance.append(alpha * scale.x * scale.y * scale.z)
            }
        }
        try Task.checkCancellation()
        let order = importance.indices.sorted { importance[$0] > importance[$1] }
        var output = Data(capacity: recordCount * 32)
        try words.withUnsafeBytes { (buffer: UnsafeRawBufferPointer) in
            for (index, record) in order.enumerated() {
                if index.isMultiple(of: 4096) { try Task.checkCancellation() }
                output.append(contentsOf: buffer[(record * 32)..<((record + 1) * 32)])
            }
        }
        return output
    }
}
