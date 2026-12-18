import Foundation
import SpatialKit

/// TRELLIS.2's PBR texture and GLB (AM4c3d), as mlx-spatial `export.py` finishes an export: the vendored Metal bake
/// (`texture_bake.mm`) samples the decoded texture voxels at every texel of the UV atlas, projecting through the
/// pre-remesh surface; the reference Telea postprocess (`texture.py`) inpaints every texel without a valid sample; the GLB
/// writer (`glb_writer.cpp`) embeds both textures as PNG, with vertices turned from TRELLIS z-up to glTF y-up.
nonisolated enum Trellis2Texture {
    nonisolated struct Baked: Sendable {
        var size: Int
        /// `size × size × 4`, row-major.
        var baseColor: [UInt8]
        /// `size × size × 3`: occlusion (unused), roughness, metallic as glTF packs them.
        var metallicRoughness: [UInt8]
        /// Per texel: 0 no face, 1 sampled, 2 missing surface, 3 out of grid, 4 fallback, 5 surface fill.
        var coverage: [UInt8]
        var stats: [String: Double]
    }

    /// Texture voxels as the texture decoder leaves them: `[N, 4]` (batch, x, y, z) and `[N, 6]` attributes in [0, 1].
    static func bake(_ mesh: Trellis2UVMesh, voxels: [Int32], attributes: [Float], source: Trellis2Mesh,
                     textureSize: Int = 1024, decodeResolution: Int = 512) throws -> Baked {
        let voxelCount = voxels.count / 4
        guard voxelCount > 0, attributes.count == voxelCount * 6, mesh.faceCount > 0, source.faceCount > 0,
              textureSize > 0, decodeResolution > 0 else {
            throw Trellis2SpatialKit.Failure(message: "texture bake needs voxels, a UV mesh and a source surface")
        }
        let faces = mesh.faces.map(Int64.init), sourceFaces = source.faces.map(Int64.init)
        let origin: [Double] = [-0.5, -0.5, -0.5]
        var out = sk_arrays()
        defer { sk_arrays_free(&out) }
        let status = mesh.vertices.withUnsafeBufferPointer { v in
            faces.withUnsafeBufferPointer { f in
                mesh.uvs.withUnsafeBufferPointer { uv in
                    voxels.withUnsafeBufferPointer { c in
                        attributes.withUnsafeBufferPointer { a in
                            source.vertices.withUnsafeBufferPointer { sv in
                                sourceFaces.withUnsafeBufferPointer { sf in
                                    origin.withUnsafeBufferPointer { o in
                                        sk_bake_pbr_texture(
                                            v.baseAddress, Int64(mesh.vertexCount), f.baseAddress, Int64(mesh.faceCount),
                                            uv.baseAddress, c.baseAddress, a.baseAddress, Int64(voxelCount),
                                            Int64(textureSize), o.baseAddress, 1.0 / Double(decodeResolution),
                                            Int64(decodeResolution), Int64(textureSize * textureSize), sv.baseAddress,
                                            Int64(source.vertexCount), sf.baseAddress, Int64(source.faceCount), &out)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let arrays = try Trellis2Simplify.read(out, status: status)
        let texels = textureSize * textureSize
        guard let base = arrays["base_color_rgba"] as? [UInt8], let mr = arrays["metallic_roughness"] as? [UInt8],
              let coverage = arrays["coverage_mask"] as? [UInt8], base.count == texels * 4, mr.count == texels * 3,
              coverage.count == texels else {
            throw Trellis2SpatialKit.Failure(message: "texture bake returned no texture")
        }
        var stats: [String: Double] = [:]
        for (key, value) in arrays["stats"] as? [String: Any] ?? [:] {
            if let number = value as? NSNumber { stats[key] = number.doubleValue }
        }
        return Baked(size: textureSize, baseColor: base, metallicRoughness: mr, coverage: coverage, stats: stats)
    }

    /// `_apply_reference_telea_postprocess`: inpaint the texels with status 0, 2 or 3 — base colour RGB at radius 3,
    /// alpha and each metallic/roughness channel at radius 1 — leaving sampled texels untouched.
    static func inpaint(_ baked: Baked) throws -> Baked {
        let texels = baked.size * baked.size
        let mask = baked.coverage.map { $0 == 0 || $0 == 2 || $0 == 3 ? UInt8(1) : 0 }
        var result = baked
        let rgb = try telea(channels(baked.baseColor, stride: 4, of: 0..<3), channels: 3, mask: mask, size: baked.size,
                            radius: 3)
        let alpha = try telea(channels(baked.baseColor, stride: 4, of: 3..<4), channels: 1, mask: mask, size: baked.size,
                              radius: 1)
        for texel in 0..<texels {
            result.baseColor[4 * texel] = rgb[3 * texel]
            result.baseColor[4 * texel + 1] = rgb[3 * texel + 1]
            result.baseColor[4 * texel + 2] = rgb[3 * texel + 2]
            result.baseColor[4 * texel + 3] = alpha[texel]
        }
        for channel in 0..<3 {
            let painted = try telea(channels(baked.metallicRoughness, stride: 3, of: channel..<(channel + 1)),
                                    channels: 1, mask: mask, size: baked.size, radius: 1)
            for texel in 0..<texels { result.metallicRoughness[3 * texel + channel] = painted[texel] }
        }
        return result
    }

    static func channels(_ image: [UInt8], stride: Int, of range: Range<Int>) -> [UInt8] {
        var out: [UInt8] = []
        out.reserveCapacity(image.count / stride * range.count)
        for texel in 0..<(image.count / stride) {
            for channel in range { out.append(image[texel * stride + channel]) }
        }
        return out
    }

    static func telea(_ image: [UInt8], channels: Int, mask: [UInt8], size: Int, radius: Int32) throws -> [UInt8] {
        var out = sk_arrays()
        defer { sk_arrays_free(&out) }
        let status = image.withUnsafeBufferPointer { i in
            mask.withUnsafeBufferPointer { m in
                sk_telea_inpaint(i.baseAddress, Int64(size), Int64(size), Int64(channels), m.baseAddress, radius, &out)
            }
        }
        guard let painted = try Trellis2Simplify.read(out, status: status)["image"] as? [UInt8],
              painted.count == image.count else {
            throw Trellis2SpatialKit.Failure(message: "Telea inpaint returned no image")
        }
        return painted
    }

    /// `vertices_to_gltf_y_up` for `trellis-z-up`: (x, y, z) → (x, z, −y).
    static func yUp(_ vertices: [Float]) -> [Float] {
        var out = vertices
        for vertex in 0..<(vertices.count / 3) {
            out[3 * vertex + 1] = vertices[3 * vertex + 2]
            out[3 * vertex + 2] = -vertices[3 * vertex + 1]
        }
        return out
    }

    /// A self-contained GLB, named as mlx-spatial names a TRELLIS.2 export.
    static func glb(_ mesh: Trellis2UVMesh, texture: Baked) throws -> Data {
        let vertices = yUp(mesh.vertices), faces = mesh.faces.map(Int64.init)
        var out = sk_arrays()
        defer { sk_arrays_free(&out) }
        let status = vertices.withUnsafeBufferPointer { v in
            faces.withUnsafeBufferPointer { f in
                mesh.uvs.withUnsafeBufferPointer { uv in
                    texture.baseColor.withUnsafeBufferPointer { b in
                        texture.metallicRoughness.withUnsafeBufferPointer { m in
                            sk_textured_glb_payload(v.baseAddress, Int64(mesh.vertexCount), f.baseAddress,
                                                    Int64(mesh.faceCount), uv.baseAddress, b.baseAddress, m.baseAddress,
                                                    Int64(texture.size), "mlx-spatial SpatialKit TRELLIS.2",
                                                    "TRELLIS2_TexturedMesh", "TRELLIS2_PBR", &out)
                        }
                    }
                }
            }
        }
        guard let payload = try Trellis2Simplify.read(out, status: status)["payload"] as? [UInt8] else {
            throw Trellis2SpatialKit.Failure(message: "GLB writer returned nothing")
        }
        return Data(payload)
    }
}
