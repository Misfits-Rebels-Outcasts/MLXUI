import CryptoKit
import Foundation

/// A pinned install can resolve every component offline and verify it before publishing the install marker.
nonisolated enum TripoSplatCheckpoint {
    static let repository = "mlx-community/tripo_splat_mlx"
    static let revision = "4b8f64a28ff96c3311cf2e0f6e39a936d47b0b8b"
    static let vaeRepository = "black-forest-labs/FLUX.2-klein-4B"
    static let vaeRevision = "e7b7dc27f91deacad38e78976d1f2b499d76a294"

    struct Component: Sendable {
        let repository: String
        let revision: String
        let path: String
        let bytes: Int64
        let sha256: String

        init(_ path: String, bytes: Int64, sha256: String,
             repository: String = TripoSplatCheckpoint.repository,
             revision: String = TripoSplatCheckpoint.revision) {
            self.repository = repository
            self.revision = revision
            self.path = path
            self.bytes = bytes
            self.sha256 = sha256
        }

        @concurrent func verify(at url: URL) async throws {
            let handle = try FileHandle(forReadingFrom: url)
            defer { try? handle.close() }
            var hash = SHA256()
            var length: Int64 = 0
            while let chunk = try handle.read(upToCount: 1 << 20), !chunk.isEmpty {
                try Task.checkCancellation()
                hash.update(data: chunk)
                length += Int64(chunk.count)
            }
            guard length == bytes, hash.finalize().hex == sha256 else {
                throw InstallError.downloadFailed("The checkpoint failed verification: " + path)
            }
        }
    }

    static let components = [
        Component("triposplat_fp16.safetensors", bytes: 741106994,
                  sha256: "c870b97ac1d6bc9177608a5ec625e19ef9f3c5019aa68f64b0fb7803abcd6d20"),
        Component("triposplat_vae_decoder_fp16.safetensors", bytes: 576148442,
                  sha256: "ed0d0c3d43b599e326845d0ec70f3cf77be9a55e2d97627ac3b34d2830763cc8"),
        Component("dino_v3_vit_h.safetensors", bytes: 1681247696,
                  sha256: "a29ef35101a16966972a0d50732a6f3a608ff7cfffb2afa9bbe9007cb842cc53"),
        Component("birefnet.safetensors", bytes: 444473596,
                  sha256: "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154"),
        Component("vae/diffusion_pytorch_model.safetensors", bytes: 168120878,
                  sha256: "ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04",
                  repository: vaeRepository, revision: vaeRevision)
    ]

    static func validateLayout(in directory: URL) throws {
        for component in components {
            let file = directory.appendingPathComponent(component.path)
            let size = try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize
            guard size == Int(component.bytes) else {
                throw InstallError.downloadFailed("Missing or incomplete checkpoint: " + component.path)
            }
        }
    }

    static func copyNotices(to directory: URL) throws {
        for name in ["TripoSplat", "DINOv3", "BiRefNet", "FLUX2"] {
            guard let source = Bundle.main.url(forResource: name + "-LICENSE", withExtension: "txt") else {
                throw InstallError.downloadFailed("Missing bundled license for " + name)
            }
            try FileManager.default.copyItem(at: source, to: directory.appendingPathComponent(source.lastPathComponent))
        }
    }
}
