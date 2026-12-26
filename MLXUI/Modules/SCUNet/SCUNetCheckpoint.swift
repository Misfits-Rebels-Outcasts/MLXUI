import Foundation

/// SCUNet (Kai Zhang and others, ETH Zurich; code Apache-2.0, weights MIT), the version for real photos that stays closest to the
/// picture (`real_psnr`), as mlx-community's MLX conversion pinned to one revision.
nonisolated enum SCUNetCheckpoint {
    static let family = "SCUNet"
    static let display = "SCUNet"
    static let repository = "mlx-community/SCUNet-color-real-psnr-fp32"
    static let revision = "183da1dde9daed6523785e2cebfc3d9a36b958ce"
    static let weights = "model.safetensors"

    /// Measured 2026-12-26 (`SCUNetSmokeTests`): 5.12 GB at most for the whole process, on an 8,192 x 8,192 photo.
    static let peakBytes: Int64 = 5_200_000_000

    static let components: [PinnedComponent] = [
        PinnedComponent(weights, bytes: 71_839_568, sha256: "9bf4f65cdf58069f62a2c686dd4e839caeb310e601ded58426ac90e6510a59b5", repository: repository, revision: revision),
    ]
}
