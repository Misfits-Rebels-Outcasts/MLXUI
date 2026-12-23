import Foundation
import MLX
import MLXNN

// FLUX.2 Klein VAE encoder: the half of `AutoencoderKLFlux2` (diffusers 0.37.1) that image editing needs, in the checkpoint's own key names:
//   encoder.{conv_in, down_blocks.N.{resnets.M, downsamplers.0.conv}, mid_block, conv_norm_out, conv_out}, quant_conv, bn.running_mean / bn.running_var.
// It is a separate module from `Flux2KleinVAE` (the decoder), so a text -> image run never loads it and an editing run holds one of the two at a time.
// The resnet, mid block and BatchNorm statistics are the decoder's classes. Checked against `g3d_vae.safetensors` and `g4_edit.safetensors`.

/// diffusers `Downsample2D(padding: 0)`: pad one pixel at the right and the bottom, then a stride-2 3 x 3 convolution.
nonisolated final class Flux2KleinVAEDownsampler: Module {
    @ModuleInfo(key: "conv") var conv: Conv2d

    init(channels: Int) {
        self._conv.wrappedValue = Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 3, stride: 2, padding: 0)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { conv(padded(x, widths: [0, [0, 1], [0, 1], 0])) }
}

nonisolated final class Flux2KleinVAEDownBlock: Module {
    @ModuleInfo(key: "resnets") var resnets: [Flux2KleinVAEResnet]
    @ModuleInfo(key: "downsamplers") var downsamplers: [Flux2KleinVAEDownsampler]

    init(inChannels: Int, outChannels: Int, resnetCount: Int, groups: Int, hasDownsampler: Bool) {
        self._resnets.wrappedValue = (0 ..< resnetCount).map {
            Flux2KleinVAEResnet(inChannels: $0 == 0 ? inChannels : outChannels, outChannels: outChannels, groups: groups)
        }
        self._downsamplers.wrappedValue = hasDownsampler ? [Flux2KleinVAEDownsampler(channels: outChannels)] : []
        super.init()
    }
}

nonisolated final class Flux2KleinVAEEncoderNet: Module {
    @ModuleInfo(key: "conv_in") var convIn: Conv2d
    @ModuleInfo(key: "down_blocks") var downBlocks: [Flux2KleinVAEDownBlock]
    @ModuleInfo(key: "mid_block") var midBlock: Flux2KleinVAEMidBlock
    @ModuleInfo(key: "conv_norm_out") var convNormOut: GroupNorm
    @ModuleInfo(key: "conv_out") var convOut: Conv2d

    init(_ s: Flux2KleinVAEShape) {
        let channels = s.blockOutChannels
        self._convIn.wrappedValue = Conv2d(inputChannels: s.outChannels, outputChannels: channels[0], kernelSize: 3, padding: 1)
        var blocks: [Flux2KleinVAEDownBlock] = []
        var previous = channels[0]
        for (i, out) in channels.enumerated() {
            blocks.append(Flux2KleinVAEDownBlock(inChannels: previous, outChannels: out, resnetCount: s.layersPerBlock, groups: s.groups,
                                                 hasDownsampler: i < channels.count - 1))
            previous = out
        }
        self._downBlocks.wrappedValue = blocks
        self._midBlock.wrappedValue = Flux2KleinVAEMidBlock(channels: previous, groups: s.groups)
        self._convNormOut.wrappedValue = GroupNorm(groupCount: s.groups, dimensions: previous, eps: 1e-6, affine: true, pytorchCompatible: true)
        self._convOut.wrappedValue = Conv2d(inputChannels: previous, outputChannels: 2 * s.latentChannels, kernelSize: 3, padding: 1)
        super.init()
    }

    /// Evaluates after every layer, as the decoder does, so MLX frees each full-resolution temporary before the next one, and Stop is checked there.
    func callAsFunction(_ x: MLXArray) throws -> MLXArray {
        var h = convIn(x)
        for block in downBlocks {
            for resnet in block.resnets {
                try Task.checkCancellation()
                h = resnet(h)
                try MLXErrorGuard.evaluate(h)
            }
            if let down = block.downsamplers.first {
                h = down(h)
                try MLXErrorGuard.evaluate(h)
            }
        }
        try Task.checkCancellation()
        return convOut(silu(convNormOut(midBlock(h))))
    }
}

nonisolated final class Flux2KleinVAEEncoder: Module {
    @ModuleInfo(key: "encoder") var encoder: Flux2KleinVAEEncoderNet
    @ModuleInfo(key: "quant_conv") var quantConv: Conv2d
    @ModuleInfo(key: "bn") var bn: Flux2KleinVAEBatchNormStats

    let shape: Flux2KleinVAEShape

    init(_ shape: Flux2KleinVAEShape) {
        self.shape = shape
        self._encoder.wrappedValue = Flux2KleinVAEEncoderNet(shape)
        self._quantConv.wrappedValue = Conv2d(inputChannels: 2 * shape.latentChannels, outputChannels: 2 * shape.latentChannels, kernelSize: 1)
        self._bn.wrappedValue = Flux2KleinVAEBatchNormStats(channels: shape.packedChannels)
        super.init()
    }

    /// The latent distribution's mean `[1, latent, H/8, W/8]` (diffusers `retrieve_latents(..., sample_mode: "argmax")`), float32, evaluated.
    /// `pixels` is `[1, 3, H, W]` in [-1, 1].
    func mean(pixels: MLXArray) throws -> MLXArray {
        let multiple = (1 << (shape.blockOutChannels.count - 1)) * shape.patch
        guard pixels.ndim == 4, pixels.dim(1) == shape.outChannels, pixels.dim(2) % multiple == 0, pixels.dim(3) % multiple == 0 else {
            throw Flux2KleinVAEError.badInput("expected a picture [1, \(shape.outChannels), H, W] with sides that are multiples of \(multiple), got \(pixels.shape)")
        }
        let moments = quantConv(try encoder(pixels.asType(quantConv.weight.dtype).transposed(0, 2, 3, 1)))
        let mean = moments[.ellipsis, 0 ..< shape.latentChannels].transposed(0, 3, 1, 2).asType(.float32)
        try MLXErrorGuard.evaluate(mean)
        return mean
    }

    /// What the image model reads: the mean, patchified and BatchNorm-normalised, `[1, 4 x latent, H/16, W/16]`, float32, evaluated
    /// (diffusers `Flux2KleinPipeline._encode_vae_image`; the inverse of the decoder's `denormalize` + `unpatchify`).
    func packedLatents(pixels: MLXArray) throws -> MLXArray {
        let packed = Flux2KleinLatents.normalize(Flux2KleinLatents.patchify(try mean(pixels: pixels)), mean: bn.runningMean.asType(.float32),
                                                 variance: bn.runningVar.asType(.float32), eps: shape.batchNormEps)
        try MLXErrorGuard.evaluate(packed)
        return packed
    }

    // MARK: Loading

    /// The decoder's half of the checkpoint, and the BatchNorm step counter.
    static func isIgnoredName(_ key: String) -> Bool {
        key.hasPrefix("decoder.") || key.hasPrefix("post_quant_conv.") || key == "bn.num_batches_tracked"
    }

    /// Production entry: `vae/` of an installed Klein model, in the checkpoint's bf16.
    static func load(vaeDirectory dir: URL) throws -> Flux2KleinVAEEncoder {
        let config = try Flux2KleinVAEConfig.decode(from: Data(contentsOf: dir.appendingPathComponent("config.json")))
        let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !files.isEmpty else { throw Flux2KleinVAEError.noWeightFiles(dir.path) }
        var tensors: [String: MLXArray] = [:]
        for file in files {
            for (key, value) in try loadArrays(url: file) where tensors.updateValue(value, forKey: key) != nil {
                throw Flux2KleinVAEError.unexpectedWeight("\(key) (duplicate)")
            }
        }
        return try load(shape: Flux2KleinVAEShape(config), tensors: tensors)
    }

    /// Tensors in diffusers layout; an unknown, missing or misshapen one throws by name (the decoder's rule).
    static func load(shape: Flux2KleinVAEShape, tensors: [String: MLXArray]) throws -> Flux2KleinVAEEncoder {
        let model = Flux2KleinVAEEncoder(shape)
        let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        var used: [String: MLXArray] = [:]
        for (key, tensor) in tensors where !isIgnoredName(key) {
            let value = key.hasSuffix(".weight") && tensor.ndim == 4 ? tensor.transposed(0, 2, 3, 1) : tensor
            guard let want = expected[key] else { throw Flux2KleinVAEError.unexpectedWeight(key) }
            guard value.shape == want else { throw Flux2KleinVAEError.unexpectedWeight("\(key) has shape \(value.shape), the encoder expects \(want)") }
            used[key] = value
        }
        let missing = expected.keys.filter { used[$0] == nil }.sorted()
        if !missing.isEmpty { throw Flux2KleinVAEError.missingWeight(missing.joined(separator: ", ")) }
        try model.update(parameters: ModuleParameters.unflattened(used), verify: [.noUnusedKeys, .shapeMismatch])
        try MLXErrorGuard.evaluate(model.parameters().flattened().map { $0.1 })
        Memory.clearCache()
        return model
    }
}
