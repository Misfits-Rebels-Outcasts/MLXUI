import Foundation

/// The pinned `amazon/chronos-2` `config.json` (revision `29ec3766d36d6f73f0696f85560a422f50e8498c`).
///
/// Two blocks matter:
/// - the T5-style core (`d_model`, `d_kv`, `d_ff`, `num_layers`, `num_heads`, `rope_theta`, ReLU FF,
///   T5 RMS-style `LayerNorm` epsilon 1e-6);
/// - `chronos_config`, which is the model's own contract: 8,192-step context, 16-step input/output patches,
///   at most 64 output patches, the 21 quantile levels, the 8,192 time-encoding scale, `arcsinh` scaling and
///   the `[REG]` token.
///
/// The port is architecture-generic where the reference is: dimensions, layer count and the editable
/// `context_length` / `max_output_patches` come from the file; only the reference's structural assertions are
/// enforced (equal input/output patch size, ReLU feed-forward, non-gated activation).
nonisolated struct Chronos2Config: Sendable, Equatable {

    // MARK: The T5 core (`chronos2/config.py::Chronos2CoreConfig`)

    let architectures: [String]
    let modelType: String
    let dModel: Int
    let dKV: Int
    let dFF: Int
    let numLayers: Int
    let numHeads: Int
    let layerNormEpsilon: Double
    let dropoutRate: Double
    let feedForwardProj: String
    let isGatedAct: Bool
    let denseActFn: String
    let padTokenId: Int
    let regTokenId: Int?
    let ropeTheta: Double

    // MARK: The forecasting contract (`chronos2/config.py::Chronos2ForecastingConfig`)

    let contextLength: Int
    let inputPatchSize: Int
    let inputPatchStride: Int
    let outputPatchSize: Int
    let maxOutputPatches: Int
    let quantiles: [Double]
    let timeEncodingScale: Int
    let useArcsinh: Bool
    let useRegToken: Bool

    /// `context_length` was absent from very early checkpoints; the reference falls back to it in
    /// `chronos2/model.py::Chronos2Model.__init__` (line: `chronos_config.get("time_encoding_scale",
    /// chronos_config["context_length"])`).
    private struct Chronos: Codable {
        let contextLength: Int
        let inputPatchSize: Int
        let inputPatchStride: Int
        let outputPatchSize: Int
        let maxOutputPatches: Int
        let quantiles: [Double]
        let timeEncodingScale: Int?
        let useArcsinh: Bool?
        let useRegToken: Bool?

        enum CodingKeys: String, CodingKey {
            case contextLength = "context_length"
            case inputPatchSize = "input_patch_size"
            case inputPatchStride = "input_patch_stride"
            case outputPatchSize = "output_patch_size"
            case maxOutputPatches = "max_output_patches"
            case quantiles
            case timeEncodingScale = "time_encoding_scale"
            case useArcsinh = "use_arcsinh"
            case useRegToken = "use_reg_token"
        }
    }

    private struct Raw: Decodable {
        let architectures: [String]
        let modelType: String
        let dModel: Int
        let dKV: Int
        let dFF: Int
        let numLayers: Int
        let numHeads: Int
        let layerNormEpsilon: Double
        let dropoutRate: Double
        let feedForwardProj: String
        let denseActFn: String?
        let isGatedAct: Bool?
        let padTokenId: Int?
        let regTokenId: Int?
        let ropeTheta: Double
        let chronosConfig: Chronos

        enum CodingKeys: String, CodingKey {
            case architectures
            case modelType = "model_type"
            case dModel = "d_model"
            case dKV = "d_kv"
            case dFF = "d_ff"
            case numLayers = "num_layers"
            case numHeads = "num_heads"
            case layerNormEpsilon = "layer_norm_epsilon"
            case dropoutRate = "dropout_rate"
            case feedForwardProj = "feed_forward_proj"
            case denseActFn = "dense_act_fn"
            case isGatedAct = "is_gated_act"
            case padTokenId = "pad_token_id"
            case regTokenId = "reg_token_id"
            case ropeTheta = "rope_theta"
            case chronosConfig = "chronos_config"
        }
    }

    init(data: Data) throws {
        let raw: Raw
        do {
            raw = try JSONDecoder().decode(Raw.self, from: data)
        } catch {
            throw Chronos2Error.unsupportedConfig("config.json could not be decoded: \(error)")
        }
        let chronos = raw.chronosConfig
        self.architectures = raw.architectures
        self.modelType = raw.modelType
        self.dModel = raw.dModel
        self.dKV = raw.dKV
        self.dFF = raw.dFF
        self.numLayers = raw.numLayers
        self.numHeads = raw.numHeads
        self.layerNormEpsilon = raw.layerNormEpsilon
        self.dropoutRate = raw.dropoutRate
        self.feedForwardProj = raw.feedForwardProj
        self.isGatedAct = raw.isGatedAct ?? false
        self.denseActFn = raw.denseActFn ?? raw.feedForwardProj
        self.padTokenId = raw.padTokenId ?? 0
        self.regTokenId = raw.regTokenId
        self.ropeTheta = raw.ropeTheta
        self.contextLength = chronos.contextLength
        self.inputPatchSize = chronos.inputPatchSize
        self.inputPatchStride = chronos.inputPatchStride
        self.outputPatchSize = chronos.outputPatchSize
        self.maxOutputPatches = chronos.maxOutputPatches
        self.quantiles = chronos.quantiles
        self.timeEncodingScale = chronos.timeEncodingScale ?? chronos.contextLength
        self.useArcsinh = chronos.useArcsinh ?? false
        self.useRegToken = chronos.useRegToken ?? false
        try validate()
    }

    /// The reference's own structural assertions (`chronos2/model.py::Chronos2Model.__init__` plus
    /// `Chronos2ForecastingConfig`). A checkpoint that fails one of these is not the ported network.
    private func validate() throws {
        guard architectures.contains("Chronos2Model") else {
            throw Chronos2Error.unsupportedConfig("architectures \(architectures) (expected Chronos2Model)")
        }
        guard modelType == "t5" else {
            throw Chronos2Error.unsupportedConfig("model_type \(modelType) (expected t5)")
        }
        guard dModel > 0, dKV > 0, dFF > 0, numLayers > 0, numHeads > 0 else {
            throw Chronos2Error.unsupportedConfig(
                "dimensions d_model \(dModel), d_kv \(dKV), d_ff \(dFF), layers \(numLayers), heads \(numHeads)")
        }
        guard layerNormEpsilon > 0, ropeTheta > 0 else {
            throw Chronos2Error.unsupportedConfig(
                "layer_norm_epsilon \(layerNormEpsilon), rope_theta \(ropeTheta)")
        }
        guard feedForwardProj == "relu", denseActFn == "relu", !isGatedAct else {
            throw Chronos2Error.unsupportedConfig(
                "feed_forward_proj \(feedForwardProj) (dense_act_fn \(denseActFn), gated \(isGatedAct)); only ReLU")
        }
        guard inputPatchSize > 0, outputPatchSize > 0, inputPatchSize == outputPatchSize else {
            throw Chronos2Error.unsupportedConfig(
                "input/output patch size \(inputPatchSize) / \(outputPatchSize)")
        }
        guard inputPatchStride == inputPatchSize else {
            throw Chronos2Error.unsupportedConfig(
                "input_patch_stride \(inputPatchStride) with patch size \(inputPatchSize)")
        }
        guard contextLength > 0, maxOutputPatches > 0, timeEncodingScale > 0 else {
            throw Chronos2Error.unsupportedConfig(
                "context_length \(contextLength), max_output_patches \(maxOutputPatches), "
                    + "time_encoding_scale \(timeEncodingScale)")
        }
        guard quantiles.count > 1, quantiles.allSatisfy({ $0 > 0 && $0 < 1 }),
              zip(quantiles, quantiles.dropFirst()).allSatisfy({ $0 < $1 }) else {
            throw Chronos2Error.unsupportedConfig("quantiles \(quantiles)")
        }
    }

    // MARK: Derived

    /// The 21 levels as `Float`s, in the reference's ascending order.
    var quantileLevels: [Float] { quantiles.map(Float.init) }

    var numQuantiles: Int { quantiles.count }

    /// One output patch's flattened quantile width (`21 × 16 = 336` for the published checkpoint).
    var outputPatchWidth: Int { numQuantiles * outputPatchSize }

    /// The most future steps one forward pass produces: the reference's
    /// `max_output_patches * output_patch_size` (1,024 for the published checkpoint).
    var maximumHorizon: Int { maxOutputPatches * outputPatchSize }

    /// The future-patch count the reference's `_predict_batch::get_num_output_patches` uses.
    func outputPatches(for horizon: Int) -> Int {
        min((horizon + outputPatchSize - 1) / outputPatchSize, maxOutputPatches)
    }

    /// The `[PAD]` row of the shared embedding is vocabulary index `pad_token_id`; the `[REG]` token is
    /// `reg_token_id` (1). `chronos2/model.py` sets the embedding size to 2 when the register token is used.
    var vocabularySize: Int { useRegToken ? 2 : 1 }

    var registerTokenID: Int { regTokenId ?? 1 }
}
