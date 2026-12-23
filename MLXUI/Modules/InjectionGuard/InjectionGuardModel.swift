import Foundation
import MLX
import MLXNN

/// `ModernBertForSequenceClassification` with mean pooling: the shared ModernBERT encoder, then
/// `head.dense -> gelu -> head.norm -> classifier`. Row 0 of the output is SAFE, row 1 is INJECTION.
nonisolated final class InjectionGuardModel: Module {
    @ModuleInfo(key: "model") private var encoder: ModernBERTEncoder
    @ModuleInfo(key: "head") private var head: Head
    @ModuleInfo(key: "classifier") private var classifier: Linear

    private final class Head: Module {
        @ModuleInfo(key: "dense") var dense: Linear
        @ModuleInfo(key: "norm") var norm: ModernBERTLayerNormNoBias

        init(_ config: ModernBERTEncoderConfig) {
            _dense.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: false)
            _norm.wrappedValue = ModernBERTLayerNormNoBias(config.hiddenSize, eps: config.normEps)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray { norm(gelu(dense(x))) }
    }

    init(_ config: ModernBERTEncoderConfig) {
        _encoder.wrappedValue = ModernBERTEncoder(config, slidingWindowEnabled: true)
        _head.wrappedValue = Head(config)
        _classifier.wrappedValue = Linear(config.hiddenSize, 2)
    }

    /// Two logits for one window of token ids. One window at a time, so there is no padding to mask out of the mean.
    func callAsFunction(_ ids: [Int]) -> MLXArray {
        let input = MLXArray(ids.map { Int32($0) }, [1, ids.count])
        let hidden = encoder(inputIds: input, attentionMask: MLXArray.ones([1, ids.count], dtype: .int32))
        return classifier(head(hidden.mean(axis: 1)))[0 ..< 1].squeezed(axis: 0)
    }
}
