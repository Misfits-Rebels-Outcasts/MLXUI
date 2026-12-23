import CoreGraphics
import Foundation

/// The two photo-editing rows, `Edit Image` and `Instruct Edit` (`[image, text] -> image`, `engines.diffusion.edit_image`), served by FLUX.2 Klein.
/// `Instruct Edit` changes the photo as the words say; `Edit Image` redraws it from a description and `strength` sets how much of it stays.
nonisolated enum PhotoEditRow {
    static let refName = "engines.diffusion.edit_image"

    /// The photo and the words: the first input's picture, then every other input's text, or the row's own quoted words (the reference's `_prompt`).
    static func inputs(_ inputs: [Asset], settings: String?, task: String, path: String) throws -> (photo: CGImage, prompt: String) {
        guard let first = inputs.first, first.items.count == 1, let item = first.items.first, item.kind == .image, let url = item.path else {
            throw FlowError.badInputCardinality(row: path, expected: "a picture first", got: inputs.first?.items.count ?? 0)
        }
        let texts = inputs.dropFirst().flatMap(\.items).compactMap(\.value)
        let prompt = (texts.isEmpty ? FlowSettings(settings).firstBare() ?? "" : texts.joined(separator: "\n")).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else { throw FlowError.missingInlineValue(row: path, kind: .text) }
        return (try Flux2KleinPhoto.read(url), prompt)
    }

    /// `Edit Image`'s `strength=`, refused by name when it isn't a number from 0 to 1. `Instruct Edit` has nothing it could mean, so it refuses the setting.
    /// SPEC-Q281
    static func strength(_ settings: FlowSettings, task: String, path: String) throws -> Double? {
        guard let raw = settings.value(for: "strength")?.trimmingCharacters(in: .whitespacesAndNewlines) else { return nil }
        guard task == "Edit Image" else {
            throw FlowSettingRefusal(description: "\(task) can't use a strength= setting; remove it, or use Edit Image to redraw the photo from a description.")
        }
        guard let value = Double(raw), (0 ... 1).contains(value) else {
            throw FlowError.invalidSettings(row: path, setting: "strength", detail: "must be a number from 0 to 1 — e.g. strength=0.5")
        }
        return value
    }

    /// `config` with a size: the row's own, or the photo's shape, at most 1 megapixel and no more than this Mac can run. When the row names one side, the
    /// other follows the photo. SPEC-Q281: the settings file's 1024 x 1024 default would squash or crop a photo that isn't square.
    static func sized(_ config: StageConfig, photo: CGImage, budgetBytes: Int64 = Flux2KleinMemoryPlan.defaultBudgetBytes) throws -> StageConfig {
        try Flux2KleinPhoto.validate(width: photo.width, height: photo.height)
        guard config.width == nil || config.height == nil else { return config }
        var config = config
        let multiple = Double(Flux2KleinLatents.sizeMultiple)
        func side(_ named: Int, _ ratio: Double) -> Int { Int(min(max(1, (Double(named) * ratio / multiple).rounded()), 65_536) * multiple) }
        let aspect = Double(photo.width) / Double(photo.height)
        if let width = config.width {
            config.height = side(width, 1 / aspect)
        } else if let height = config.height {
            config.width = side(height, aspect)
        } else if let mode = Flux2KleinSDK.editMode(for: config) {
            let size = Flux2KleinPhoto.outputSize(width: photo.width, height: photo.height, mode: mode,
                                                  quantize: config.quantize ?? Flux2KleinRunSettings.defaultQuantize, budgetBytes: budgetBytes)
            config.width = size.width
            config.height = size.height
        }
        return config
    }
}
