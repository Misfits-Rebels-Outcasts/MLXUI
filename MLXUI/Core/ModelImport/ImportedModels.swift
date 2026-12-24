import Foundation

// IM-3 — an imported model as the rest of the app sees it. The catalog doesn't know these models, so what it would say is
// read from the model's own files.
nonisolated enum ImportedModels {
    private static let hfPrefix = "imported/"

    static func isImported(hfModelID: String) -> Bool { hfModelID.hasPrefix(hfPrefix) }

    static func hfModelID(for id: String) -> String { hfPrefix + id.dropFirst(ModelImporter.idPrefix.count) }

    /// The catalog's own rule for its entries: 1.5 times the weights.
    static func ramGB(weightBytes: Int64) -> Double { Double(weightBytes) / 1e9 * 1.5 }

    /// What the Local Server lists. From the folders alone, because it is read off the main actor.
    static func indexEntries(ids: Set<String>, store: ModelStore = .shared) -> [InstalledModelIndex.Entry] {
        ids.filter { $0.hasPrefix(ModelImporter.idPrefix) }.sorted().map { id in
            let bytes = ModelWeightCharge.safetensorsBytes(in: store.directory(forModelID: id))
            return InstalledModelIndex.Entry(id: id, hfModelId: hfModelID(for: id), kind: .llm, ramGB: ramGB(weightBytes: bytes),
                                             downloadSizeGB: Double(bytes) / 1e9)
        }
    }

    /// The imported models in the registry. Told apart by id, because an older version of the app drops the other marks when
    /// it saves the file; the name is then taken from the id.
    @MainActor static func records(in registry: [String: InstalledModel]) -> [String: InstalledModel] {
        registry.filter { $0.key.hasPrefix(ModelImporter.idPrefix) }.reduce(into: [:]) { result, item in
            var record = item.value
            record.source = InstalledModel.importedSource
            record.displayName = record.displayName ?? String(item.key.dropFirst(ModelImporter.idPrefix.count))
            result[item.key] = record
        }
    }

    @MainActor static func entry(id: String, record: InstalledModel, store: ModelStore = .shared) -> ModelEntry {
        let directory = store.directory(forModelID: id)
        let configData = ModelContainerPool.configData(directory: directory)
        let modelType = ModelContainerPool.modelTypeString(configData: configData)
        let bytes = ModelWeightCharge.safetensorsBytes(in: directory)
        let weights = weightFormat(configData: configData)
        return ModelEntry(
            // A fixed family: `runnerKind` routes some catalog families away from chat.
            id: id, family: "imported", displayName: record.displayName ?? id,
            paramSize: [weights, modelType].compactMap { $0 }.joined(separator: " · "), paramCountB: nil, modelType: .llm,
            source: .mlx, format: weights ?? "", platforms: ["macOS"], minMacOSVersion: nil,
            hfRepo: "", hfModelId: hfModelID(for: id), ramGB: ramGB(weightBytes: bytes), downloadSizeGB: Double(bytes) / 1e9,
            contextWindow: ModelContextWindow.limit(configData: configData), license: nil, licenseUrl: nil,
            description: nil, summary: "A model you imported from a folder.", descriptionSource: nil, architecture: modelType,
            languages: nil, lastUpdated: nil, taskTags: nil, benchmarks: nil, speedTokensPerSec: nil, speedHardware: nil,
            speedEstimated: nil, communityDownloads: nil, communityLikes: nil, variants: nil)
    }

    /// "4-bit" from the config's `quantization`, or `nil` when the weights aren't quantized.
    static func weightFormat(configData: Data?) -> String? {
        guard let configData,
              let config = try? JSONSerialization.jsonObject(with: configData, options: .json5Allowed) as? [String: Any],
              let bits = (config["quantization"] as? [String: Any])?["bits"] as? Int else { return nil }
        return "\(bits)-bit"
    }

    /// Where Hugging Face's tools keep downloads. From the account's real home folder: the sandboxed edition's own "home" is
    /// its container. The file picker ignores a folder that isn't there.
    static var huggingFaceFolder: URL? {
        guard let home = getpwuid(getuid())?.pointee.pw_dir else { return nil }
        return URL(fileURLWithPath: String(cString: home)).appendingPathComponent(".cache/huggingface/hub", isDirectory: true)
    }
}
