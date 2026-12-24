import Foundation
import MLXLLM
import MLXLMCommon

// IM-1 — can a model folder the person already has be imported? Reads the folder and answers in plain English, one
// verdict per check. No UI, no network, nothing written. The rules mirror what the text loader really does
// (`LLMModelFactory` and swift-transformers), so a folder that passes has everything the loader asks for.

/// One line of the verdict.
nonisolated struct ModelFolderCheck: Equatable, Sendable {
    enum Kind: String, CaseIterable, Sendable {
        case folder, config, architecture, weights, tokenizer, chatTemplate
    }

    enum Outcome: Equatable, Sendable {
        case passed
        case failed
        /// An earlier failure means this one can't be answered.
        case notChecked
    }

    let kind: Kind
    let outcome: Outcome
    let message: String
}

nonisolated struct ModelFolderReport: Equatable, Sendable {
    /// The folder that holds `config.json`. Differs from the chosen one for a Hugging Face `models--…` folder.
    let modelFolder: URL
    let checks: [ModelFolderCheck]
    /// `model_type` in `config.json`.
    let modelType: String?
    /// The bytes of the weight files the loader would read, links followed.
    let weightBytes: Int64
    /// The files behind `weightBytes`, relative to `modelFolder`.
    let weightFiles: [String]

    var canImport: Bool { checks.allSatisfy { $0.outcome == .passed } }

    func check(_ kind: ModelFolderCheck.Kind) -> ModelFolderCheck? { checks.first { $0.kind == kind } }
}

nonisolated enum ModelFolderValidator {
    static let registrySupports: @Sendable (String) async -> Bool = { await LLMTypeRegistry.shared.contains($0) }

    /// Checks `folder`. `supportsModelType` defaults to the text loader's own registry, so the answer moves with the
    /// pinned mlx-swift-lm and no list is kept here.
    @concurrent static func validate(
        folder: URL,
        supportsModelType: @Sendable (String) async -> Bool = registrySupports
    ) async -> ModelFolderReport {
        let root = modelFolder(for: folder)
        let folderCheck = checkFolder(root)
        guard folderCheck.outcome == .passed else {
            let rest = ModelFolderCheck.Kind.allCases.filter { $0 != .folder }
                .map(notChecked)
            return ModelFolderReport(modelFolder: root, checks: [folderCheck] + rest, modelType: nil, weightBytes: 0,
                                     weightFiles: [])
        }

        let config = jsonObject(at: root.appendingPathComponent("config.json"))
        let modelType = config?["model_type"] as? String
        let weights = checkWeights(root, config: config)
        return ModelFolderReport(
            modelFolder: root,
            checks: [
                folderCheck,
                checkConfig(root, config: config),
                await checkArchitecture(root, modelType: modelType, supports: supportsModelType),
                weights.check,
                // Without a config.json this is probably the wrong folder, so more failures would only be noise.
                config == nil ? notChecked(.tokenizer) : checkTokenizer(root),
                config == nil ? notChecked(.chatTemplate) : checkChatTemplate(root),
            ],
            modelType: modelType, weightBytes: weights.bytes, weightFiles: weights.files)
    }

    // MARK: Folder

    /// A Hugging Face cache keeps the files under `models--org--name/snapshots/<commit>`, as links into `blobs/` beside
    /// it. Choosing the `models--…` folder is the way in for the sandboxed edition: access covers the links' targets.
    private static func modelFolder(for folder: URL) -> URL {
        let fm = FileManager.default
        let snapshots = folder.appendingPathComponent("snapshots")
        guard !fm.fileExists(atPath: folder.appendingPathComponent("config.json").path), isDirectory(snapshots) else {
            return folder
        }
        if let ref = try? String(contentsOf: folder.appendingPathComponent("refs/main"), encoding: .utf8) {
            let commit = ref.trimmingCharacters(in: .whitespacesAndNewlines)
            let current = snapshots.appendingPathComponent(commit)
            if !commit.isEmpty, !commit.contains("/"), !commit.contains(".."), isDirectory(current) { return current }
        }
        let all = (try? fm.contentsOfDirectory(at: snapshots, includingPropertiesForKeys: [.contentModificationDateKey],
                                               options: .skipsHiddenFiles)) ?? []
        func modified(_ url: URL) -> Date {
            (try? url.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate ?? .distantPast
        }
        return all.filter(isDirectory).max { modified($0) < modified($1) } ?? folder
    }

    private static func checkFolder(_ root: URL) -> ModelFolderCheck {
        guard isDirectory(root) else {
            return failed(.folder, "MLXUI can't open this folder.")
        }
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: root.path) else {
            return failed(.folder, "MLXUI isn't allowed to read this folder.")
        }
        let unreachable = names.contains { name in
            guard name.hasSuffix(".safetensors") || name.hasSuffix(".json") || name.hasSuffix(".jinja") else { return false }
            return !FileManager.default.isReadableFile(atPath: root.appendingPathComponent(name).path)
        }
        if unreachable {
            return failed(.folder, """
                Some files in this folder can't be opened. The download may not have finished. If this is a Hugging Face \
                cache folder, choose the folder above it whose name starts with "models--".
                """)
        }
        return passed(.folder, "MLXUI can read this folder.")
    }

    // MARK: config.json

    private static func checkConfig(_ root: URL, config: [String: Any]?) -> ModelFolderCheck {
        guard exists("config.json", in: root) else {
            return failed(.config, "There is no config.json. Choose the folder that has the model's config.json in it.")
        }
        guard config != nil else {
            return failed(.config, "config.json is damaged. Download the model again.")
        }
        return passed(.config, "config.json is there and readable.")
    }

    private static func checkArchitecture(
        _ root: URL, modelType: String?, supports: @Sendable (String) async -> Bool
    ) async -> ModelFolderCheck {
        guard let modelType, !modelType.isEmpty else {
            return ModelFolderCheck(kind: .architecture, outcome: .notChecked,
                                    message: "config.json doesn't say what kind of model this is.")
        }
        // sentence-transformers markers. Many embedding models share a chat model's `model_type`.
        if exists("modules.json", in: root) || exists("config_sentence_transformers.json", in: root) {
            return failed(.architecture, "This is an embedding model, not a chat model. Only chat models can be imported.")
        }
        guard await supports(modelType) else {
            return failed(.architecture, "MLXUI can't run this kind of model (\(modelType)) as a chat model.")
        }
        return passed(.architecture, "MLXUI can run this kind of model (\(modelType)).")
    }

    // MARK: Weights

    private static func checkWeights(_ root: URL, config: [String: Any]?) -> (check: ModelFolderCheck, bytes: Int64, files: [String]) {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? []
        let present = names.filter { $0.hasSuffix(".safetensors") }.sorted()

        if exists(indexName, in: root), indexedFiles(root) == nil {
            return (failed(.weights, "The list of weight files (\(indexName)) is damaged. Download the model again."), 0, [])
        }
        let selected = weightFiles(root, present: present)
        guard !selected.isEmpty else {
            if names.contains(where: { $0.lowercased().hasSuffix(".gguf") }) {
                return (failed(.weights, "This is a GGUF model. MLXUI needs the MLX version, with .safetensors files."), 0, [])
            }
            if names.contains(where: { $0.hasSuffix(".bin") || $0.hasSuffix(".pt") || $0.hasSuffix(".pth") }) {
                return (failed(.weights, "This is a PyTorch model. MLXUI needs the MLX version, with .safetensors files."), 0, [])
            }
            return (failed(.weights, "There are no weight files (.safetensors) in this folder."), 0, [])
        }
        // An MLX conversion always writes `quantization`; other tools' formats only have `quantization_config`.
        if config?["quantization"] == nil,
           let other = config?["quantization_config"] as? [String: Any], let method = other["quant_method"] as? String {
            return (failed(.weights, """
                The weights are compressed in a format MLXUI can't read (\(method)). Look for an MLX version of this model.
                """), 0, [])
        }
        if let missing = missingShards(selected) {
            return (failed(.weights, "\(missing.missing) of \(missing.total) weight files are missing. Finish the download first."), 0, [])
        }
        var bytes: Int64 = 0
        for name in selected {
            guard let size = completeSafetensorsSize(root.appendingPathComponent(name)) else {
                return (failed(.weights, "The weight file \(name) is damaged or only partly downloaded. Download it again."), 0, [])
            }
            bytes += size
        }
        return (passed(.weights, selected.count == 1 ? "The weight file is complete."
                                                    : "All \(selected.count) weight files are complete."), bytes, selected)
    }

    private static let indexName = "model.safetensors.index.json"

    /// The files the loader reads (`safetensorWeightURLs` in mlx-swift-lm, `.automatic`): the index's, when all are there;
    /// else `model*`, else `weight*`, else every one. Quantized uploads often carry the original model's index.
    private static func weightFiles(_ root: URL, present: [String]) -> [String] {
        if let indexed = indexedFiles(root), !indexed.isEmpty, indexed.allSatisfy({ exists($0, in: root) }) {
            return indexed
        }
        for prefix in ["model", "weight"] {
            let matches = present.filter { $0.hasPrefix(prefix) }
            if !matches.isEmpty { return matches }
        }
        return present
    }

    /// `nil` when the index can't be read, or names a file outside the folder.
    private static func indexedFiles(_ root: URL) -> [String]? {
        guard let map = jsonObject(at: root.appendingPathComponent(indexName))?["weight_map"] as? [String: String] else { return nil }
        let files = Set(map.values).sorted()
        guard files.allSatisfy({ !$0.hasPrefix("/") && !$0.split(separator: "/").contains("..") }) else { return nil }
        return files
    }

    /// Shards are named `<stem>-00001-of-00005.safetensors`, so the names say when some are missing.
    private static func missingShards(_ files: [String]) -> (missing: Int, total: Int)? {
        var seen: [String: (total: Int, parts: Set<Int>)] = [:]
        for name in files {
            guard let match = name.wholeMatch(of: #/(.*)-(\d+)-of-(\d+)\.safetensors/#),
                  let part = Int(match.2), let total = Int(match.3) else { continue }
            let group = "\(match.1)-\(total)"
            seen[group, default: (total: total, parts: [])].parts.insert(part)
        }
        for group in seen.values where group.parts.count < group.total {
            return (group.total - group.parts.count, group.total)
        }
        return nil
    }

    /// The file's size, or `nil` unless its header is readable and every tensor the header lists fits in the file. Catches
    /// interrupted downloads and Git LFS pointer files without reading the weights.
    private static func completeSafetensorsSize(_ url: URL) -> Int64? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        guard let size = try? handle.seekToEnd(), (try? handle.seek(toOffset: 0)) != nil,
              let prefix = try? handle.read(upToCount: 8), prefix.count == 8 else { return nil }
        let headerLength = prefix.reversed().reduce(UInt64(0)) { $0 << 8 | UInt64($1) }
        // 100 MB is the format's own limit on the header.
        guard headerLength > 0, headerLength <= 100_000_000, headerLength <= size - 8,
              let data = try? handle.read(upToCount: Int(headerLength)), data.count == Int(headerLength),
              let header = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        let end = header.values.compactMap { ($0 as? [String: Any])?["data_offsets"] as? [NSNumber] }
            .compactMap { $0.last?.uint64Value }.max() ?? 0
        guard end <= size - 8 - headerLength else { return nil }
        return Int64(size)
    }

    // MARK: Tokenizer and chat template

    private static func checkTokenizer(_ root: URL) -> ModelFolderCheck {
        for name in ["tokenizer.json", "tokenizer_config.json"] {
            guard exists(name, in: root) else {
                return failed(.tokenizer, "\(name) is missing. The model needs it to read and write text.")
            }
            guard jsonObject(at: root.appendingPathComponent(name)) != nil else {
                return failed(.tokenizer, "\(name) is damaged. Download it again.")
            }
        }
        return passed(.tokenizer, "The tokenizer files are there.")
    }

    /// swift-transformers' order: `chat_template.jinja`, then `chat_template.json`, then `tokenizer_config.json`.
    private static func checkChatTemplate(_ root: URL) -> ModelFolderCheck {
        let template: Any?
        if exists("chat_template.jinja", in: root) {
            template = try? String(contentsOf: root.appendingPathComponent("chat_template.jinja"), encoding: .utf8)
        } else {
            template = jsonObject(at: root.appendingPathComponent("chat_template.json"))?["chat_template"]
                ?? jsonObject(at: root.appendingPathComponent("tokenizer_config.json"))?["chat_template"]
        }
        let texts: [String]
        switch template {
        case let text as String: texts = [text]
        // Several named templates.
        case let list as [[String: Any]]: texts = list.compactMap { $0["template"] as? String }
        default: texts = []
        }
        guard texts.contains(where: { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
            return failed(.chatTemplate, "The model has no chat template, so it can't hold a conversation. Look for an \"Instruct\" or \"Chat\" version.")
        }
        // A reranker's template reads a `query` and a `document` message (mlx-community/Qwen3-Reranker-0.6B-4bit), and its
        // `model_type` is a chat model's.
        if texts.contains(where: { hasRole("query", $0) && hasRole("document", $0) }) {
            return failed(.chatTemplate, "This model scores search results. It isn't a chat model, and only chat models can be imported.")
        }
        return passed(.chatTemplate, "The model has a chat template.")
    }

    private static func hasRole(_ role: String, _ template: String) -> Bool {
        template.contains("\"\(role)\"") || template.contains("'\(role)'")
    }

    // MARK: Helpers

    private static func notChecked(_ kind: ModelFolderCheck.Kind) -> ModelFolderCheck {
        ModelFolderCheck(kind: kind, outcome: .notChecked, message: "Not checked.")
    }

    private static func passed(_ kind: ModelFolderCheck.Kind, _ message: String) -> ModelFolderCheck {
        ModelFolderCheck(kind: kind, outcome: .passed, message: message)
    }

    private static func failed(_ kind: ModelFolderCheck.Kind, _ message: String) -> ModelFolderCheck {
        ModelFolderCheck(kind: kind, outcome: .failed, message: message)
    }

    private static func exists(_ name: String, in root: URL) -> Bool {
        FileManager.default.fileExists(atPath: root.appendingPathComponent(name).path)
    }

    private static func isDirectory(_ url: URL) -> Bool {
        var directory: ObjCBool = false
        return FileManager.default.fileExists(atPath: url.path, isDirectory: &directory) && directory.boolValue
    }

    /// The loader reads `config.json` as JSON5, so this does too.
    private static func jsonObject(at url: URL) -> [String: Any]? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        return (try? JSONSerialization.jsonObject(with: data, options: .json5Allowed)) as? [String: Any]
    }
}
