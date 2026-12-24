import Foundation
import Testing
@testable import MLXUIKit

/// IM-1. Every folder is built in a temporary directory; no network and no real weights.
@Suite("Model folder validator")
struct ModelFolderValidatorTests {
    private final class Folder {
        let base: URL
        let root: URL

        init(_ name: String = "Some-Model-4bit") throws {
            base = FileManager.default.temporaryDirectory.appendingPathComponent("im1-\(UUID().uuidString)")
            root = base.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        }

        deinit { try? FileManager.default.removeItem(at: base) }

        func write(_ name: String, _ text: String) throws { try write(name, Data(text.utf8)) }

        func write(_ name: String, _ data: Data) throws {
            let url = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
        }

        func remove(_ name: String) throws { try FileManager.default.removeItem(at: root.appendingPathComponent(name)) }

        /// LM Studio-style: plain files, everything a chat model needs.
        func fillGood(modelType: String = "qwen3") throws {
            try write("config.json", #"{"model_type": "\#(modelType)", "quantization": {"group_size": 64, "bits": 4}}"#)
            try write("tokenizer.json", #"{"model": {}}"#)
            try write("tokenizer_config.json", #"{"tokenizer_class": "Qwen2Tokenizer", "chat_template": "{{ messages }}"}"#)
            try write("model.safetensors", Self.weights())
        }

        static func weights(payload: Int = 16) -> Data {
            let header = Data(#"{"__metadata__":{"format":"mlx"},"w":{"dtype":"U8","shape":[16],"data_offsets":[0,16]}}"#.utf8)
            var data = Data((0..<8).map { UInt8(truncatingIfNeeded: header.count >> (8 * $0)) })
            data.append(header)
            data.append(Data(repeating: 1, count: payload))
            return data
        }
    }

    private func expectOnlyFailure(_ report: ModelFolderReport, _ kind: ModelFolderCheck.Kind, contains text: String) {
        #expect(!report.canImport)
        #expect(report.checks.filter { $0.outcome != .passed }.map(\.kind) == [kind])
        #expect(report.check(kind)?.message.contains(text) == true, "\(report.check(kind)?.message ?? "none")")
    }

    @Test func aCompletePlainFolderPassesEveryCheck() async throws {
        let folder = try Folder()
        try folder.fillGood()
        let report = await ModelFolderValidator.validate(folder: folder.root)
        #expect(report.canImport)
        #expect(report.checks.map(\.kind) == ModelFolderCheck.Kind.allCases)
        #expect(report.modelType == "qwen3")
        #expect(report.weightBytes == Int64(Folder.weights().count))
    }

    @Test(arguments: [true, false])
    func aHuggingFaceCacheFolderPassesThroughItsLinks(chooseRepoFolder: Bool) async throws {
        let repo = try Folder("models--org--name")
        let source = try Folder()
        try source.fillGood()
        let old = repo.root.appendingPathComponent("snapshots/old")
        let current = repo.root.appendingPathComponent("snapshots/abc123")
        let fm = FileManager.default
        for url in [old, current, repo.root.appendingPathComponent("blobs")] {
            try fm.createDirectory(at: url, withIntermediateDirectories: true)
        }
        try repo.write("refs/main", "abc123\n")
        for (index, name) in try fm.contentsOfDirectory(atPath: source.root.path).enumerated() {
            try fm.copyItem(at: source.root.appendingPathComponent(name), to: repo.root.appendingPathComponent("blobs/b\(index)"))
            try fm.createSymbolicLink(atPath: current.appendingPathComponent(name).path, withDestinationPath: "../../blobs/b\(index)")
        }
        let report = await ModelFolderValidator.validate(folder: chooseRepoFolder ? repo.root : current)
        #expect(report.canImport, "\(report.checks)")
        #expect(report.modelFolder.lastPathComponent == "abc123")
        #expect(report.weightBytes == Int64(Folder.weights().count))
    }

    @Test func aLinkWithNoTargetPointsToTheFolderAbove() async throws {
        let folder = try Folder()
        try folder.fillGood()
        try folder.remove("model.safetensors")
        try FileManager.default.createSymbolicLink(
            atPath: folder.root.appendingPathComponent("model.safetensors").path, withDestinationPath: "../../blobs/gone")
        let report = await ModelFolderValidator.validate(folder: folder.root)
        #expect(!report.canImport)
        #expect(report.check(.folder)?.outcome == .failed)
        #expect(report.check(.folder)?.message.contains("models--") == true)
        #expect(report.check(.weights)?.outcome == .notChecked)
    }

    @Test func aMissingFolderIsRefused() async throws {
        let folder = try Folder()
        let report = await ModelFolderValidator.validate(folder: folder.root.appendingPathComponent("nope"))
        #expect(report.check(.folder)?.outcome == .failed)
        #expect(!report.canImport)
    }

    @Test(arguments: ["tokenizer.json", "tokenizer_config.json"])
    func aMissingTokenizerFileIsNamed(name: String) async throws {
        let folder = try Folder()
        try folder.fillGood()
        try folder.write("chat_template.jinja", "{{ messages }}")
        try folder.remove(name)
        expectOnlyFailure(await ModelFolderValidator.validate(folder: folder.root), .tokenizer, contains: name)
    }

    @Test func anUnsupportedModelTypeIsNamed() async throws {
        let folder = try Folder()
        try folder.fillGood(modelType: "not_a_real_model")
        expectOnlyFailure(await ModelFolderValidator.validate(folder: folder.root), .architecture, contains: "not_a_real_model")
    }

    @Test func theAnswerComesFromTheRegistryItIsGiven() async throws {
        let folder = try Folder()
        try folder.fillGood(modelType: "brand_new")
        let report = await ModelFolderValidator.validate(folder: folder.root) { $0 == "brand_new" }
        #expect(report.canImport)
    }

    @Test func anEmbeddingModelIsRefusedEvenWithAChatArchitecture() async throws {
        let folder = try Folder()
        try folder.fillGood()
        try folder.write("modules.json", "[]")
        expectOnlyFailure(await ModelFolderValidator.validate(folder: folder.root), .architecture, contains: "embedding")
    }

    /// The role reads are from mlx-community/Qwen3-Reranker-0.6B-4bit, whose `model_type` is `qwen3`.
    @Test func aRerankerIsRefusedEvenWithAChatArchitecture() async throws {
        let folder = try Folder()
        try folder.fillGood()
        try folder.write("chat_template.jinja", #"""
            {%- set query_text = messages | selectattr("role", "eq", "query") | map(attribute="content") | first -%}
            {%- set document_text = messages | selectattr("role", "eq", "document") | map(attribute="content") | first -%}
            """#)
        expectOnlyFailure(await ModelFolderValidator.validate(folder: folder.root), .chatTemplate, contains: "scores search results")
    }

    @Test(arguments: [("model-Q4_K_M.gguf", "GGUF"), ("pytorch_model.bin", "PyTorch"), ("README.md", "no weight files")])
    func otherWeightFormatsAreNamed(file: String, expected: String) async throws {
        let folder = try Folder()
        try folder.fillGood()
        try folder.remove("model.safetensors")
        try folder.write(file, "x")
        expectOnlyFailure(await ModelFolderValidator.validate(folder: folder.root), .weights, contains: expected)
    }

    @Test func anotherToolsQuantizationIsRefusedAndMLXsIsNot() async throws {
        let folder = try Folder()
        try folder.fillGood()
        try folder.write("config.json", #"{"model_type": "qwen3", "quantization_config": {"quant_method": "gptq", "bits": 4}}"#)
        expectOnlyFailure(await ModelFolderValidator.validate(folder: folder.root), .weights, contains: "gptq")

        let both = #"{"group_size": 64, "bits": 4, "quant_method": "bitnet"}"#
        try folder.write("config.json", #"{"model_type": "qwen3", "quantization": \#(both), "quantization_config": \#(both)}"#)
        #expect(await ModelFolderValidator.validate(folder: folder.root).canImport)
    }

    // MARK: Weights

    private func index(_ files: [String]) -> String {
        #"{"weight_map": {"# + files.enumerated().map { #""w\#($0.offset)": "\#($0.element)""# }.joined(separator: ",") + "}}"
    }

    private func shard(_ part: Int, of total: Int) -> String { "model-0000\(part)-of-0000\(total).safetensors" }

    @Test func shardsAreCountedAndTheirSizesAdded() async throws {
        let folder = try Folder()
        try folder.fillGood()
        try folder.remove("model.safetensors")
        let names = (1...3).map { shard($0, of: 3) }
        try folder.write("model.safetensors.index.json", index(names))
        for name in names { try folder.write(name, Folder.weights()) }
        let whole = await ModelFolderValidator.validate(folder: folder.root)
        #expect(whole.canImport)
        #expect(whole.weightBytes == Int64(Folder.weights().count * 3))

        try folder.remove(names[1])
        expectOnlyFailure(await ModelFolderValidator.validate(folder: folder.root), .weights, contains: "1 of 3 weight files are missing")
    }

    /// Quantized uploads often keep the original model's index; the loader ignores it, so it must not block an import.
    @Test func aLeftOverIndexDoesNotBlockACompleteFile() async throws {
        let folder = try Folder()
        try folder.fillGood()
        try folder.write("model.safetensors.index.json", index([shard(1, of: 2), shard(2, of: 2)]))
        #expect(await ModelFolderValidator.validate(folder: folder.root).canImport)
    }

    @Test(arguments: ["../../secret.safetensors", "/etc/secret.safetensors"])
    func anIndexThatLeavesTheFolderIsRefused(path: String) async throws {
        let folder = try Folder()
        try folder.fillGood()
        try folder.write("model.safetensors.index.json", index([path]))
        expectOnlyFailure(await ModelFolderValidator.validate(folder: folder.root), .weights, contains: "damaged")
    }

    @Test func cutOffAndPointerFilesAreRefused() async throws {
        let folder = try Folder()
        try folder.fillGood()
        let pointer = Data("version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 4000000000\n".utf8)
        for bad in [Folder.weights(payload: 15), pointer, Data(), Data([1, 2, 3])] {
            try folder.write("model.safetensors", bad)
            expectOnlyFailure(await ModelFolderValidator.validate(folder: folder.root), .weights, contains: "model.safetensors")
        }
    }

    // MARK: Config and chat template

    @Test func aMissingOrDamagedConfigIsRefused() async throws {
        let folder = try Folder()
        try folder.fillGood()
        try folder.write("config.json", "{ nope")
        let damaged = await ModelFolderValidator.validate(folder: folder.root)
        #expect(damaged.check(.config)?.message.contains("damaged") == true)
        #expect(damaged.check(.architecture)?.outcome == .notChecked)
        #expect(!damaged.canImport)
        try folder.remove("config.json")
        let missing = await ModelFolderValidator.validate(folder: folder.root)
        #expect(missing.check(.config)?.message.contains("no config.json") == true)
        #expect(missing.checks.filter { $0.outcome == .failed }.map(\.kind) == [.config])
        #expect(!missing.canImport)
    }

    @Test func aChatTemplateIsFoundWhereverTheLoaderLooks() async throws {
        let folder = try Folder()
        try folder.fillGood()
        try folder.write("tokenizer_config.json", "{}")
        expectOnlyFailure(await ModelFolderValidator.validate(folder: folder.root), .chatTemplate, contains: "chat template")

        try folder.write("tokenizer_config.json", #"{"chat_template": [{"name": "default", "template": "{{ messages }}"}]}"#)
        #expect(await ModelFolderValidator.validate(folder: folder.root).canImport)

        try folder.write("tokenizer_config.json", "{}")
        try folder.write("chat_template.json", #"{"chat_template": "{{ messages }}"}"#)
        #expect(await ModelFolderValidator.validate(folder: folder.root).canImport)

        try folder.remove("chat_template.json")
        try folder.write("chat_template.jinja", "{{ messages }}")
        #expect(await ModelFolderValidator.validate(folder: folder.root).canImport)
    }
}
