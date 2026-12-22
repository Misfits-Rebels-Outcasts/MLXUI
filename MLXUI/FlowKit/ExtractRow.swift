import CoreGraphics
import Foundation

/// The `Extract Structured` row when its model is NuExtract3: one call per document, from text or a page image, into the
/// same `{columns, rows}` table the LLM path writes. Also the one place that says which inputs the row takes.
nonisolated enum ExtractRow {
    static let task = "Extract Structured"

    // MARK: - What the row takes

    // SPEC-Q280: the task's catalog signature accepts text or an image, but only an extraction model reads the image. The
    // shape a given row accepts therefore depends on its model, the way `controlnet=` widens Generate Image's.
    static func accepts(model: String?) -> Shape {
        readsPageImages(model) ? .unionOf([.text, .image]) : .single(.text)
    }

    /// Whether the model a row names is NuExtract3 (by its display name or its repository).
    static func readsPageImages(_ model: String?) -> Bool {
        guard let model else { return false }
        return model == NuExtractCheckpoint.repository
            || CatalogBridge.entry(for: model)?.pinnedID == NuExtractCheckpoint.repository
    }

    /// SPEC-Q280: an `<each>` turns "takes one text" into "takes a list of texts". `Shape` has no "list of text or image",
    /// so a block starting with a NuExtract3 row takes anything and the row inside is checked instead.
    /// Every other model keeps the list of texts it always took.
    static func liftedForEach(_ first: Shape, task: String?, model: String?) -> Shape {
        guard task == Self.task, case .unionOf = first else { return first }
        return readsPageImages(model) ? .anyKind : .listOf(.text)
    }

    /// The single kind a row wants when it was handed a list of that kind, for the "add an <each>" message: the shape's own
    /// kind, or (for this task) whichever of text and image the list holds.
    static func oneOf(_ accepts: Shape, task: String?, given: Shape) -> Kind? {
        if case .single(let kind) = accepts { return kind }
        if task == Self.task, case .unionOf(let kinds) = accepts, case .listOf(let kind) = given, kinds.contains(kind) { return kind }
        return nil
    }

    /// The refusal for a page image and a model that can't read one.
    static func imageRefusal(model: String?) -> String {
        "\(model ?? "This model") can't read an image. Use NuExtract3 for this row, or add an OCR row before it."
    }

    /// The check-time refusal for one row, given the shapes that reach it.
    static func imageIssue(task: String?, model: String?, given: [Shape]) -> String? {
        guard task == Self.task, !readsPageImages(model), given.contains(where: { Shape.baseKind($0) == .image }) else { return nil }
        return imageRefusal(model: model)
    }

    /// Whether a row's issues include `imageIssue`'s refusal, i.e. an image reaches a row whose model can't read one.
    static func refusesImage(_ issues: [FlowIssue], model: String?) -> Bool {
        issues.contains { $0.code == "E202" && $0.message == imageRefusal(model: model) }
    }

    // MARK: - The request

    /// `{"records": [{"<column>": "verbatim-string", ...}]}`, columns in the row's order. Written by hand because the order
    /// matters to the model and a dictionary has none. A repeated column is asked for once (JSON keys are unique) and filled
    /// twice.
    static func template(columns: [String]) -> String {
        var seen: Set<String> = []
        let fields = columns.filter { seen.insert($0).inserted }.map { NuExtractJSON.quoted($0) + ": \"verbatim-string\"" }
        return "{\"records\": [{" + fields.joined(separator: ", ") + "}]}"
    }

    enum Document {
        case text(String)
        case page(URL)
    }

    /// The row's one document: its texts joined as the LLM path joins them, or exactly one page image.
    static func document(from inputs: [Asset]) throws -> Document {
        let items = inputs.flatMap(\.items)
        let images = items.filter { $0.kind == .image }
        guard !images.isEmpty else {
            let texts = items.compactMap(\.value)
            guard !texts.isEmpty, texts.count == items.count else {
                throw failure("Extract Structured needs a text or a page image to extract from.")
            }
            return .text(texts.joined(separator: "\n"))
        }
        guard items.count == 1, let path = images[0].path else {
            throw failure("Extract Structured reads one page image at a time. Put the row inside an <each> block to read several.")
        }
        return .page(path)
    }

    // MARK: - The reply

    /// The reply's records as table rows: exactly `columns`, in order. A missing or null value is an empty cell. A record
    /// with nothing in it is dropped, so a document without any of the columns gives an empty table.
    static func rows(from reply: String, columns: [String]) throws -> [[String]] {
        guard (try? JSONSerialization.jsonObject(with: Data(reply.utf8))) != nil,
              let root = try? JSONSerialization.jsonObject(with: Data(NuExtractJSON.quotingNumbers(reply).utf8)) as? [String: Any]
        else { throw NuExtractError.replyNotJSON }
        let records: [Any]
        switch root["records"] {
        case nil, is NSNull: records = []
        case let list as [Any]: records = list
        default: throw NuExtractError.replyNotJSON
        }
        return try records.compactMap { record in
            if record is NSNull { return nil }
            guard let fields = record as? [String: Any] else { throw NuExtractError.replyNotJSON }
            let row = columns.map { cell(fields[$0]) }
            return row.allSatisfy(\.isEmpty) ? nil : row
        }
    }

    private static func cell(_ value: Any?) -> String {
        switch value {
        case let text as String: return text
        case let list as [Any]: return list.map { cell($0) }.filter { !$0.isEmpty }.joined(separator: ", ")
        case let flag as NSNumber: return flag.boolValue ? "true" : "false"   // numbers were quoted; only true/false are left
        case let fields as [String: Any]:
            return fields.keys.sorted().map { cell(fields[$0]) }.filter { !$0.isEmpty }.joined(separator: ", ")
        default: return ""
        }
    }

    // MARK: - The run

    static func extract(inputs: [Asset], settings: String?, in blobDirectory: URL,
                        makeStage: (StageConfig) async throws -> any PipelineStage) async throws -> Asset {
        let columns = try ExtractStructuredStage.parseSchema(settings)
        let input: Media
        switch try document(from: inputs) {
        case .text(let text): input = .text(text)
        case .page(let url): input = .image(ImageMedia(cgImage: try NuExtractPage.load(contentsOf: url)))
        }
        let stage = try await makeStage(StageConfig(extractionTemplate: template(columns: columns)))
        guard case .text(let reply) = try await stage.run(input, progress: { _ in }) else { throw NuExtractError.replyNotJSON }
        let rows = try rows(from: reply, columns: columns)
        return Asset(items: [try TableTool.tableItem(columns: columns, rows: rows.map { $0.map { $0 as Any? } }, in: blobDirectory)])
    }

    private static func failure(_ message: String) -> FlowError { .stageFailure(row: task, message: message) }
}
