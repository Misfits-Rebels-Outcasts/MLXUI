import Foundation

/// SH-1 (`RSI/DelegateSettingHelpContracts.md`) — what the Step tab's "?" says about one setting of one row.
/// Every entry describes what the Swift reader does, bugs included, and cites where it reads the value.
///
/// Owner ruling SH-Q2 (Boo, 2026-11-29): "help entries are written in Swift in FlowKit/SettingHelp.swift, not JSON."
/// The prose is inline markdown (`code` spans); `examples` are field values and are shown verbatim.
nonisolated struct SettingHelp: Sendable, Equatable {
    let key: String
    /// One sentence; shown in the header's list.
    let summary: String
    /// What the reader does with the value, precedence and fallback included.
    let howTheRowUsesIt: String
    /// What to type.
    let format: String
    let defaultValue: SettingDefault
    /// Field values, exactly what the field shows after *Use*.
    let examples: [String]
    let knownIssues: [String]
    /// Where the code reads it, for tests and reviewers; never shown.
    let readAt: [ReadSite]
}

nonisolated struct ReadSite: Sendable, Equatable {
    /// Path under `MLXUI/`.
    let file: String
    let line: Int
    /// Text that line must contain.
    let token: String
}

/// Owner ruling SH-Q6 (Boo, 2026-11-29): "defaults are read from the code's constants, never retyped." There is no case
/// for a literal inside a run path: owner ruling SH-Q10 (Boo, 2026-11-30) makes it a constant on its reader first.
nonisolated enum SettingDefault: Sendable, Equatable {
    case none(String)
    /// `text` is built by interpolating the constant named by `symbol`.
    case constant(text: String, symbol: String)
    /// `text` is built from a pure reader's result for an absent setting.
    case reader(text: String, call: String)

    var text: String {
        switch self {
        case .none(let text), .constant(let text, _), .reader(let text, _):
            return text
        }
    }
}

/// What a field's "?" says about a key that a bundled flow writes but *Add a setting…* doesn't offer for the row.
nonisolated struct UnofferedSettingHelp: Sendable, Equatable {
    let text: String
    /// Where the code reads it, or reads the row's settings without it; never shown.
    let readAt: [ReadSite]
}

/// An offered (task, key) pair whose help isn't written yet.
nonisolated struct SettingHelpTodo: Hashable, Sendable {
    let task: String
    let key: String
}

/// The lookup behind both popovers. Entries are built per reader, never shared by key name alone: `timeout` is seconds on
/// the network rows and a duration with a unit on the human rows and Improvise.
nonisolated enum SettingHelpCatalog {
    /// Help for `key` on `row`, or nil: a key *Add a setting…* doesn't offer for the row has none.
    static func help(for row: Row, key: String, catalog: [ModelEntry]) -> SettingHelp? {
        guard let task = row.task, let desc = TaskCatalog.get(task),
              RowSettingKeys.menu(for: row, catalog: catalog).contains(key) else { return nil }
        if desc.taskClass == .model { return modelHelp(row, desc, key: key, catalog: catalog) }
        switch (task, key) {
        case ("Web Fetch", "url"):
            return netURL(summary: "The web address the row fetches.", examples: pageURLs, callLine: 120)
        case ("Web Fetch", "as"): return webFetchAs
        case ("Web Fetch", "timeout"): return netTimeout(netFile, line: 127)
        case ("HTTP Get", "url"):
            return netURL(summary: "The web address the row fetches.", examples: pageURLs, callLine: 144)
        case ("HTTP Get", "headers"): return httpGetHeaders
        case ("HTTP Get", "timeout"): return netTimeout(netFile, line: 147)
        case ("Fetch Feed", "url"):
            return netURL(summary: "The address of the RSS or Atom feed the row reads.", examples: feedURLs, callLine: 199)
        case ("Fetch Feed", "max_items"): return fetchFeedMaxItems
        case ("Fetch Feed", "timeout"): return netTimeout(netFile, line: 202)
        case ("Download File", "url"):
            return netURL(summary: "The web address of the file to download.", examples: fileURLs, callLine: 162)
        case ("Download File", "path"): return downloadFilePath
        case ("Download File", "timeout"): return netTimeout(netFile, line: 170)
        case ("Web Search", "query"): return webSearchQuery
        case ("Web Search", "top_k"): return webSearchTopK
        case ("Web Search", "site"): return webSearchSite
        case ("Web Search", "recency"): return webSearchRecency
        case ("Web Search", "timeout"): return netTimeout(webSearchFile, line: 103)
        case ("Web Search", "provider"): return webSearchProvider
        case ("Replace", "find"): return replaceFind
        case ("Replace", "pattern"): return replacePattern
        case ("Replace", "with"): return replaceWith
        case ("Split", "by"): return splitBy
        case ("Split", "chunk_size"): return splitChunkSize
        case ("Split", "overlap"): return splitOverlap
        case ("Filter", "contains"): return filterContains
        case ("Filter", "regex"): return filterRegex
        case ("Dedupe", "by"): return dedupeBy
        case ("Dedupe", "direction"): return dedupeDirection
        case ("Sort", "by"): return sortBy
        case ("Sort", "direction"): return sortDirection
        case ("Extract", "regex"): return extractRegex
        case ("Join Text", "separator"): return joinTextSeparator
        case ("Diff", "format"): return diffFormat
        case ("Read CSV", "delimiter"): return readCSVDelimiter
        case ("Read JSON", "at"): return readJSONAt
        case ("Query Table", "filter"): return queryTableFilter
        case ("Query Table", "group"): return queryTableGroup
        case ("Query Table", "columns"): return queryTableColumns
        case ("Query Table", "sort"): return queryTableSort
        case ("Query Table", "direction"): return queryTableDirection
        case ("Table to Text", "format"): return tableToTextFormat
        case ("Merge Record", "key"): return mergeRecordKey
        case ("Make PDF", "page"): return makePDFPage
        case ("Make PDF", "title"): return makePDFTitle
        case ("Save File", "to"): return saveFileTo
        case ("Read Barcode", "type"): return readBarcodeType
        case ("Make Barcode", "type"): return makeBarcodeType
        case ("Make Barcode", "scale"): return makeBarcodeScale
        case ("Resize", "max"): return resizeMax
        case ("Resize", "format"): return resizeFormat
        case ("Crop", "box"): return cropBox
        case ("Convert", "format"): return convertFormat
        case ("Watermark", "asset"): return watermarkAsset
        case ("Watermark", "position"): return watermarkPosition
        case ("Overlay Text", "text"): return overlayTextText
        case ("Overlay Text", "position"): return overlayTextPosition
        case ("Contact Sheet", "cols"): return contactSheetCols
        case ("Contact Sheet", "size"): return contactSheetSize
        case ("Extract Frame", "at"): return extractFrameAt
        case ("Trim", "in"): return trimIn
        case ("Trim", "out"): return trimOut
        case ("Detect Edges", "method"): return detectEdgesMethod
        case ("Detect Edges", "low"): return detectEdgesLow
        case ("Detect Edges", "high"): return detectEdgesHigh
        case ("Range", "step"): return rangeStep
        case ("Chart", "kind"): return chartKind
        case ("Chart", "x"): return chartX
        case ("Chart", "y"): return chartY
        case ("Read Images", "pattern"): return readImagesPattern
        case ("Read Files", "pattern"): return readFilesPattern
        case ("Read Files", "recursive"): return readFilesRecursive
        case ("Save Images", "folder"): return saveImagesFolder
        case ("Save Images", "naming"): return saveImagesNaming
        case ("Store Index", "name"): return storeIndexName
        case ("Store Index", "embedder"): return storeIndexEmbedder
        case ("Store Index", "normalization"): return storeIndexNormalization
        case ("Retrieve", "top_k"): return retrieveTopK
        case ("Retrieve", "min_score"): return retrieveMinScore
        case ("Keyword Search", "top_k"): return keywordSearchTopK
        case ("Store Read", "path"), ("Store Query", "path"), ("Store Write", "path"): return storePath(task)
        case ("Store Read", "table"), ("Store Query", "table"), ("Store Write", "table"): return storeTable(task)
        case ("Store Query", "filter"): return storeQueryFilter
        case ("Store Write", "mode"): return storeWriteMode
        case ("Store Write", "key"): return storeWriteKey
        case ("Ask Human", "wait"), ("Human Input", "wait"): return humanWait
        case ("Ask Human", "timeout"), ("Human Input", "timeout"): return humanTimeout(task)
        case ("Ask Human", "default"): return askHumanDefault
        case ("Human Input", "default"): return humanInputDefault
        case ("Improvise", "max_actions"): return improviseMaxActions
        case ("Improvise", "timeout"): return improviseTimeout
        case ("Improvise", "workdir"): return improviseWorkdir
        case ("On File", "path"): return onFilePath
        case ("On File", "pattern"): return onFilePattern
        case ("On File", "settle"): return onFileSettle
        case ("On Schedule", "at"): return onScheduleAt
        case ("On File", "max_runs"), ("On Schedule", "max_runs"), ("On Flow", "max_runs"):
            return triggerMaxRuns(task)
        default: return nil
        }
    }

    /// One or two sentences true of the whole row, shown at the top of the header's popover, or nil.
    static func rowNote(for row: Row, catalog: [ModelEntry]) -> String? {
        switch row.task {
        case "Web Fetch", "HTTP Get", "Fetch Feed", "Download File":
            return "The URL usually comes from the row above: when that row gives text, `url` is ignored."
        case "Web Search":
            return "The query usually comes from the row above: when that row gives text, `query` is ignored."
        case "Ask Human", "Human Input":
            return "The check asks for either `wait=forever`, or both `timeout` and `default`."
        case "Improvise":
            return proOnly
        case "On Flow":
            return neverFires
        case "Filter":
            return "A rule such as `length>40` or `length >= 40` also filters, by each text's length in characters; "
                + "`length=>40` is silently ignored."
        default:
            return nil
        }
    }

    /// SH-3 — the keys the bundled flows write on rows whose menu doesn't offer them, each with what the code does with
    /// it. `CatFlowSettingHelpMediaRowsTests` holds this set to a scan of the bundled `.cat` files, both ways.
    static var unoffered: [SettingHelpTodo: UnofferedSettingHelp] {
        [SettingHelpTodo(task: "On Flow", key: "status"): onFlowStatus,
         SettingHelpTodo(task: "On Schedule", key: "every"): onScheduleEvery,
         SettingHelpTodo(task: "RagQuery", key: "top_k"): ragQueryTopK,
         SettingHelpTodo(task: "Read PDF", key: "layout"): readPDFLayout,
         SettingHelpTodo(task: "RunSuite", key: "model"): runSuiteModel,
         SettingHelpTodo(task: "Set Field", key: "status"): setFieldStatus,
         SettingHelpTodo(task: "Transcribe", key: "timestamps"): transcribeTimestamps]
    }

    /// The hand entry for `key` on `row`, or nil. It is shown instead of `notOfferedSentence`; there is no *Use*.
    static func unofferedHelp(for row: Row, key: String) -> UnofferedSettingHelp? {
        row.task.flatMap { unoffered[SettingHelpTodo(task: $0, key: key)] }
    }

    /// SH-L4 (lead's call) — the sentence for a key on the row that *Add a setting…* doesn't offer.
    static func notOfferedSentence(key: String) -> String {
        "*Add a setting* doesn't offer `\(key)` for this row, so there is no help for it here."
    }

    /// Owner ruling SH-Q11 (Boo, 2026-11-30) — what a read-only pane's popovers say where *Use* would be.
    static let readOnlyLine = "Duplicate this flow to change its settings."

    /// What a field's "?" says when `help(for:key:catalog:)` has nothing: every offered key has help, so the key is one
    /// *Add a setting…* doesn't offer for the row.
    static func missingSentence(for row: Row, key: String) -> String {
        unofferedHelp(for: row, key: key)?.text ?? notOfferedSentence(key: key)
    }

    /// Offered (task, key) pairs whose help isn't written yet: none. It stays empty: `CatFlowSettingHelpTests` fails on
    /// an offered key that has no help.
    static let todo: Set<SettingHelpTodo> = []
}

// MARK: - Network rows

nonisolated private extension SettingHelpCatalog {
    static let netFile = "FlowKit/Tools/NetTools.swift"
    static let webSearchFile = "FlowKit/Tools/WebSearchTool.swift"

    /// A citation of the line that reads `key` by name.
    static func read(_ file: String, _ line: Int, _ key: String) -> ReadSite {
        ReadSite(file: file, line: line, token: "\"\(key)\"")
    }

    static let pageURLs = ["https://example.com/api/status", "https://de.wikipedia.org/wiki/Rechnung"]
    static let feedURLs = ["https://blog.python.org/feeds/posts/default?alt=rss", "https://www.tagesschau.de/xml/rss2/"]
    static let fileURLs = ["https://example.com/files/report.pdf", "https://example.com/files/rechnung.pdf"]

    static func netURL(summary: String, examples: [String], callLine: Int) -> SettingHelp {
        let megabytes = NetTools.defaultMaxBytes / 1_048_576
        return SettingHelp(
            key: "url",
            summary: summary,
            howTheRowUsesIt: "When the row above (or the row picked as input) gives text whose first item isn't empty, "
                + "that item is the address, whatever it says, and `url` is not read. Otherwise the row takes `url`, or "
                + "else a value written without a key. Only a 2xx answer is accepted, after at most "
                + "\(NetTools.maxRedirects) redirects and up to \(megabytes) MB.",
            format: "A full address that starts with `http://` or `https://`.",
            defaultValue: .none("None: with no address from either place, the row refuses to run."),
            examples: examples,
            knownIssues: ["An address that starts with `HTTP://` or `HTTPS://`, in capitals, is refused."],
            readAt: [read(netFile, 225, "url"),
                     ReadSite(file: netFile, line: 221, token: "inputs.first?.items.first"),
                     ReadSite(file: netFile, line: callLine, token: "NetTools.resolveURL"),
                     ReadSite(file: netFile, line: 40, token: "url.scheme == \"https\""),
                     ReadSite(file: netFile, line: 64, token: "(200..<300).contains(http.statusCode)"),
                     ReadSite(file: netFile, line: 81, token: "total > maxBytes"),
                     ReadSite(file: netFile, line: 107, token: "count <= limit")])
    }

    /// The four GET rows and Web Search read `timeout` through `NetTools.parseTimeout`.
    static func netTimeout(_ file: String, line: Int) -> SettingHelp {
        SettingHelp(
            key: "timeout",
            summary: "How long the row waits for the server before giving up.",
            howTheRowUsesIt: "The row fails when the server stays silent this long, before it answers or between "
                + "pieces of data, so this is not a limit on the whole transfer. Anything that isn't a number greater "
                + "than `0` uses the default.",
            format: "Seconds, a number such as `10` or `2.5`, without a unit.",
            defaultValue: .constant(text: "\(Int(NetTools.defaultTimeout)) seconds", symbol: "NetTools.defaultTimeout"),
            examples: ["10", "60"],
            knownIssues: ["A value with a unit, such as `30s`, isn't a number here, so the default applies without a message.",
                          "`inf` turns the timeout off."],
            readAt: [read(file, line, "timeout"),
                     ReadSite(file: netFile, line: 246, token: "t > 0 else { return NetTools.defaultTimeout }"),
                     ReadSite(file: netFile, line: 44, token: "timeoutInterval: timeout")])
    }

    static var webFetchAs: SettingHelp {
        SettingHelp(
            key: "as",
            summary: "How a web page is turned into text.",
            howTheRowUsesIt: "Only an answer the server labels as HTML (`text/html`) is converted: `markdown` keeps "
                + "headings, links and list marks, and `plain` leaves them out. Any other kind of answer is returned as "
                + "it came, whichever you pick.",
            format: "`markdown` or `plain`, in lower case; anything else is refused.",
            defaultValue: .constant(text: "`\(WebFetchTool.defaultFormat)`", symbol: "WebFetchTool.defaultFormat"),
            examples: ["plain", "markdown"],
            knownIssues: [],
            readAt: [read(netFile, 122, "as"),
                     ReadSite(file: netFile, line: 123, token: "asFormat == \"plain\""),
                     ReadSite(file: netFile, line: 130, token: "contentType == \"text/html\"")])
    }

    static var httpGetHeaders: SettingHelp {
        SettingHelp(
            key: "headers",
            summary: "Extra headers sent with the request.",
            howTheRowUsesIt: "The headers are separated by `;`, and each is split at its first `:` into a name and a "
                + "value, with the spaces around both removed. A part with no `:`, or with not even a space before it or "
                + "after it, such as `Name:` or `:Value`, is dropped without a message; `Name: `, with a space after the "
                + "`:`, is sent with an empty value. A header you name replaces the app's own one of that name, such as "
                + "`User-Agent`.",
            format: "`Name:Value;Name:Value`, typed like that into the field. Not for secrets: the value is saved in "
                + "the `.cat` file as plain text.",
            defaultValue: .none("None: no extra headers are sent."),
            examples: ["Accept:application/json;Accept-Language:de-DE", "Accept-Language:fr-FR"],
            knownIssues: ["A header value can't contain `;`, because `;` starts the next header.",
                          "A part with only spaces before its `:`, such as ` :Value`, is sent as a header with no name."],
            readAt: [read(netFile, 146, "headers"),
                     ReadSite(file: netFile, line: 235, token: "raw.split(separator: \";\")"),
                     ReadSite(file: netFile, line: 236, token: "pair.split(separator: \":\", maxSplits: 1)"),
                     ReadSite(file: netFile, line: 48, token: "merged[k] = v")])
    }

    static var fetchFeedMaxItems: SettingHelp {
        SettingHelp(
            key: "max_items",
            summary: "The most feed entries the row gives.",
            howTheRowUsesIt: "The row gives the first entries in the order the feed lists them, each as one text with "
                + "its title, link and summary.",
            format: "A whole number, such as `5`.",
            defaultValue: .constant(text: "\(FetchFeedTool.defaultMaxItems) entries",
                                    symbol: "FetchFeedTool.defaultMaxItems"),
            examples: ["5", "50"],
            knownIssues: ["A value that isn't a whole number, such as `2.5` or `all`, is read as "
                            + "\(FetchFeedTool.defaultMaxItems) without a message.",
                          "`0` or a negative number gives no entries."],
            readAt: [read(netFile, 201, "max_items"),
                     ReadSite(file: netFile, line: 209, token: "entries.prefix(maxItems)")])
    }

    static var downloadFilePath: SettingHelp {
        SettingHelp(
            key: "path",
            summary: "Where in the flow's folder the file is saved.",
            howTheRowUsesIt: "The row saves the download there, making any missing folders; a file already there is "
                + "first moved into a `.trash` folder beside it. Only `path` names the destination, because a value "
                + "written without a key is read as the address. An HTML page is refused as not being a file.",
            format: "A file name or a path inside the flow's folder, such as `downloads/rechnung.pdf`; not an absolute "
                + "path, `~` or `..`.",
            defaultValue: .constant(
                text: "The URL's last path segment, such as `report.pdf` for `https://example.com/files/report.pdf` "
                    + "(the code's name of last resort is `\(DownloadFileTool.fallbackFileName)`).",
                symbol: "DownloadFileTool.fallbackFileName"),
            examples: ["downloads/rechnung.pdf", "report.pdf"],
            knownIssues: ["With `path` empty, an address that names no file, such as `https://example.com/`, makes the "
                            + "row fail before it fetches anything: set `path`.",
                          "A `path` that names an existing folder moves the whole folder into `.trash` and saves the "
                            + "file under that name."],
            readAt: [read(netFile, 164, "path"),
                     ReadSite(file: netFile, line: 165, token: "lastPathComponent"),
                     ReadSite(file: netFile, line: 169, token: "workspace.resolve(rawPath"),
                     ReadSite(file: netFile, line: 174, token: "contentType == \"text/html\""),
                     ReadSite(file: netFile, line: 187, token: "FlowParity.replace(dest: dest"),
                     ReadSite(file: "FlowKit/Tools/FlowParity.swift", line: 42, token: "moveToTrash(dest)")])
    }

    static var webSearchQuery: SettingHelp {
        SettingHelp(
            key: "query",
            summary: "What the row searches for.",
            howTheRowUsesIt: "When the row above (or the row picked as input) gives text whose first item isn't empty, "
                + "that item is the query and `query` is not read. Otherwise the row takes `query`, or else a value "
                + "written without a key; with both, `query` wins. The query is sent to the search service under your "
                + "own key, and the row gives the addresses of the results, one text each.",
            format: "Any text, spaces included.",
            defaultValue: .none("None: with no query from either place, the row refuses to run."),
            examples: ["local LLM quantization", "Rechnung Aufbewahrungsfrist"],
            knownIssues: [],
            readAt: [read(webSearchFile, 154, "query"),
                     ReadSite(file: webSearchFile, line: 151, token: "inputs.first?.items.first"),
                     ReadSite(file: webSearchFile, line: 99, token: "Self.resolveQuery"),
                     ReadSite(file: webSearchFile, line: 141, token: "Item(kind: .text, value: $0")])
    }

    static var webSearchTopK: SettingHelp {
        SettingHelp(
            key: "top_k",
            summary: "How many results the row asks for.",
            howTheRowUsesIt: "The number is sent to the search service, and the row keeps at most that many addresses.",
            format: "A whole number, `1` or more.",
            defaultValue: .constant(text: "\(WebSearchTool.defaultTopK) results", symbol: "WebSearchTool.defaultTopK"),
            examples: ["3", "10"],
            knownIssues: ["A value that isn't a whole number is read as \(WebSearchTool.defaultTopK) without a message.",
                          "`0` or a negative number gets you no results: the row keeps none of them, and the service "
                            + "may refuse the request."],
            readAt: [read(webSearchFile, 100, "top_k"),
                     ReadSite(file: webSearchFile, line: 43, token: "\"max_results\": topK"),
                     ReadSite(file: webSearchFile, line: 70, token: "String(topK)"),
                     ReadSite(file: webSearchFile, line: 141, token: "urls.prefix(max(topK, 0))")])
    }

    static var webSearchSite: SettingHelp {
        SettingHelp(
            key: "site",
            summary: "Limits the search to one website.",
            howTheRowUsesIt: "Tavily gets it as the one domain to include; Brave gets `site:` followed by the value, "
                + "added to the query. The row passes it on unchecked.",
            format: "A domain, such as `de.wikipedia.org`.",
            defaultValue: .none("None: the search isn't limited to one site."),
            examples: ["de.wikipedia.org", "example.com"],
            knownIssues: [],
            readAt: [read(webSearchFile, 101, "site"),
                     ReadSite(file: webSearchFile, line: 44, token: "include_domains"),
                     ReadSite(file: webSearchFile, line: 68, token: "site:\\(site)")])
    }

    static var webSearchRecency: SettingHelp {
        SettingHelp(
            key: "recency",
            summary: "Limits the results to a recent period.",
            howTheRowUsesIt: "Tavily gets the word as its time range; Brave gets its own freshness filter for that "
                + "period.",
            format: "`day`, `week`, `month` or `year`, in lower case.",
            defaultValue: .none("None: results aren't limited by age."),
            examples: ["day", "week", "year"],
            knownIssues: ["The row doesn't check the value: any other one, `Week` included, is dropped without a "
                            + "message for Brave and sent to Tavily as written."],
            readAt: [read(webSearchFile, 102, "recency"),
                     ReadSite(file: webSearchFile, line: 45, token: "time_range"),
                     ReadSite(file: webSearchFile, line: 61, token: "braveFreshness"),
                     ReadSite(file: webSearchFile, line: 71, token: "braveFreshness[recency]")])
    }

    static var webSearchProvider: SettingHelp {
        let tavily = WebSearchProvider.tavily, brave = WebSearchProvider.brave
        return SettingHelp(
            key: "provider",
            summary: "Which search service runs the query.",
            howTheRowUsesIt: "The row uses the service you name instead of choosing one, and if that service has no "
                + "key it stops and asks for it. Keys are entered in Settings → Providers, never in the flow.",
            format: "`\(tavily.rawValue)` or `\(brave.rawValue)`, in any case; anything else is refused.",
            defaultValue: .none("None: \(tavily.displayName) when a \(tavily.displayName) key is set, otherwise "
                + "\(brave.displayName) when a \(brave.displayName) key is set; with neither, the row asks for a "
                + "\(tavily.displayName) key."),
            examples: [tavily.rawValue, brave.rawValue],
            knownIssues: [],
            readAt: [read(webSearchFile, 105, "provider"),
                     ReadSite(file: webSearchFile, line: 106, token: "providerSetting.lowercased()"),
                     ReadSite(file: webSearchFile, line: 113, token: "?? .tavily"),
                     ReadSite(file: webSearchFile, line: 25, token: "return .tavily"),
                     ReadSite(file: webSearchFile, line: 26, token: "return .brave")])
    }
}

// MARK: - Text rows

nonisolated private extension SettingHelpCatalog {
    static let textFile = "FlowKit/Tools/TextTools.swift"
    static let edgeFile = "FlowKit/Tools/EdgeRowTools.swift"
    static let editorFile = "FlowKit/FlowSettingsEditor.swift"
    static let quotesFile = "FlowKit/Tools/TypographicQuotes.swift"
    static let settingsFile = "FlowKit/FlowSettings.swift"

    /// `a`, `b` or `c`, each in code marks.
    static func codeList(_ names: [String]) -> String {
        let marked = names.map { "`\($0)`" }
        guard let last = marked.last, marked.count > 1 else { return marked.joined() }
        return marked.dropLast().joined(separator: ", ") + " or " + last
    }

    /// A field writes a backslash doubled, and `FlowSettings.unquote` replaces `\n` and `\t` before it halves them.
    static let typedEscape = "A `\\n` or `\\t` typed in this field doesn't stay as typed: it becomes a backslash "
        + "followed by a real line break or tab."

    /// What `ExtractTool.presets` misses, true wherever a named pattern is used.
    static let presetLimits = [
        "`emails` matches ASCII letters only: of `jürgen@example.de` it finds just `rgen@example.de`, and it misses "
            + "`max@müller.de`.",
        "`dates` finds `2026-11-30` and `30/11/2026`, but not `30.11.2026`.",
        "`urls` finds only addresses that start with `http://` or `https://` in lower case, and takes a full stop or "
            + "comma right after one as part of it.",
    ]

    static var presetSites: [ReadSite] {
        [ReadSite(file: textFile, line: 346, token: "\"emails\":"),
         ReadSite(file: textFile, line: 347, token: "\"urls\":"),
         ReadSite(file: textFile, line: 348, token: "\"dates\":")]
    }

    static var replaceFind: SettingHelp {
        SettingHelp(
            key: "find",
            summary: "The exact text the row looks for.",
            howTheRowUsesIt: "Every place the input text has it is replaced with `with`. The match is literal and "
                + "case-sensitive, so characters such as `.`, `*` or `(` have no special meaning. The row needs "
                + "exactly one of `find` and `pattern`, and with `find` it needs `with` too.",
            format: "Any text, typographic quotes such as `„` and no-break spaces kept as typed.",
            defaultValue: .none("None: the row needs `find` or `pattern`."),
            examples: ["Herr Müller", "„Entwurf“"],
            knownIssues: [typedEscape],
            readAt: [read(edgeFile, 109, "find"),
                     ReadSite(file: edgeFile, line: 101, token: "hasPattern"),
                     ReadSite(file: edgeFile, line: 116, token: "escapedPattern(for: find)"),
                     ReadSite(file: quotesFile, line: 20, token: "(\"Replace\", \"find\")"),
                     ReadSite(file: settingsFile, line: 94, token: "of: \"\\\\n\""),
                     ReadSite(file: editorFile, line: 146, token: "(\"Replace\", \"find\")")])
    }

    static var replacePattern: SettingHelp {
        SettingHelp(
            key: "pattern",
            summary: "A regular expression, or a named pattern, for what the row replaces.",
            howTheRowUsesIt: "Every match in the input text is replaced with `with`. The expression is case-sensitive "
                + "unless it starts with `(?i)`. `emails`, `dates` and `urls`, in any case, name patterns built into "
                + "the app, which have a replacement of their own when `with` is absent. The row needs exactly one of "
                + "`find` and `pattern`.",
            format: "An ICU regular expression, such as `\\d{5}`, or `emails`, `dates` or `urls`. An expression "
                + "that isn't valid is refused before the flow runs.",
            defaultValue: .none("None: the row needs `find` or `pattern`."),
            examples: ["emails", "\\d{5}", "(?i)entwurf"],
            knownIssues: presetLimits,
            readAt: [read(edgeFile, 118, "pattern"),
                     ReadSite(file: edgeFile, line: 122, token: "pattern.lowercased()"),
                     ReadSite(file: edgeFile, line: 123, token: "ExtractTool.presets[named]"),
                     ReadSite(file: edgeFile, line: 130, token: "compile(pattern)")] + presetSites)
    }

    static var replaceWith: SettingHelp {
        func standIn(_ name: String) -> String {
            "`\(ReplaceSettings.namedDefaults[name] ?? "")` for `\(name)`"
        }
        return SettingHelp(
            key: "with",
            summary: "The text that replaces each match.",
            howTheRowUsesIt: "The value is put in place of every match exactly as written: `$1` and `\\` don't refer "
                + "to anything that was matched. When it is empty, each match is deleted: clearing this field keeps "
                + "the setting, empty, and the remove button next to the field takes it off the row. It is required "
                + "with `find` and with a regular expression.",
            format: "Any text, typographic quotes and no-break spaces kept as typed.",
            defaultValue: .constant(
                text: "With a named pattern, \(standIn("emails")), \(standIn("dates")) and \(standIn("urls")); "
                    + "otherwise none, and the row refuses to run without it.",
                symbol: "ReplaceSettings.namedDefaults"),
            examples: ["Frau Weber", "[entfernt]"],
            knownIssues: [typedEscape],
            readAt: [read(edgeFile, 116, "with"),
                     ReadSite(file: edgeFile, line: 124, token: "namedDefaults[named]"),
                     read(edgeFile, 130, "with"),
                     ReadSite(file: edgeFile, line: 157, token: "escapedTemplate(for: parsed.replacement)"),
                     ReadSite(file: settingsFile, line: 94, token: "of: \"\\\\n\""),
                     ReadSite(file: editorFile, line: 110, token: "(\"Replace\", \"with\")")])
    }

    static var splitBy: SettingHelp {
        SettingHelp(
            key: "by",
            summary: "How the text is cut into pieces.",
            howTheRowUsesIt: "`tokens` makes pieces of up to `chunk_size` words (words set apart by spaces or line "
                + "breaks, not a model's tokens) and joins each piece's words with single spaces. `lines` gives a "
                + "piece for each line that isn't blank, `sentences` one for each sentence, cut after `.`, `!` or `?` "
                + "where space follows, and `headings` one for each section that starts at a line beginning with `#`, "
                + "any text before the first being a piece of its own. An empty input gives one empty piece.",
            format: "`tokens`, `lines`, `sentences` or `headings`, in lower case. Anything else acts as `tokens`, "
                + "without a message.",
            defaultValue: .constant(text: "`\(SplitTool.defaultBy)`", symbol: "SplitTool.defaultBy"),
            examples: ["sentences", "lines", "headings"],
            knownIssues: ["`sentences` also cuts after an abbreviation, as in `Dr. Weber` or `z. B. heute`.",
                          "A word written without a key, as in `Split lines` in Raw settings, doesn't set `by`: it is "
                            + "read as `chunk_size`, and the row refuses it."],
            readAt: [read(textFile, 53, "by"),
                     ReadSite(file: textFile, line: 57, token: "by == \"headings\""),
                     ReadSite(file: textFile, line: 103, token: "pythonSplitLines(text).filter"),
                     ReadSite(file: textFile, line: 109, token: "(?<=[.!?])\\s+"),
                     ReadSite(file: textFile, line: 125, token: "split(whereSeparator: \\.isWhitespace)"),
                     ReadSite(file: textFile, line: 136, token: "line.hasPrefix(\"#\")")])
    }

    static var splitChunkSize: SettingHelp {
        SettingHelp(
            key: "chunk_size",
            summary: "The most words each piece holds.",
            howTheRowUsesIt: "Read only when the text is cut into words, that is unless `by` is `lines`, `sentences` "
                + "or `headings`. Without it, a value written without a key is read as the size, so `Split 500` works.",
            format: "A whole number, `1` or more; anything else is refused when the row runs.",
            defaultValue: .constant(text: "\(SplitTool.defaultChunkSize) words", symbol: "SplitTool.defaultChunkSize"),
            examples: ["100", "500"],
            knownIssues: [],
            readAt: [read(textFile, 64, "chunk_size"),
                     ReadSite(file: textFile, line: 67, token: "v >= 1"),
                     ReadSite(file: textFile, line: 89, token: "i + chunkSize")])
    }

    static var splitOverlap: SettingHelp {
        SettingHelp(
            key: "overlap",
            summary: "How many words a piece repeats from the one before.",
            howTheRowUsesIt: "Read only when the text is cut into words, that is unless `by` is `lines`, `sentences` "
                + "or `headings`. Each piece starts `chunk_size` minus `overlap` words after the one before, and "
                + "always at least one word after it.",
            format: "A whole number, `0` or more, normally smaller than `chunk_size`; anything else is refused when "
                + "the row runs.",
            defaultValue: .constant(text: "\(SplitTool.defaultOverlap) words, so pieces don't overlap",
                                    symbol: "SplitTool.defaultOverlap"),
            examples: ["20", "50"],
            knownIssues: ["An `overlap` of `chunk_size` or more isn't refused: each piece then starts one word after "
                            + "the one before."],
            readAt: [read(textFile, 76, "overlap"),
                     ReadSite(file: textFile, line: 77, token: "v >= 0"),
                     ReadSite(file: textFile, line: 85, token: "max(chunkSize - overlap, 1)")])
    }

    static var filterContains: SettingHelp {
        SettingHelp(
            key: "contains",
            summary: "Keeps only the texts that have this in them.",
            howTheRowUsesIt: "An item of the input is kept when it holds the value exactly, capital letters included. "
                + "With `regex` set too, an item must pass both.",
            format: "Any text, spaces included.",
            defaultValue: .none("None: items aren't filtered by their words."),
            examples: ["Rechnung", "Müller GmbH"],
            knownIssues: ["A value that holds `length` and a number, such as `length5`, also filters the items by "
                            + "their length.", typedEscape],
            readAt: [read(textFile, 169, "contains"),
                     ReadSite(file: textFile, line: 186, token: "text.contains(contains)"),
                     ReadSite(file: textFile, line: 204, token: "in: settings"),
                     ReadSite(file: settingsFile, line: 94, token: "of: \"\\\\n\"")])
    }

    static var filterRegex: SettingHelp {
        SettingHelp(
            key: "regex",
            summary: "Keeps only the texts that match this regular expression.",
            howTheRowUsesIt: "An item is kept when the expression matches anywhere in it; it is case-sensitive unless "
                + "it starts with `(?i)`. With `contains` set too, an item must pass both.",
            format: "An ICU regular expression, such as `\\d{4}`; one that isn't valid is refused when the row runs.",
            defaultValue: .none("None: items aren't filtered by a pattern."),
            examples: ["\\d{4}-\\d{2}-\\d{2}", "(?i)^mahnung"],
            knownIssues: ["An expression that holds `length` and a number, such as `length 5`, also filters the items "
                            + "by their length."],
            readAt: [read(textFile, 173, "regex"),
                     ReadSite(file: textFile, line: 175, token: "NSRegularExpression(pattern: pattern)"),
                     ReadSite(file: textFile, line: 187, token: "regex.firstMatch"),
                     ReadSite(file: textFile, line: 204, token: "in: settings")])
    }

    static var dedupeBy: SettingHelp {
        SettingHelp(
            key: "by",
            summary: "When two texts count as the same.",
            howTheRowUsesIt: "`exact` compares the texts as they are. `normalized` ignores capital letters (`ß` "
                + "counts as `ss`), extra spaces and line breaks. The texts that are kept come out unchanged.",
            format: "`exact` or `normalized`, in lower case; anything else acts as `exact`, without a message.",
            defaultValue: .constant(text: "`\(DedupeTool.defaultBy)`", symbol: "DedupeTool.defaultBy"),
            examples: ["normalized", "exact"],
            knownIssues: [],
            readAt: [read(textFile, 238, "by"),
                     ReadSite(file: textFile, line: 242, token: "by == \"normalized\""),
                     ReadSite(file: textFile, line: 298, token: "pythonCasefold.split")])
    }

    static var dedupeDirection: SettingHelp {
        SettingHelp(
            key: "direction",
            summary: "Which copy of a repeated text is kept.",
            howTheRowUsesIt: "`first` keeps the first copy, where it stands; `last` keeps the last copy, in the last "
                + "copy's place.",
            format: "`first` or `last`, in lower case; anything else acts as `first`, without a message.",
            defaultValue: .constant(text: "`\(DedupeTool.defaultDirection)`", symbol: "DedupeTool.defaultDirection"),
            examples: ["last", "first"],
            knownIssues: [],
            readAt: [read(textFile, 239, "direction"),
                     ReadSite(file: textFile, line: 257, token: "direction == \"last\"")])
    }

    static var sortBy: SettingHelp {
        SettingHelp(
            key: "by",
            summary: "What the texts are ordered by.",
            howTheRowUsesIt: "`alpha` compares character codes, not dictionary order: digits come before capital "
                + "letters, capitals before small letters and `Ä` after `z`, giving `Apfel`, `Zebra`, `apfel`, "
                + "`Äpfel`; `10` comes before `9`. `length` orders by the number of characters (Unicode code points).",
            format: "`alpha` or `length`, in lower case; anything else acts as `alpha`, without a message.",
            defaultValue: .constant(text: "`\(SortTool.defaultBy)`", symbol: "SortTool.defaultBy"),
            examples: ["length", "alpha"],
            knownIssues: [],
            readAt: [read(textFile, 316, "by"),
                     ReadSite(file: textFile, line: 320, token: "by == \"length\""),
                     ReadSite(file: textFile, line: 322, token: "unicodeScalars.count"),
                     ReadSite(file: textFile, line: 325, token: "$0 < $1")])
    }

    static var sortDirection: SettingHelp {
        SettingHelp(
            key: "direction",
            summary: "Whether the order runs up or down.",
            howTheRowUsesIt: "`asc` gives the first in order, or the shortest, first; `desc` turns the order around.",
            format: "`asc` or `desc`, in lower case; anything else acts as `asc`, without a message.",
            defaultValue: .constant(text: "`\(SortTool.defaultDirection)`", symbol: "SortTool.defaultDirection"),
            examples: ["desc", "asc"],
            knownIssues: [],
            readAt: [read(textFile, 317, "direction"),
                     ReadSite(file: textFile, line: 318, token: "direction == \"desc\"")])
    }

    static var extractRegex: SettingHelp {
        SettingHelp(
            key: "regex",
            summary: "The regular expression whose matches the row takes out.",
            howTheRowUsesIt: "The row gives one text for each match in the input; when the expression has a group in "
                + "parentheses, the text is only what the first group matched. When `regex` is absent, a value written "
                + "without a key is used instead: `emails`, `urls` or `dates`, in any case, pick a pattern built into "
                + "the app, and anything else is the expression.",
            format: "An ICU regular expression, case-sensitive unless it starts with `(?i)`; one that isn't valid "
                + "makes the row fail when it runs.",
            defaultValue: .none("None: with no pattern at all, the row gives no texts."),
            examples: ["\\d{4}-\\d{2}-\\d{2}", "RE-(\\d+)"],
            knownIssues: ["`regex=emails` searches for the word `emails`. For the built-in pattern, write `emails` "
                            + "alone in Raw settings."] + presetLimits,
            readAt: [read(textFile, 356, "regex"),
                     ReadSite(file: textFile, line: 357, token: "presets[bare.lowercased()]"),
                     ReadSite(file: textFile, line: 365, token: "NSRegularExpression(pattern: pattern)"),
                     ReadSite(file: textFile, line: 366, token: "numberOfCaptureGroups"),
                     ReadSite(file: textFile, line: 371, token: "match.range(at: 1)")] + presetSites)
    }

    static var joinTextSeparator: SettingHelp {
        let shown = String(FlowSettingsEditor.quote(JoinTextTool.defaultSeparator).dropFirst().dropLast())
        return SettingHelp(
            key: "separator",
            summary: "The text put between the items.",
            howTheRowUsesIt: "The row joins every item of its input into one text, with the separator between each "
                + "two. Empty, it joins them with nothing: clearing this field keeps the setting, empty, and the "
                + "remove button next to the field takes it off the row. Without `separator`, any other text in the "
                + "settings is used as the separator.",
            format: "Any text, shown escaped in this field: `\\n` is a line break, `\\t` a tab and `\\\\` a "
                + "backslash.",
            defaultValue: .constant(text: "`\(shown)`, a line break, when the settings hold nothing at all.",
                                    symbol: "JoinTextTool.defaultSeparator"),
            examples: [", ", "\\n\\n", " | "],
            knownIssues: ["`separator=` written by hand, with no quotes and no value, joins with the text "
                            + "`separator=`.",
                          "A backslash followed by `n` or `t` can't be entered here: `\\\\n` becomes a backslash "
                            + "followed by a line break, and `\\\\t` a backslash followed by a tab."],
            readAt: [read(textFile, 419, "separator"),
                     ReadSite(file: textFile, line: 422, token: "unquoteWhole(settings)"),
                     ReadSite(file: textFile, line: 426, token: "texts.joined(separator: sep)"),
                     ReadSite(file: editorFile, line: 110, token: "(\"Join Text\", \"separator\")"),
                     ReadSite(file: settingsFile, line: 94, token: "of: \"\\\\n\"")])
    }

    static var diffFormat: SettingHelp {
        SettingHelp(
            key: "format",
            summary: "How the differences are written out.",
            howTheRowUsesIt: "The row compares the first text of its first input, the old one, with the first text of "
                + "its second, the new one; with one input, the new one is empty. `inline` lists the lines, marked `-` "
                + "when removed, `+` when added and with spaces when unchanged, plus `?` lines that point at changed "
                + "characters. `unified` is the compact patch form: the changed lines with a few lines around them, "
                + "and nothing at all when the texts match.",
            format: "`inline` or `unified`, in lower case; anything else acts as `inline`, without a message.",
            defaultValue: .constant(text: "`\(DiffTool.defaultFormat)`", symbol: "DiffTool.defaultFormat"),
            examples: ["unified", "inline"],
            knownIssues: [],
            readAt: [read(textFile, 544, "format"),
                     ReadSite(file: textFile, line: 542, token: "inputs.first?.items.first"),
                     ReadSite(file: textFile, line: 543, token: "inputs[1].items.first"),
                     ReadSite(file: textFile, line: 548, token: "fmt == \"unified\"")])
    }
}

// MARK: - Table rows

nonisolated private extension SettingHelpCatalog {
    static let tableFile = "FlowKit/Tools/TableTools.swift"

    static var readCSVDelimiter: SettingHelp {
        SettingHelp(
            key: "delimiter",
            summary: "The character that separates the columns in the file.",
            howTheRowUsesIt: "Only the first character of the value is used. The file's first row names the columns, "
                + "and a cell below it that reads as a number becomes a number.",
            format: "One character, such as `;` (usual in German exports) or `|`. This field can't hold a tab: for "
                + "one, write `delimiter=\"\\t\"` in Raw settings.",
            defaultValue: .constant(text: "A comma, `\(TableTool.defaultCSVDelimiter)`",
                                    symbol: "TableTool.defaultCSVDelimiter"),
            examples: [";", "|"],
            knownIssues: ["A file with Windows line endings (CRLF), as Excel on Windows writes them, isn't split into "
                            + "rows: the result is a table with no data rows.",
                          "A number with a decimal comma, such as `2,50`, stays text.",
                          "`delimiter=;` written by hand without quotes reads as no delimiter, because `;` ends the "
                            + "setting."],
            readAt: [read(tableFile, 156, "delimiter"),
                     ReadSite(file: tableFile, line: 133, token: "c == \"\\n\" || c == \"\\r\""),
                     ReadSite(file: tableFile, line: 162, token: "coerce($0)")])
    }

    static var readJSONAt: SettingHelp {
        SettingHelp(
            key: "at",
            summary: "Where in the JSON file the list of rows is.",
            howTheRowUsesIt: "The value is a path of names separated by `.`, followed from the top of the file; a "
                + "number picks an item of a list, counting from `0`. It must end at a list of objects: each object "
                + "becomes a row, and the names in them become the columns.",
            format: "A dotted path, such as `data.items` or `results.0.rows`.",
            defaultValue: .none("None: the whole file must be a list of objects."),
            examples: ["data.items", "ergebnis.rechnungen"],
            knownIssues: ["A name that itself holds a `.` can't be reached."],
            readAt: [read(tableFile, 211, "at"),
                     ReadSite(file: tableFile, line: 215, token: "at.split(separator: \".\")"),
                     ReadSite(file: tableFile, line: 216, token: "let i = Int(key)"),
                     ReadSite(file: tableFile, line: 228, token: "[[String: Any]]")])
    }

    static var queryTableFilter: SettingHelp {
        SettingHelp(
            key: "filter",
            summary: "Keeps only the rows that meet one condition.",
            howTheRowUsesIt: "The condition is a column name, an operator and a value. Two numbers are compared as "
                + "numbers; otherwise only `=` and `!=` work, comparing the text exactly. A missing value (a JSON "
                + "`null`) meets no condition. The filter runs before the other settings.",
            format: "`column op value`, where `op` is `=`, `!=`, `>`, `>=`, `<` or `<=`, as in `betrag>=100`. A "
                + "column that isn't in the table is refused.",
            defaultValue: .none("None: every row is kept."),
            examples: ["betrag>=100", "stadt = Köln"],
            knownIssues: ["A column name with a space or a hyphen can't be used: `Gesamt Betrag>5` looks for a column "
                            + "`Betrag`.",
                          "There is only one condition: in `betrag>1 and betrag<5`, all that follows the first `>` is "
                            + "the value, so no row matches.",
                          "`>`, `>=`, `<` and `<=` on text, as in `name>M`, match no row, without a message."],
            readAt: [read(tableFile, 251, "filter"),
                     ReadSite(file: tableFile, line: 88, token: "(>=|<=|!=|>|<|=)"),
                     ReadSite(file: tableFile, line: 99, token: "unknown column"),
                     ReadSite(file: tableFile, line: 101, token: "coerce("),
                     ReadSite(file: tableFile, line: 82, token: "return false")])
    }

    static var queryTableGroup: SettingHelp {
        SettingHelp(
            key: "group",
            summary: "Makes one row for each value of a column.",
            howTheRowUsesIt: "The result has a row for each value of the column, in the order first seen, with the "
                + "sums of the other columns that hold a number in every row; `columns` picks which of them. When "
                + "there is nothing to sum, the rows are counted, in a column `count`. With `group`, `sort` and "
                + "`direction` aren't read.",
            format: "One column name, exactly as in the table; an unknown one is refused.",
            defaultValue: .none("None: rows aren't grouped."),
            examples: ["stadt", "kunde"],
            knownIssues: ["The counts lose the value they belong to: each row of the result holds only its count, "
                            + "which lands under the grouped column."],
            readAt: [read(tableFile, 255, "group"),
                     ReadSite(file: tableFile, line: 271, token: "number($0[c]) != nil"),
                     ReadSite(file: tableFile, line: 293, token: "[groupCol, \"count\"]"),
                     ReadSite(file: tableFile, line: 294, token: "[counts[$0]!]")])
    }

    static var queryTableColumns: SettingHelp {
        SettingHelp(
            key: "columns",
            summary: "Which columns the result has.",
            howTheRowUsesIt: "Without `group`, the result has these columns, in this order, taken after sorting. With "
                + "`group`, they say which columns are summed, and the result starts with the grouped column.",
            format: "Column names separated by `,`, exactly as in the table; spaces around a name are ignored, and an "
                + "unknown name is refused.",
            defaultValue: .none("None: all columns."),
            examples: ["name,betrag", "kunde, stadt"],
            knownIssues: [],
            readAt: [read(tableFile, 260, "columns"),
                     read(tableFile, 308, "columns"),
                     ReadSite(file: tableFile, line: 265, token: "$0 != groupCol"),
                     ReadSite(file: tableFile, line: 315, token: "columns = selected")])
    }

    static var queryTableSort: SettingHelp {
        SettingHelp(
            key: "sort",
            summary: "The column of numbers the rows are ordered by.",
            howTheRowUsesIt: "The rows are ordered by the column's numbers, smallest first unless `direction` is "
                + "`desc`; a cell that isn't a number counts as larger than every number. With `group`, it isn't read.",
            format: "One column name, exactly as in the table; an unknown one is refused.",
            defaultValue: .none("None: rows keep their order."),
            examples: ["betrag", "anzahl"],
            knownIssues: ["Text isn't sorted: ordering by a column of names, or of dates such as `2026-11-30`, "
                            + "doesn't put them in order."],
            readAt: [read(tableFile, 297, "sort"),
                     ReadSite(file: tableFile, line: 303, token: "greatestFiniteMagnitude")])
    }

    static var queryTableDirection: SettingHelp {
        SettingHelp(
            key: "direction",
            summary: "Whether `sort` puts the largest number first.",
            howTheRowUsesIt: "Read only together with `sort`, and not at all with `group`: `desc` puts the largest "
                + "number first, and cells that aren't numbers before it.",
            format: "`desc`, in lower case; anything else orders from the smallest up, without a message.",
            defaultValue: .constant(text: "`\(TableTool.defaultQueryDirection)`, smallest first",
                                    symbol: "TableTool.defaultQueryDirection"),
            examples: ["desc", "asc"],
            knownIssues: [],
            readAt: [read(tableFile, 301, "direction"),
                     ReadSite(file: tableFile, line: 305, token: "reverse ? an > bn : an < bn")])
    }

    static var tableToTextFormat: SettingHelp {
        SettingHelp(
            key: "format",
            summary: "How the table is written as text.",
            howTheRowUsesIt: "`markdown` writes the column names, a line of `---`, then a line for each row, with `|` "
                + "between the cells. `csv` writes the column names and then each row on a line, with `,` between the "
                + "cells and Windows line endings.",
            format: "`markdown` or `csv`, in lower case; anything else acts as `markdown`, without a message.",
            defaultValue: .constant(text: "`\(TableTool.defaultTableToTextFormat)`",
                                    symbol: "TableTool.defaultTableToTextFormat"),
            examples: ["csv", "markdown"],
            knownIssues: ["`csv` puts no quotes around a cell, so a cell that holds a `,` or a line break splits into "
                            + "more cells or lines.",
                          "`markdown` doesn't escape a `|` inside a cell, so it breaks that row into more cells."],
            readAt: [read(tableFile, 447, "format"),
                     ReadSite(file: tableFile, line: 449, token: "fmt == \"csv\""),
                     ReadSite(file: tableFile, line: 455, token: "\"\\r\\n\""),
                     ReadSite(file: tableFile, line: 457, token: "\" | \"")])
    }

    static var mergeRecordKey: SettingHelp {
        SettingHelp(
            key: "key",
            summary: "The column that matches the rows of the two tables.",
            howTheRowUsesIt: "Each row of the first table takes in the row of the second that has the same value in "
                + "this column. In columns both tables have, the second table's value replaces the first's, a missing "
                + "one included. When the second table repeats a value, its last row counts. Its rows that match "
                + "nothing are added at the end. A number and the same digits stored as text don't match.",
            format: "One column name that both tables have, exactly as written.",
            defaultValue: .none("None: the row refuses to run without it."),
            examples: ["id", "Kundennummer"],
            knownIssues: [],
            readAt: [read(tableFile, 388, "key"),
                     ReadSite(file: tableFile, line: 391, token: "firstIndex(of: key)"),
                     ReadSite(file: tableFile, line: 415, token: "bByKey[k] = row"),
                     ReadSite(file: tableFile, line: 426, token: "record[c] = bRow[i]"),
                     ReadSite(file: tableFile, line: 430, token: "!matched.contains(k)")])
    }
}

// MARK: - Document and barcode rows

nonisolated private extension SettingHelpCatalog {
    static let pdfFile = "FlowKit/Tools/MakePDFTool.swift"
    static let barcodeFile = "FlowKit/Tools/BarcodeTools.swift"
    static let saveCopyFile = "FlowKit/Tools/SaveImageTools.swift"

    static var makePDFPage: SettingHelp {
        SettingHelp(
            key: "page",
            summary: "The paper size of the PDF.",
            howTheRowUsesIt: "`a4` makes A4 pages with 20 mm margins, `letter` US Letter pages with margins of 0.75 "
                + "inch.",
            format: "`a4` or `letter`, in any case; anything else is refused.",
            defaultValue: .constant(text: "`\(MakePdfSettings.defaultPage)`", symbol: "MakePdfSettings.defaultPage"),
            examples: ["letter", "a4"],
            knownIssues: [],
            readAt: [read(pdfFile, 39, "page"),
                     ReadSite(file: pdfFile, line: 40, token: "page.lowercased()"),
                     ReadSite(file: pdfFile, line: 167, token: "parsed.page == \"a4\""),
                     ReadSite(file: pdfFile, line: 168, token: "56.6929 : 54")])
    }

    static var makePDFTitle: SettingHelp {
        SettingHelp(
            key: "title",
            summary: "The document title stored in the PDF.",
            howTheRowUsesIt: "The title is saved in the file's information, where a PDF viewer can show it. It isn't "
                + "printed on a page.",
            format: "Any text, spaces included.",
            defaultValue: .none("None: no title is set."),
            examples: ["Rechnung November", "Quartalsbericht"],
            knownIssues: [],
            readAt: [read(pdfFile, 43, "title"),
                     ReadSite(file: pdfFile, line: 202, token: "kCGPDFContextTitle")])
    }

    static var saveFileTo: SettingHelp {
        SettingHelp(
            key: "to",
            summary: "Where in the flow's folder the file is saved.",
            howTheRowUsesIt: "The row copies the file it receives to this path, making any missing folders; a file "
                + "already there is first moved into a `.trash` folder beside it.",
            format: "A file name or a path inside the flow's folder, such as `out/report.pdf`. A path that starts with "
                + "`/` or `~`, or has a `..` part, is refused.",
            defaultValue: .none("None: the row refuses to run without it."),
            examples: ["out/report.pdf", "Rechnungen/rechnung.pdf"],
            knownIssues: ["The row's File name box doesn't write `to`: what you type there is added as a value this "
                            + "row refuses. Set `to` here, and remove that value in Raw settings.",
                          "A `to` that names an existing folder moves the whole folder into `.trash` and saves the "
                            + "file under that name."],
            readAt: [read(edgeFile, 27, "to"),
                     ReadSite(file: edgeFile, line: 33, token: "staticPathProblem(to)"),
                     ReadSite(file: edgeFile, line: 41, token: "raw.hasPrefix(\"~\")"),
                     ReadSite(file: saveCopyFile, line: 45, token: "workspace.resolve(rawPath"),
                     ReadSite(file: saveCopyFile, line: 57, token: "moveToTrash(dest)")])
    }

    static var readBarcodeType: SettingHelp {
        SettingHelp(
            key: "type",
            summary: "Which kind of code the row looks for.",
            howTheRowUsesIt: "The row gives the codes it finds in the image, one per line, from top to bottom and, "
                + "side by side, from left to right; when it finds none, it gives an empty text. A named type returns "
                + "only that kind. An EAN-13 code that starts with `0` counts as `upca` and loses the `0`, so `ean13` "
                + "doesn't return it.",
            format: "\(codeList(BarcodeSettings.readTypes)), in any case; anything else is refused.",
            defaultValue: .constant(
                text: "`\(BarcodeSettings.defaultReadType)`: a code of any kind the system can read.",
                symbol: "BarcodeSettings.defaultReadType"),
            examples: ["qr", "ean13"],
            knownIssues: [],
            readAt: [read(barcodeFile, 45, "type"),
                     ReadSite(file: barcodeFile, line: 46, token: ".lowercased()"),
                     ReadSite(file: barcodeFile, line: 123, token: "payload.hasPrefix(\"0\")"),
                     ReadSite(file: barcodeFile, line: 165, token: "normalised.type != kind"),
                     ReadSite(file: barcodeFile, line: 170, token: "joined(separator: \"\\n\")")])
    }

    static var makeBarcodeType: SettingHelp {
        SettingHelp(
            key: "type",
            summary: "Which kind of code the row draws.",
            howTheRowUsesIt: "`qr` draws a QR code. `code128` draws a bar code, and takes only ASCII characters, so "
                + "no `ä`, `ö`, `ü` or `ß` and no line break; either kind refuses a text too long for one code. EAN "
                + "and UPC codes can be read but not made.",
            format: "\(codeList(BarcodeSettings.makeTypes)), in any case; anything else is refused.",
            defaultValue: .constant(text: "`\(BarcodeSettings.defaultMakeType)`",
                                    symbol: "BarcodeSettings.defaultMakeType"),
            examples: ["code128", "qr"],
            knownIssues: [],
            readAt: [read(barcodeFile, 63, "type"),
                     ReadSite(file: barcodeFile, line: 64, token: ".lowercased()"),
                     ReadSite(file: barcodeFile, line: 65, token: "\"upce\""),
                     ReadSite(file: barcodeFile, line: 270, token: "scalar.value > 126"),
                     ReadSite(file: barcodeFile, line: 280, token: "symbols <= code128MaxSymbols")])
    }

    static var makeBarcodeScale: SettingHelp {
        SettingHelp(
            key: "scale",
            summary: "How many pixels wide the smallest square or bar is.",
            howTheRowUsesIt: "Each module, the smallest square of a QR code or the narrowest bar of a bar code, is "
                + "drawn this many pixels wide, so a larger number gives a larger image.",
            format: "A whole number from `\(BarcodeSettings.minScale)` to `\(BarcodeSettings.maxScale)`, digits only; "
                + "anything else is refused.",
            defaultValue: .constant(text: "\(BarcodeSettings.defaultScale) pixels",
                                    symbol: "BarcodeSettings.defaultScale"),
            examples: ["4", "16"],
            knownIssues: [],
            readAt: [read(barcodeFile, 71, "scale"),
                     ReadSite(file: barcodeFile, line: 73, token: "scale >= minScale, scale <= maxScale"),
                     ReadSite(file: barcodeFile, line: 242, token: "0..<scale")])
    }
}

// MARK: - Image and video rows

nonisolated private extension SettingHelpCatalog {
    static let imageFile = "FlowKit/Tools/ImageTools.swift"
    static let videoFile = "FlowKit/Tools/VideoTools.swift"
    static let visionFile = "FlowKit/Tools/VisionTools.swift"
    static let calcFile = "FlowKit/Tools/CalcTools.swift"

    /// A field value, then the bare-value fallback most of these rows share.
    static let orBare = "Without the key, a value written without one is used."

    /// What a `format` value gives: only JPEG or PNG comes out of `ImageTools.save`.
    static let imageFormats = "`jpeg` (or `jpg`) or `png`, in any case; any other value, such as `webp` or `tiff`, "
        + "gives a PNG, without a message."

    static var imageSaveSites: [ReadSite] {
        [ReadSite(file: imageFile, line: 41, token: "== \"jpeg\""),
         ReadSite(file: imageFile, line: 41, token: ".lowercased()")]
    }

    static var resizeMax: SettingHelp {
        SettingHelp(
            key: "max",
            summary: "The longest side of the resized picture, in pixels.",
            howTheRowUsesIt: "The picture is shrunk to fit a square of this size, keeping its shape. A picture that "
                + "already fits keeps its size: it is never enlarged. " + orBare,
            format: "A whole number of pixels greater than `0`. Anything else, such as `0`, `-3`, `50%` or `800px`, "
                + "leaves the size as it was, without a message.",
            defaultValue: .none("None: the size doesn't change."),
            examples: ["1024", "640"],
            knownIssues: [],
            readAt: [read(imageFile, 112, "max"),
                     ReadSite(file: imageFile, line: 115, token: "Int(maxRaw)"),
                     ReadSite(file: imageFile, line: 94, token: "CGFloat(maxDim) / h, 1)")])
    }

    static var resizeFormat: SettingHelp {
        SettingHelp(
            key: "format",
            summary: "The file type the resized picture is saved as.",
            howTheRowUsesIt: "The row saves its result as JPEG or PNG. It doesn't keep the input's file type.",
            format: imageFormats,
            defaultValue: .constant(text: "`\(ImageTools.defaultFormat)`, even when the input is a JPEG",
                                    symbol: "ImageTools.defaultFormat"),
            examples: ["jpeg", "png"],
            knownIssues: [],
            readAt: [read(imageFile, 120, "format")] + imageSaveSites)
    }

    static var cropBox: SettingHelp {
        SettingHelp(
            key: "box",
            summary: "The rectangle the row cuts out of the picture.",
            howTheRowUsesIt: "The four numbers are the left, top, right and bottom edges in pixels, counted from the "
                + "picture's top left corner. A part of the box outside the picture is cut off; a box wholly outside "
                + "it, or with no width or height, makes the row fail. Two edges given the wrong way round are "
                + "swapped. The result is a PNG. " + orBare,
            format: "Four whole numbers separated by commas, `left,top,right,bottom`.",
            defaultValue: .none("None: with no box, the row refuses to run."),
            examples: ["0,0,800,600", "100, 50, 700, 450"],
            knownIssues: ["Written by hand in Raw settings with spaces and no quotes, as in `box=0, 0, 800, 600`, the "
                            + "box is refused: put quotes around it."],
            readAt: [read(imageFile, 141, "box"),
                     ReadSite(file: imageFile, line: 142, token: "split(separator: \",\")"),
                     ReadSite(file: imageFile, line: 150, token: "cg.cropping(to:"),
                     ReadSite(file: imageFile, line: 152, token: "box is outside the image")])
    }

    static var convertFormat: SettingHelp {
        SettingHelp(
            key: "format",
            summary: "The file type the picture is converted to.",
            howTheRowUsesIt: "The row saves the picture again as JPEG or PNG. " + orBare,
            format: imageFormats,
            defaultValue: .none("None: with no format, the row refuses to run."),
            examples: ["jpeg", "png"],
            knownIssues: ["With no format, the message says `Convert is missing its file content`, which doesn't name "
                            + "the setting."],
            readAt: [read(imageFile, 174, "format"),
                     ReadSite(file: imageFile, line: 176, token: "missingInlineValue")] + imageSaveSites)
    }

    static var watermarkAsset: SettingHelp {
        SettingHelp(
            key: "asset",
            summary: "The picture stamped onto the input picture.",
            howTheRowUsesIt: "The file is drawn on top of the input at its own size, `10` pixels in from the edges in "
                + "a corner, and the result is a PNG. " + orBare,
            format: "A path inside the flow's folder, such as `logo.png`; a path outside it is refused.",
            defaultValue: .none("None: with no file, the row refuses to run."),
            examples: ["logo.png", "bilder/stempel.png"],
            knownIssues: [],
            readAt: [read(imageFile, 200, "asset"),
                     ReadSite(file: imageFile, line: 204, token: "workspace.resolve(markSetting"),
                     ReadSite(file: imageFile, line: 211, token: "margin: 10"),
                     ReadSite(file: imageFile, line: 219, token: "ctx.draw(mark")])
    }

    static var positionSites: [ReadSite] {
        [ReadSite(file: imageFile, line: 234, token: "case \"top-left\""),
         ReadSite(file: imageFile, line: 238, token: "default:")]
    }

    static let positionFormat = "`top-left`, `top-right`, `bottom-left`, `bottom-right` or `center`, in lower case; "
        + "anything else counts as `bottom-right`, without a message."

    static var watermarkPosition: SettingHelp {
        SettingHelp(
            key: "position",
            summary: "Where on the picture the stamp goes.",
            howTheRowUsesIt: "Top and bottom come out swapped: `top-left` puts the stamp at the bottom left, "
                + "`top-right` at the bottom right, and `bottom-left` and `bottom-right` put it at the top. `center` "
                + "is the middle. So the default puts the stamp at the top right.",
            format: positionFormat,
            defaultValue: .constant(text: "`\(WatermarkTool.defaultPosition)`",
                                    symbol: "WatermarkTool.defaultPosition"),
            examples: ["bottom-left", "center"],
            knownIssues: ["Top and bottom are swapped: for a stamp at the top, choose a `bottom-` position."],
            readAt: [read(imageFile, 205, "position")] + positionSites)
    }

    static let noOverlay = "The row draws no text: the picture comes out looking as it went in."

    static var overlayTextText: SettingHelp {
        SettingHelp(
            key: "text",
            summary: "The words meant to be written on the picture.",
            howTheRowUsesIt: noOverlay + " The result is saved as a PNG. The row still needs a text to run. " + orBare,
            format: "Any text.",
            defaultValue: .none("None: with no text, the row refuses to run."),
            examples: ["Entwurf", "Vertraulich"],
            knownIssues: [noOverlay,
                          "With no text, the message says `Overlay Text is missing its text content`, which doesn't "
                            + "name the setting.",
                          typedEscape],
            readAt: [read(imageFile, 256, "text"),
                     ReadSite(file: imageFile, line: 277, token: ".draw(at: xy"),
                     ReadSite(file: settingsFile, line: 94, token: "of: \"\\\\n\"")])
    }

    static var overlayTextPosition: SettingHelp {
        SettingHelp(
            key: "position",
            summary: "Where on the picture the words are meant to go.",
            howTheRowUsesIt: "It takes the same values as Watermark's `position`. Since the row draws no text, it "
                + "changes nothing you can see.",
            format: positionFormat,
            defaultValue: .constant(text: "`\(WatermarkTool.defaultPosition)`",
                                    symbol: "WatermarkTool.defaultPosition"),
            examples: ["bottom-left", "center"],
            knownIssues: [noOverlay],
            readAt: [read(imageFile, 260, "position"),
                     ReadSite(file: imageFile, line: 277, token: ".draw(at: xy")] + positionSites)
    }

    static let sheetOrder = "Rows fill from the bottom up: the first picture is at the bottom left of the sheet."
    static let sheetLabels = "The texts given as labels aren't drawn; the sheet only leaves an empty strip for them."

    static var contactSheetCols: SettingHelp {
        SettingHelp(
            key: "cols",
            summary: "How many pictures stand side by side on the sheet.",
            howTheRowUsesIt: "The sheet is always this many cells wide, even with fewer pictures. " + sheetOrder,
            format: "A whole number; `0` or less counts as `1`, and anything that isn't a whole number uses the "
                + "default. A value written without the key is ignored.",
            defaultValue: .constant(text: "\(ContactSheetTool.defaultCols) columns",
                                    symbol: "ContactSheetTool.defaultCols"),
            examples: ["3", "6"],
            knownIssues: [sheetOrder, sheetLabels],
            readAt: [read(imageFile, 305, "cols"),
                     ReadSite(file: imageFile, line: 328, token: "CGFloat(row) * cellH"),
                     ReadSite(file: imageFile, line: 334, token: "text.draw(at:")])
    }

    static var contactSheetSize: SettingHelp {
        SettingHelp(
            key: "size",
            summary: "The largest width and height of each picture on the sheet, in pixels.",
            howTheRowUsesIt: "Each picture is shrunk to fit a square of this size, keeping its shape; a smaller one "
                + "isn't enlarged. Every cell is as large as the widest and the tallest of the pictures after that.",
            format: "A whole number of pixels; `0` or less counts as `1`, and anything that isn't a whole number "
                + "uses the default.",
            defaultValue: .constant(text: "\(ContactSheetTool.defaultSize) pixels",
                                    symbol: "ContactSheetTool.defaultSize"),
            examples: ["128", "512"],
            knownIssues: [sheetLabels],
            readAt: [read(imageFile, 306, "size"),
                     ReadSite(file: imageFile, line: 309, token: "max: size"),
                     ReadSite(file: imageFile, line: 334, token: "text.draw(at:")])
    }

    static let timeFormat = "Seconds, such as `1.5`, or `minutes:seconds` or `hours:minutes:seconds`, such as `0:30` "
        + "or `00:01:15`."

    static let strayColon = "A stray extra colon is ignored, so `1::30` is read as `1:30`."

    static var extractFrameAt: SettingHelp {
        SettingHelp(
            key: "at",
            summary: "The moment in the video the picture is taken from.",
            howTheRowUsesIt: "The row gives the frame shown at that time. A time before the start gives the first "
                + "frame, and the video's exact end gives the last. Past the end, some videos make the row fail and "
                + "others give the last frame. " + orBare,
            format: timeFormat + " A value with a unit, such as `30s`, is refused.",
            defaultValue: .constant(text: "`\(ExtractFrameTool.defaultAt)`, the first frame",
                                    symbol: "ExtractFrameTool.defaultAt"),
            examples: ["1.5", "00:00:02"],
            knownIssues: [strayColon],
            readAt: [read(videoFile, 82, "at"),
                     ReadSite(file: videoFile, line: 83, token: "VideoTools.parseTime(at)"),
                     ReadSite(file: videoFile, line: 13, token: "split(separator: \":\")"),
                     ReadSite(file: videoFile, line: 94, token: "copyCGImage(at: time")])
    }

    static let ignoredTime = "A value that isn't a time, such as `10s`, is ignored without a message."

    static var trimIn: SettingHelp {
        SettingHelp(
            key: "in",
            summary: "The time at which the kept part of the video or audio starts.",
            howTheRowUsesIt: "The row keeps the clip from this time up to `out`, or to the end. A negative time keeps "
                + "it from the start; a time past the end gives an empty clip. The row needs `in`, `out` or both.",
            format: timeFormat,
            defaultValue: .none("None: the kept part starts at the beginning."),
            examples: ["5", "0:30"],
            knownIssues: [ignoredTime, strayColon],
            readAt: [read(videoFile, 150, "in"),
                     ReadSite(file: videoFile, line: 151, token: "start != nil || end != nil"),
                     ReadSite(file: videoFile, line: 167, token: "min(t, duration)"),
                     ReadSite(file: videoFile, line: 13, token: "split(separator: \":\")")])
    }

    static var trimOut: SettingHelp {
        SettingHelp(
            key: "out",
            summary: "The time at which the kept part of the video or audio ends.",
            howTheRowUsesIt: "The time is counted from the start of the file, not from `in`. A time past the end keeps "
                + "everything to the end. The row needs `in`, `out` or both.",
            format: timeFormat,
            defaultValue: .none("None: the kept part runs to the end."),
            examples: ["10", "1:30"],
            knownIssues: ["An `out` at or before `in`, or `0`, keeps the whole file, the part before `in` included.",
                          ignoredTime, strayColon],
            readAt: [read(videoFile, 150, "out"),
                     ReadSite(file: videoFile, line: 169, token: "VideoTools.parseTime(end)"),
                     ReadSite(file: videoFile, line: 170, token: "max(t - range.start.seconds, 0)"),
                     ReadSite(file: videoFile, line: 13, token: "split(separator: \":\")")])
    }

    static var detectEdgesMethod: SettingHelp {
        SettingHelp(
            key: "method",
            summary: "How the row finds the edges in the picture.",
            howTheRowUsesIt: "`canny` marks edges in white on black, using `low` and `high`. `sobel` shades each point "
                + "by how sharply the brightness changes there, and shows a change of about a quarter of the way from "
                + "black to white, or more, as white. It ignores `low` and `high`.",
            format: "`canny` or `sobel`, in lower case; anything else is refused.",
            defaultValue: .constant(text: "`\(DetectEdgesTool.defaultMethod)`",
                                    symbol: "DetectEdgesTool.defaultMethod"),
            examples: ["sobel", "canny"],
            knownIssues: ["A value written without the key, such as `sobel` alone, is ignored.", edgeBorder],
            readAt: [read(visionFile, 28, "method"),
                     ReadSite(file: visionFile, line: 45, token: "min(max($0, 0), 1)"),
                     ReadSite(file: visionFile, line: 92, token: "else { continue }"),
                     ReadSite(file: visionFile, line: 31, token: "method == \"sobel\""),
                     ReadSite(file: visionFile, line: 44, token: "method == \"sobel\"")])
    }

    static let edgeBorder = "The picture's own border is marked as an edge wherever the picture isn't dark there."
    static let edgeNumber = "A whole number. An edge's strength is about four times the difference in brightness "
        + "across it, where brightness runs from `0`, black, to `255`, white, so a sharp edge between black and white "
        + "scores about `1020`. Larger values keep fewer edges. A value that isn't a whole number, such as `1.5`, uses "
        + "the default without a message."

    static var detectEdgesLow: SettingHelp {
        SettingHelp(
            key: "low",
            summary: "The weaker threshold of the `canny` method.",
            howTheRowUsesIt: "A point whose edge strength reaches `low` is kept only when it connects to a point that "
                + "reaches `high`. `sobel` doesn't use it.",
            format: edgeNumber,
            defaultValue: .constant(text: "\(DetectEdgesTool.defaultLow)", symbol: "DetectEdgesTool.defaultLow"),
            examples: ["40", "120"],
            knownIssues: ["Nothing checks that `low` is below `high`."],
            readAt: [read(visionFile, 29, "low"),
                     ReadSite(file: visionFile, line: 48, token: "low / 255.0"),
                     ReadSite(file: visionFile, line: 49, token: "hysteresis(strong:")])
    }

    static var detectEdgesHigh: SettingHelp {
        SettingHelp(
            key: "high",
            summary: "The stronger threshold of the `canny` method.",
            howTheRowUsesIt: "A point whose edge strength reaches `high` is always kept, and the weaker points "
                + "connected to it with it. `sobel` doesn't use it.",
            format: edgeNumber,
            defaultValue: .constant(text: "\(DetectEdgesTool.defaultHigh)", symbol: "DetectEdgesTool.defaultHigh"),
            examples: ["150", "300"],
            knownIssues: ["Nothing checks that `low` is below `high`."],
            readAt: [read(visionFile, 30, "high"),
                     ReadSite(file: visionFile, line: 47, token: "high / 255.0"),
                     ReadSite(file: visionFile, line: 49, token: "hysteresis(strong:")])
    }

    static var rangeStep: SettingHelp {
        SettingHelp(
            key: "step",
            summary: "How far apart the numbers of the range are.",
            howTheRowUsesIt: "The row gives the whole numbers of its `a..b` range, counting up from the first by this "
                + "much; the last number appears only when a step lands on it.",
            format: "A whole number greater than `0`, digits only; `0`, a negative number or `+2` is refused.",
            defaultValue: .constant(text: "`\(RangeTool.defaultStep)`", symbol: "RangeTool.defaultStep"),
            examples: ["5", "10"],
            knownIssues: [],
            readAt: [read(calcFile, 329, "step"),
                     ReadSite(file: calcFile, line: 335, token: "step > 0"),
                     ReadSite(file: "FlowKit/FlowValidator.swift", line: 2154, token: "reInt.firstMatch(in: stepRaw)")])
    }

    static var chartKind: SettingHelp {
        SettingHelp(
            key: "kind",
            summary: "What the chart is drawn with: bars, a line or dots.",
            howTheRowUsesIt: "`line` joins the points in the table's order, `scatter` draws a dot for each row, and every "
                + "other value draws bars.",
            format: "`bar`, `line` or `scatter`, in lower case; anything else, `Line` included, draws bars, without a "
                + "message.",
            defaultValue: .constant(text: "`\(ChartTool.defaultKind)`", symbol: "ChartTool.defaultKind"),
            examples: ["scatter", "bar"],
            knownIssues: [],
            readAt: [read(calcFile, 423, "kind"),
                     ReadSite(file: calcFile, line: 525, token: "case \"line\""),
                     ReadSite(file: calcFile, line: 529, token: "ctx.addLines(between:"),
                     ReadSite(file: calcFile, line: 531, token: "case \"scatter\""),
                     ReadSite(file: calcFile, line: 537, token: "default:")])
    }

    static var chartX: SettingHelp {
        SettingHelp(
            key: "x",
            summary: "The column that names the rows of the chart.",
            howTheRowUsesIt: "Each row's value in this column is written under its bar or point, and the column's name "
                + "below the chart. There is one bar or point for each row, evenly spaced in the table's order; when "
                + "the names are too wide to fit side by side, only every second, third or later one is written.",
            format: "A column name, exactly as in the table; an unknown one is refused.",
            defaultValue: .none("The table's first column."),
            examples: ["monat", "stadt"],
            knownIssues: [],
            readAt: [read(calcFile, 424, "x"),
                     ReadSite(file: calcFile, line: 426, token: "columns.firstIndex(of: xCol)"),
                     ReadSite(file: calcFile, line: 511, token: "let every"),
                     ReadSite(file: calcFile, line: 514, token: "drawText(xs[i]"),
                     ReadSite(file: calcFile, line: 518, token: "drawText(xLabel")])
    }

    static var chartY: SettingHelp {
        SettingHelp(
            key: "y",
            summary: "The column with the numbers the chart shows.",
            howTheRowUsesIt: "Each row's number in this column sets how high its bar or point reaches; a cell that isn't "
                + "a number counts as `0`. The scale is written on the left, and the column's name above the chart.",
            format: "A column name, exactly as in the table; an unknown one is refused.",
            defaultValue: .none("The table's second column, or the first when it is the only one."),
            examples: ["umsatz", "betrag"],
            knownIssues: [],
            readAt: [read(calcFile, 425, "y"),
                     ReadSite(file: calcFile, line: 434, token: "Double(str) ?? 0"),
                     ReadSite(file: calcFile, line: 477, token: "func yPos"),
                     ReadSite(file: calcFile, line: 507, token: "drawText(String(format:"),
                     ReadSite(file: calcFile, line: 519, token: "drawText(yLabel")])
    }
}

// MARK: - File and folder rows

nonisolated private extension SettingHelpCatalog {
    static let readToolsFile = "FlowKit/Tools/ReadTools.swift"

    static let globRule = "a file name pattern, where `*` stands for any characters and `?` for one. It is "
        + "case-sensitive and is compared with the file name only"

    static var readImagesPattern: SettingHelp {
        SettingHelp(
            key: "pattern",
            summary: "Which files in the folder the row reads.",
            howTheRowUsesIt: "Without it, the row reads the files ending in `jpg`, `jpeg`, `png`, `gif`, `bmp`, `webp` "
                + "or `tiff`, in any case. With it, the row reads every file whose name matches, picture or not. Files "
                + "in subfolders and hidden files are left out, and the row fails when nothing is left.",
            format: "Such as `scan-*.jpg`: " + globRule + ".",
            defaultValue: .none("None: every file with one of those endings."),
            examples: ["*.png", "scan-*.jpg"],
            knownIssues: ["`heic` and `tif` files are read only when a pattern matches them."],
            readAt: [read(readToolsFile, 170, "pattern"),
                     ReadSite(file: readToolsFile, line: 171, token: "\"webp\""),
                     ReadSite(file: readToolsFile, line: 176, token: "if let pattern"),
                     ReadSite(file: readToolsFile, line: 177, token: "imageExts.contains")])
    }

    static var readFilesPattern: SettingHelp {
        SettingHelp(
            key: "pattern",
            summary: "Which files in the folder the row lists.",
            howTheRowUsesIt: "The row lists the files whose names match, sorted by name, and fails when none does. "
                + "Hidden files are left out. When `pattern` is absent, a value written without a key is used as the "
                + "pattern.",
            format: "Such as `*.md`: " + globRule + ", so `sub/*` matches nothing.",
            defaultValue: .constant(text: "`\(ReadFilesTool.defaultPattern)`, every file",
                                    symbol: "ReadFilesTool.defaultPattern"),
            examples: ["*.md", "rechnung-*.pdf"],
            knownIssues: ["A folder written without `path=`, as the File section writes it, is also taken as the "
                            + "pattern when there is no `pattern`, so nothing matches and the row fails. Set "
                            + "`pattern`, for example to `*`."],
            readAt: [read(readToolsFile, 215, "pattern"),
                     ReadSite(file: readToolsFile, line: 215, token: "firstBare()"),
                     ReadSite(file: readToolsFile, line: 232, token: "GlobMatch.matches")])
    }

    static var readFilesRecursive: SettingHelp {
        SettingHelp(
            key: "recursive",
            summary: "Whether files in subfolders are listed too.",
            howTheRowUsesIt: "With `true`, the row lists the files of all subfolders along with the folder's own, "
                + "leaving hidden files and folders out.",
            format: "`true`, in any case; any other value, such as `yes`, counts as `false`.",
            defaultValue: .constant(text: "`\(ReadFilesTool.defaultRecursive)`",
                                    symbol: "ReadFilesTool.defaultRecursive"),
            examples: ["true", "false"],
            knownIssues: [],
            readAt: [read(readToolsFile, 216, "recursive"),
                     ReadSite(file: readToolsFile, line: 217, token: "== \"true\""),
                     ReadSite(file: readToolsFile, line: 219, token: "if recursive")])
    }

    static let folderBox = "The Folder box above doesn't change `folder`: with `folder` set, what you type in the box "
        + "is added without a key and the row keeps using `folder`."

    static var saveImagesFolder: SettingHelp {
        SettingHelp(
            key: "folder",
            summary: "The folder the pictures are saved in.",
            howTheRowUsesIt: "The folder is inside the flow's folder and is created when missing. Without `folder`, a "
                + "value written without a key is used, which is what the Folder box above writes on a row with no "
                + "`folder` or `path=`.",
            format: "A folder path inside the flow's folder; one outside it, such as `../x` or a path starting with "
                + "`/`, is refused.",
            defaultValue: .constant(text: "`\(SaveImagesTool.defaultFolder)`, the flow's folder itself",
                                    symbol: "SaveImagesTool.defaultFolder"),
            examples: ["ausgabe", "bilder/fertig"],
            knownIssues: [folderBox,
                          "This row ignores `path=`. When the settings hold `path=`, the Folder box changes it, and "
                            + "the row still doesn't read it."],
            readAt: [read(saveCopyFile, 112, "folder"),
                     ReadSite(file: saveCopyFile, line: 114, token: "workspace.resolve(folderRaw"),
                     ReadSite(file: "Views/Flows/FlowRowInspectorView.swift", line: 638, token: "model.setPath"),
                     ReadSite(file: editorFile, line: 187, token: "static func replacePath")])
    }

    static var saveImagesNaming: SettingHelp {
        SettingHelp(
            key: "naming",
            summary: "The file name each saved picture gets.",
            howTheRowUsesIt: "In the name, `{n}` becomes the picture's number, starting at `1`, `{ext}` its file type "
                + "when saved, with the dot, such as `.png` (a Convert to JPEG changes it to `.jpg`), and `{name}` the "
                + "name of the photo it comes from, without the type, also after Resize, Watermark or another picture "
                + "tool. A "
                + "file already saved under that name is first moved to a `.trash` folder beside it. Before it saves "
                + "anything, the row checks every name: if one is empty, `.` or `..`, or holds a `/`, the row refuses "
                + "it, names it, and writes nothing.",
            format: "A plain file name with those placeholders, written in lower case, with no `/`.",
            defaultValue: .constant(text: "`\(SaveImagesTool.defaultNaming)`",
                                    symbol: "SaveImagesTool.defaultNaming"),
            examples: ["foto_{n}{ext}", "Bild-{n}{ext}"],
            knownIssues: ["Without `{n}` or `{name}`, every picture gets the same name and only the last one stays in "
                            + "the folder; the others end up in `.trash`.",
                          typedEscape,
                          "If two photos have exactly the same content but different file names, and a step such as "
                            + "Resize or Watermark runs on them before Save Images, both come out with the first "
                            + "one's name. Without `{n}` in the name, only one stays in the folder and the other "
                            + "goes to `.trash`."],
            readAt: [read(saveCopyFile, 113, "naming"),
                     ReadSite(file: saveCopyFile, line: 120, token: "isPlainFileName(name)"),
                     ReadSite(file: saveCopyFile, line: 169, token: "\"{n}\""),
                     ReadSite(file: saveCopyFile, line: 138, token: "appendingPathComponent(name)"),
                     ReadSite(file: saveCopyFile, line: 142, token: "moveToTrash(dest)"),
                     ReadSite(file: settingsFile, line: 94, token: "of: \"\\\\n\"")])
    }
}

// MARK: - Index and store rows

nonisolated private extension SettingHelpCatalog {
    static let indexFile = "FlowKit/Tools/IndexStoreTools.swift"
    static let storeFile = "FlowKit/Tools/StoreTools.swift"

    static var storeIndexName: SettingHelp {
        SettingHelp(
            key: "name",
            summary: "The folder the search index is saved in.",
            howTheRowUsesIt: "The row writes the index into this folder inside the flow's folder. An older index, an "
                + "empty folder or a file already there is first moved to a `.trash` folder beside it. The row refuses "
                + "a name that means the flow's own folder, such as `.`, or a folder that isn't an index, meaning one "
                + "with no `manifest.json` that holds more than hidden files; it then changes nothing. " + orBare,
            format: "A path inside the flow's folder, such as `wissen.index`.",
            defaultValue: .none("None: with no name, the row refuses to run."),
            examples: ["wissen.index", "archiv/dokumente.index"],
            knownIssues: [],
            readAt: [read(indexFile, 226, "name"),
                     ReadSite(file: indexFile, line: 229, token: "workspace.resolve(name"),
                     ReadSite(file: indexFile, line: 231, token: "refuseToReplace(dir"),
                     ReadSite(file: indexFile, line: 234, token: "moveToTrash(dir)")])
    }

    static let manifestQuote = "A value with a `\"` in it makes the file `manifest.json` unreadable, and with it the "
        + "index."

    static var storeIndexEmbedder: SettingHelp {
        SettingHelp(
            key: "embedder",
            summary: "A label naming the model that made the vectors.",
            howTheRowUsesIt: "It is written into the index's `manifest.json`. `Retrieve` compares the vectors' length, "
                + "not this label. Without `embedder`, the label comes from a file `embedder.json` beside the vectors, "
                + "when there is one.",
            format: "Any model name, as text.",
            defaultValue: .constant(
                text: "`\(StoreIndexTool.fallbackEmbedder)`, unless a file `embedder.json` beside the vectors names "
                    + "one",
                symbol: "StoreIndexTool.fallbackEmbedder"),
            examples: ["BGE-M3", "Qwen3 Embedding"],
            knownIssues: [manifestQuote],
            readAt: [read(indexFile, 241, "embedder"),
                     ReadSite(file: indexFile, line: 102, token: "\\(embedder)"),
                     ReadSite(file: indexFile, line: 310, token: "query.count == manifest.dims")])
    }

    static var storeIndexNormalization: SettingHelp {
        SettingHelp(
            key: "normalization",
            summary: "A label saying how the vectors were normalised.",
            howTheRowUsesIt: "It is written into the index's `manifest.json` as you give it. The row doesn't change "
                + "the vectors, and `Retrieve` ranks by cosine similarity whatever the label says.",
            format: "A short word, such as `none` or `l2`.",
            defaultValue: .constant(text: "`\(StoreIndexTool.defaultNormalization)`",
                                    symbol: "StoreIndexTool.defaultNormalization"),
            examples: ["l2", "none"],
            knownIssues: [manifestQuote],
            readAt: [read(indexFile, 242, "normalization"),
                     ReadSite(file: indexFile, line: 104, token: "\\(normalization)"),
                     ReadSite(file: indexFile, line: 339, token: "cosineScores(vectors:")])
    }

    static var retrieveTopK: SettingHelp {
        SettingHelp(
            key: "top_k",
            summary: "How many passages the row gives back at most.",
            howTheRowUsesIt: "The passages of the index are ranked by how close their vectors are to the query's, and "
                + "the closest come first.",
            format: "A whole number; `0` or less still gives one passage, and anything that isn't a whole number is "
                + "refused.",
            defaultValue: .constant(text: "\(RetrieveTool.defaultTopK) passages", symbol: "RetrieveTool.defaultTopK"),
            examples: ["3", "10"],
            knownIssues: [],
            readAt: [read(indexFile, 321, "top_k"),
                     ReadSite(file: indexFile, line: 349, token: "results.count >= topK")])
    }

    static var retrieveMinScore: SettingHelp {
        SettingHelp(
            key: "min_score",
            summary: "The lowest similarity a passage may have.",
            howTheRowUsesIt: "A passage whose cosine similarity to the query is below this is left out, so the row "
                + "can give fewer than `top_k` passages, or none.",
            format: "A number; similarities run from `-1` to `1`. Anything that isn't a number is refused.",
            defaultValue: .none("None: no passage is left out for its score."),
            examples: ["0.35", "0.5"],
            knownIssues: [],
            readAt: [read(indexFile, 330, "min_score"),
                     ReadSite(file: indexFile, line: 347, token: "< minScore")])
    }

    static var keywordSearchTopK: SettingHelp {
        SettingHelp(
            key: "top_k",
            summary: "How many passages the row gives back at most.",
            howTheRowUsesIt: "The passages of the index are ranked by how well their words match the query's. A "
                + "passage that shares no word with the query is never given.",
            format: "A whole number, `0` or more; `0` gives nothing, and anything that isn't a whole number, or is "
                + "negative, is refused.",
            defaultValue: .constant(text: "\(KeywordSearchTool.defaultTopK) passages",
                                    symbol: "KeywordSearchTool.defaultTopK"),
            examples: ["3", "10"],
            knownIssues: [],
            readAt: [read(indexFile, 390, "top_k"),
                     ReadSite(file: indexFile, line: 395, token: "guard v >= 0"),
                     ReadSite(file: indexFile, line: 409, token: "order.prefix(topK)")])
    }

    static let storeKinds = "A name ending in `.json` is read as a JSON file, any other as a SQLite database."

    static let notADatabase = "A file that is not a SQLite database and doesn't end in `.json` fails the row with "
        + "\"couldn't prepare SQL\"; the file is left as it was."

    static func storePath(_ task: String) -> SettingHelp {
        let writes = task == "Store Write"
        return SettingHelp(
            key: "path",
            summary: writes ? "The store file the row writes into." : "The store file the row reads.",
            howTheRowUsesIt: writes
                ? "The row's input is the table to write, so the file always comes from `path`, or else from a value "
                    + "written without a key. The file must exist; before writing, the row keeps a copy of it in the "
                    + "flow's `.trash` folder. " + storeKinds
                : "A file given by the row above, or by the row picked as input, is used instead, and `path` isn't "
                    + "read. Otherwise the row takes `path`, or else a value written without a key. " + storeKinds,
            format: "A path inside the flow's folder, such as `lager.db` or `lager.json`.",
            defaultValue: .none("None: with no file from either place, the row refuses to run."),
            examples: ["lager.db", "daten/bestand.json"],
            knownIssues: writes ? [notADatabase] : [],
            readAt: [read(storeFile, 29, "path"),
                     ReadSite(file: storeFile, line: 25, token: "first.kind == .file"),
                     ReadSite(file: storeFile, line: 47, token: "== \"json\"")]
                + (writes ? [ReadSite(file: storeFile, line: 207, token: "snapshotToTrash(path: path"),
                             ReadSite(file: storeFile, line: 234, token: "try prepare(db")] : []))
    }

    static func storeTable(_ task: String) -> SettingHelp {
        let writes = task == "Store Write"
        return SettingHelp(
            key: "table",
            summary: writes ? "The table the rows are written into." : "The table the row reads.",
            howTheRowUsesIt: writes
                ? "The table must already be in the store; the row doesn't create one."
                : "The row gives the rows of this table of the store.",
            format: "A table name made of the letters `a` to `z`, digits and `_`, not starting with a digit; "
                + "another, such as `wären`, is refused.",
            defaultValue: .none("None: with no table, the row refuses to run."),
            examples: ["bestand", "kunden"],
            knownIssues: writes
                ? ["In a SQLite file, a table named like an SQL word, such as `order`, can't be written: the row fails "
                    + "with \"couldn't prepare SQL\" and the file keeps its rows."]
                : ["In a SQLite file, a table named like an SQL word, such as `order`, can't be read."],
            readAt: [read(storeFile, 37, "table"),
                     ReadSite(file: storeFile, line: 38, token: "identifierRegex.fullMatch(table)"),
                     writes ? ReadSite(file: storeFile, line: 248, token: "prepareInTransaction(db, sql)")
                            : ReadSite(file: storeFile, line: 75, token: "SELECT * FROM")])
    }

    static var storeQueryFilter: SettingHelp {
        let queryTable = queryTableFilter
        return SettingHelp(
            key: "filter",
            summary: "Keeps only the rows that meet one condition.",
            howTheRowUsesIt: "The condition is a column name, an operator and a value, applied after the table is read. "
                + "Two numbers are compared as numbers; otherwise only `=` and `!=` work, comparing the text exactly. "
                + "An SQL `NULL`, or a key that a JSON record doesn't have, meets no condition.",
            format: "`column op value`, where `op` is `=`, `!=`, `>`, `>=`, `<` or `<=`, as in `bestand<10`. A column "
                + "that isn't in the table is refused.",
            defaultValue: .none("None: every row of the table is given."),
            examples: ["bestand<10", "stadt = Köln"],
            knownIssues: queryTable.knownIssues
                + ["In a JSON file, a `null` counts as the text `<null>`, so a `!=` condition keeps its row.",
                   typedEscape],
            readAt: [read(storeFile, 154, "filter"),
                     ReadSite(file: storeFile, line: 155, token: "TableTool.filterRows"),
                     ReadSite(file: storeFile, line: 122, token: "row[$0]"),
                     ReadSite(file: tableFile, line: 81, token: "\"\\(cell)\" != "),
                     ReadSite(file: tableFile, line: 88, token: "(>=|<=|!=|>|<|=)"),
                     ReadSite(file: tableFile, line: 101, token: "coerce("),
                     ReadSite(file: tableFile, line: 82, token: "return false"),
                     ReadSite(file: settingsFile, line: 94, token: "of: \"\\\\n\"")])
    }

    static var storeWriteMode: SettingHelp {
        SettingHelp(
            key: "mode",
            summary: "How the input rows are written into the table.",
            howTheRowUsesIt: "`insert` adds every input row. `upsert` changes the stored row whose `key` column "
                + "matches, keeping its other columns, and adds the row when none matches. `replace` swaps the whole "
                + "matching row for the new one: in a JSON file the matching record is removed and the new one is "
                + "added at the end of the table, in a SQLite file the row is deleted and the new one inserted. "
                + "When the store can't take a write, such as an input column the table doesn't have, the row fails "
                + "with \"couldn't prepare SQL\" and the file keeps the rows it had.",
            format: "\(codeList(StoreTool.writeModes)), in lower case; anything else is refused.",
            defaultValue: .constant(text: "`\(StoreTool.defaultWriteMode)`", symbol: "StoreTool.defaultWriteMode"),
            examples: ["insert", "upsert"],
            knownIssues: [],
            readAt: [read(storeFile, 195, "mode"),
                     ReadSite(file: storeFile, line: 196, token: "writeModes.contains(mode)"),
                     ReadSite(file: storeFile, line: 264, token: "deleteRow(db"),
                     ReadSite(file: storeFile, line: 369, token: "existing.remove(at: position)"),
                     ReadSite(file: storeFile, line: 371, token: "matchPos = nil"),
                     ReadSite(file: storeFile, line: 248, token: "prepareInTransaction(db, sql)")])
    }

    static var storeWriteKey: SettingHelp {
        SettingHelp(
            key: "key",
            summary: "The column that tells which stored row an input row belongs to.",
            howTheRowUsesIt: "`upsert` and `replace` look for the stored row whose value in this column equals the "
                + "input row's. `insert` doesn't use it, but still refuses a column that isn't in the input table. "
                + "In a SQLite file, an `upsert` whose input table holds only the key column fails the row with "
                + "\"couldn't prepare SQL\" when a row matches, and the file keeps the rows it had.",
            format: "One column name, exactly as in the input table.",
            defaultValue: .none("None: `upsert` and `replace` refuse to run without it."),
            examples: ["id", "artikelnummer"],
            knownIssues: [],
            readAt: [read(storeFile, 199, "key"),
                     ReadSite(file: storeFile, line: 200, token: "mode != \"insert\""),
                     ReadSite(file: storeFile, line: 203, token: "columns.contains(key)"),
                     ReadSite(file: storeFile, line: 267, token: "prepareInTransaction(db, \"UPDATE")])
    }
}

// MARK: - Human rows, Improvise and triggers

nonisolated private extension SettingHelpCatalog {
    static let interpreterFile = "FlowKit/FlowInterpreter.swift"
    static let validatorFile = "FlowKit/FlowValidator.swift"
    static let fencedFile = "../MLXUIDirect/FencedRunner.swift"
    static let armFile = "Views/Flows/FlowArmSession.swift"

    static var humanWait: SettingHelp {
        SettingHelp(
            key: "wait",
            summary: "Lets the run wait for you without a time limit.",
            howTheRowUsesIt: "With `forever`, the run pauses at this row until you answer. When the row also has "
                + "`timeout`, the time limit still applies.",
            format: "Only `forever`, in lower case. With any other value the check refuses the row (E501) unless "
                + "`timeout` and `default` are both set.",
            defaultValue: .none("None: the row then needs both `timeout` and `default`."),
            examples: ["forever"],
            knownIssues: ["Quotes written around it in Raw settings, as in `wait=\"forever\"`, make the check refuse "
                            + "it."],
            readAt: [read(validatorFile, 1803, "wait"),
                     ReadSite(file: interpreterFile, line: 1176, token: "forever"),
                     ReadSite(file: interpreterFile, line: 615, token: "waitsForever(execRow)"),
                     read(interpreterFile, 1190, "timeout")])
    }

    static func humanTimeout(_ task: String) -> SettingHelp {
        let askHuman = task == "Ask Human"
        return SettingHelp(
            key: "timeout",
            summary: "How long the paused run waits for your answer.",
            howTheRowUsesIt: "The app shows a countdown with the question. When it reaches zero unanswered, "
                + (askHuman ? "the run takes the `default` tag" : "the row passes its input on unchanged")
                + " and flags the row as unreviewed. The check also needs `default` beside it (E501).",
            format: "A number with a unit: `500ms`, `30s`, `10m`, `2h`, or several together, such as `1h30m`.",
            defaultValue: .none("None: the row then needs `wait=forever`."),
            examples: ["30m", "2h"],
            knownIssues: ["A number without a unit, such as `30`, or a unit such as `d`, passes the check, but the "
                            + "time never runs out."],
            readAt: [read(interpreterFile, 1190, "timeout"),
                     ReadSite(file: "Views/Flows/FlowRunSession.swift", line: 296, token: "parseDuration(raw)"),
                     ReadSite(file: editorFile, line: 27, token: "(ms|s|m|h)"),
                     ReadSite(file: "Views/Flows/FlowHumanPromptView.swift", line: 151, token: "Date() < deadline"),
                     ReadSite(file: interpreterFile, line: 623, token: "\"F002\""),
                     read(validatorFile, 1804, "timeout")])
    }

    static var askHumanDefault: SettingHelp {
        SettingHelp(
            key: "default",
            summary: "The tag the run takes when nobody answers in time.",
            howTheRowUsesIt: "It is used only when `timeout` runs out. It must be one of the row's tags, or the check "
                + "refuses the row (E502).",
            format: "One of the row's tags, exactly, capital letters included.",
            defaultValue: .none("None: a row with `timeout` needs it."),
            examples: ["approve", "reject"],
            knownIssues: ["The check refuses a value with quotes around it, such as `default=\"approve\"`. The field "
                            + "adds quotes to a value with a space or `;` in it, so a tag like that can't be chosen "
                            + "here.",
                          typedEscape],
            readAt: [read(interpreterFile, 1231, "default"),
                     read(validatorFile, 1804, "default"),
                     ReadSite(file: validatorFile, line: 1812, token: "tags.contains(dflt)"),
                     ReadSite(file: editorFile, line: 223, token: "needsQuoting"),
                     ReadSite(file: settingsFile, line: 94, token: "of: \"\\\\n\"")])
    }

    static var humanInputDefault: SettingHelp {
        SettingHelp(
            key: "default",
            summary: "A value the check asks for beside `timeout`.",
            howTheRowUsesIt: "The check needs it when the row has `timeout` (E501), but its value isn't used: when "
                + "the time runs out, the row passes its input on unchanged, whatever it says.",
            format: "Any text; `unchanged` says what will happen.",
            defaultValue: .none("None: a row with `timeout` needs it."),
            examples: ["unchanged", "unverändert"],
            knownIssues: ["Whatever you type, the input is passed on unchanged.", typedEscape],
            readAt: [read(validatorFile, 1804, "default"),
                     ReadSite(file: interpreterFile, line: 1236, token: "answer.isTimeoutDefault"),
                     ReadSite(file: settingsFile, line: 94, token: "of: \"\\\\n\"")])
    }

    static let proOnly = "Only AI Browser Pro runs this row."

    static var improviseMaxActions: SettingHelp {
        SettingHelp(
            key: "max_actions",
            summary: "The number of steps the row is meant to take at most.",
            howTheRowUsesIt: proOnly + " The check and the row ask for it, but nothing counts steps: the row runs "
                + "its instruction as one shell command, whatever the number.",
            format: "A whole number other than `0`.",
            defaultValue: .none("None: the check and the row refuse to go on without it (E110)."),
            examples: ["5", "20"],
            knownIssues: ["No number of steps is enforced.",
                          "A value that isn't a number, such as `viele`, is accepted."],
            readAt: [read(fencedFile, 239, "max_actions"),
                     ReadSite(file: validatorFile, line: 694, token: "max_actions"),
                     ReadSite(file: fencedFile, line: 255, token: "\"/bin/zsh\"")])
    }

    static var improviseTimeout: SettingHelp {
        SettingHelp(
            key: "timeout",
            summary: "How long the command may run.",
            howTheRowUsesIt: proOnly + " The command is stopped, and the row fails, when it runs longer than this.",
            format: "A number with a unit, such as `90s`, `10m` or `1h30m`.",
            defaultValue: .none("None: the check and the row refuse to go on without it (E110)."),
            examples: ["90s", "10m"],
            knownIssues: ["A value without a unit, such as `60`, or one that can't be read, sets no time limit at all."],
            readAt: [read(fencedFile, 252, "timeout"),
                     ReadSite(file: fencedFile, line: 252, token: "parseDuration"),
                     ReadSite(file: editorFile, line: 27, token: "(ms|s|m|h)"),
                     ReadSite(file: validatorFile, line: 694, token: "timeout")])
    }

    static var improviseWorkdir: SettingHelp {
        SettingHelp(
            key: "workdir",
            summary: "The folder the command works in.",
            howTheRowUsesIt: proOnly + " The command runs in this folder, which is inside the flow's folder and is "
                + "created when missing, and it can change files only there. It has no network access and can't read "
                + "your other files in `/Users` or on other disks. A copy of the folder is kept beside it before the "
                + "command runs. The row fails if the folder holds more than 2 GB afterwards.",
            format: "A folder path inside the flow's folder; one outside it is refused.",
            defaultValue: .none("None: the check and the row refuse to go on without it (E111)."),
            examples: ["arbeit", "werkstatt/skripte"],
            knownIssues: [],
            readAt: [read(fencedFile, 247, "workdir"),
                     ReadSite(file: fencedFile, line: 250, token: "workspace.resolve(workdirRaw"),
                     ReadSite(file: fencedFile, line: 32, token: "/Users"),
                     ReadSite(file: fencedFile, line: 43, token: "(deny network*)"),
                     ReadSite(file: fencedFile, line: 254, token: "snapshot(workdir"),
                     ReadSite(file: fencedFile, line: 258, token: "checkWorkdirBound"),
                     ReadSite(file: validatorFile, line: 702, token: "workdir")])
    }

    static var onFilePath: SettingHelp {
        SettingHelp(
            key: "path",
            summary: "The folder the trigger watches.",
            howTheRowUsesIt: "While the flow is armed, a change in this folder starts a run with the newest file that "
                + "matches. The folder is inside the flow's folder and is created when missing. Without `path`, a "
                + "value written without a key is used.",
            format: "A folder path inside the flow's folder, such as `eingang`.",
            defaultValue: .none("None: with no folder, nothing is watched."),
            examples: ["eingang", "belege/neu"],
            knownIssues: ["A folder outside the flow's folder, such as `../x`, isn't watched, without a message."],
            readAt: [read(settingsFile, 103, "path"),
                     ReadSite(file: armFile, line: 230, token: "guard let rawPath = settings"),
                     ReadSite(file: armFile, line: 234, token: "createDirectory(at: folder"),
                     ReadSite(file: armFile, line: 280, token: "matching.sorted")])
    }

    static let everyChange = "Any change in the folder, a file that doesn't match included, starts a run again with "
        + "the newest match."

    static var onFilePattern: SettingHelp {
        SettingHelp(
            key: "pattern",
            summary: "Which files in the watched folder start a run.",
            howTheRowUsesIt: "After a change in the folder, the trigger takes the newest file whose name matches, and "
                + "does nothing when none matches.",
            format: "A file name pattern such as `*.pdf`, where `*` stands for any characters and `?` for one; it is "
                + "case-sensitive.",
            defaultValue: .constant(text: "`\(FlowArmSession.defaultFilePattern)`, any file",
                                    symbol: "FlowArmSession.defaultFilePattern"),
            examples: ["*.pdf", "scan-*.jpg"],
            knownIssues: [everyChange],
            readAt: [read(armFile, 241, "pattern"),
                     ReadSite(file: armFile, line: 278, token: "defaultFilePattern"),
                     ReadSite(file: armFile, line: 359, token: "func glob")])
    }

    static var onFileSettle: SettingHelp {
        SettingHelp(
            key: "settle",
            summary: "How long the trigger waits after a change before it starts the run.",
            howTheRowUsesIt: "Each change in the folder waits this long and then starts its own run; a new change "
                + "doesn't restart the wait.",
            format: "Seconds, written `30` or `30s`, or minutes, such as `5m`.",
            defaultValue: .constant(
                text: "\(Int(FlowArmSession.defaultSettleSeconds)) seconds: the run starts at once",
                symbol: "FlowArmSession.defaultSettleSeconds"),
            examples: ["10s", "5m"],
            knownIssues: ["Hours (`1h`), `ms` and anything else that can't be read mean no wait, without a message.",
                          "Several changes in a row start several runs, which can all take the same file."],
            readAt: [read(armFile, 242, "settle"),
                     ReadSite(file: armFile, line: 266, token: "asyncAfter"),
                     ReadSite(file: armFile, line: 354, token: "hasSuffix(\"m\")")])
    }

    static var onScheduleAt: SettingHelp {
        SettingHelp(
            key: "at",
            summary: "The time of day at which the armed flow runs.",
            howTheRowUsesIt: "While the flow is armed, it runs every day at this time, in the Mac's local time.",
            format: "`HH:MM` on a 24-hour clock, such as `06:30`.",
            defaultValue: .none("None: without `at`, arming does nothing."),
            examples: ["06:30", "18:00"],
            knownIssues: ["A time written another way is misread without a message: `6.30` means midnight, and "
                            + "`06:30pm` means 06:00.",
                          "The run repeats every 24 hours, so after the clocks change it comes an hour off until the "
                            + "flow is armed again."],
            readAt: [read(armFile, 291, "at"),
                     ReadSite(file: armFile, line: 296, token: "interval: 86400"),
                     ReadSite(file: armFile, line: 335, token: "split(separator: \":\")"),
                     ReadSite(file: armFile, line: 336, token: "parts.first ?? 0")])
    }

    static let neverFires = "Arming `On Flow` has no effect: the app never tells it that another flow has finished."

    static func triggerMaxRuns(_ task: String) -> SettingHelp {
        let onFlow = task == "On Flow"
        return SettingHelp(
            key: "max_runs",
            summary: "A limit on runs that the check asks for; nothing enforces it.",
            howTheRowUsesIt: "A flow that starts with a trigger and has rows that cost something, such as network "
                + "rows or large models, must give a limit, or the check refuses it (E605). Any `max_runs` answers "
                + "the check. Nothing counts or limits the runs." + (onFlow ? " " + neverFires : ""),
            format: "Written like `10/hour` or `4/day`; the text itself isn't read.",
            defaultValue: .none("None: with such rows, the check refuses the flow (E605)."),
            examples: ["10/hour", "4/day"],
            knownIssues: ["The limit isn't enforced."] + (onFlow ? [neverFires] : []),
            readAt: [ReadSite(file: validatorFile, line: 1869, token: "max_runs"),
                     ReadSite(file: validatorFile, line: 1874, token: "reMaxRuns.firstMatch")]
                + (onFlow ? [ReadSite(file: armFile, line: 199, token: "func notifyFlowCompleted")] : []))
    }
}

// MARK: - Keys a bundled flow writes that the row's menu doesn't offer

nonisolated private extension SettingHelpCatalog {
    static var onFlowStatus: UnofferedSettingHelp {
        UnofferedSettingHelp(
            text: "Nothing reads `status`: `On Flow` takes only the other flow's name. " + neverFires,
            readAt: [ReadSite(file: armFile, line: 174, token: "flowName = s.firstBare()"),
                     ReadSite(file: armFile, line: 199, token: "func notifyFlowCompleted")])
    }

    static var onScheduleEvery: UnofferedSettingHelp {
        UnofferedSettingHelp(
            text: "`every` changes only the sentence the app shows for the trigger. The armed flow runs once a day at "
                + "`at`, whatever `every` says.",
            readAt: [read(armFile, 324, "every"),
                     ReadSite(file: armFile, line: 296, token: "interval: 86400")])
    }

    static var ragQueryTopK: UnofferedSettingHelp {
        UnofferedSettingHelp(
            text: "This row calls the flow `RagQuery`, and `top_k` fills that flow's parameter of the same name. "
                + "What it changes is up to the rows of that flow; without it, the flow's own default applies.",
            readAt: [ReadSite(file: interpreterFile, line: 1346, token: "func bindCompositeParams")])
    }

    static var readPDFLayout: UnofferedSettingHelp {
        UnofferedSettingHelp(
            text: "Nothing reads `layout`: the row reads the PDF the same way without it.",
            readAt: [ReadSite(file: readToolsFile, line: 261, token: "row: \"Read PDF\"")])
    }

    static var runSuiteModel: UnofferedSettingHelp {
        UnofferedSettingHelp(
            text: "This row calls the block `RunSuite`, and `model` fills the block's parameter of the same name. It "
                + "changes a model only where a row inside the block uses `{model}`.",
            readAt: [ReadSite(file: interpreterFile, line: 1346, token: "func bindCompositeParams")])
    }

    static var setFieldStatus: UnofferedSettingHelp {
        UnofferedSettingHelp(
            text: "`Set Field` writes each setting into the table as a column: `status` sets the column `status` to "
                + "this value on every row, and adds the column when the table lacks it.",
            readAt: [ReadSite(file: tableFile, line: 332, token: "orderedPairs"),
                     ReadSite(file: tableFile, line: 341, token: "columns.append(field)")])
    }

    static var transcribeTimestamps: UnofferedSettingHelp {
        UnofferedSettingHelp(
            text: "Nothing reads `timestamps`: the transcript is the same without it.",
            readAt: [read("FlowKit/RealExecutor.swift", 1422, "lang")])
    }
}

// MARK: - Model rows

nonisolated private extension SettingHelpCatalog {
    static let redactFile = "FlowKit/Tools/RedactRowSettings.swift"
    static let alignFile = "FlowKit/AlignRow.swift"

    static var redactOnly: SettingHelp {
        let categories = PrivacyFilterCategory.allCases.map(\.rawValue)
        return SettingHelp(
            key: "only",
            summary: "Which kinds of personal data are redacted.",
            howTheRowUsesIt: "Only what the model finds of the kinds you list is replaced, each by a placeholder such "
                + "as `\(PrivacyFilterCategory.person.placeholder)`. The rest of the text, other personal data "
                + "included, stays as it was.",
            format: "Names from \(codeList(categories)), separated by `,`, in any case; spaces around a name are "
                + "ignored. An empty or unknown name is refused.",
            defaultValue: .constant(
                text: "All \(categories.count) kinds: \(categories.map { "`\($0)`" }.joined(separator: ", ")).",
                symbol: "PrivacyFilterCategory.allCases"),
            examples: ["person,email,phone", "address, account"],
            knownIssues: ["A list with spaces written by hand without quotes, as in `only=person, email`, is refused: "
                            + "put quotes around it."],
            readAt: [read(redactFile, 26, "only"),
                     ReadSite(file: redactFile, line: 28, token: "value.split(separator: \",\""),
                     ReadSite(file: redactFile, line: 29, token: "lowercased()"),
                     ReadSite(file: "FlowKit/RealExecutor.swift", line: 1624, token: "resolved[\"only\"]"),
                     ReadSite(file: "Modules/PrivacyFilter/PrivacyFilterRedactor.swift", line: 139,
                              token: "contains(span.category)")])
    }

    static var alignLang: SettingHelp {
        let languages = ForcedAlignerEngine.languages.map { "`\($0.code)` \($0.name)" }.joined(separator: ", ")
        let code = ForcedAlignerEngine.defaultLanguageCode
        let name = ForcedAlignerEngine.languageNames[code] ?? code
        return SettingHelp(
            key: "lang",
            summary: "The language spoken in the audio.",
            howTheRowUsesIt: "The row finds when each part of the transcript is spoken in the audio, and the language "
                + "tells the model how to cut the transcript into those parts. The transcript is the row's second "
                + "input, never a setting.",
            format: "One of these codes, in any case: \(languages). Anything else is refused when the row runs.",
            defaultValue: .constant(text: "`\(code)`, \(name)", symbol: "ForcedAlignerEngine.defaultLanguageCode"),
            examples: ["fr", "de"],
            knownIssues: [],
            readAt: [read(alignFile, 29, "lang"),
                     ReadSite(file: alignFile, line: 31, token: ".lowercased()"),
                     ReadSite(file: alignFile, line: 32, token: "libraryLanguageName(for: code)"),
                     ReadSite(file: "FlowKit/RealExecutor.swift", line: 757, token: "AlignRowRequest.languageCode")])
    }
}

// MARK: - Model rows: the lookup

/// SH-4 — a model row's help follows the path `RealExecutor` takes for it (owner ruling SH-Q5, Boo, 2026-11-29). Ranges,
/// allowed values and manifest defaults are read from the row's curated manifest; a path that never checks the manifest
/// says what the settings file lists, and its default is the code's.
nonisolated private extension SettingHelpCatalog {
    static let executorFile = "FlowKit/RealExecutor.swift"

    static func modelHelp(_ row: Row, _ desc: TaskDescriptor, key: String, catalog: [ModelEntry]) -> SettingHelp? {
        guard let reading = RowSettingKeys.modelReading(for: row, catalog: catalog),
              let help = pathHelp(row, reading, key: key) else { return nil }
        if desc.refKind == .engine, !TaskModels.isServedByExecutor(desc.name) { return neverRuns(desc.name, help) }
        return adding(rowFacts(row, desc, reading, catalog: catalog), to: help)
    }

    static func pathHelp(_ row: Row, _ reading: ModelRowReading, key: String) -> SettingHelp? {
        switch (reading.path, key) {
        case (.textToTable, "expected"): return expectedColumns(namesModel: row.model != nil)
        case (.system, "to"), (.frame, "to"), (.provider, "to"): return framedTarget
        case (.translate, "to"): return translateTarget
        case (.provider, "max_tokens"): return reading.provider.map(providerReplyLimit)
        case (.frame, "max_tokens"), (.generate, "max_tokens"): return replyLimit(reading.manifest)
        case (.frame, "temperature"), (.generate, "temperature"): return replyTemperature(reading.manifest)
        case (.translate, "max_tokens"): return translateReplyLimit(reading.manifest)
        case (.translate, "temperature"): return translateTemperature(reading.manifest)
        case (.redact, "only"): return redactOnly
        case (.align, "lang"): return alignLang
        case (.rerank, "query"): return rerankQuery
        case (.rerank, "top_k"): return rerankTopK
        case (.speak, "voice"): return reading.model.map(isOmniVoice) == true ? omniVoiceVoice : speakVoice(reading.manifest)
        case (.speak, "speed"): return speakSpeed(reading.manifest)
        case (.speak, "trim_silence"): return speakTrimSilence(reading.manifest)
        case (.speak, "seed"): return speakSeed(reading.model)
        case (.transcribe, "lang"): return transcribeLanguage(reading.model)
        case (.diffusion, "seed"), (.photoEdit, "seed"): return reading.model.map(diffusionSeed)
        case (.diffusion, "width"), (.diffusion, "height"): return pictureSize(key, reading.manifest)
        case (.photoEdit, "strength"): return photoStrength
        case (.photoEdit, "width"), (.photoEdit, "height"): return pictureSize(key, reading.manifest, editing: true)
        case (.diffusion, "steps"), (.photoEdit, "steps"): return reading.model.map { diffusionSteps($0, reading.manifest) }
        case (.diffusion, "scale"): return reading.model.map { upscaleFactor($0, reading.manifest) }
        case (.diffusion, "quantize"), (.photoEdit, "quantize"): return quantizeBits(reading.manifest)
        case (.mesh, "seed"): return meshSeed
        case (.mesh, "texture_size"): return meshTextureSize(reading.manifest)
        case (.mesh, "face_target"): return meshFaceTarget(reading.manifest)
        case (.forecast, "target"): return forecastTarget
        case (.forecast, "horizon"): return forecastHorizon
        case (.forecast, "time"): return forecastTime
        case (.forecast, "quantiles"): return forecastQuantiles
        default: return nil
        }
    }

    /// What is true of every setting on this row, whatever the key.
    static func rowFacts(_ row: Row, _ desc: TaskDescriptor, _ reading: ModelRowReading,
                         catalog: [ModelEntry]) -> [String] {
        var facts: [String] = []
        let task = desc.name
        let tunedTranslate = reading.path == .frame
            && reading.manifest?.settings.values.contains { $0.mapsTo == "temp" } == true
        if task == "Translate", tunedTranslate || reading.path == .provider {
            facts.append("With this model the row can't name the target language: `to` is refused when the row runs, "
                         + "and the prompt's `Target language:` line is left blank.")
        }
        if reading.path == .provider, desc.refKind == .engine, task != "Generate",
           TaskCatalog.deciderTasks[task] == nil {
            facts.append("A provider model is refused for the `\(task)` task: the row doesn't run on it, so pick a model "
                         + "on this Mac.")
        }
        if let display = row.model,
           case .runnable(.cataloged(let model), .substitute, _) = CatalogBridge.resolve(display, catalog: catalog) {
            facts.append("The row names `\(display)`, but this app loads \(model.displayName) in its place.")
        }
        return facts
    }

    // Which module runs a model. Each repeats that module's `ModelSDK.claim`, which only the main actor may call; a
    // test holds the help to `ModelRegistry.bestModule` for every catalog model.

    static func isKokoro(_ model: ModelEntry) -> Bool {
        model.runnerKind == .tts && model.family.lowercased().contains("kokoro")
    }

    static func isOmniVoice(_ model: ModelEntry) -> Bool { model.runnerKind == .voiceclone }

    static func isWhisper(_ model: ModelEntry) -> Bool {
        model.runnerKind == .asr && model.source == .mlx && model.family.lowercased().contains("whisper")
    }

    static func isMusicGen(_ model: ModelEntry) -> Bool {
        model.runnerKind == .music && model.source == .mlx && named(model, "musicgen")
    }

    static func isUpscaler(_ model: ModelEntry) -> Bool {
        model.runnerKind == .upscale && named(model, "seedvr2")
    }

    static func named(_ model: ModelEntry, _ fragment: String) -> Bool {
        "\(model.id) \(model.hfModelId)".lowercased().contains(fragment)
    }

    static func adding(_ facts: [String], to help: SettingHelp) -> SettingHelp {
        SettingHelp(key: help.key, summary: help.summary, howTheRowUsesIt: help.howTheRowUsesIt, format: help.format,
                    defaultValue: help.defaultValue, examples: help.examples,
                    knownIssues: help.knownIssues + facts, readAt: help.readAt)
    }

    /// An engine task `RealExecutor` has no path for: preflight refuses the flow, whatever the setting says.
    static func neverRuns(_ task: String, _ help: SettingHelp) -> SettingHelp {
        SettingHelp(
            key: help.key, summary: help.summary,
            howTheRowUsesIt: "It doesn't: this app can't run `\(task)` rows yet. Running this flow is refused, saying "
                + "the row is not supported, before any model is loaded.",
            format: "Nothing runs that would check the value.",
            defaultValue: .none("None: the row doesn't run."),
            examples: help.examples,
            knownIssues: [],
            readAt: [ReadSite(file: "FlowKit/FlowPreflight.swift", line: 152, token: "isServedByExecutor(desc.name)"),
                     ReadSite(file: "FlowKit/FlowPreflight.swift", line: 155, token: "not supported in this app yet")])
    }

    // MARK: Manifest text

    static func plain(_ number: Double) -> String {
        number == number.rounded() ? String(Int(number)) : String(number)
    }

    /// "1 to 32768", from the manifest's own bounds.
    static func bounds(_ manifest: CuratedManifest?, _ key: String) -> String {
        let spec = manifest?.settings[key]
        return "\(spec?.min.map(plain) ?? "any") to \(spec?.max.map(plain) ?? "any")"
    }

    static func listedDefault(_ manifest: CuratedManifest?, _ key: String) -> String? {
        manifest?.settings[key]?.defaultValue?.settingString
    }

    /// A default `resolveEngineSettings` fills in.
    static func filledIn(_ manifest: CuratedManifest?, _ key: String, unit: String = "") -> SettingDefault {
        guard let value = listedDefault(manifest, key) else { return .none("None.") }
        return .reader(text: "\(value)\(unit), from the model's settings file.",
                       call: "CuratedManifest.resolveEngineSettings")
    }

    static func resolveSite(_ file: String = "FlowKit/CatalogBridge.swift") -> ReadSite {
        ReadSite(file: file, line: 868, token: "func resolveEngineSettings")
    }
}

// MARK: - Model rows: language models

nonisolated private extension SettingHelpCatalog {
    static let chatFile = "Modules/Chat/ChatSDK.swift"
    static let frameFile = "FlowKit/FrameRenderer.swift"
    static let translateRowFile = "FlowKit/TranslateRow.swift"
    static let translateEngineFile = "Modules/TranslateGemma/TranslateGemmaEngine.swift"
    static let translateSDKFile = "Modules/TranslateGemma/TranslateGemmaSDK.swift"
    static let tableStageFile = "FlowKit/TextToTableStage.swift"

    static let replyLimitSummary = "The most tokens the model's reply may have."
    static let temperatureSummary = "How much chance there is in the model's choice of words."
    static let targetSummary = "The language to translate into."

    static func replyLimit(_ manifest: CuratedManifest?) -> SettingHelp {
        SettingHelp(
            key: "max_tokens", summary: replyLimitSummary,
            howTheRowUsesIt: "The model stops when its reply reaches this many tokens (words or pieces of words), so a "
                + "reply that needs more is cut off.",
            format: "A number from \(bounds(manifest, "max_tokens")). Text such as `many`, and numbers outside that "
                + "range, are refused when the row runs; a fraction is cut to a whole number.",
            defaultValue: filledIn(manifest, "max_tokens", unit: " tokens"),
            examples: ["256", "1024"],
            knownIssues: [],
            readAt: [resolveSite(),
                     ReadSite(file: executorFile, line: 1586, token: "config.maxTokens = Int(value)"),
                     ReadSite(file: chatFile, line: 35, token: "maxTokens: maxTokens")])
    }

    static func replyTemperature(_ manifest: CuratedManifest?) -> SettingHelp {
        SettingHelp(
            key: "temperature", summary: temperatureSummary,
            howTheRowUsesIt: "At `0` the model takes the likeliest token every time; the higher the number, the more "
                + "the replies vary.",
            format: "A number from \(bounds(manifest, "temperature")). Text such as `high`, and numbers outside that "
                + "range, are refused when the row runs.",
            defaultValue: filledIn(manifest, "temperature"),
            examples: ["0", "0.8"],
            knownIssues: [],
            readAt: [resolveSite(),
                     ReadSite(file: executorFile, line: 1589, token: "config.temperature = value"),
                     ReadSite(file: chatFile, line: 35, token: "temperature: temperature")])
    }

    static func translateReplyLimit(_ manifest: CuratedManifest?) -> SettingHelp {
        let most = TranslateGemmaLanguages.maxOutputTokens
        return SettingHelp(
            key: "max_tokens", summary: replyLimitSummary,
            howTheRowUsesIt: "TranslateGemma ignores it: a translation may always have up to \(most) tokens.",
            format: "A number from \(bounds(manifest, "max_tokens")). The value changes nothing, but text such as "
                + "`many`, and numbers outside that range, are still refused when the row runs.",
            defaultValue: .constant(text: "\(most) tokens, whatever is set.",
                                    symbol: "TranslateGemmaLanguages.maxOutputTokens"),
            examples: ["256", "1024"],
            knownIssues: ["A smaller number doesn't shorten the translation."],
            readAt: [resolveSite(),
                     ReadSite(file: translateSDKFile, line: 31, token: "TranslateGemmaStage(modelID: model.id"),
                     ReadSite(file: translateEngineFile, line: 120, token: "maxTokens: maxOutputTokens")])
    }

    static func translateTemperature(_ manifest: CuratedManifest?) -> SettingHelp {
        SettingHelp(
            key: "temperature", summary: temperatureSummary,
            howTheRowUsesIt: "TranslateGemma ignores it: it always takes the likeliest token, as at `0`.",
            format: "A number from \(bounds(manifest, "temperature")). The value changes nothing, but text such as "
                + "`high`, and numbers outside that range, are still refused when the row runs.",
            defaultValue: .none("The model always works as at `0`, whatever is set."),
            examples: ["0", "0.8"],
            knownIssues: ["A higher number doesn't make the translation vary."],
            readAt: [resolveSite(),
                     ReadSite(file: translateSDKFile, line: 31, token: "TranslateGemmaStage(modelID: model.id"),
                     ReadSite(file: translateEngineFile, line: 120, token: "temperature: 0")])
    }

    static var framedTarget: SettingHelp {
        SettingHelp(
            key: "to", summary: targetSummary,
            howTheRowUsesIt: "The value is put, as it is, into the `Target language:` line of the prompt the model gets.",
            format: "Any text, such as a language's name or code; nothing checks it.",
            defaultValue: .none("None: the line is left blank."),
            examples: ["German", "fr"],
            knownIssues: [],
            readAt: [ReadSite(file: frameFile, line: 64, token: "for: key)")])
    }

    static var translateTarget: SettingHelp {
        SettingHelp(
            key: "to", summary: targetSummary,
            howTheRowUsesIt: "TranslateGemma works out the input's own language by itself and translates into this one.",
            format: "A language's name as the Translate screen lists it, such as `German`, in any case, or a code such "
                + "as `fr` or `en-GB`. Anything else is refused when the row runs, and so is a bare `Chinese`: write "
                + "`zh-Hans` or `zh-Hant`.",
            defaultValue: .none("None: the row refuses to run without it."),
            examples: ["German", "fr"],
            knownIssues: [],
            readAt: [ReadSite(file: translateRowFile, line: 43, token: "value(for: \"to\")"),
                     ReadSite(file: translateRowFile, line: 46, token: "requestCode(for: raw)")])
    }

    static func providerReplyLimit(_ ref: ProviderModelRef) -> SettingHelp {
        let manifest = ref.manifest
        let fallback = RealExecutor.fallbackProviderMaxTokens
        let defaultValue: SettingDefault = listedDefault(manifest, "max_tokens") == nil
            ? .constant(text: "\(fallback) tokens.", symbol: "RealExecutor.fallbackProviderMaxTokens")
            : .reader(text: "\(listedDefault(manifest, "max_tokens") ?? "") tokens, from the provider's settings file.",
                      call: "CuratedManifest.resolveEngineSettings")
        let destination = manifest.credentials == nil ? "to that server" : "to that provider under your own API key"
        return SettingHelp(
            key: "max_tokens", summary: "The most tokens the provider's reply may have.",
            howTheRowUsesIt: "The row's request goes \(destination), with this number as the reply's token limit.",
            format: "A whole number from \(bounds(manifest, "max_tokens")). Text such as `many`, and numbers outside "
                + "that range, are refused when the row runs.",
            defaultValue: defaultValue,
            examples: ["256", "1024"],
            knownIssues: ["A number written with a decimal point or an `e`, such as `100.5` or `1e3`, passes the check, "
                            + "but the row then asks for \(fallback) tokens."],
            readAt: [resolveSite(),
                     ReadSite(file: executorFile, line: 1234, token: "ref.manifest.resolveEngineSettings"),
                     ReadSite(file: executorFile, line: 1235, token: "fallbackProviderMaxTokens")])
    }

    static func expectedColumns(namesModel: Bool) -> SettingHelp {
        SettingHelp(
            key: "expected", summary: "The column names of the table the row makes.",
            howTheRowUsesIt: namesModel
                ? "The model reads the input text, one record at a time, and fills in these columns."
                : "With no model, the input must already be CSV text whose first line has exactly these names, in any "
                    + "order; the table's columns come out in the order you list them. Other text is refused: choose a "
                    + "model for it.",
            format: namesModel
                ? "Names separated by `,`; spaces around a name, and empty names, are ignored."
                : "Names separated by `,`; spaces around a name, and empty names, are ignored. The names must match "
                    + "the input's first line exactly, capitals included.",
            defaultValue: .none("None: the row refuses to run without it."),
            examples: ["name, date, amount", "Datum,Betrag"],
            knownIssues: ["A list with spaces written by hand without quotes, as in `expected=name, date`, keeps only "
                            + "`name`: put quotes around it."],
            readAt: [read(tableStageFile, 26, "expected"),
                     ReadSite(file: tableStageFile, line: 33, token: "split(separator: \",\")"),
                     ReadSite(file: executorFile, line: 710, token: "TextToTableStage.toTable")])
    }
}

// MARK: - Model rows: speech, ranking and sound

nonisolated private extension SettingHelpCatalog {
    static let kokoroSDKFile = "Modules/Kokoro/KokoroSDK.swift"
    static let kokoroFile = "Modules/Kokoro/KokoroEngine.swift"
    static let omniVoiceFile = "Modules/OmniVoice/OmniVoiceModule.swift"
    static let omniVoiceEngineFile = "Modules/OmniVoice/OmniVoiceEngine.swift"
    static let whisperFile = "Modules/MLXWhisper/MLXWhisperSDK.swift"
    static let rerankFile = "FlowKit/RerankStage.swift"
    static let seedFile = "FlowKit/FlowSeed.swift"
    static let cacheFile = "FlowKit/CachingExecutor.swift"

    static let seedSummary = "The number that stands for the run's randomness."
    static let derivedSeed = SettingDefault.reader(
        text: "A number the app works out from the row's place, task and model, the same on every run.",
        call: "FlowSeed.resolveSeedSettings")
    static let autoSeed = "`auto` is replaced by a number worked out from the flow's text and how often the row has run "
        + "in it."
    static let ignored = SettingDefault.none("None that matters: the model ignores it.")

    static var seedSites: [ReadSite] {
        [ReadSite(file: seedFile, line: 53, token: "func resolveSeedSettings"),
         ReadSite(file: cacheFile, line: 206, token: "manifest.settings[\"seed\"]")]
    }

    static func speakVoice(_ manifest: CuratedManifest?) -> SettingHelp {
        let listed = manifest?.settings["voice"]?.values ?? []
        return SettingHelp(
            key: "voice", summary: "Which voice speaks.",
            howTheRowUsesIt: "The voice of this name is loaded from the installed model. A value written without a key "
                + "is taken as the voice too, and `voice` wins over it. Only English voices run: a name that starts "
                + "with `e`, `f`, `h`, `i`, `j`, `p` or `z` is a voice of another language, and the row refuses it by "
                + "name before anything loads.",
            format: "A voice's name. The model's settings file lists \(codeList(listed)); the row doesn't check the "
                + "name against that list, and a name the model has no voice for makes the row fail.",
            defaultValue: .constant(text: "`\(KokoroEngine.defaultVoice)`", symbol: "KokoroEngine.defaultVoice"),
            examples: ["af_bella", "am_adam"],
            knownIssues: [],
            readAt: [read(executorFile, 1395, "voice"),
                     ReadSite(file: kokoroSDKFile, line: 19, token: "KokoroEngine.defaultVoice"),
                     ReadSite(file: kokoroFile, line: 75, token: "voice: voice"),
                     ReadSite(file: kokoroFile, line: 41, token: "refusal(forVoice: voice)")])
    }

    static var omniVoiceVoice: SettingHelp {
        let words = OmniVoiceDesign.groups.map { "\($0.id): \(codeList($0.traits))" }.joined(separator: ". ")
        return SettingHelp(
            key: "voice", summary: "What the voice sounds like.",
            howTheRowUsesIt: "OmniVoice makes up a voice that fits the description. It has no named voices. A value written "
                + "without a key is taken as the description too.",
            format: "Words from this list, at most one of each kind, separated by commas and in quotes. \(words). Any other "
                + "word is refused when the row runs.",
            defaultValue: .none("No description: the seed decides the voice."),
            examples: ["female, low pitch", "male, elderly, british accent"],
            knownIssues: [],
            readAt: [ReadSite(file: executorFile, line: 1394, token: "OmniVoiceRow.config"),
                     ReadSite(file: omniVoiceFile, line: 58, token: "OmniVoiceDesign.normalized(described)")])
    }

    static func speakSpeed(_ manifest: CuratedManifest?) -> SettingHelp {
        SettingHelp(
            key: "speed", summary: "How fast the voice speaks.",
            howTheRowUsesIt: "The number is handed to the voice model: above `1` it speaks faster, below `1` slower.",
            format: "A number. The model's settings file lists \(bounds(manifest, "speed")), which the row doesn't "
                + "check. Text such as `fast` or `1,5` is read as the default, without a message.",
            defaultValue: .constant(text: "\(plain(Double(RealExecutor.defaultSpeakSpeed))), normal speed",
                                    symbol: "RealExecutor.defaultSpeakSpeed"),
            examples: ["0.9", "1.2"],
            knownIssues: [],
            readAt: [read(executorFile, 1396, "speed"),
                     ReadSite(file: kokoroFile, line: 64, token: "model.speed = speed")])
    }

    static func speakTrimSilence(_ manifest: CuratedManifest?) -> SettingHelp {
        let listed = listedDefault(manifest, "trim_silence") ?? "nothing"
        return SettingHelp(
            key: "trim_silence", summary: "Whether silence at the start and end of the audio is cut off.",
            howTheRowUsesIt: "With `true`, near-silent audio at the start and end is removed, leaving a short margin.",
            format: "`true` or `false`, in any case; anything else is refused when the row runs.",
            defaultValue: .none("Off: the audio isn't trimmed, although the model's settings file says `\(listed)`."),
            examples: ["true", "false"],
            knownIssues: [],
            readAt: [read(executorFile, 1410, "trim_silence"),
                     ReadSite(file: kokoroFile, line: 88, token: "if trimSilence == true")])
    }

    static func speakSeed(_ model: ModelEntry?) -> SettingHelp {
        let kokoro = model.map(isKokoro) ?? false
        let omni = model.map(isOmniVoice) ?? false
        return SettingHelp(
            key: "seed", summary: seedSummary,
            howTheRowUsesIt: (kokoro
                ? "Kokoro draws no random numbers, so the audio is the same whatever the seed. Changing it only makes "
                    + "the row run again instead of reusing its saved result. "
                : omni ? "OmniVoice starts from this number, so it changes the voice and the way the text is spoken. "
                : "The row hands the number to the model. ") + autoSeed,
            format: "A whole number, `0` or more, or `auto`; anything else is refused when the row runs.",
            defaultValue: derivedSeed,
            examples: ["42", "auto"],
            knownIssues: [],
            readAt: (omni
                ? [ReadSite(file: omniVoiceFile, line: 65, token: "UInt32(given)"),
                   ReadSite(file: omniVoiceEngineFile, line: 72, token: "MLXRandom.seed(request.seed)")]
                : [read(executorFile, 1401, "seed"),
                   ReadSite(file: kokoroFile, line: 68, token: "MLXRandom.seed(seed)")]) + seedSites)
    }

    static func transcribeLanguage(_ model: ModelEntry?) -> SettingHelp {
        let whisper = model.map(isWhisper) ?? false
        let language = RealExecutor.defaultTranscribeLanguage
        return SettingHelp(
            key: "lang", summary: "The language spoken in the audio.",
            howTheRowUsesIt: whisper
                ? "Whisper is told that the audio is in this language."
                : "This model ignores it: of the speech-to-text models, only Whisper uses `lang`.",
            format: whisper
                ? "A code such as `de` or `fr`, or an English name such as `German`. The row doesn't check it, and a "
                    + "value Whisper doesn't know gives it no language at all, without a message."
                : "Any value; nothing checks it.",
            defaultValue: whisper
                ? .constant(text: "`\(language)`, English", symbol: "RealExecutor.defaultTranscribeLanguage")
                : ignored,
            examples: ["de", "fr"],
            knownIssues: [],
            readAt: [read(executorFile, 1422, "lang"),
                     ReadSite(file: whisperFile, line: 22, token: "let language = config.language")])
    }

    static var rerankQuery: SettingHelp {
        SettingHelp(
            key: "query", summary: "What the list is ranked against.",
            howTheRowUsesIt: "Each item of the input list is scored against this text, and the list comes out with the "
                + "best match first. The input is the list being ranked, never the query. A value written without a key "
                + "is taken as the query too, and `query` wins over it.",
            format: "Any text on one line; a line break in it is refused when the row runs.",
            defaultValue: .none("None: the row refuses to run without a query."),
            examples: ["refund policy", "Wie lange gilt die Garantie?"],
            knownIssues: ["A query of more than one word written by hand without quotes, as in `query=refund policy`, "
                            + "keeps only the first word."],
            readAt: [read(executorFile, 1515, "query"),
                     ReadSite(file: executorFile, line: 1526, token: "query.contains(\"\\n\")")])
    }

    static var rerankTopK: SettingHelp {
        SettingHelp(
            key: "top_k", summary: "How many of the best matches the row keeps.",
            howTheRowUsesIt: "After ranking, only this many items are passed on.",
            format: "A whole number, `0` or more: `0` keeps nothing, and a number larger than the list keeps all of it. "
                + "A value that isn't a whole number also keeps all of it, without a message. A number below zero is "
                + "refused, and the row doesn't run.",
            defaultValue: .none("None: every item is kept."),
            examples: ["3", "5"],
            knownIssues: [],
            readAt: [read(executorFile, 1531, "top_k"),
                     ReadSite(file: executorFile, line: 1535, token: "topK < 0"),
                     ReadSite(file: rerankFile, line: 67, token: "order.prefix($0)")])
    }
}

// MARK: - Model rows: pictures and music

nonisolated private extension SettingHelpCatalog {
    static let kleinSDKFile = "Modules/Flux2Klein/Flux2KleinSDK.swift"
    static let kleinStageFile = "Modules/Flux2Klein/Flux2KleinStage.swift"
    static let kleinEngineFile = "Modules/Flux2Klein/Flux2KleinEngine.swift"
    static let aceStageFile = "Modules/AceStep/AceStepStage.swift"
    static let musicSDKFile = "Modules/MusicGen/MusicGenSDK.swift"
    static let musicStageFile = "Modules/MusicGen/MusicGenStage.swift"
    static let upscaleSDKFile = "Modules/SeedVR2/SeedVR2SDK.swift"
    static let upscaleEngineFile = "Modules/SeedVR2/SeedVR2Engine.swift"

    static func diffusionSeed(_ model: ModelEntry) -> SettingHelp {
        let how: String
        var ignores = false
        let site: ReadSite
        if Flux2KleinBooking.isKlein(model) {
            how = "The random noise the picture starts from is made from this number. " + autoSeed
            site = ReadSite(file: kleinStageFile, line: 124, token: "settings.seed ??")
        } else if AceStepSDK.claimsAceStep(model) {
            how = "The random noise the music starts from is made from this number. " + autoSeed
            site = ReadSite(file: aceStageFile, line: 37, token: "settings.seed ??")
        } else if isMusicGen(model) {
            how = "MusicGen ignores it: it picks its sounds at random each time it runs. Changing the seed only makes "
                + "the row run again instead of reusing its saved result."
            ignores = true
            site = ReadSite(file: musicSDKFile, line: 18, token: "MusicGenStage(modelID: model.id)")
        } else if isUpscaler(model) {
            how = "SeedVR2 ignores it: each run takes its noise from the clock. Changing the seed only makes the row "
                + "run again instead of reusing its saved result."
            ignores = true
            site = ReadSite(file: upscaleEngineFile, line: 121, token: "seed ?? UInt64(Date()")
        } else {
            how = "The row hands the number to the model. " + autoSeed
            site = ReadSite(file: executorFile, line: 1500, token: "number(\"seed\")")
        }
        return SettingHelp(
            key: "seed", summary: seedSummary,
            howTheRowUsesIt: how,
            format: ignores
                ? "Any value; nothing checks it."
                : "A whole number, `0` or more, or `auto`. Anything else is dropped without a message, and the model "
                    + "picks a random seed.",
            defaultValue: ignores ? ignored : derivedSeed,
            examples: ["42", "auto"],
            knownIssues: [],
            readAt: [read(executorFile, 1500, "seed"), site] + seedSites)
    }

    static func pictureSize(_ key: String, _ manifest: CuratedManifest?, editing: Bool = false) -> SettingHelp {
        let width = key == "width"
        return SettingHelp(
            key: key, summary: "The \(width ? "width" : "height") of the picture, in pixels.",
            howTheRowUsesIt: "FLUX.2 Klein makes a picture this \(width ? "wide" : "high").",
            format: "A multiple of 16, such as `768`. The model's settings file lists \(bounds(manifest, key)), which "
                + "the row doesn't check. A size that isn't a positive multiple of 16, or is too big for this Mac's "
                + "memory, is refused when the row runs; a value that isn't a whole number is dropped without a "
                + "message.",
            defaultValue: editing ? .none("The photo's own shape, at most about 1 megapixel, or smaller on a Mac with less memory.")
                : .constant(text: "\(Flux2KleinRunSettings.defaultSize) pixels", symbol: "Flux2KleinRunSettings.defaultSize"),
            examples: ["768", "1024"],
            knownIssues: ["A size enormously beyond the listed range can close the app instead of being refused."],
            readAt: [read(executorFile, width ? 1501 : 1502, key),
                     ReadSite(file: kleinSDKFile, line: width ? 39 : 40, token: "config.\(key) ??"),
                     ReadSite(file: kleinSDKFile, line: 114, token: "Int64((busiest")])
    }

    static func diffusionSteps(_ model: ModelEntry, _ manifest: CuratedManifest?) -> SettingHelp {
        let summary = "How many steps the model takes to make its result."
        let readSite = read(executorFile, 1503, "steps")
        if AceStepSDK.claimsAceStep(model) {
            let range = AceStepRunSettings.stepsRange
            let steps = AceStepSamplerConfig().steps
            return SettingHelp(
                key: "steps", summary: summary,
                howTheRowUsesIt: "The model refines the music in this many passes; more passes take longer.",
                format: "A whole number from \(range.lowerBound) to \(range.upperBound); anything else is refused when "
                    + "the row runs.",
                defaultValue: .constant(text: "\(steps) steps", symbol: "AceStepSamplerConfig().steps"),
                examples: ["8", "16"],
                knownIssues: [],
                readAt: [readSite, read(executorFile, 1488, "steps"),
                         ReadSite(file: aceStageFile, line: 40, token: "request.steps = steps")])
        }
        if isMusicGen(model) {
            return SettingHelp(
                key: "steps", summary: summary,
                howTheRowUsesIt: "MusicGen ignores it: every clip has the same fixed length, a few seconds.",
                format: "Any value; nothing checks it.",
                defaultValue: ignored,
                examples: ["8", "16"],
                knownIssues: [],
                readAt: [readSite, ReadSite(file: musicSDKFile, line: 18, token: "MusicGenStage(modelID: model.id)"),
                         ReadSite(file: musicStageFile, line: 44, token: "maxSteps: Int = 250")])
        }
        return SettingHelp(
            key: "steps", summary: summary,
            howTheRowUsesIt: "FLUX.2 Klein refines the picture in this many passes; more passes take longer.",
            format: "A whole number, `1` or more. The model's settings file lists \(bounds(manifest, "steps")), whose "
                + "upper end the row doesn't check. A number below `1` is refused when the row runs; a value that isn't "
                + "a whole number is dropped without a message.",
            defaultValue: .constant(text: "\(Flux2KleinRunSettings.defaultSteps) steps",
                                    symbol: "Flux2KleinRunSettings.defaultSteps"),
            examples: ["4", "8"],
            knownIssues: [],
            readAt: [readSite,
                     ReadSite(file: kleinSDKFile, line: 41, token: "config.steps ??"),
                     ReadSite(file: kleinEngineFile, line: 372, token: "request.steps >= 1")])
    }

    static var photoStrength: SettingHelp {
        SettingHelp(
            key: "strength", summary: "How much of the photo stays.",
            howTheRowUsesIt: "The redraw starts part way, from the photo mixed with noise. A higher number keeps more of the photo and "
                + "takes fewer steps; `0` ignores the photo, and `1` changes nothing.",
            format: "A number from `0` to `1`. Anything else is refused when the row runs.",
            defaultValue: .constant(text: "`\(Flux2KleinEditMode.defaultStrength)`", symbol: "Flux2KleinEditMode.defaultStrength"),
            examples: ["0.5", "0.75"],
            knownIssues: [],
            readAt: [ReadSite(file: "FlowKit/PhotoEditRow.swift", line: 22, token: "static func strength(")])
    }

    static func upscaleFactor(_ model: ModelEntry, _ manifest: CuratedManifest?) -> SettingHelp {
        let isRealESRGAN = RealESRGANSDK.claims(model) == .exact
        return SettingHelp(
            key: "scale", summary: "How many times wider and higher the picture becomes.",
            howTheRowUsesIt: "The input picture is enlarged by this factor. " + (isRealESRGAN
                ? "An input of more than 12.6 million pixels, such as 4096 x 3072, is refused."
                : "A result too large for this Mac's memory is refused, with the largest input that fits."),
            format: "A whole number from \(bounds(manifest, "scale")); `2.0` counts as `2`. Anything else is refused "
                + "when the row runs.",
            defaultValue: .constant(text: "\(SeedVR2SDK.defaultScale) times", symbol: "SeedVR2SDK.defaultScale"),
            examples: ["2", "4"],
            knownIssues: [],
            readAt: [read(executorFile, 1468, "scale")] + (isRealESRGAN
                ? [ReadSite(file: "Modules/RealESRGAN/RealESRGANModule.swift", line: 35, token: "config.scale ?? SeedVR2SDK.defaultScale"),
                   ReadSite(file: "Modules/RealESRGAN/RealESRGANEngine.swift", line: 34, token: "width * height <= maxPixels")]
                : [ReadSite(file: upscaleSDKFile, line: 21, token: "config.scale ?? Self.defaultScale"),
                   ReadSite(file: upscaleEngineFile, line: 84, token: "SeedVR2Preflight.check")]))
    }

    static func quantizeBits(_ manifest: CuratedManifest?) -> SettingHelp {
        SettingHelp(
            key: "quantize", summary: "How many bits the picture model's weights are squeezed into while it runs.",
            howTheRowUsesIt: "The part of FLUX.2 Klein that draws the picture runs at this bit width, and `4` makes it "
                + "smaller. From 1024 x 1024 pixels up, another step needs the most memory, so the memory the app plans "
                + "for the run is the same with either.",
            format: "`4` or `8`. Anything else is refused when the row runs, although the model's settings file lists "
                + "\(bounds(manifest, "quantize")).",
            defaultValue: .constant(text: "`\(Flux2KleinRunSettings.defaultQuantize)`",
                                    symbol: "Flux2KleinRunSettings.defaultQuantize"),
            examples: ["4", "8"],
            knownIssues: [],
            readAt: [read(executorFile, 1497, "quantize"),
                     ReadSite(file: kleinSDKFile, line: 82, token: "present(\"quantize\")"),
                     ReadSite(file: kleinEngineFile, line: 181, token: "static func peaks(")])
    }
}

// MARK: - Model rows: 3D meshes (TRELLIS.2, AM-W)

nonisolated private extension SettingHelpCatalog {
    static let meshStageFile = "Modules/Trellis2/Trellis2Stage.swift"
    static let meshEngineFile = "Modules/Trellis2/Trellis2Engine.swift"

    static var meshSeed: SettingHelp {
        SettingHelp(
            key: "seed", summary: seedSummary,
            howTheRowUsesIt: "The random noise the shape and its surface start from is made from this number, so the same "
                + "photo and seed make the same mesh. " + autoSeed,
            format: "A whole number from `0` to `4294967295`, or `auto`. Anything else is refused when the row runs.",
            defaultValue: derivedSeed,
            examples: ["42", "auto"],
            knownIssues: [],
            readAt: [read(executorFile, 1730, "seed"),
                     ReadSite(file: meshStageFile, line: 93, token: "config.seed"),
                     ReadSite(file: meshEngineFile, line: 100, token: "RandomState(seed: settings.seed)")] + seedSites)
    }

    static func meshTextureSize(_ manifest: CuratedManifest?) -> SettingHelp {
        let size = Trellis2Engine.Settings().textureSize
        return SettingHelp(
            key: "texture_size", summary: "The width and height of the mesh's colour and surface pictures, in pixels.",
            howTheRowUsesIt: "The mesh is unwrapped onto square pictures of this size, and its colour, metal and roughness "
                + "are painted into them. Bigger pictures show finer detail, take longer and make a bigger file.",
            format: "`256`, `512`, `1024` or `2048`. Anything else is refused when the row runs; the model's settings "
                + "file lists \(bounds(manifest, "texture_size")).",
            defaultValue: .constant(text: "\(size) pixels", symbol: "Trellis2Engine.Settings().textureSize"),
            examples: ["1024", "2048"],
            knownIssues: [],
            readAt: [read(executorFile, 1737, "texture_size"),
                     ReadSite(file: meshStageFile, line: 94, token: "config.meshTextureSize"),
                     ReadSite(file: meshEngineFile, line: 13, token: "var textureSize: Int = 1024")])
    }

    static func meshFaceTarget(_ manifest: CuratedManifest?) -> SettingHelp {
        let faces = Trellis2Engine.Settings().faceTarget
        return SettingHelp(
            key: "face_target", summary: "How many triangles the finished mesh keeps, at most.",
            howTheRowUsesIt: "The mesh is simplified until it has no more than this many triangles. Fewer triangles make "
                + "a lighter file with less detail.",
            format: "A whole number from \(bounds(manifest, "face_target")). Anything else is refused when the row runs.",
            defaultValue: .constant(text: "\(faces) triangles", symbol: "Trellis2Engine.Settings().faceTarget"),
            examples: ["200000", "50000"],
            knownIssues: [],
            readAt: [read(executorFile, 1744, "face_target"),
                     ReadSite(file: meshStageFile, line: 95, token: "config.meshFaceTarget"),
                     ReadSite(file: meshEngineFile, line: 15, token: "var faceTarget: Int = 200_000")])
    }
}

// MARK: - Model rows: forecasts (Chronos-2)

nonisolated private extension SettingHelpCatalog {
    static let forecastRowFile = "FlowKit/ForecastRow.swift"
    static let forecastRequestFile = "Modules/Chronos2/ForecastRequest.swift"

    static var forecastTarget: SettingHelp {
        SettingHelp(
            key: "target", summary: "The table column to forecast.",
            howTheRowUsesIt: "The model reads this column from the first row to the last as one series and predicts the "
                + "values that come next. An empty cell is a gap in the series; any other cell that isn't a number is "
                + "refused, and so is a column with fewer than \(ForecastRequest.minimumObservedValues) numbers. Only the "
                + "last \(ForecastRequest.maximumHistory) rows are used.",
            format: "The column's name, as the table spells it. Spaces around the name don't matter; capitals do.",
            defaultValue: .none("None: without it the row is refused when it runs."),
            examples: ["sales", "unit sales"],
            knownIssues: [],
            readAt: [read(forecastRowFile, 27, "target"),
                     ReadSite(file: forecastRequestFile, line: 91, token: "columnIndex(of: target"),
                     ReadSite(file: forecastRequestFile, line: 110, token: "allValues.suffix(Self.maximumHistory)"),
                     ReadSite(file: forecastRequestFile, line: 112, token: "observed >= Self.minimumObservedValues")])
    }

    static var forecastHorizon: SettingHelp {
        let range = ForecastRequest.horizonRange
        return SettingHelp(
            key: "horizon", summary: "How many steps ahead to predict.",
            howTheRowUsesIt: "The output table has one row for each step. A step is one row of the input table, so with a "
                + "row per month, `12` is a year ahead. The band widens the further ahead it goes.",
            format: "A whole number from \(range.lowerBound) to \(range.upperBound). Anything else is refused when the "
                + "row runs.",
            defaultValue: .none("None: without it the row is refused when it runs."),
            examples: ["6", "12"],
            knownIssues: [],
            readAt: [read(forecastRowFile, 29, "horizon"),
                     ReadSite(file: forecastRequestFile, line: 60, token: "static let horizonRange"),
                     ReadSite(file: forecastRequestFile, line: 156, token: "guard horizonRange.contains(value)")])
    }

    static var forecastTime: SettingHelp {
        SettingHelp(
            key: "time", summary: "The table column that says when each row was.",
            howTheRowUsesIt: "The model never sees it: the row only continues it, so the output says which month or day "
                + "each prediction is for. Every row must be one regular step after the row above it, oldest first, or "
                + "the row is refused.",
            format: "The name of a column of whole numbers, dates like `2025-03-01` or months like `2025-03`.",
            defaultValue: .none("None: the output counts its rows from 1 in a column called `step`."),
            examples: ["month", "date"],
            knownIssues: [],
            readAt: [read(forecastRowFile, 28, "time"),
                     ReadSite(file: forecastRequestFile, line: 119, token: "Self.classifyTime(cells"),
                     ReadSite(file: "Modules/Chronos2/ForecastResult.swift", line: 18, token: "\"step\"")])
    }

    static var forecastQuantiles: SettingHelp {
        let levels = ForecastRequest.modelQuantileLevels.map(ForecastRequest.levelText)
        let usual = ForecastRequest.defaultQuantileLevels.map(ForecastRequest.levelText).joined(separator: ",")
        return SettingHelp(
            key: "quantiles", summary: "Which points of the predicted range to put in the table.",
            howTheRowUsesIt: "Each level becomes one output column: `0.5` is `p50`, the middle prediction, and `0.1` is "
                + "`p10`, the value the model expects the real one to stay above nine times in ten.",
            format: "Levels from \(codeList(levels)), with a comma between them, each at most once. Anything else is refused "
                + "when the row runs.",
            defaultValue: .constant(text: "`\(usual)`", symbol: "ForecastRequest.defaultQuantileLevels"),
            examples: ["0.1,0.5,0.9", "0.05,0.5,0.95"],
            knownIssues: [],
            readAt: [read(forecastRowFile, 30, "quantiles"),
                     ReadSite(file: forecastRequestFile, line: 167, token: "return defaultQuantileLevels"),
                     ReadSite(file: forecastRequestFile, line: 196, token: "guard modelQuantileLevels.contains(level)")])
    }
}
