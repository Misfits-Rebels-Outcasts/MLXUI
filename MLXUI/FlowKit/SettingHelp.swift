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

/// An offered (task, key) pair whose help isn't written yet.
nonisolated struct SettingHelpTodo: Hashable, Sendable {
    let task: String
    let key: String
}

/// The lookup behind both popovers. Entries are built per reader, never shared by key name alone: `timeout` is seconds on
/// the network rows and a duration with a unit on the human rows and Improvise.
nonisolated enum SettingHelpCatalog {
    /// Help for `key` on `row`, or nil: a key *Add a setting…* doesn't offer for the row has none, and a model row has
    /// it only for the pairs in `writtenModelPairs`.
    static func help(for row: Row, key: String, catalog: [ModelEntry]) -> SettingHelp? {
        guard let task = row.task,
              TaskCatalog.get(task)?.taskClass != .model
                || writtenModelPairs.contains(SettingHelpTodo(task: task, key: key)),
              RowSettingKeys.menu(for: row, catalog: catalog).contains(key) else { return nil }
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
        case ("Redact", "only"): return redactOnly
        case ("Align", "lang"): return alignLang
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
        case "Filter":
            return "A rule such as `length>40` or `length >= 40` also filters, by each text's length in characters; "
                + "`length=>40` is silently ignored."
        default:
            return nil
        }
    }

    /// SH-L4 (lead's call) — the sentence for a key on the row that *Add a setting…* doesn't offer.
    static func notOfferedSentence(key: String) -> String {
        "*Add a setting* doesn't offer `\(key)` for this row, so there is no help for it here."
    }

    static let notWrittenSentence = "Help for this setting isn't written yet."

    /// Owner ruling SH-Q11 (Boo, 2026-11-30) — what a read-only pane's popovers say where *Use* would be.
    static let readOnlyLine = "Duplicate this flow to change its settings."

    /// What a field's "?" says when `help(for:key:catalog:)` has nothing.
    static func missingSentence(for row: Row, key: String, catalog: [ModelEntry]) -> String {
        RowSettingKeys.menu(for: row, catalog: catalog).contains(key) ? notWrittenSentence : notOfferedSentence(key: key)
    }

    /// SH-2 — the model rows' (task, key) pairs with help so far; each is written only where the row's menu offers it.
    private static let writtenModelPairs = pairs(["Redact": ["only"], "Align": ["lang"]])

    /// Offered (task, key) pairs whose help isn't written yet; a model row's pair is (task, key) whatever the model. Can
    /// only shrink: `CatFlowSettingHelpTests` pins the count and refuses an entry that has help or is offered nowhere.
    static let todo: Set<SettingHelpTodo> = pairs([
        // Tool, human, Improvise and trigger rows.
        "Ask Human": ["wait", "timeout", "default"],
        "Chart": ["kind", "x", "y"],
        "Contact Sheet": ["cols", "size"],
        "Convert": ["format"],
        "Crop": ["box"],
        "Detect Edges": ["method", "low", "high"],
        "Extract Frame": ["at"],
        "Human Input": ["wait", "timeout", "default"],
        "Improvise": ["max_actions", "timeout", "workdir"],
        "Keyword Search": ["top_k"],
        "On File": ["path", "pattern", "settle", "max_runs"],
        "On Flow": ["max_runs"],
        "On Schedule": ["at", "max_runs"],
        "Overlay Text": ["text", "position"],
        "Range": ["step"],
        "Read Files": ["pattern", "recursive"],
        "Read Images": ["pattern"],
        "Resize": ["max", "format"],
        "Retrieve": ["top_k", "min_score"],
        "Save Images": ["folder", "naming"],
        "Store Index": ["name", "embedder", "normalization"],
        "Store Query": ["path", "table", "filter"],
        "Store Read": ["path", "table"],
        "Store Write": ["path", "table", "mode", "key"],
        "Trim": ["in", "out"],
        "Watermark": ["asset", "position"],
        // Model rows.
        "Answer": ["max_tokens", "temperature"],
        "Ask": ["max_tokens", "temperature"],
        "Critique": ["max_tokens", "temperature"],
        "Decide": ["max_tokens"],
        "Decode Latent": ["height", "quantize", "seed", "steps", "width"],
        "Draft": ["max_tokens", "temperature"],
        "Encode Latent": ["height", "quantize", "seed", "steps", "width"],
        "Generate": ["max_tokens", "temperature"],
        "Generate Image": ["height", "quantize", "seed", "steps", "width"],
        "Generate Sound": ["seed", "steps"],
        "Init Latent": ["height", "quantize", "seed", "steps", "width"],
        "Merge": ["max_tokens", "temperature"],
        "Rerank": ["query", "top_k"],
        "Revise": ["max_tokens", "temperature"],
        "Rewrite": ["max_tokens", "temperature"],
        "Speak": ["seed", "speed", "trim_silence", "voice"],
        "Summarize": ["max_tokens", "temperature"],
        "Text to Table": ["expected"],
        "Title": ["max_tokens", "temperature"],
        "Transcribe": ["lang"],
        "Translate": ["max_tokens", "temperature", "to"],
        "Upscale": ["scale", "seed"],
        "Verify": ["max_tokens", "temperature"],
    ])

    private static func pairs(_ byTask: [String: [String]]) -> Set<SettingHelpTodo> {
        Set(byTask.flatMap { task, keys in keys.map { SettingHelpTodo(task: task, key: $0) } })
    }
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
                     ReadSite(file: saveCopyFile, line: 43, token: "workspace.resolve(rawPath"),
                     ReadSite(file: saveCopyFile, line: 55, token: "moveToTrash(dest)")])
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
                     ReadSite(file: "FlowKit/RealExecutor.swift", line: 1551, token: "resolved[\"only\"]"),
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
                     ReadSite(file: "FlowKit/RealExecutor.swift", line: 733, token: "AlignRowRequest.languageCode")])
    }
}
