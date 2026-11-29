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
    /// Help for `key` on `row`, or nil: a key *Add a setting…* doesn't offer for the row has none, and neither does a
    /// model row yet.
    static func help(for row: Row, key: String, catalog: [ModelEntry]) -> SettingHelp? {
        guard let task = row.task, TaskCatalog.get(task)?.taskClass != .model,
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

    /// Offered (task, key) pairs whose help isn't written yet; a model row's pair is (task, key) whatever the model. Can
    /// only shrink: `CatFlowSettingHelpTests` pins the count and refuses an entry that has help or is offered nowhere.
    static let todo: Set<SettingHelpTodo> = pairs([
        // Tool, human, Improvise and trigger rows.
        "Ask Human": ["wait", "timeout", "default"],
        "Chart": ["kind", "x", "y"],
        "Contact Sheet": ["cols", "size"],
        "Convert": ["format"],
        "Crop": ["box"],
        "Dedupe": ["by", "direction"],
        "Detect Edges": ["method", "low", "high"],
        "Diff": ["format"],
        "Extract": ["regex"],
        "Extract Frame": ["at"],
        "Filter": ["contains", "regex"],
        "Human Input": ["wait", "timeout", "default"],
        "Improvise": ["max_actions", "timeout", "workdir"],
        "Join Text": ["separator"],
        "Keyword Search": ["top_k"],
        "Make Barcode": ["type", "scale"],
        "Make PDF": ["page", "title"],
        "Merge Record": ["key"],
        "On File": ["path", "pattern", "settle", "max_runs"],
        "On Flow": ["max_runs"],
        "On Schedule": ["at", "max_runs"],
        "Overlay Text": ["text", "position"],
        "Query Table": ["filter", "group", "columns", "sort", "direction"],
        "Range": ["step"],
        "Read Barcode": ["type"],
        "Read CSV": ["delimiter"],
        "Read Files": ["pattern", "recursive"],
        "Read Images": ["pattern"],
        "Read JSON": ["at"],
        "Replace": ["find", "pattern", "with"],
        "Resize": ["max", "format"],
        "Retrieve": ["top_k", "min_score"],
        "Save File": ["to"],
        "Save Images": ["folder", "naming"],
        "Sort": ["by", "direction"],
        "Split": ["by", "chunk_size", "overlap"],
        "Store Index": ["name", "embedder", "normalization"],
        "Store Query": ["path", "table", "filter"],
        "Store Read": ["path", "table"],
        "Store Write": ["path", "table", "mode", "key"],
        "Table to Text": ["format"],
        "Trim": ["in", "out"],
        "Watermark": ["asset", "position"],
        // Model rows.
        "Align": ["lang"],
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
        "Redact": ["only"],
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
