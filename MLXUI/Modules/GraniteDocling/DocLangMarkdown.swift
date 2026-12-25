import Foundation

/// Turns DocLang, the markup Granite Docling writes, into Markdown. The model's text isn't always well formed (a `<` in a sentence, a
/// page cut short), so this reads known tags only, treats anything else as text and closes what was left open.
nonisolated enum DocLangMarkdown {
    static func convert(_ markup: String) -> String {
        let root = parse(markup)
        return blocks(root.children).filter { !$0.isEmpty }.joined(separator: "\n\n")
    }

    // MARK: Reading

    final class Element {
        let name: String
        let attributes: [String: String]
        var children: [Node] = []
        init(_ name: String, _ attributes: [String: String] = [:]) { self.name = name; self.attributes = attributes }

        func first(_ name: String) -> Element? { children.lazy.compactMap(\.element).first { $0.name == name } }
    }

    enum Node {
        case text(String)
        case element(Element)
        var element: Element? { if case .element(let element) = self { element } else { nil } }
    }

    private static let cells: Set<String> = ["fcel", "ecel", "ched", "rhed", "corn", "srow", "lcel", "ucel", "xcel", "nl"]
    private static let inline: Set<String> = ["bold", "italic", "underline", "strikethrough", "superscript", "subscript", "handwriting", "rtl", "content"]
    private static let tables: Set<String> = ["table", "tabular", "index", "otsl"]
    /// Where something is, or how it's linked: nothing a reader sees.
    private static let hidden: Set<String> = ["location", "layer", "label", "thread", "xref", "href", "h_ref", "src", "custom", "head", "meta"]
    private static let groups: Set<String> = ["doclang", "group", "section", "floating_group", "field_region", "picture", "list", "inline"]
    private static let paragraphs: Set<String> = [
        "text", "heading", "field_heading", "caption", "description", "summary", "footnote", "page_header", "page_footer", "formula", "code",
        "field_item", "key", "value", "hint", "marker", "title", "watermark",
    ]
    private static let empty: Set<String> = cells.union(["location", "layer", "label", "thread", "xref", "href", "h_ref", "src", "checkbox", "br", "page_break"])
    private static let known = cells.union(inline).union(tables).union(hidden).union(groups).union(paragraphs).union(["checkbox", "br", "page_break", "ldiv"])

    static func parse(_ markup: String) -> Element {
        let root = Element("doclang")
        var open = [root], text = ""
        func flush() {
            if !text.isEmpty { open[open.count - 1].children.append(.text(text)) }
            text = ""
        }
        var rest = Substring(markup)
        while let character = rest.first {
            if rest.hasPrefix("<![CDATA["), let end = rest.range(of: "]]>") {
                text += rest[rest.index(rest.startIndex, offsetBy: 9) ..< end.lowerBound]
                rest = rest[end.upperBound...]
            } else if character == "<", let tag = tag(at: rest) {
                flush()
                rest = tag.rest
                if tag.closes {
                    if let index = open.lastIndex(where: { $0.name == tag.name }), index > 0 { open.removeSubrange(index...) }
                } else {
                    let element = Element(tag.name, tag.attributes)
                    open[open.count - 1].children.append(.element(element))
                    if !tag.isEmpty && !empty.contains(tag.name) { open.append(element) }
                }
            } else if character == "&", let entity = entities.first(where: { rest.hasPrefix($0.key) }) {
                text += entity.value
                rest = rest.dropFirst(entity.key.count)
            } else {
                text.append(character)
                rest = rest.dropFirst()
            }
        }
        flush()
        return root
    }

    private static let entities = ["&lt;": "<", "&gt;": ">", "&amp;": "&", "&quot;": "\"", "&apos;": "'"]

    private static func tag(at text: Substring) -> (name: String, attributes: [String: String], closes: Bool, isEmpty: Bool, rest: Substring)? {
        guard let end = text.firstIndex(of: ">"), text.distance(from: text.startIndex, to: end) < 400 else { return nil }
        var body = text[text.index(after: text.startIndex) ..< end]
        let closes = body.hasPrefix("/"), isEmpty = body.hasSuffix("/")
        if closes { body = body.dropFirst() }
        if isEmpty { body = body.dropLast() }
        let name = String(body.prefix { $0.isLetter || $0 == "_" })
        guard known.contains(name) else { return nil }
        let tail = body.dropFirst(name.count)
        guard tail.isEmpty || tail.first == " " else { return nil }
        var attributes: [String: String] = [:]
        for match in tail.matches(of: #/([a-z_]+)="([^"]*)"/#) { attributes[String(match.1)] = String(match.2) }
        return (name, attributes, closes, isEmpty, text[text.index(after: end)...])
    }

    // MARK: Writing

    private static func blocks(_ nodes: [Node]) -> [String] {
        var result: [String] = [], loose: [Node] = []
        func flush() {
            let line = tidy(run(loose))
            if !line.isEmpty { result.append(line) }
            loose = []
        }
        for node in nodes {
            guard let element = node.element, !inline.contains(element.name), !["checkbox", "br"].contains(element.name) else {
                loose.append(node)
                continue
            }
            if hidden.contains(element.name) { continue }
            flush()
            result += block(element)
        }
        flush()
        return result
    }

    private static func block(_ element: Element) -> [String] {
        switch element.name {
        case "heading", "field_heading":
            let level = min(6, max(1, Int(element.attributes["level"] ?? "") ?? 2))
            let line = tidy(run(element.children)).replacingOccurrences(of: "\n", with: " ")
            return line.isEmpty ? [] : [String(repeating: "#", count: level) + " " + line]
        case "list":
            return [list(element)]
        case _ where tables.contains(element.name):
            return table(element)
        case "formula":
            let formula = plain(element.children).trimmingCharacters(in: .whitespacesAndNewlines)
            return satellites(element) + (formula.isEmpty ? [] : ["$$\n\(formula)\n$$"])
        case "code":
            var code = plain(element.children)
            while let last = code.last, last.isWhitespace { code.removeLast() }
            while code.first == "\n" { code.removeFirst() }
            let language = element.first("label")?.attributes["value"]?.lowercased() ?? ""
            let fence = code.contains("```") ? "````" : "```"
            return satellites(element) + (code.isEmpty ? [] : [fence + (language == "unknown" ? "" : language) + "\n" + code + "\n" + fence])
        case "field_item":
            let key = element.first("key").map { tidy(run($0.children)) } ?? "", value = element.first("value").map { tidy(run($0.children)) } ?? ""
            guard !key.isEmpty, !value.isEmpty else { return blocks(element.children) }
            return [key + (key.hasSuffix(":") ? " " : ": ") + value]
        case "page_break":
            return []
        case "text", "caption", "footnote", "page_header", "page_footer", "description", "summary", "title", "watermark", "hint", "key", "value", "marker":
            // Mostly a sentence; now and then the model puts a formula, a list or a table inside.
            if element.children.contains(where: { $0.element.map { $0.name == "list" || tables.contains($0.name) } ?? false }) { return blocks(element.children) }
            let line = tidy(run(element.children))
            return line.isEmpty ? [] : [line]
        default:
            return blocks(element.children)
        }
    }

    private static func satellites(_ element: Element) -> [String] {
        element.children.compactMap(\.element).filter { $0.name == "caption" }.flatMap(block)
    }

    /// One line of running text with its styles.
    private static func run(_ nodes: [Node]) -> String {
        nodes.map { node in
            switch node {
            case .text(let text): return text
            case .element(let element):
                func styled(_ before: String, _ after: String) -> String {
                    let inner = run(element.children), core = inner.trimmingCharacters(in: .whitespaces)
                    guard !core.isEmpty else { return inner }
                    return inner.prefix { $0 == " " } + before + core + after + String(inner.reversed().prefix { $0 == " " })
                }
                switch element.name {
                case _ where hidden.contains(element.name): return ""
                case "bold": return styled("**", "**")
                case "italic": return styled("*", "*")
                case "strikethrough": return styled("~~", "~~")
                case "superscript": return styled("<sup>", "</sup>")
                case "subscript": return styled("<sub>", "</sub>")
                case "formula": return "$" + plain(element.children).trimmingCharacters(in: .whitespacesAndNewlines) + "$"
                case "code": return "`" + plain(element.children) + "`"
                case "br": return "\n"
                case "checkbox": return element.attributes["class"] == "selected" ? "[x] " : "[ ] "
                case "list": return "\n" + list(element)
                default: return run(element.children)
                }
            }
        }.joined()
    }

    /// The characters alone, for formulas and code.
    private static func plain(_ nodes: [Node]) -> String {
        nodes.map { node in
            switch node {
            case .text(let text): text
            case .element(let element) where element.name == "br": "\n"
            case .element(let element) where hidden.contains(element.name) || element.name == "caption": ""
            case .element(let element): plain(element.children)
            }
        }.joined()
    }

    private static func tidy(_ text: String) -> String {
        text.split(separator: "\n", omittingEmptySubsequences: true).map { line in
            var line = line
            while let last = line.last, last.isWhitespace { line.removeLast() }
            return String(line)
        }.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Every `ldiv` starts an item and may hold the page's own bullet or number.
    private static func list(_ element: Element) -> String {
        let ordered = element.attributes["class"] == "ordered" || element.attributes["ordered"] == "true"
        var items: [(marker: String, nodes: [Node])] = []
        for node in element.children {
            if let divider = node.element, divider.name == "ldiv" {
                items.append((divider.first("marker").map { tidy(run($0.children)) } ?? "", []))
            } else if items.isEmpty {
                if case .text(let text) = node, text.allSatisfy(\.isWhitespace) { continue }
                items.append(("", [node]))
            } else {
                items[items.count - 1].nodes.append(node)
            }
        }
        var lines: [String] = []
        for item in items {
            let nested = item.nodes.compactMap(\.element).filter { $0.name == "list" }
            let others = item.nodes.filter { $0.element?.name != "list" }
            var body = others.contains { $0.element.map { paragraphs.contains($0.name) || tables.contains($0.name) } ?? false }
                ? blocks(others).joined(separator: "\n") : tidy(run(others))
            var marker = item.marker
            if marker.isEmpty, let found = body.prefixMatch(of: #/([-–—•*]|\d+[.)])\s+/#) {
                marker = String(found.1)
                body = String(body[found.range.upperBound...])
            }
            let isNumber = marker.contains { $0.isNumber } && marker.allSatisfy { $0.isNumber || $0 == "." || $0 == ")" || $0 == "(" }
            let bullet: String
            if isNumber {
                bullet = marker.filter(\.isNumber) + "."
            } else if marker.count > 1 || marker.first?.isLetter == true {
                bullet = "- " + marker                                                       // "a)" or "iv." has no Markdown form
            } else {
                bullet = ordered && marker.isEmpty ? "\(lines.count + 1)." : "-"
            }
            if !body.isEmpty { lines.append(bullet + " " + body.replacingOccurrences(of: "\n", with: "\n  ")) }
            for inner in nested { lines.append("  " + list(inner).replacingOccurrences(of: "\n", with: "\n  ")) }
        }
        return lines.joined(separator: "\n")
    }

    /// A Markdown table can't join cells, so a joined cell's text stands in its first place and the others are empty.
    private static func table(_ element: Element) -> [String] {
        var rows: [[String]] = [], row: [String] = [], heads = false, cell: [Node]?, before: [String] = [], after: [String] = []
        func endCell() {
            guard let nodes = cell else { return }
            row.append(tidy(run(nodes)).replacingOccurrences(of: "\n", with: " ").replacingOccurrences(of: "|", with: "\\|"))
            cell = nil
        }
        func endRow() {
            endCell()
            if !row.isEmpty { rows.append(row) }
            row = []
        }
        for node in element.children {
            switch node.element?.name {
            case "caption": before += node.element.map(block) ?? []
            case "footnote": after += node.element.map(block) ?? []
            case "nl": endRow()
            case let name? where cells.contains(name):
                endCell()
                if rows.isEmpty, name == "ched" || name == "corn" { heads = true }
                cell = []
            default: cell?.append(node)
            }
        }
        endRow()
        let width = rows.map(\.count).max() ?? 0
        guard width > 0 else { return before + after }
        if !heads { rows.insert([], at: 0) }                                                 // Markdown needs a first row of titles
        var lines = rows.map { "| " + ($0 + [String](repeating: "", count: width - $0.count)).joined(separator: " | ") + " |" }
        lines.insert("|" + String(repeating: " --- |", count: width), at: 1)
        return before + [lines.joined(separator: "\n")] + after
    }
}
