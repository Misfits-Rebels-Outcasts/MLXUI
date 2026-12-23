import Foundation

/// The sites the person listed. Fara1.5 opens nothing else, whatever the model or a page asks for.
nonisolated struct FaraSites: Sendable, Equatable {
    private(set) var hosts: [String]

    /// Reads what the person typed: names or whole addresses, separated by commas, spaces or new lines.
    init(_ text: String = "") {
        hosts = []
        for part in text.split(whereSeparator: { $0 == "," || $0.isWhitespace }) { add(String(part)) }
    }

    /// A plain name such as `example.com`, or `nil` when the text isn't one. A name without a dot would cover too much.
    static func host(in text: String) -> String? {
        let address = text.contains("://") ? text : "https://" + text
        guard let host = URL(string: address)?.host(percentEncoded: true)?.lowercased(), !host.contains("%") else { return nil }
        let parts = host.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count >= 2, parts.allSatisfy({ !$0.isEmpty }) else { return nil }
        return host.hasPrefix("www.") && parts.count > 2 ? String(host.dropFirst(4)) : host
    }

    @discardableResult
    mutating func add(_ text: String) -> Bool {
        guard let host = Self.host(in: text) else { return false }
        if !hosts.contains(host) { hosts.append(host) }
        return true
    }

    /// A listed name covers itself and what sits under it: `example.com` covers `shop.example.com`, never `badexample.com`.
    func covers(_ url: URL) -> Bool {
        guard let host = url.host(percentEncoded: true)?.lowercased() else { return false }
        return hosts.contains { host == $0 || host.hasSuffix("." + $0) }
    }

    /// Turns the address a model wrote into one this app may consider. Only secure web addresses pass; `http` becomes `https`.
    static func address(_ text: String) -> URL? {
        var text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.lowercased().hasPrefix("http://") { text = "https://" + text.dropFirst(7) }
        if !text.contains("://") { text = "https://" + text }
        guard let url = URL(string: text), url.scheme?.lowercased() == "https", url.user == nil, host(in: text) != nil else { return nil }
        return url
    }

    /// Microsoft's agent searches with Bing.
    static func search(_ query: String) -> URL? {
        var parts = URLComponents(string: "https://www.bing.com/search")
        parts?.queryItems = [URLQueryItem(name: "q", value: query)]
        return parts?.url
    }
}
