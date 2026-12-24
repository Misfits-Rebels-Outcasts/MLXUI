import Foundation

/// S4 — what the Connect sheet shows for `/mcp`. Each block was checked against the client's own docs and is a C-row in
/// `RSI/DelegateServeReadme.md`. Claude Desktop is missing on purpose: its custom connectors are reached from
/// Anthropic's servers, which can't reach this Mac.
nonisolated enum MCPSnippets {
    enum Client: String, CaseIterable, Identifiable, Sendable {
        case claudeCode = "Claude Code"
        case codex = "Codex"
        case cursor = "Cursor"
        case other = "Another app"
        var id: String { rawValue }
    }

    /// The run stays here, but its result goes to the app that asked, which may well be a cloud one (Claude Code, Codex).
    static let privacyNote = "Workflows run on this Mac. The app you connect gets the result, and may send it to its own online service."

    static func url(port: Int) -> String { "http://127.0.0.1:\(port)/mcp" }

    static func text(for client: Client, port: Int) -> String {
        let url = url(port: port)
        switch client {
        case .claudeCode:
            return "claude mcp add --transport http \(MCPServerIdentity.name) \(url)"
        case .codex:
            return """
            [mcp_servers.\(MCPServerIdentity.name)]
            url = "\(url)"
            tool_timeout_sec = 600
            """
        case .cursor:
            return """
            {
              "mcpServers": {
                "\(MCPServerIdentity.name)": {
                  "url": "\(url)"
                }
              }
            }
            """
        case .other:
            return """
            Name: \(MCPServerIdentity.name)
            Type: Streamable HTTP
            URL: \(url)
            No sign-in or key.
            """
        }
    }

    /// Where the block goes; it stays out of the block so that Copy gives something that can be pasted as it is.
    static func note(for client: Client) -> String {
        switch client {
        case .claudeCode: return "Run this in Terminal:"
        case .codex: return "Add this to ~/.codex/config.toml:"
        case .cursor: return "Add this to ~/.cursor/mcp.json:"
        case .other: return "Use these settings in an app that supports MCP over HTTP:"
        }
    }

    static func docsURL(for client: Client) -> URL? {
        switch client {
        case .claudeCode: return URL(string: "https://code.claude.com/docs/en/mcp")
        case .codex: return URL(string: "https://developers.openai.com/codex/mcp")
        case .cursor: return URL(string: "https://cursor.com/docs/mcp")
        case .other: return nil
        }
    }
}

nonisolated enum MCPServerIdentity {
    /// The server's name, in the snippets and in the protocol.
    static let name = "mlxui"
    /// The version of this tool interface, not of the app (the package doesn't read the host's bundle).
    static let version = "1.0"
}
