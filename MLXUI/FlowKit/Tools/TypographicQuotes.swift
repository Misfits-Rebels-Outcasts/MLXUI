import Foundation

/// R8 (owner ruling, Boo, 2026-11-24) — belt and braces for macOS smart quotes. A `.cat` row's settings are parsed text, so
/// `only=“person”` (curly) is a different, refused string from `only="person"`. Whatever slips through the text view's own
/// substitution switches is straightened here, **in the Raw settings box and the setting value fields only** — never in a prompt,
/// an instruction or Template text, where a typographic quote is legitimate content. One exception among the value fields
/// (AS-R10): Replace's `find` and `with` keep their quotes (`forSettingField`). The Raw settings box has no exception.
nonisolated enum TypographicQuotes {
    /// “ ” „ ‟ → `"`  ·  ‘ ’ → `'`
    static func straightened(_ text: String) -> String {
        guard text.contains(where: { double.contains($0) || single.contains($0) }) else { return text }
        return String(text.map { double.contains($0) ? "\"" : (single.contains($0) ? "'" : $0) })
    }
    /// AS-R10 (owner ruling, Boo, 2026-11-29): "Q7: Replace's `find` and `with` fields keep exactly what is typed — no
    /// TypographicQuotes straightening (smart substitution stays off via plainCatTextInput). `pattern` and every other field
    /// are unchanged." Keyed on task **and** key, never the key alone. `find` is read at `ReplaceSettings.parse`
    /// (EdgeRowTools.swift:109), `with` at EdgeRowTools.swift:116, 124 and 130.
    static func keepsTypedQuotes(task: String?, key: String) -> Bool {
        switch (task, key) {
        case ("Replace", "find"), ("Replace", "with"): return true
        default: return false
        }
    }

    /// What one setting value field hands to the row: the typed text for a field that keeps its quotes (AS-R10), the
    /// straightened text (R8) for every other.
    static func forSettingField(_ typed: String, task: String?, key: String) -> String {
        keepsTypedQuotes(task: task, key: key) ? typed : straightened(typed)
    }
    private static let double: Set<Character> = ["\u{201C}", "\u{201D}", "\u{201E}", "\u{201F}"]
    private static let single: Set<Character> = ["\u{2018}", "\u{2019}"]
}
