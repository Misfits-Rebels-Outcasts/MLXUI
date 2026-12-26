import Foundation

/// What was said, and when each word was said.
nonisolated struct TimedTranscript: Codable, Equatable, Sendable {
    struct Word: Codable, Equatable, Sendable {
        let text: String
        /// Seconds from the start of the recording.
        let start: Double
        let end: Double
    }

    /// One stretch of the recording. `words` is nil when its words couldn't be timed.
    struct Part: Equatable, Sendable {
        let text: String
        let words: [Word]?
    }

    let text: String
    let words: [Word]
    /// Some of the text has no times.
    let missesTimes: Bool

    init(parts: [Part]) {
        let spoken = parts.filter { !$0.text.isEmpty }
        text = spoken.reduce("") { Self.joined($0, $1.text) }
        words = spoken.flatMap { $0.words ?? [] }
        missesTimes = spoken.contains { $0.words == nil }
    }

    /// The package gives no word to a mark that stands alone, such as the question mark in "jeudi ?". This puts each one back on the
    /// word before it, so the subtitles read like the text.
    static func withMarks(_ words: [Word], from text: String) -> [Word] {
        var starts: [String.Index] = []
        var from = text.startIndex
        for word in words {
            guard let found = text.range(of: word.text, range: from ..< text.endIndex) else { return words }
            starts.append(found.lowerBound)
            from = found.upperBound
        }
        guard !starts.isEmpty else { return words }
        starts[0] = text.startIndex
        return words.indices.map { index in
            let end = index + 1 < starts.count ? starts[index + 1] : text.endIndex
            return Word(text: text[starts[index] ..< end].trimmingCharacters(in: .whitespacesAndNewlines),
                        start: words[index].start, end: words[index].end)
        }
    }

    /// Chinese and Japanese are written without spaces; everything else gets one between two parts.
    private static func joined(_ first: String, _ second: String) -> String {
        guard let last = first.last, let next = second.first else { return first + second }
        return first + (isUnspaced(last) && isUnspaced(next) ? "" : " ") + second
    }

    private static func isUnspaced(_ character: Character) -> Bool {
        guard let code = character.unicodeScalars.first?.value else { return false }
        let isHangul = (0xAC00 ... 0xD7AF).contains(code)
        return !isHangul && (AlignmentExport.isCJK(character) || (0xFF00 ... 0xFFEF).contains(code))
    }

    /// `m:ss.t`, or `h:mm:ss.t` from one hour.
    static func clock(_ seconds: Double) -> String {
        let tenths = Int((max(0, seconds) * 10).rounded(.down))
        return "\(SpokenTranscript.clock(Double(tenths / 10))).\(tenths % 10)"
    }

    /// `text,start,end`, seconds with a point whatever the locale.
    var csv: String {
        let rows = words.map { word in
            "\"\(word.text.replacingOccurrences(of: "\"", with: "\"\""))\","
                + "\(AlignmentExport.seconds(word.start)),\(AlignmentExport.seconds(word.end))"
        }
        return ([AlignmentExport.csvHeader] + rows).joined(separator: "\n") + "\n"
    }

    /// Subtitles, cut at the ends of sentences.
    var srt: String {
        AlignmentExport.srt(words.map { AlignedUnit(text: $0.text, start: $0.start, end: $0.end) })
    }
}
