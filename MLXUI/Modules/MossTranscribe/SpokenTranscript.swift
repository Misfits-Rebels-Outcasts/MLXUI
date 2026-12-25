import Foundation

/// Who said what, and when.
nonisolated struct SpokenTranscript: Codable, Equatable, Sendable {
    struct Line: Codable, Equatable, Sendable {
        /// The model's own number, from 1. `nil` for text it gave to nobody.
        let speaker: Int?
        /// Seconds from the start of the recording.
        let start: Double
        let end: Double
        let text: String

        var label: String { speaker.map { "Speaker \($0)" } ?? "Unknown speaker" }
    }

    let lines: [Line]
    let duration: Double
    /// The model was still writing when it reached its length limit.
    let reachedLimit: Bool

    /// Reads the model's own format, `[0.48][S01]Welcome.[1.66][2.10][S02]Thanks.[3.05]`. Nothing the model wrote is dropped: a
    /// line with no closing time ends where the next one starts, or at the end of the recording.
    init(modelText: String, duration: Double, reachedLimit: Bool) {
        var lines: [Line] = []
        var speaker: Int?
        var start = 0.0
        var words = ""
        func close(at end: Double) {
            let text = words.trimmingCharacters(in: .whitespacesAndNewlines)
            if !text.isEmpty { lines.append(Line(speaker: speaker, start: start, end: max(start, end), text: text)) }
            words = ""
            speaker = nil
        }
        var rest = modelText[...]
        while let tag = rest.firstMatch(of: #/\[(?:(?<time>\d+(?:[.,]\d+)?)|S(?<speaker>\d+))\]/#) {
            words += rest[..<tag.range.lowerBound]
            if let number = tag.output.speaker {
                close(at: start)
                speaker = Int(number)
            } else if let time = tag.output.time.flatMap({ Double($0.replacing(",", with: ".")) }) {
                let time = min(max(0, time), duration)
                close(at: time)
                start = time
            }
            rest = rest[tag.range.upperBound...]
        }
        words += rest
        close(at: duration)
        self.lines = lines
        self.duration = duration
        self.reachedLimit = reachedLimit
    }

    var speakers: [Int] { Set(lines.compactMap(\.speaker)).sorted() }

    /// For the timeline the speaker-detection screen draws, which counts speakers from 0.
    var segments: [SpeakerSegment] {
        lines.compactMap { line in
            line.speaker.flatMap { line.end > line.start && $0 > 0
                ? SpeakerSegment(speaker: $0 - 1, start: line.start, end: line.end) : nil }
        }
    }

    /// What the person should know about the end of the recording.
    var notice: String? {
        let last = lines.map(\.end).max() ?? 0
        if reachedLimit {
            return "The model reached its length limit, so the text after \(Self.clock(last)) may be missing. "
                + "Split the recording and run the parts."
        }
        return !lines.isEmpty && duration - last > 30 ? "The model wrote nothing after \(Self.clock(last)). Check that part of the recording." : nil
    }

    /// `m:ss`, or `h:mm:ss` from one hour.
    static func clock(_ seconds: Double) -> String {
        let total = Int(max(0, seconds))
        let (hours, minutes, rest) = (total / 3600, total / 60 % 60, total % 60)
        return hours > 0 ? String(format: "%d:%02d:%02d", hours, minutes, rest) : String(format: "%d:%02d", minutes, rest)
    }

    var plainText: String {
        lines.map { "[\(Self.clock($0.start))] \($0.label): \($0.text)" }.joined(separator: "\n")
    }

    /// What a `Transcribe` row writes: `[00:12] Speaker 1: Good morning.`, one line per turn. A row has no other place to say that
    /// the end may be missing, so that note is the last line.
    var rowText: String {
        let turns = lines.map { line in
            let clock = Self.clock(line.start)
            return "[\(clock.count < 5 ? "0" : "")\(clock)] \(line.label): \(line.text)"
        }
        return (turns + (notice.map { ["[Note: \($0)]"] } ?? [])).joined(separator: "\n")
    }

    /// `speaker,start,end,text`, seconds with a point whatever the locale.
    var csv: String {
        let rows = lines.map { line in
            let text = line.text.replacingOccurrences(of: "\"", with: "\"\"")
            return "\(line.speaker.map(String.init) ?? ""),\(SpeakerSegments.seconds(line.start)),"
                + "\(SpeakerSegments.seconds(line.end)),\"\(text)\""
        }
        return (["speaker,start,end,text"] + rows).joined(separator: "\n") + "\n"
    }
}
