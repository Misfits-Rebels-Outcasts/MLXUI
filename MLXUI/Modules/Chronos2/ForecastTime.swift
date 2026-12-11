import Foundation

/// The time column's shape (issue #15, decision 6, Trap 6). The whole column is classified once
/// from its values; `continued(count:)` then appends the next values in exactly the style the
/// history used. Dates and months are parsed and generated with a fixed Gregorian calendar in
/// UTC and `en_US_POSIX` — never the user's locale or time zone, which is what makes a monthly
/// continuation go by calendar month and an ISO continuation survive a daylight-saving change.
nonisolated enum ForecastTime: Sendable, Equatable {
    /// Integers with a constant step, e.g. `1, 2, 3` or `2024, 2025, 2026`.
    case integers(last: Int, step: Int)
    /// ISO dates `YYYY-MM-DD` with a constant step in days.
    case isoDays(last: String, stepDays: Int)
    /// Months advancing exactly one calendar month each, written either bare (`YYYY-MM`) or as the
    /// first of the month (`YYYY-MM-01`).
    case months(lastYear: Int, lastMonth: Int, dayStyle: DayStyle)

    /// How a month column is written. Continuation keeps the same style, so `YYYY-MM` stays
    /// `YYYY-MM` and `YYYY-MM-01` stays `YYYY-MM-01`.
    nonisolated enum DayStyle: Sendable, Equatable {
        case bare
        case firstOfMonth
    }

    /// The next `count` time values as table cells, in order: `Int` for integer steps, `String`
    /// for dates and months.
    func continued(count: Int) -> [Any] {
        guard count > 0 else { return [] }
        switch self {
        case .integers(let last, let step):
            // Wrapping arithmetic only guards an absurd step that could overflow `Int`; real time
            // values never come near it, and a crash here would be worse than a wrapped value.
            return (0 ..< count).map { index in (last &+ step &* (index + 1)) as Any }
        case .isoDays(let last, let stepDays):
            guard let start = Self.parseISODate(last) else { return [] }
            var values: [Any] = []
            values.reserveCapacity(count)
            for index in 0 ..< count {
                let offset = stepDays.multipliedReportingOverflow(by: index + 1)
                // A step this large can't be a real date column; `table(for:quantiles:)` falls
                // back to the step number for the unreachable short case.
                guard !offset.overflow,
                      let date = Self.calendar.date(byAdding: .day, value: offset.partialValue, to: start) else {
                    return []
                }
                values.append(Self.isoString(for: date))
            }
            return values
        case .months(let lastYear, let lastMonth, let dayStyle):
            // Pure month arithmetic from the first of the month: never 30 days, so December →
            // January and a leap-year February are both exact.
            return (0 ..< count).map { index in
                let monthIndex = lastYear * 12 + (lastMonth - 1) + (index + 1)
                let year = monthIndex / 12
                let month = monthIndex % 12 + 1
                switch dayStyle {
                case .bare:
                    return (Self.pad(year, width: 4) + "-" + Self.pad(month, width: 2)) as Any
                case .firstOfMonth:
                    return (Self.pad(year, width: 4) + "-" + Self.pad(month, width: 2) + "-01") as Any
                }
            }
        }
    }

    // MARK: - Fixed calendar and formatting (Trap 6)

    /// A fixed Gregorian calendar in UTC: the only calendar this type ever asks. `TimeZone(secondsFromGMT: 0)`
    /// always exists, so the guard only satisfies the type checker.
    static let calendar: Calendar = {
        guard let utc = TimeZone(secondsFromGMT: 0) else {
            preconditionFailure("TimeZone(secondsFromGMT: 0) is always available")
        }
        var calendar = Calendar(identifier: .gregorian)
        calendar.locale = Locale(identifier: "en_US_POSIX")
        calendar.timeZone = utc
        return calendar
    }()

    /// Strict ISO date parsing: exactly `YYYY-MM-DD` (ASCII digits), a real Gregorian date.
    static func parseISODate(_ text: String) -> Date? {
        guard let parts = isoDayComponents(text) else { return nil }
        return date(year: parts.year, month: parts.month, day: parts.day)
    }

    /// A real Gregorian date for the components, or nil when the calendar would normalise them.
    static func date(year: Int, month: Int, day: Int) -> Date? {
        let requested = DateComponents(year: year, month: month, day: day)
        guard let date = calendar.date(from: requested) else { return nil }
        let roundTrip = calendar.dateComponents([.year, .month, .day], from: date)
        guard roundTrip.year == year, roundTrip.month == month, roundTrip.day == day else { return nil }
        return date
    }

    /// The day count between two dates in the fixed UTC calendar — no DST, no local time.
    static func dayDifference(from start: Date, to end: Date) -> Int? {
        calendar.dateComponents([.day], from: start, to: end).day
    }

    /// `YYYY-MM-DD`, built from calendar components with zero padding and no locale involved.
    static func isoString(for date: Date) -> String {
        let components = calendar.dateComponents([.year, .month, .day], from: date)
        let year = components.year ?? 0
        let month = components.month ?? 0
        let day = components.day ?? 0
        return pad(year, width: 4) + "-" + pad(month, width: 2) + "-" + pad(day, width: 2)
    }

    // MARK: - Shape inspection (used by `ForecastRequest` to classify the whole column)

    /// Format-only check of `YYYY-MM-DD`: exactly ten ASCII bytes with dashes at 4 and 7.
    /// Calendar validity is a separate question (`date(year:month:day:)`).
    static func isoDayComponents(_ text: String) -> (year: Int, month: Int, day: Int)? {
        let bytes = Array(text.utf8)
        guard bytes.count == 10, bytes[4] == ascii("-"), bytes[7] == ascii("-") else { return nil }
        let digits = bytes.enumerated().compactMap { (index, byte) in
            index == 4 || index == 7 ? nil : byte
        }
        guard digits.count == 8, digits.allSatisfy({ $0 >= ascii("0") && $0 <= ascii("9") }) else { return nil }
        guard let year = number(digits, 0 ..< 4),
              let month = number(digits, 4 ..< 6),
              let day = number(digits, 6 ..< 8) else { return nil }
        return (year, month, day)
    }

    /// Format-only check of a bare month `YYYY-MM`: exactly seven ASCII bytes with a dash at 4.
    static func bareMonthComponents(_ text: String) -> (year: Int, month: Int)? {
        let bytes = Array(text.utf8)
        guard bytes.count == 7, bytes[4] == ascii("-") else { return nil }
        let digits = bytes.enumerated().compactMap { (index, byte) in
            index == 4 ? nil : byte
        }
        guard digits.count == 6, digits.allSatisfy({ $0 >= ascii("0") && $0 <= ascii("9") }) else { return nil }
        guard let year = number(digits, 0 ..< 4), let month = number(digits, 4 ..< 6) else { return nil }
        return (year, month)
    }

    /// A month's absolute index, for "advances exactly one calendar month" checks.
    static func monthIndex(year: Int, month: Int) -> Int {
        year * 12 + (month - 1)
    }

    // MARK: - Small helpers

    private static func ascii(_ scalar: Unicode.Scalar) -> UInt8 {
        UInt8(ascii: scalar)
    }

    private static func number(_ digits: [UInt8], _ range: Range<Int>) -> Int? {
        Int(String(decoding: digits[range], as: UTF8.self))
    }

    private static func pad(_ value: Int, width: Int) -> String {
        var text = String(value)
        if text.count < width {
            text = String(repeating: "0", count: width - text.count) + text
        }
        return text
    }
}
