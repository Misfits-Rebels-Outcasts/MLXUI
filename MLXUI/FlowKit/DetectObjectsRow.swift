import Foundation

/// The `Detect Objects` row (SPEC-Q290 in catflow-mlx): a photo in, a table out with one line for each thing that was found: its name,
/// and the left, top, right and bottom of the box around it, in the photo's own pixels as it is shown, counted from the top left corner.
///
/// `Identify Speakers` is the other row whose model writes a list as CSV, so both are read back here.
nonisolated enum DetectObjectsRow {
    static let refName = "engines.detect.detect_objects"

    static func table(_ refName: String, csv: String) throws -> (columns: [String], rows: [TableTool.Row]) {
        guard refName == Self.refName else { return (IdentifySpeakersTable.columns, try IdentifySpeakersTable.rows(fromCSV: csv)) }
        return (DetectedObjects.columns, DetectedObjects.rows(try DetectedObjects.parse(csv)))
    }

    /// What the list is called in a message.
    static func list(_ refName: String) -> String { refName == Self.refName ? "list of objects" : "speaker list" }
}
