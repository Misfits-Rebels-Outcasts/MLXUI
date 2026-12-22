import Foundation

/// AS-1 (owner ruling AS-R2, Boo, 2026-11-29: "Choosing a key in *Add a setting…* shows an empty field for it straight away.
/// The field lives in the inspector only; nothing is written to the row until a value is typed. … A non-exception field left
/// empty is gone when the row is deselected.") — the Step tab's settings fields for **one selection of one row**.
///
/// Editor view state, not part of the document: `FlowEditorModel` holds it outside the undo snapshot and drops it when the
/// selected row changes.
nonisolated struct SettingsFieldSession: Equatable, Sendable {
    /// The row these fields belong to.
    let rowID: UUID
    /// Every key seen in this selection, in the order it was first drawn — so a field keeps its place when its token leaves the
    /// row (cleared) or comes back at the end of the settings string (typed again).
    private(set) var order: [String] = []
    /// Keys drawn even while the row doesn't carry them: chosen from the menu and not typed yet, or cleared.
    private(set) var held: Set<String> = []

    init(rowID: UUID) { self.rowID = rowID }

    /// The keys to draw, in display order: remembered ones that are on the row or held, then any key the row has gained some
    /// other way (the Raw settings box, an undo), in the row's own source order.
    static func displayKeys(order: [String], held: Set<String>, onRow: [String]) -> [String] {
        let present = Set(onRow)
        let remembered = order.filter { present.contains($0) || held.contains($0) }
        let seen = Set(order)
        return remembered + onRow.filter { !seen.contains($0) }
    }

    func keys(onRow: [String]) -> [String] {
        Self.displayKeys(order: order, held: held, onRow: onRow)
    }

    /// Fix the current places, before an edit moves or removes a token.
    mutating func remember(onRow: [String]) {
        for key in onRow where !order.contains(key) { order.append(key) }
    }

    /// Keep drawing `key` whether or not the row carries it.
    mutating func hold(_ key: String) {
        held.insert(key)
        remember(onRow: [key])
    }

    /// The remove control: the field goes, and its place with it.
    mutating func forget(_ key: String) {
        held.remove(key)
        order.removeAll { $0 == key }
    }
}
