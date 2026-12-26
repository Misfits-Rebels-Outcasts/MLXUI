import Testing
import Foundation
@testable import MLXUIKit

/// Covers CFM-R2-1: the `TaskCatalog` data port of `catflow-mlx/src/catflow/catalog/tasks.py`
/// (CATALOG 106 + DECIDER_TASKS 6 = allTasks 112) and `catalog/families.py`. Counts,
/// histogram, and the ten spot-checks are verified against the Python by running the same
/// queries through `catflow/catalog/tasks.py`. See `RSI/DelegateMergeBacklog.md` CFM-R2-1.
struct CatFlowTaskCatalogTests {

    // MARK: - Counts

    @Test func catalogCounts() {
        // PF-9 (SPEC-Q252, owner ruling 2026-11-18): the `Redact` text task joins CATALOG (+1, a `.model` task), 114 → 115 (`allTasks` 120 → 121, `.model` 46 → 47).
        // FA-6 (issue #13 decision 8): the `Align` row joins the catalog (+1, a `.model` task), 115 → 116 (`allTasks` 121 → 122, `.model` 47 → 48), rebased onto PF (trap 8).
        // Reconstruct Splat adds one model task. AM-W: Reconstruct Mesh adds one more, 117 → 118 (`allTasks` 123 → 124).
        // CH-9 (issue #15 decision 9): + Forecast, a model task, 118 → 119 (`allTasks` 124 → 125).
        // Isolate Vocals (SPEC-Q282), a model task, 119 → 120 (`allTasks` 125 → 126).
        // Remove Background (SPEC-Q283), a model task, 120 → 121 (`allTasks` 126 → 127).
        // Remove Silence (SPEC-Q284), a model task, 121 → 122 (`allTasks` 127 → 128).
        // Vectorize Image (SPEC-Q285), a model task, 122 → 123 (`allTasks` 128 → 129).
        // Erase Object (SPEC-Q286), a model task, 123 → 124 (`allTasks` 129 → 130).
        // Colorize Image (SPEC-Q287), a model task, 124 → 125 (`allTasks` 130 → 131).
        // Denoise Photo (SPEC-Q288), a model task, 125 → 126 (`allTasks` 131 → 132).
        // Detect Objects (SPEC-Q290), a model task, 126 → 127 (`allTasks` 132 → 133).
        // Flatten Page (SPEC-Q291), a model task, 127 → 128 (`allTasks` 133 → 134).
        #expect(TaskCatalog.catalog.count == 128)  // ER-11: + Stage Print; ER-10: + Identify Speakers, Clean Audio; ER-7: + Save File, Replace; ER-8: + Make PDF; ER-9: + Read/Make Barcode
        #expect(TaskCatalog.deciderTasks.count == 6)
        #expect(TaskCatalog.allTasks().count == 134)
    }

    @Test func noDuplicateTaskNames() {
        let names = TaskCatalog.allTasks().map(\.name)
        #expect(Set(names).count == names.count)
    }

    // MARK: - Class histogram (verified against the Python)

    @Test func classHistogram() {
        let histogram = Dictionary(grouping: TaskCatalog.allTasks(), by: \.taskClass)
            .mapValues(\.count)
        // PF-9: `Redact` is a `.model` task, 46 → 47. FA-6 (issue #13 decision 8): `Align` is a `.model` task, 47 → 48.
        #expect(histogram == [
            .instant: 60,  // ER-7: + Save File, Replace; ER-8: + Make PDF; ER-9: + 2 barcodes
             .model: 60, .net: 5, .trigger: 3,  // AM-W: + Reconstruct Mesh; CH-9: + Forecast; + Isolate Vocals, Remove Background, Remove Silence, Vectorize Image, Erase Object, Colorize Image, Denoise Photo, Detect Objects, Flatten Page
            .human: 2, .staged: 3, .agent: 1,
        ])
    }

    @Test func decidersAreModelClassHeldSeparately() {
        let deciderNames = Set(TaskCatalog.deciderTasks.keys)
        #expect(deciderNames == ["Classify", "Decide", "Gate", "Judge", "Score", "Think"])
        // Deciders are model tasks, but not in CATALOG.
        for name in deciderNames {
            #expect(TaskCatalog.deciderTasks[name]?.taskClass == .model)
            #expect(TaskCatalog.catalog[name] == nil)
        }
    }

    // MARK: - Spot-checks (from the backlog; expected values from the Python)

    @Test func spotCheckReadAudio() {
        let d = try! #require(TaskCatalog.get("Read Audio"))
        #expect(d.accepts == .single(.file))
        #expect(d.gives == .single(.audio))
        #expect(d.taskClass == .instant)
        #expect(d.refKind == .tool)
        #expect(d.refName == "tools.files.read_audio")
    }

    @Test func spotCheckSaveText() {
        let d = try! #require(TaskCatalog.get("Save Text"))
        #expect(d.accepts == .anyKind)
        #expect(d.gives == .single(.status))
        #expect(d.taskClass == .instant)
    }

    @Test func spotCheckStoreIndex() {
        let d = try! #require(TaskCatalog.get("Store Index"))
        #expect(d.accepts == .tupleOf([.text, .vector]))
        #expect(d.gives == .single(.index))
        #expect(d.taskClass == .instant)
    }

    @Test func spotCheckSplit() {
        let d = try! #require(TaskCatalog.get("Split"))
        #expect(d.accepts == .single(.text))
        #expect(d.gives == .listOf(.text))
        #expect(d.taskClass == .instant)
    }

    @Test func spotCheckTemplate() {
        let d = try! #require(TaskCatalog.get("Template"))
        #expect(d.accepts == .listOf(.text))
        #expect(d.gives == .single(.text))
        #expect(d.taskClass == .instant)
    }

    @Test func spotCheckSummarizeIsFrameBacked() {
        let d = try! #require(TaskCatalog.get("Summarize"))
        #expect(d.accepts == .single(.text))
        #expect(d.gives == .single(.text))
        #expect(d.taskClass == .model)
        #expect(d.refKind == .frame)
        #expect(d.refName == "frames/Summarize.frame.txt")
    }

    @Test func spotCheckTranscribe() {
        let d = try! #require(TaskCatalog.get("Transcribe"))
        #expect(d.accepts == .single(.audio))
        #expect(d.gives == .single(.text))
        #expect(d.taskClass == .model)
        #expect(d.refKind == .engine)
        #expect(d.refName == "engines.asr.transcribe")
    }

    /// FA-6 (issue #13 decision 8): audio + text in, a table out, served through the already-allowed `engines.asr.`
    /// prefix.
    @Test func spotCheckAlign() {
        let d = try! #require(TaskCatalog.get("Align"))
        #expect(d.accepts == .tupleOf([.audio, .text]))
        #expect(d.gives == .single(.table))
        #expect(d.taskClass == .model)
        #expect(d.refKind == .engine)
        #expect(d.refName == "engines.asr.align")
        #expect(TaskModels.isServedByExecutor("Align"), "engines.asr. is already a served prefix")
        #expect(TaskFamilies.family(of: "Align") == "Audio, image, video")
    }

    @Test func spotCheckSpeak() {
        let d = try! #require(TaskCatalog.get("Speak"))
        #expect(d.accepts == .single(.text))
        #expect(d.gives == .single(.audio))
        #expect(d.taskClass == .model)
        #expect(d.refKind == .engine)
    }

    @Test func spotCheckSegment() {
        let d = try! #require(TaskCatalog.get("Segment"))
        #expect(d.accepts == .single(.image))
        #expect(d.gives == .single(.image))
        #expect(d.taskClass == .model)
        #expect(d.refKind == .engine)
    }

    @Test func spotCheckGate() {
        let d = try! #require(TaskCatalog.get("Gate"))
        #expect(d.accepts == .anyKind)
        #expect(d.gives == .sameAsInput)
        #expect(d.taskClass == .model)
        #expect(d.refKind == .frame)
        #expect(d.refName == "frames/Gate.frame.txt")
    }

    @Test func unknownTaskIsNil() {
        #expect(TaskCatalog.get("Nope") == nil)
    }

    // MARK: - Families (catalog/families.py)

    @Test func familiesCoverEveryTask() {
        let allNames = Set(TaskCatalog.allTasks().map(\.name))
        let familyTasks = Set(TaskFamilies.families.values.flatMap { $0 })
        #expect(familyTasks == allNames, "every task must belong to exactly one family")
    }

    @Test func familyOfKnownAndUnknown() {
        #expect(TaskFamilies.family(of: "Summarize") == "Language models")
        #expect(TaskFamilies.family(of: "Read Audio") == "Files")
        #expect(TaskFamilies.family(of: "Web Search") == "Networked tools")
        #expect(TaskFamilies.family(of: "Nope") == nil)
    }
}
