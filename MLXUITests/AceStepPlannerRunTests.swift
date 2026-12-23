import Foundation
import Testing
@testable import MLXUIKit

/// MC6-7: the planner on the Run screen, through `AceStepRunModel` and the installer it is given. The stub network is `AceStepPlannerInstallTests`'.
extension AceStepPlannerInstallTests {

    /// R2: opening the screen, typing lyrics and generating download nothing. R7: once installed it is used by default, never for an instrumental song.
    @Test func theRunScreenUsesThePlannerOnlyWhenItIsInstalledAndThereAreLyrics() async throws {
        let s = try Self.setup()
        defer { try? FileManager.default.removeItem(at: s.base) }
        let seen = AceStepRunModelTests.Seen()
        let model = AceStepRunModel(planner: s.installer, generator: AceStepRunModelTests.stub(seen))
        model.vocalsEnabled = true
        model.lyrics = "hello"
        model.generate()
        await model.finished()
        #expect(Net.asked.isEmpty && s.installer.state == .notInstalled)
        #expect(seen.all.first?.usePlanner == false, "not installed: MC5's path")

        s.installer.install()
        await s.installer.finished()
        for (lyrics, toggle, want) in [("hello", true, true), ("  ", true, false), ("hello", false, false)] {
            model.lyrics = lyrics; model.usePlanner = toggle
            model.generate(); await model.finished()
            #expect(seen.all.last?.usePlanner == want, "\(lyrics) \(toggle)")
        }
        model.lyrics = "hello"; model.usePlanner = true; model.vocalsEnabled = false
        model.generate(); await model.finished()
        #expect(seen.all.last?.usePlanner == false, "the Vocals section is closed")
    }

    @Test func theRunScreenSpeaksPlainly() {
        #expect(AceStepRunModel.plannerInstallTitle == "Install planner for better singing, 1.4 GB")
        #expect(AceStepRunModel.label(for: .plan(done: 1, of: 50)) == "Planning the song…")
        let missing = AceStepRunModel.message(for: AceStepWeightsError.missingFile("acestep-5Hz-lm-0.6B/tokenizer.json"))
        #expect(missing.contains("Use planner") && !missing.contains("Reinstall ACE-Step"))
    }

    /// The booking does not move with the planner: 7.22 GB of weights x 1.10 stays under the entry's 10.9 GiB.
    @Test func thePlannerDoesNotChangeTheBooking() {
        let sizes = Dictionary(uniqueKeysWithValues: AceStepInstallTests.siblings)
        let main = AceStepInstallTests.selected().filter { $0.hasSuffix(".safetensors") }.reduce(0) { $0 + (sizes[$1] ?? 0) }
        let planner = AceStepPlannerAddOn.components.filter { $0.path.hasSuffix(".safetensors") }.reduce(Int64(0)) { $0 + $1.bytes }
        #expect(main > 5_000_000_000 && Double(Int64(main) + planner) * 1.10 < 10.9 * 1_073_741_824)
    }
}
