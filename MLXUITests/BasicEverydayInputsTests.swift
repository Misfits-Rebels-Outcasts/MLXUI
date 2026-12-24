import Testing
import Foundation
import AVFoundation
import CryptoKit
@testable import MLXUIKit

/// BV-3 (`RSI/DelegateBasicEverydayBacklog.md`): the sample inputs for Basic flows 21-25 materialise from the built bundle
/// under their bare names, with the pinned bytes.
struct BasicEverydayInputsTests {
    static let flowIDs = ["21-EditAPhoto", "22-CleanUpRecording", "23-FindThePassage", "24-WhoSpokeWhen", "25-ForecastSales"]

    @MainActor private func prepared(_ flowID: String) throws -> (dir: URL, ws: FlowWorkspace, cleanup: URL) {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("bv3-\(UUID().uuidString)")
        let ws = try #require(FlowWorkspace(root: root))
        try ws.prepare(flowID: flowID, sourceDir: try #require(GalleryLoader.resourcesDirectory),
                       bundledAssets: GalleryLoader.bundledAssets(flowID: flowID))
        return (ws.directory(for: flowID), ws, root)
    }

    @MainActor private func sample(_ flowID: String, _ name: String) throws -> Data {
        let p = try prepared(flowID); defer { try? FileManager.default.removeItem(at: p.cleanup) }
        return try Data(contentsOf: p.dir.appendingPathComponent(name))
    }

    private func sha(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    static let handbook = """
        # Working hours
        The office is open from 8 in the morning until 6 in the evening. Core hours, when everyone should be reachable, are 10 to 3.

        # Working from home
        You can work from home up to two days a week. Agree the days with your manager and add them to the team calendar.

        # Travel and expenses
        Pay for rail journeys yourself and keep the receipt. Send it to finance within 30 days and the full cost is reimbursed with your next salary.

        # Season ticket loan
        After your probation you can borrow the price of a yearly travel pass. The loan is repaid from your salary over ten months.

        # Sick leave
        Tell your manager before 10 on the first day. A doctor's note is needed from the fourth day.

        # Visitors
        Sign visitors in at the front desk and stay with them while they are in the building.

        # Lost property
        Found items go to the front desk. Anything not collected after 60 days is given to charity.

        """

    static let monthlySales = """
        month,sales
        2023-01,4320
        2023-02,4165
        2023-03,4770
        2023-04,4925
        2023-05,5110
        2023-06,5335
        2023-07,5580
        2023-08,5515
        2023-09,5260
        2023-10,5255
        2023-11,5730
        2023-12,6435
        2024-01,4860
        2024-02,4705
        2024-03,5310
        2024-04,5465
        2024-05,5650
        2024-06,5875
        2024-07,6120
        2024-08,6055
        2024-09,5800
        2024-10,5795
        2024-11,6270
        2024-12,6975
        2025-01,5400
        2025-02,5245
        2025-03,5850
        2025-04,6005
        2025-05,6190
        2025-06,6415
        2025-07,6660
        2025-08,6595
        2025-09,6340
        2025-10,6335
        2025-11,6810
        2025-12,7515

        """

    @Test @MainActor func flow21MaterialisesThePhotoByteIdenticalToFlowSix() throws {
        let photo = try sample("21-EditAPhoto", "photo.jpg")
        #expect(photo == (try sample("6-CutOutSubject", "photo.jpg")))
        #expect(sha(photo) == BasicExpansionInputsTests.kittenSHA)
    }

    @Test @MainActor func flows23And25MaterialiseTheirTextsExactly() throws {
        #expect(String(decoding: try sample("23-FindThePassage", "handbook.md"), as: UTF8.self) == Self.handbook)
        #expect(String(decoding: try sample("25-ForecastSales", "monthly-sales.csv"), as: UTF8.self) == Self.monthlySales)
    }

    /// 16 kHz mono 16-bit PCM and nothing else in the file: a 44-byte header, then samples, so no metadata chunk can hide.
    @Test(arguments: [("22-CleanUpRecording", "noisy-memo.wav", "294248804e73ab68ae66d027b5aa86d3433f6cf0e3ec9e202756da1cfb08c03f"),
                      ("24-WhoSpokeWhen", "meeting.wav", "4ea3107d86b6bfe8e4ebcde076f27dde4310b08c7d5588d30b57584e9e36240f")])
    @MainActor func theRecordingsAreCleanSmallWavs(flowID: String, name: String, expected: String) throws {
        let p = try prepared(flowID); defer { try? FileManager.default.removeItem(at: p.cleanup) }
        let url = p.dir.appendingPathComponent(name)
        let data = try Data(contentsOf: url)
        #expect(sha(data) == expected)
        #expect(data.count < 2_000_000)
        let file = try AVAudioFile(forReading: url)
        #expect(file.fileFormat.sampleRate == 16000 && file.fileFormat.channelCount == 1)
        #expect(Int(file.length) * 2 + 44 == data.count, "only the header and the samples")
    }

    @Test @MainActor func noMissingInputBannerForAnyOfTheFiveAfterPrepare() throws {
        for flowID in Self.flowIDs {
            let p = try prepared(flowID); defer { try? FileManager.default.removeItem(at: p.cleanup) }
            let advisory = FlowInputAdvisory.advisory(for: try GalleryLoader.loadDocument(flowID: flowID),
                                                      scope: FlowScope(identity: flowID, workspace: p.ws, locationID: flowID))
            #expect(advisory == nil, "\(flowID): \(advisory?.reason ?? "")")
        }
    }
}
