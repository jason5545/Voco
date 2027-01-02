import CryptoKit
import Foundation
import SwiftData
import Testing
@testable import Voco

struct PronunciationReviewTests {
    typealias Snapshot = PronunciationReview.Snapshot
    let token = UUID()
    let audio = UUID().uuidString + ".wav"

    func sample(_ text: String = "今天，公圓散步。", converted: String? = nil, id: UUID = UUID()) -> Snapshot {
        .init(row: id, audio: audio, first: text, source: text, converted: converted ?? text, pinyin: nil,
              processed: text, cleaned: text, normalized: nil, selected: nil, displayed: text, enhanced: nil, text: text)
    }

    func reply(_ edits: [String: Any] = [:]) throws -> Data {
        var body: [String: Any] = [
            "version": 1, "token": token.uuidString, "requestSHA": "abc",
            "reviewOnly": true, "trainable": false, "autoApply": false, "execute": false,
            "evidence": "acoustic", "agreeingHeads": 3, "before": "公圓", "after": "公園", "offset": 3
        ]
        body.merge(edits) { _, new in new }
        return try JSONSerialization.data(withJSONObject: body)
    }

    func review(_ snapshot: Snapshot, _ edits: [String: Any] = [:]) throws -> PronunciationReview? {
        PronunciationReview.verified(try reply(edits), for: snapshot, token: token, requestSHA: "abc")
    }

    @Test func onlyTheSupportedSpanChanges() throws {
        let original = sample()
        let suggestion = try #require(try review(original))
        #expect(suggestion.suggestion == "今天，公園散步。")
        #expect(original.text == "今天，公圓散步。")
        let partial: [String: Any] = ["evidence": "anchored", "before": "圓", "after": "園", "offset": 4]
        #expect(try review(original, partial)?.suggestion == suggestion.suggestion)
        #expect(try review(sample("今天，公圓。"), partial) == nil)
    }

    @Test func rejectsMalformedOrUnboundResponses() throws {
        for edit: [String: Any] in [
            ["version": 2], ["token": UUID().uuidString], ["requestSHA": "stale"], ["offset": 2],
            ["offset": -1], ["before": "公園"], ["after": "公園內"], ["after": "公圓"],
            ["after": "公？"], ["after": "公\n"], ["after": "公園\u{FE0F}"], ["evidence": "guess"],
            ["agreeingHeads": 2], ["trainable": true], ["reviewOnly": false], ["execute": true],
            ["autoApply": true], ["paste": "test"], ["agreeingHeads": "3"]
        ] {
            #expect(try review(sample(), edit) == nil)
        }
        #expect(PronunciationReview.verified(Data("{".utf8), for: sample(), token: token, requestSHA: "abc") == nil)
    }

    @Test func protectsSensitiveChangesAndAmbiguousAlignment() throws {
        for text in ["今天，公圓公圓。", "今天，公圓……", "今天，公圓，", "今天，公圓—", "今天，公圓全部 刪除"] {
            #expect(try review(sample(text)) == nil)
        }
        #expect(try review(sample(converted: "明天，公圓散步。")) == nil)
        for word in ["刪除", "不去", "沒有", "共三", "共３", "第十", "你們", "牠們", "它們", "她說", "我去"] {
            #expect(try review(sample(), ["after": word]) == nil)
            #expect(try review(sample("今天，" + word + "散步。"), ["before": word]) == nil)
        }
    }

    func mailbox(timeout: Duration = .seconds(3)) throws -> PronunciationMailbox {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        for dir in [root, root.appendingPathComponent("queue"), root.appendingPathComponent("replies")] {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false,
                                                    attributes: [.posixPermissions: 0o700])
        }
        try Data("test data".utf8).write(to: root.appendingPathComponent(audio))
        return .init(root: root, recordings: root, timeout: timeout)
    }

    func waitForRequest(_ box: PronunciationMailbox) async throws -> URL {
        let queue = box.root.appendingPathComponent("queue")
        for _ in 0..<200 {
            if let item = try FileManager.default.contentsOfDirectory(at: queue, includingPropertiesForKeys: nil)
                .first(where: { $0.pathExtension == "request" }) { return item }
            try await Task.sleep(for: .milliseconds(10))
        }
        throw CocoaError(.fileReadUnknown)
    }

    @Test func missingListenerTimeoutAndUnsafeDirectory() async throws {
        let box = try mailbox(timeout: .milliseconds(50))
        defer { try? FileManager.default.removeItem(at: box.root) }
        await #expect(throws: CocoaError.self) { try await box.review(sample(), token: token) }
        #expect(try FileManager.default.contentsOfDirectory(atPath: box.root.appendingPathComponent("queue").path).isEmpty)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: box.root.path)
        #expect(!box.installed)
        await #expect(throws: CocoaError.self) { try await box.review(sample(), token: token) }
    }

    @Test func changedAudioRejectsOtherwiseValidReply() async throws {
        let box = try mailbox()
        defer { try? FileManager.default.removeItem(at: box.root) }
        let task = Task { try await box.review(sample(), token: token) }
        let path = try await waitForRequest(box)
        let sha = SHA256.hash(data: try Data(contentsOf: path)).map { String(format: "%02x", $0) }.joined()
        try Data("changed".utf8).write(to: box.root.appendingPathComponent(audio))
        try reply(["requestSHA": sha]).write(to: box.root.appendingPathComponent("replies/\(token).answer"), options: .atomic)
        await #expect(throws: CocoaError.self) { try await task.value }
    }

    @MainActor @Test func explicitChoiceOnlyAndNoTrainingOrRewrite() async throws {
        let box = try mailbox()
        defer { try? FileManager.default.removeItem(at: box.root) }
        let suite = UUID().uuidString
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let reviews = PronunciationReviews(mailbox: box, defaults: defaults)
        let store = try ModelContainer(for: Transcription.self, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        let text = sample().text
        let row = Transcription(text: text, duration: 1, audioFileURL: box.root.appendingPathComponent(audio).absoluteString,
                                rawTranscript: text, finalPastedText: text, pasteCommandPosted: true)
        row.transcriptionStatus = TranscriptionStatus.completed.rawValue
        store.mainContext.insert(row)
        try store.mainContext.save()
        let priorFeedback = row.correctionFeedbackJSON
        let snapshot = sample(id: row.id)
        #expect(!reviews.enabled)
        reviews.submit(snapshot, for: row)
        reviews.enabled = true
        reviews.submit(snapshot, for: row)
        let pending = try await waitForRequest(box)
        reviews.enabled = false
        for _ in 0..<100 where FileManager.default.fileExists(atPath: pending.path) {
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(!FileManager.default.fileExists(atPath: pending.path))
        #expect(reviews.suggestion(for: row) == nil)
        reviews.enabled = true
        reviews.submit(snapshot, for: row)
        let request = try await waitForRequest(box)
        let id = request.deletingPathExtension().lastPathComponent
        let hash = SHA256.hash(data: try Data(contentsOf: request)).map { String(format: "%02x", $0) }.joined()
        try reply(["token": id, "requestSHA": hash]).write(to: box.root.appendingPathComponent("replies/\(id).answer"), options: .atomic)
        for _ in 0..<150 where reviews.suggestion(for: row) == nil { try await Task.sleep(for: .milliseconds(10)) }
        let candidate = try #require(reviews.suggestion(for: row))
        let receipt = box.root.appendingPathComponent("queue/\(id).decision")
        #expect(!FileManager.default.fileExists(atPath: receipt.path))
        row.finalPastedText = "edited"
        #expect(reviews.suggestion(for: row) == nil)
        #expect(!reviews.decide(.acceptedCopy, review: candidate, row: row, copy: { _ in Issue.record("stale"); return true }))
        row.finalPastedText = text
        #expect(!reviews.decide(.acceptedCopy, review: candidate, row: row, copy: { _ in false }))
        var copies: [String] = []
        #expect(reviews.decide(.acceptedCopy, review: candidate, row: row, copy: { copies.append($0); return true }))
        #expect(copies == ["今天，公園散步。"])
        #expect(!reviews.decide(.repeated, review: candidate, row: row))
        for _ in 0..<100 where !FileManager.default.fileExists(atPath: receipt.path) { try await Task.sleep(for: .milliseconds(10)) }
        let event = try JSONDecoder().decode([String: String].self, from: Data(contentsOf: receipt))
        #expect(event == ["token": id, "requestSHA": hash, "decision": "acceptedCopy"])
        #expect(row.text == text && row.finalPastedText == text && row.rawTranscript == text)
        #expect(row.correctionFeedbackJSON == priorFeedback && row.correctionFeedback.isEmpty)
    }
}

extension PronunciationReviewTests {
    private func automaticSample(_ text: String = "今天去公圓散步。") -> Snapshot {
        .init(row: UUID(), audio: audio, first: text, source: text, converted: text, pinyin: text,
              processed: text, cleaned: text, normalized: text, selected: text, displayed: text,
              enhanced: nil, text: text)
    }

    private func proof(_ edits: [String: Any] = [:], context: [String: Any] = [:]) throws -> Data {
        let support: [String: Any] = ["left": "今天去公", "right": "散步", "days": 5, "opposingDays": 1,
                                      "frames": [[12, 17], [13, 18], [13, 17]]]
        let fields: [String: Any] = ["version": 2, "autoApply": true, "reviewOnly": false,
                                     "evidence": "anchored", "before": "圓", "after": "園", "offset": 4,
                                     "support": support.merging(context) { _, new in new }]
        return try reply(fields.merging(edits) { _, new in new })
    }

    private func verifiedProof(_ data: Data, text: String = "今天去公圓散步。") -> PronunciationReview? {
        PronunciationReview.verified(data, for: automaticSample(text), token: token, requestSHA: "abc", beforePaste: true)
    }

    @Test func firstOccurrenceRequiresIndependentTimeAndContextSupport() throws {
        let data = try proof()
        #expect(verifiedProof(data)?.suggestion == "今天去公園散步。")
        #expect(PronunciationReview.verified(data, for: automaticSample(), token: token, requestSHA: "abc") == nil)
        #expect(try verifiedProof(reply()) == nil)
        for change: [String: Any] in [
            ["days": 2], ["days": 3, "opposingDays": 1], ["opposingDays": -1], ["opposingDays": 2],
            ["frames": [[1, 6], [3, 8]]], ["frames": [[1, 6], [2, 7], [5, 10]]],
            ["frames": [[1, 6], [1, 1], [1, 6]]], ["frames": [[-1, 2], [0, 3], [0, 3]]],
            ["frames": [[1], [2], [3]]], ["left": "昨天去公"], ["right": "散心"], ["source": "unverified"]
        ] {
            #expect(try verifiedProof(proof(context: change)) == nil)
        }
        for change: [String: Any] in [
            ["agreeingHeads": 2], ["version": 1], ["execute": true], ["trainable": true],
            ["reviewOnly": true], ["autoApply": false], ["evidence": "syllables"], ["paste": "override"],
            ["after": "不"], ["after": "我"], ["after": "四"], ["after": "園區"], ["offset": 1]
        ] {
            #expect(try verifiedProof(proof(change)) == nil)
        }
        for text in ["今天去公圓散步，花圓也去", "今天去公圓散步……", "今天去公圓散步，全部刪除", "今天去公圓散步，這是錯字", "今天去公圓散步，走 2 圈"] {
            #expect(verifiedProof(data, text: text) == nil)
        }
        #expect(try verifiedProof(proof(context: ["left": "今天不去"]), text: "今天不去圓散步。") == nil)
    }

    @Test func shortWordsRequireTheWholeUtterance() throws {
        let data = try proof(["evidence": "phonetic", "offset": 2], context: ["left": "到公"])
        #expect(verifiedProof(data, text: "到公圓散步。")?.suggestion == "到公園散步。")
        #expect(verifiedProof(data, text: "到公圓散步之後。") == nil)
        #expect(verifiedProof(data, text: "到公圓。") == nil)
    }

    @Test func expiredProbeCannotAffectLaterDelivery() async throws {
        let box = try mailbox()
        defer { try? FileManager.default.removeItem(at: box.root) }
        let deadline = ContinuousClock.now + .milliseconds(25)
        await #expect(throws: CocoaError.self) {
            try await box.review(automaticSample(), token: token, pasteDeadline: deadline)
        }
        #expect(try FileManager.default.contentsOfDirectory(atPath: box.root.appendingPathComponent("queue").path).isEmpty)
        try proof().write(to: box.root.appendingPathComponent("replies/\(token).answer"))
        let late = try await box.review(automaticSample(), token: token, pasteDeadline: deadline)
        #expect(late == nil)
    }
}

extension PronunciationReviewTests {
    @Test func mixedSpanRequiresSoundAndBoundaries() throws {
        let text = "請看貝塔版本。"
        let fields: [String: Any] = ["evidence": "mixed", "before": "貝塔", "after": " Beta ", "offset": 2]
        let extra: [String: Any] = [
            "left": "看", "right": "版本", "witnessDays": 2,
            "forms": ["beta","beta","beto"], "sounds": ["beta","beta","beto"],
            "units": [[[12,17,12]], [[13,18,13]], [[13,17,13]]]
        ]
        #expect(try verifiedProof(proof(fields, context: extra), text: text)?.suggestion == "請看 Beta 版本。")
        for value in [" Beta!", " Beta", " Beta Gamma ", " B2 ", " BET "] {
            #expect(try verifiedProof(proof(fields.merging(["after": value]) { _, n in n }, context: extra), text: text) == nil)
        }
        for bad: [String: Any] in [
            ["witnessDays": 1], ["days": 2], ["forms": ["beta","beto","beto"]],
            ["sounds": ["beta","beta","solo"]], ["units": [[[12,17,20]], [[13,18,13]], [[13,17,13]]]]
        ] {
            #expect(try verifiedProof(proof(fields, context: extra.merging(bad) { _, n in n }), text: text) == nil)
        }
    }

    @Test func phraseMustAlignEverySyllableAndPreserveNumbers() throws {
        let fields: [String: Any] = ["evidence":"phrase", "before":"絲期", "after":"司機", "offset":2]
        let extra: [String: Any] = [
            "left":"位", "right":"到了", "witnessDays": 3, "frames": Array(repeating: [12,21], count: 3),
            "forms": Array(repeating: "司機", count: 3), "sounds": Array(repeating:"ㄙ/ㄐㄧ",count:3),
            "units": Array(repeating: [[12,16,13],[17,21,18]], count:3)
        ]
        let text = "那位絲期到了"
        #expect(try verifiedProof(proof(fields, context: extra.merging(["right":"到"]) { _, n in n }), text: text)?.suggestion == "那位司機到了")
        for bad: [String: Any] in [
            ["units": [[[12,16,13],[17,21,18]], [[12,16,13],[17,21,18]], [[12,13,12],[14,21,18]]]],
            ["forms": ["司機","司機","絲期"]]
        ] {
            #expect(try verifiedProof(proof(fields, context: extra.merging(["right":"到"]) { _, n in n }.merging(bad) { _, n in n }), text: text) == nil)
        }
        let numbered: [String: Any] = ["evidence":"attested", "before":"二目", "after":"三木", "offset":2]
        let numbers = extra.merging(["left":"這是","right":"的編號","forms":["木","木","木"]]) { _, n in n }
        #expect(try verifiedProof(proof(numbered, context: numbers), text: "這是二目的編號") == nil)
    }
}
