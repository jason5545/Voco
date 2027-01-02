import AppKit
import CryptoKit
import Foundation
import SwiftData

/// A review can only describe a single, unambiguous difference in a single dictation.
/// The client never accepts a replacement sentence, a command or an executable path.
struct PronunciationReview: Equatable, Sendable {
    let token: UUID
    let requestSHA: String
    let snapshot: Snapshot
    let before: String
    let after: String

    var suppressionID: String {
        PronunciationMailbox.digest(Data((before + "\0" + after).utf8))
    }

    var suggestion: String { snapshot.text.replacingOccurrences(of: before, with: after) }

    struct Snapshot: Codable, Equatable, Sendable {
        let row: UUID
        let audio: String
        let first: String
        let source: String
        let converted: String
        let pinyin: String?
        let processed: String
        let cleaned: String
        let normalized: String?
        let selected: String?
        let displayed: String
        let enhanced: String?
        let text: String

        @MainActor func matches(_ transcription: Transcription, delivered: Bool = true, expected: String? = nil) -> Bool {
            guard transcription.modelContext != nil, !transcription.isDeleted,
                  transcription.transcriptionStatus == TranscriptionStatus.completed.rawValue,
                  transcription.id == row, delivered ? transcription.pasteCommandPosted == true : transcription.pasteCommandPosted == nil,
                  transcription.sourceTranscriptionID == nil,
                  let path = transcription.audioFileURL, let url = URL(string: path), url.isFileURL,
                  url.lastPathComponent == audio else { return false }
            return transcription.rawTranscript == first && transcription.normalizedTranscript == normalized
                && transcription.selectedCandidate == selected && transcription.text == displayed
                && transcription.enhancedText == enhanced && transcription.finalPastedText == (expected ?? text)
        }

        var eligible: Bool {
            let stages = [first, source, converted, pinyin, processed, cleaned, normalized,
                          selected, displayed, enhanced, text].compactMap { $0 }
            return !first.isEmpty && !source.isEmpty && !converted.isEmpty && !cleaned.isEmpty
                && text.count >= 2 && text.count <= 256 && text.contains(where: \.isCJK)
                && stages.allSatisfy { $0.utf8.count <= 2048 && !Self.unsafe($0) }
        }

        static func unsafe(_ text: String) -> Bool {
            let compact = text.filter { $0.isLetter || $0.isNumber }
            return compact.contains("刪除") || compact.contains("\u{5220}除")
                || text.contains("…") || text.contains("...") || text.contains("\0")
                || ["-", "—", "，", "、", "："].contains(String(text.trimmingCharacters(in: .whitespacesAndNewlines).suffix(1)))
        }
    }

    struct Support: Codable {
        let left: String
        let right: String
        let days: Int
        let opposingDays: Int
        let frames: [[Int]]
        let forms: [String]?
        let sounds: [String]?
        let units: [[[Int]]]?
        let witnessDays: Int?

        /// 每個音節都要有三路同一時間的證據，不能只讓整個詞的首尾碰到。
        func verifiesWord(_ old: String, _ new: String, kind: String, protected: String) -> Bool {
            guard let forms, let sounds, let units, let witnessDays, forms.count == 3,
                  sounds.count == 3, units.count == 3, days >= 4, (1...100_000).contains(witnessDays),
                  (2...4).contains(old.count), old.allSatisfy({ $0.isCJK && $0.unicodeScalars.count == 1 })
            else { return false }
            let length = kind == "mixed" ? 1 : old.count
            for (i, slots) in units.enumerated() {
                guard slots.count == length, slots.allSatisfy({ u in
                    u.count == 3 && u[0] >= 0 && u[0] <= u[2] && u[2] < u[1] && u[1] <= 1600
                }), frames[i] == [slots[0][0], slots[length - 1][1]],
                    zip(slots, slots.dropFirst()).allSatisfy({ (0...6).contains($1[0] - $0[1]) })
                else { return false }
            }
            for j in 0..<length {
                let starts = units.map { $0[j][0] }, ends = units.map { $0[j][1] }
                guard (ends.min()! - starts.max()!) * 5 >= (ends.max()! - starts.min()!) * 3 else { return false }
            }
            if kind == "mixed" {
                func latin(_ word: String) -> Bool {
                    (2...16).contains(word.count) && word.allSatisfy { $0.isASCII && $0.isLetter }
                }
                let term = String(new.dropFirst().dropLast())
                guard left.count == 1, right.count == 2, !old.contains(where: protected.contains),
                      latin(term), new == " " + term + " ", (forms + sounds).allSatisfy(latin) else { return false }
                let target = term.lowercased()
                let exact = forms.indices.filter { forms[$0] == target && sounds[$0] == target }
                guard exact.count >= 2 else { return false }
                for i in forms.indices where !exact.contains(i) {
                    guard witnessDays >= 2, forms[i].replacingOccurrences(of: "ck", with: "c") == sounds[i],
                          sounds[i].count == target.count, zip(sounds[i], target).filter({ $0 != $1 }).count == 1
                    else { return false }
                }
                return true
            }
            guard old.count == new.count, new.allSatisfy({ $0.isCJK && $0.unicodeScalars.count == 1 }),
                  sounds.allSatisfy({ line in
                      let parts = line.split(separator: "/", omittingEmptySubsequences: false)
                      return parts.count == length && parts.allSatisfy {
                          (1...3).contains($0.count) && $0.allSatisfy { ("ㄅ"..."ㄩ").contains($0) }
                      }
                  }) else { return false }
            let changes = zip(old, new).filter { $0 != $1 }
            guard changes.allSatisfy({ !protected.contains($0) && !protected.contains($1) }) else { return false }
            if kind == "phrase" {
                return left.count == 1 && right.count == 1 && witnessDays >= 2 && changes.count >= 2 &&
                    !(old + new).contains(where: protected.contains) && forms.allSatisfy { $0 == new } &&
                    Set(sounds).count == 1
            }
            let digits = "零〇兩一二三四五六七八九十百千萬億兆壹貳參肆伍陸柒捌玖拾佰仟半幾"
            guard kind == "attested", left.count == 2, right.count == 3, changes.count == 1,
                  old.contains(where: digits.contains),
                  !(old + new).contains(where: { protected.contains($0) && !digits.contains($0) }),
                  forms.allSatisfy({ $0.count == 1 && $0.first?.isCJK == true }),
                  forms.filter({ $0 == String(changes[0].1) }).count >= 2,
                  let changed = zip(old, new).enumerated().first(where: { $0.element.0 != $0.element.1 })?.offset
            else { return false }
            let phonemes = sounds.map { $0.split(separator: "/") }
            return (0..<length).allSatisfy { i in
                Set(phonemes.map { $0[i] }).count <= (i == changed ? 1 : 2)
            }
        }

        func verifies(_ text: String, span: Range<String.Index>, evidence: String) -> Bool {
            guard (3...100_000).contains(days), (0...1).contains(opposingDays), days >= 4 * opposingDays,
                  !left.isEmpty, !right.isEmpty, (left + right).allSatisfy(\.isCJK),
                  text[..<span.lowerBound].hasSuffix(left), text[span.upperBound...].hasPrefix(right),
                  frames.count == 3, frames.allSatisfy({ pair in
                      pair.count == 2 && (0...1600).contains(pair[0]) && (1...1600).contains(pair[1])
                          && pair[0] < pair[1]
                  }) else { return false }
            let local = text[..<span.lowerBound].suffix(4) + text[span.upperBound...].prefix(3)
            guard !local.contains(where: { "不沒無勿別莫非否未毋甭".contains($0) || $0.isWholeNumber && $0.isASCII }),
                  !text.contains(where: { "「」『』“”\"".contains($0) }),
                  !["錯字", "寫成", "聽成", "辨識成", "打成", "改成", "反例", "字面", "不要改", "原文", "意思是", "拼成"]
                    .contains(where: text.contains) else { return false }
            let overlap = frames.map { $0[1] }.min()! - frames.map { $0[0] }.max()!
            let longest = frames.map { $0[1] - $0[0] }.max()!
            guard overlap * 5 >= longest * 3 else { return false }
            switch evidence {
            case "mixed", "attested", "phrase": return true
            case "anchored": return (3...4).contains(left.count) && right.count == 2
            case "acoustic", "phonetic":
                let word = left + text[span] + right
                return (4...5).contains(word.count) && text.filter { $0.isLetter || $0.isNumber } == word
            default: return false
            }
        }
    }

    struct Reply: Codable {
        let version: Int
        let token: UUID
        let requestSHA: String
        let reviewOnly: Bool
        let trainable: Bool
        let autoApply: Bool
        let execute: Bool
        let evidence: String
        let agreeingHeads: Int
        let before: String
        let after: String
        let offset: Int
        let support: Support?
    }

    static func verified(_ data: Data, for snapshot: Snapshot, token: UUID, requestSHA: String, beforePaste: Bool = false) -> Self? {
        guard let reply = try? JSONDecoder().decode(Reply.self, from: data),
              let fields = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              fields.count == (beforePaste || reply.support != nil ? 13 : 12), reply.version == (beforePaste ? 2 : 1),
              reply.token == token, reply.requestSHA == requestSHA,
              reply.reviewOnly != beforePaste, !reply.trainable, reply.autoApply == beforePaste, !reply.execute,
              ["acoustic", "phonetic", "syllables", "anchored", "mixed", "attested", "phrase"].contains(reply.evidence), reply.agreeingHeads == 3,
              snapshot.eligible else { return nil }
        let old = reply.before, new = reply.after, text = snapshot.text
        let protected = "不沒\u{6CA1}無\u{65E0}勿別\u{522B}非莫否未毋甭休禁止免拒絕零〇兩\u{4E24}一二三四五六七八九十百千萬\u{4E07}億\u{4EBF}兆壹貳參肆伍陸柒捌玖拾佰仟半幾你妳他她它牠祂我您咱誰哪這那其們"
        let word = ["mixed", "attested", "phrase"].contains(reply.evidence)
        guard !old.isEmpty, old != new, let range = text.range(of: old),
              text.range(of: old, options: .backwards) == range,
              text[..<range.lowerBound].count == reply.offset else { return nil }
        if !word {
            guard (1...8).contains(old.count), old.count == new.count,
                  (old + new).allSatisfy({ $0.isCJK && $0.unicodeScalars.count == 1 && !$0.isNumber && !protected.contains($0) }),
                  beforePaste || reply.support == nil else { return nil }
        }
        if beforePaste || word {
            guard let support = reply.support,
                  (fields["support"] as? [String: Any])?.count == (word ? 9 : 5),
                  support.verifies(text, span: range, evidence: reply.evidence),
                  word ? support.verifiesWord(old, new, kind: reply.evidence, protected: protected) : old.count == 1,
                  snapshot.enhanced == nil, snapshot.first == snapshot.source,
                  snapshot.selected == snapshot.displayed, snapshot.normalized == snapshot.displayed,
                  !text.contains(where: { $0.isNewline || $0.isASCII && $0.isNumber }) else { return nil }
        } else if reply.evidence == "anchored" {
            guard old.count == 1, reply.offset >= 3, text[range.upperBound...].prefix(2).filter(\.isCJK).count == 2 else { return nil }
        } else if reply.evidence != "syllables" && old.count < 2 {
            return nil
        }
        // If cleanup, AI enhancement or context insertion changed the words, an
        // acoustic offset in one layer is no longer reliable in the other.
        let words = text.filter { $0.isLetter || $0.isNumber }
        guard [snapshot.converted, snapshot.cleaned, snapshot.displayed, snapshot.enhanced]
            .compactMap({ $0 }).allSatisfy({ $0.filter { $0.isLetter || $0.isNumber } == words })
        else { return nil }
        let review = Self(token: token, requestSHA: requestSHA, snapshot: snapshot, before: old, after: new)
        guard !Snapshot.unsafe(review.suggestion) else { return nil }
        return review
    }
}

/// Both directories are provisioned privately by the optional local listener. The app
/// neither starts a helper nor passes it a URL. A short-lived probe is independent of the post-delivery review.
struct PronunciationMailbox: Sendable {
    let root: URL
    let recordings: URL
    var timeout: Duration = .seconds(20)

    func owns(_ rowURL: String?, name: String) -> Bool {
        guard let rowURL, let url = URL(string: rowURL), url.isFileURL else { return false }
        return url.standardizedFileURL == recordings.appendingPathComponent(name).standardizedFileURL
    }

    private var queue: URL { root.appendingPathComponent("queue") }
    private var replies: URL { root.appendingPathComponent("replies") }

    var installed: Bool {
        [root, queue, replies].allSatisfy { url in
            var info = stat()
            return lstat(url.path, &info) == 0 && info.st_uid == getuid()
                && (info.st_mode & S_IFMT) == S_IFDIR && (info.st_mode & 0o077) == 0
        }
    }

    private struct Request: Encodable {
        let version: Int
        let token: UUID
        let created = Date().timeIntervalSince1970
        let wavSHA: String
        let snapshot: PronunciationReview.Snapshot
    }

    static func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private func read(_ url: URL, limit: Int) throws -> Data {
        let fd = open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { throw CocoaError(.fileReadUnknown) }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        defer { try? handle.close() }
        var info = stat()
        guard fstat(fd, &info) == 0, info.st_uid == getuid(), info.st_mode & S_IFMT == S_IFREG,
              (1...limit).contains(Int(info.st_size)),
              let data = try handle.read(upToCount: limit + 1), data.count == info.st_size
        else { throw CocoaError(.fileReadCorruptFile) }
        return data
    }

    @concurrent
    func review(_ snapshot: PronunciationReview.Snapshot, token: UUID,
                pasteDeadline: ContinuousClock.Instant? = nil) async throws -> PronunciationReview? {
        let beforePaste = pasteDeadline != nil
        let deadline = pasteDeadline ?? (ContinuousClock.now + timeout)
        guard installed else { throw CocoaError(.fileNoSuchFile) }
        guard snapshot.eligible, snapshot.audio.hasSuffix(".wav"),
              let id = UUID(uuidString: String(snapshot.audio.dropLast(4))),
              snapshot.audio == id.uuidString + ".wav" else { return nil }
        let audio = recordings.appendingPathComponent(snapshot.audio)
        let wavSHA = Self.digest(try read(audio, limit: 2_000_000))
        let payload = try JSONEncoder().encode(Request(version: beforePaste ? 2 : 1, token: token, wavSHA: wavSHA, snapshot: snapshot))
        let request = queue.appendingPathComponent(token.uuidString + (beforePaste ? ".probe" : ".request"))
        let answer = replies.appendingPathComponent(token.uuidString + ".answer")
        guard ContinuousClock.now < deadline else { return nil }
        try Task.checkCancellation()
        try payload.write(to: request, options: .atomic)
        defer {
            try? FileManager.default.removeItem(at: request)
            try? FileManager.default.removeItem(at: answer)
        }
        while ContinuousClock.now < deadline {
            try Task.checkCancellation()
            if FileManager.default.fileExists(atPath: answer.path) {
                let data = try read(answer, limit: 4096)
                if data == Data("null".utf8) { return nil }
                guard let result = PronunciationReview.verified(data, for: snapshot, token: token,
                                                                requestSHA: Self.digest(payload), beforePaste: beforePaste),
                      Self.digest(try read(audio, limit: 2_000_000)) == wavSHA,
                      ContinuousClock.now < deadline else { throw CocoaError(.fileReadCorruptFile) }
                return result
            }
            try await Task.sleep(until: min(deadline, .now + .milliseconds(beforePaste ? 3 : 100)), clock: .continuous)
        }
        throw CocoaError(.fileReadUnknown)
    }

    @concurrent
    func send(_ decision: Decision, for review: PronunciationReview) async throws {
        guard installed else { throw CocoaError(.fileWriteUnknown) }
        let event = ["token": review.token.uuidString, "requestSHA": review.requestSHA, "decision": decision.rawValue]
        try JSONEncoder().encode(event).write(to: queue.appendingPathComponent(review.token.uuidString + ".decision"),
                                             options: .atomic)
    }

    @concurrent
    func warm() async {
        guard installed, !Task.isCancelled else { return }
        try? Data().write(to: queue.appendingPathComponent(UUID().uuidString + ".warm"), options: .atomic)
    }

    @concurrent
    func posted(_ review: PronunciationReview, text: String) async throws {
        guard installed else { throw CocoaError(.fileWriteUnknown) }
        let event = ["token": review.token.uuidString, "requestSHA": review.requestSHA, "delivered": text]
        try JSONEncoder().encode(event).write(to: queue.appendingPathComponent(review.token.uuidString + ".posted"),
                                             options: .atomic)
    }

    enum Decision: String { case acceptedCopy, skipped, repeated }
}

@MainActor
final class PronunciationReviews: ObservableObject {
    static var shared = PronunciationReviews(
        mailbox: PronunciationMailbox(root: AppDirectories.data.appendingPathComponent("PronunciationReview"),
                                      recordings: AppDirectories.recordings), defaults: .standard
    )

    static let key = "VocoPronunciationReviewEnabled"
    static let automaticKey = "VocoAutomaticPronunciationCorrection"
    private static let blockedKey = "VocoBlockedPronunciationCorrections"
    private var generation = UUID()
    private var warming: Task<Void, Never>?
    private let mailbox: PronunciationMailbox
    private let defaults: UserDefaults
    private var pending = [UUID: Task<Void, Never>]()
    private var order = [UUID]()
    @Published private(set) var suggestions = [UUID: PronunciationReview]()
    @Published private(set) var unavailable = false
    @Published private(set) var applied = [UUID: PronunciationReview]()
    @Published var automatic: Bool {
        didSet {
            defaults.set(automatic, forKey: Self.automaticKey)
            updateWarmup()
        }
    }
    @Published var enabled: Bool {
        didSet {
            defaults.set(enabled, forKey: Self.key)
            if !enabled {
                pending.values.forEach { $0.cancel() }
                pending.removeAll()
                suggestions.removeAll()
                order.removeAll()
                applied.removeAll()
            }
            updateWarmup()
            unavailable = enabled && !mailbox.installed
        }
    }

    init(mailbox: PronunciationMailbox, defaults: UserDefaults) {
        self.mailbox = mailbox
        self.defaults = defaults
        self.automatic = defaults.bool(forKey: Self.automaticKey)
        self.enabled = defaults.bool(forKey: Self.key)
        self.unavailable = enabled && !mailbox.installed
    }

    func updateWarmup() {
        generation = UUID()
        warming?.cancel()
        guard enabled, automatic, !VoiceInkApp.isRunningTests else { return }
        warming = Task(priority: .utility) { [mailbox] in
            while !Task.isCancelled {
                await mailbox.warm()
                try? await Task.sleep(for: .seconds(300))
            }
        }
    }

    struct PendingCorrection {
        let review: PronunciationReview
        let target: pid_t
        let generation: UUID
        let deadline: ContinuousClock.Instant
    }

    func prepare(_ snapshot: PronunciationReview.Snapshot, for row: Transcription, target: pid_t?) async -> PendingCorrection? {
        guard enabled, automatic, let target, NSWorkspace.shared.frontmostApplication?.processIdentifier == target,
              snapshot.matches(row, delivered: false), mailbox.owns(row.audioFileURL, name: snapshot.audio),
              snapshot.eligible, snapshot.enhanced == nil, snapshot.first == snapshot.source else { return nil }
        let current = generation
        let deadline = ContinuousClock.now + .milliseconds(180)
        guard let review = try? await mailbox.review(snapshot, token: UUID(), pasteDeadline: deadline),
              !Task.isCancelled, current == generation, ContinuousClock.now < deadline else { return nil }
        return PendingCorrection(review: review, target: target, generation: current, deadline: deadline)
    }

    func replacement(_ request: PendingCorrection, for row: Transcription, original: String) -> String? {
        let review = request.review
        guard enabled, automatic, request.generation == generation, !Task.isCancelled,
              request.target == NSWorkspace.shared.frontmostApplication?.processIdentifier,
              original == review.snapshot.text, review.snapshot.matches(row, delivered: false),
              mailbox.owns(row.audioFileURL, name: review.snapshot.audio),
              !(defaults.stringArray(forKey: Self.blockedKey) ?? []).contains(review.suppressionID),
              ContinuousClock.now < request.deadline else { return nil }
        return review.suggestion
    }

    private func remember(_ id: UUID) {
        if order.count >= 100 {
            let oldest = order.removeFirst()
            suggestions[oldest] = nil
            applied[oldest] = nil
        }
        order.append(id)
    }

    func recordIfPosted(_ request: PendingCorrection, row: Transcription) -> Bool {
        let review = request.review
        guard enabled, let text = row.finalPastedText, text == review.suggestion || text == review.suggestion + " ",
              review.snapshot.matches(row, expected: text) else { return false }
        remember(row.id)
        applied[row.id] = review
        Task(priority: .utility) { [mailbox] in
            do { try await mailbox.posted(review, text: text) }
            catch { unavailable = enabled }
        }
        return true
    }

    func appliedReview(for row: Transcription) -> PronunciationReview? {
        guard enabled, let review = applied[row.id], let text = row.finalPastedText,
              text == review.suggestion || text == review.suggestion + " ",
              review.snapshot.matches(row, expected: text) else { return nil }
        return review
    }

    func reject(_ review: PronunciationReview, row: Transcription) {
        guard appliedReview(for: row) == review else { return }
        var blocked = Set(defaults.stringArray(forKey: Self.blockedKey) ?? [])
        blocked.insert(review.suppressionID)
        defaults.set(blocked.sorted(), forKey: Self.blockedKey)
        applied[row.id] = nil
        order.removeAll { $0 == row.id }
    }

    func submit(_ snapshot: PronunciationReview.Snapshot, for row: Transcription) {
        guard enabled, snapshot.matches(row), mailbox.owns(row.audioFileURL, name: snapshot.audio),
              snapshot.eligible, pending.count < 4,
              pending[row.id] == nil, suggestions[row.id] == nil else { return }
        let id = row.id
        pending[id] = Task(priority: .utility) { [weak self, mailbox] in
            defer { if !Task.isCancelled { self?.pending[id] = nil } }
            do {
                let result = try await mailbox.review(snapshot, token: UUID())
                guard !Task.isCancelled, let self, enabled, snapshot.matches(row),
                      mailbox.owns(row.audioFileURL, name: snapshot.audio) else { return }
                unavailable = false
                guard let result else { return }
                remember(id)
                suggestions[id] = result
            } catch {
                if !Task.isCancelled { self?.unavailable = true }
            }
        }
    }

    func suggestion(for row: Transcription) -> PronunciationReview? {
        guard enabled, let review = suggestions[row.id], review.snapshot.matches(row),
              mailbox.owns(row.audioFileURL, name: review.snapshot.audio) else { return nil }
        return review
    }

    func decide(_ decision: PronunciationMailbox.Decision, review: PronunciationReview, row: Transcription,
                copy: (String) -> Bool = { ClipboardManager.setClipboard($0, transient: true) }) -> Bool {
        guard suggestion(for: row) == review else { return false }
        if decision == .acceptedCopy && !copy(review.suggestion) { return false }
        suggestions.removeValue(forKey: row.id)
        order.removeAll { $0 == row.id }
        Task(priority: .utility) { [mailbox] in
            do { try await mailbox.send(decision, for: review) }
            catch { unavailable = enabled }
        }
        return true
    }
}
