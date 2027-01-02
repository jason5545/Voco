import CryptoKit
import Foundation
import SwiftData

/// A review can only describe a single, unambiguous difference in an already delivered row.
/// The client never accepts a replacement sentence, a command or an executable path.
struct PronunciationReview: Equatable, Sendable {
    let token: UUID
    let requestSHA: String
    let snapshot: Snapshot
    let before: String
    let after: String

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

        @MainActor func matches(_ transcription: Transcription) -> Bool {
            guard transcription.modelContext != nil, !transcription.isDeleted,
                  transcription.transcriptionStatus == TranscriptionStatus.completed.rawValue,
                  transcription.id == row, transcription.pasteCommandPosted == true,
                  transcription.sourceTranscriptionID == nil,
                  let path = transcription.audioFileURL, let url = URL(string: path), url.isFileURL,
                  url.lastPathComponent == audio else { return false }
            return transcription.rawTranscript == first && transcription.normalizedTranscript == normalized
                && transcription.selectedCandidate == selected && transcription.text == displayed
                && transcription.enhancedText == enhanced && transcription.finalPastedText == text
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
    }

    static func verified(_ data: Data, for snapshot: Snapshot, token: UUID, requestSHA: String) -> Self? {
        guard let reply = try? JSONDecoder().decode(Reply.self, from: data),
              let fields = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              fields.count == 12, reply.version == 1, reply.token == token, reply.requestSHA == requestSHA,
              reply.reviewOnly, !reply.trainable, !reply.autoApply, !reply.execute,
              ["acoustic", "phonetic", "syllables", "anchored"].contains(reply.evidence), reply.agreeingHeads == 3,
              snapshot.eligible else { return nil }
        let old = reply.before, new = reply.after, text = snapshot.text
        let protected = "不沒\u{6CA1}無\u{65E0}勿別\u{522B}非莫否未毋甭休禁止免拒絕零〇兩\u{4E24}一二三四五六七八九十百千萬\u{4E07}億\u{4EBF}兆壹貳參肆伍陸柒捌玖拾佰仟半幾你妳他她它牠祂我您咱誰哪這那其們"
        guard (1...8).contains(old.count), old.count == new.count, old != new,
              (old + new).allSatisfy({ $0.isCJK && $0.unicodeScalars.count == 1 && !$0.isNumber && !protected.contains($0) }),
              let range = text.range(of: old),
              text.range(of: old, options: .backwards) == range,
              text[..<range.lowerBound].count == reply.offset else { return nil }
        if reply.evidence == "anchored" {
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
/// neither starts a helper nor passes it a URL. All I/O happens after delivery.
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
        let version = 1
        let token: UUID
        let created = Date().timeIntervalSince1970
        let wavSHA: String
        let snapshot: PronunciationReview.Snapshot
    }

    private static func digest(_ data: Data) -> String {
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
    func review(_ snapshot: PronunciationReview.Snapshot, token: UUID) async throws -> PronunciationReview? {
        guard installed else { throw CocoaError(.fileNoSuchFile) }
        guard snapshot.eligible, snapshot.audio.hasSuffix(".wav"),
              let id = UUID(uuidString: String(snapshot.audio.dropLast(4))),
              snapshot.audio == id.uuidString + ".wav" else { return nil }
        let audio = recordings.appendingPathComponent(snapshot.audio)
        let wavSHA = Self.digest(try read(audio, limit: 2_000_000))
        let payload = try JSONEncoder().encode(Request(token: token, wavSHA: wavSHA, snapshot: snapshot))
        let request = queue.appendingPathComponent(token.uuidString + ".request")
        let answer = replies.appendingPathComponent(token.uuidString + ".answer")
        let deadline = ContinuousClock.now + timeout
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
                                                                requestSHA: Self.digest(payload)),
                      Self.digest(try read(audio, limit: 2_000_000)) == wavSHA,
                      ContinuousClock.now < deadline else { throw CocoaError(.fileReadCorruptFile) }
                return result
            }
            try await Task.sleep(for: .milliseconds(100))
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

    enum Decision: String { case acceptedCopy, skipped, repeated }
}

@MainActor
final class PronunciationReviews: ObservableObject {
    static var shared = PronunciationReviews(
        mailbox: PronunciationMailbox(root: AppDirectories.data.appendingPathComponent("PronunciationReview"),
                                      recordings: AppDirectories.recordings), defaults: .standard
    )

    static let key = "VocoPronunciationReviewEnabled"
    private let mailbox: PronunciationMailbox
    private let defaults: UserDefaults
    private var pending = [UUID: Task<Void, Never>]()
    private var order = [UUID]()
    @Published private(set) var suggestions = [UUID: PronunciationReview]()
    @Published private(set) var unavailable = false
    @Published var enabled: Bool {
        didSet {
            defaults.set(enabled, forKey: Self.key)
            if !enabled {
                pending.values.forEach { $0.cancel() }
                pending.removeAll()
                suggestions.removeAll()
                order.removeAll()
            }
            unavailable = enabled && !mailbox.installed
        }
    }

    init(mailbox: PronunciationMailbox, defaults: UserDefaults) {
        self.mailbox = mailbox
        self.defaults = defaults
        self.enabled = defaults.bool(forKey: Self.key)
        self.unavailable = enabled && !mailbox.installed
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
                if order.count >= 100 { suggestions.removeValue(forKey: order.removeFirst()) }
                order.append(id)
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
