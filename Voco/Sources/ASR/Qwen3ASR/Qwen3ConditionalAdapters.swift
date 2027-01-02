import Foundation

/// 個人規則只存在模型目錄。停用或更換主 adapter 時不繼承舊版的選字。
struct Qwen3ConditionalAdapters: Decodable, Sendable {
    static let directory = "conditional-v1"
    let baseline: String
    let branches: [Branch]
    let display: [String: String]

    // 舊清單沒有此欄。跨句重聽只在原有分支都沒命中時使用。
    var termGroups: [TermGroup]? = nil

    struct TermGroup: Decodable, Sendable {
        let id, sha256, source, target: String
        let cues, exclusions: [String]

        var isValid: Bool {
            id.range(of: #"^[A-Za-z0-9_-]{1,64}$"#, options: .regularExpression) != nil &&
                sha256.count == 64 && sha256.allSatisfy(\.isHexDigit) &&
                source.count >= 2 && target.count == source.count && target != source &&
                source.dropLast() == target.dropLast() &&
                !cues.isEmpty && (cues + exclusions).allSatisfy { !$0.isEmpty }
        }
    }

    struct Edit: Decodable, Hashable, Sendable {
        let source: String
        let target: String
        let left: String
        let right: String
        let isolated: Bool

        func matches(_ text: [Character], at start: Int) -> Bool {
            guard text[start...].starts(with: source) else { return false }
            let end = start + source.count
            if isolated { return start == 0 && end == text.count }
            let prefix = String(text[..<start].suffix(2))
            if right.isEmpty { return end == text.count && !left.isEmpty && prefix == left }
            guard String(text[end...].prefix(2)) == right else { return false }
            return source.count > 1 || prefix == left
        }
    }

    struct Branch: Decodable, Sendable {
        let id: String
        let sha256: String
        let exactSource: String
        let records: [Edit]

        var specialistID: String { Qwen3ConditionalAdapters.directory + "/" + id }

        func matches(_ text: [Character]) -> Bool {
            guard exactSource.isEmpty || text.elementsEqual(exactSource) else { return false }
            return records.contains { edit in text.indices.contains { edit.matches(text, at: $0) } }
        }
    }

    static func load(in modelDirectory: URL, primary: Qwen3ASRAdapterMetadata) -> Self? {
        guard primary.adapterApplied, primary.adapterLoaded, let hash = primary.adapterSHA256 else { return nil }
        let url = Qwen3ASRAudioAdapterLoader.specialistAdaptersDirectory(in: modelDirectory)
            .appendingPathComponent(directory).appendingPathComponent("manifest.json")
        guard let data = try? Data(contentsOf: url), data.count <= 1_048_576,
              let plan = try? JSONDecoder().decode(Self.self, from: data),
              plan.baseline == hash, hash.count == 64,
              !plan.branches.isEmpty, plan.branches.allSatisfy({ branch in
                  branch.id.range(of: #"^[A-Za-z0-9_-]{1,64}$"#, options: .regularExpression) != nil &&
                  branch.sha256.count == 64 && branch.sha256.allSatisfy(\.isHexDigit) &&
                  !branch.records.isEmpty && branch.records.allSatisfy {
                      !$0.source.isEmpty && !$0.target.isEmpty && $0.source != $0.target &&
                      ($0.isolated || !$0.left.isEmpty || !$0.right.isEmpty)
                  }
              }) else { return nil }
        return plan
    }

    /// 保留原始字元索引。無法保證逐字對齊時，不拼接不同解碼的字串。
    private struct Surface {
        let raw: [Character]
        let key: [Character]
        let offsets: [Int]

        init?(_ text: String, convert: Bool = true) {
            let converted = convert ? OpenCCConverter.shared.traditionalScript(text).lowercased() : text
            let original = Array(text)
            let normalized = Array(converted)
            guard original.count == normalized.count else { return nil }
            let indices = normalized.indices.filter { normalized[$0].isLetter || normalized[$0].isNumber }
            guard !indices.isEmpty else { return nil }
            raw = original
            key = indices.map { normalized[$0] }
            offsets = indices
        }
        var isCommand: Bool {
            let text = String(key)
            return VoiceCommand.allCases.contains { $0.rawValue == text } ||
                EditModeCommand.allCases.contains { $0.rawValue == text }
        }
    }

    func branch(for text: String) -> Branch? {
        guard let input = Surface(text), !input.isCommand else { return nil }
        return branches.first { $0.matches(input.key) } ?? grouped(input)
    }

    private func grouped(_ input: Surface) -> Branch? {
        guard let groups = termGroups, !groups.isEmpty else { return nil }
        let text = String(input.key)
        // 同句只允許一處詞尾差異。不要把跨標點、重複或混用的詞送進重聽。
        let hits = groups.filter { text.contains($0.source) }
        guard hits.count == 1, let g = hits.first, g.isValid,
              let from = g.source.last, let to = g.target.last, from.isLetter, to.isLetter,
              !branches.contains(where: { $0.id == g.id }),
              groups.filter({ $0.id == g.id }).count == 1,
              text.count >= g.source.count + 4, !text.contains(g.target),
              g.cues.contains(where: { text.contains($0) }),
              !g.exclusions.contains(where: { text.contains($0) }) else { return nil }
        let positions = input.key.indices.filter { input.key[$0...].starts(with: g.source) }
        guard positions.count == 1, let start = positions.first else { return nil }
        let index = start + g.source.count - 1
        guard input.offsets[index] - input.offsets[start] == g.source.count - 1 else { return nil }
        let left = String(input.key[..<index].suffix(2))
        let right = String(input.key[(index + 1)...].prefix(2))
        let edit = Edit(source: String(from), target: String(to), left: left, right: right, isolated: false)
        // 沿用原有合併器。只允許這個位置，第二遍必須自己辨出核准字。
        guard input.key.indices.filter({ edit.matches(input.key, at: $0) }) == [index] else { return nil }
        return Branch(id: g.id, sha256: g.sha256, exactSource: text, records: [edit])
    }

    /// 從左至右驗證每個不同的片段。只從第二遍擷取核准位置，保留第一遍的其他原文與標點。
    func merge(_ text: String, with second: String, branch: Branch) -> String? {
        guard let a = Surface(text), let b = Surface(second), !a.isCommand, !b.isCommand,
              a.key != b.key, branch.matches(a.key) else { return nil }
        var i = 0, j = 0, cursor = 0
        var used = Set<Edit>()
        var output = ""
        while i < a.key.count && j < b.key.count {
            if a.key[i] == b.key[j] {
                i += 1
                j += 1
                continue
            }
            let options = Set(branch.records.filter { $0.matches(a.key, at: i) })
            guard options.count == 1, let edit = options.first, used.insert(edit).inserted,
                  b.key[j...].starts(with: edit.target) else { return nil }
            let nextI = i + edit.source.count, nextJ = j + edit.target.count
            var end = a.offsets[nextI - 1] + 1
            let segment = b.raw[b.offsets[j]...b.offsets[nextJ - 1]]
            let punctuation = "，。！？、"
            let nextStart = nextI < a.key.count ? a.offsets[nextI] : a.raw.count
            if segment.contains(where: { punctuation.contains($0) }), nextStart == end + 1,
               "，。、".contains(a.raw[end]) { end += 1 }
            let safe: (Character) -> Bool = { $0.isLetter || $0.isNumber || $0 == " " || punctuation.contains($0) }
            guard segment.allSatisfy(safe), a.raw[a.offsets[i]..<end].allSatisfy(safe) else { return nil }
            output += String(a.raw[cursor..<a.offsets[i]]) + String(segment)
            cursor = end
            i = nextI
            j = nextJ
        }
        guard i == a.key.count, j == b.key.count, !used.isEmpty else { return nil }
        output += String(a.raw[cursor...])
        guard let check = Surface(output), check.key == b.key, !check.isCommand else { return nil }
        return output
    }

    /// 精確比對整句，不改插入位置、標點和空白。
    func spelling(_ text: String) -> String {
        guard !display.isEmpty, let surface = Surface(text, convert: false),
              let approved = display[String(surface.key)], approved.count == surface.key.count,
              approved.allSatisfy({ $0.isLetter || $0.isNumber }),
              OpenCCConverter.shared.scriptEquivalent(approved, String(surface.key))
        else { return text }
        var chars = surface.raw
        for (offset, ch) in zip(surface.offsets, approved) { chars[offset] = ch }
        return String(chars)
    }
}
