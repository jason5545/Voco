import Foundation
import OpenCC

extension ChineseConverter: @unchecked Sendable {}

/// OpenCC s2twp converter wrapper
/// Converts Simplified Chinese to Traditional Chinese (Taiwan) with phrase conversion
class OpenCCConverter {
    static let shared = OpenCCConverter()

    private let converter: ChineseConverter
    private let scriptConverter: ChineseConverter
    private let simplified = try! ChineseConverter(options: [.simplify])

    // 先切開會被相鄰詞誤併的副詞「只」和助詞「了」，保留量詞「一隻」及「了解」。
    private static let preservedCharacters = try! NSRegularExpression(
        pattern: #"(?<![0-9一二三四五六七八九十百千兩两每幾几某哪])只(?=[有能])|(?<=[說说]明)了(?!解)"#
    )

    /// Supplementary phrase mappings not covered by OpenCC s2twp dictionaries
    private static let supplementaryMappings: [(String, String)] = [
        ("優盤", "隨身碟"),  // TWPhrases only has U盤→隨身碟, not 優盤
        ("拍制", "拍製"),    // STPhrases doesn't have this compound
        ("賬", "帳"),        // TWVariants missing: 賬→帳 (Taiwan standard for 帳號/帳戶/帳目 etc.)
    ]

    /// Revert OpenCC 里→裡 false conversions in Japanese name patterns.
    /// 裡 is not a valid Japanese kanji; names always use 里(さと/り).
    private static let japaneseNameReversions: [(String, String)] = [
        ("裡沙", "里沙"),  // りさ (Risa) — e.g. 織部里沙 (LiSA)
        ("裡奈", "里奈"),  // りな (Rina)
        ("裡美", "里美"),  // さとみ (Satomi)
        ("裡香", "里香"),  // りか (Rika)
        ("裡穗", "里穗"),  // りほ (Riho)
        ("裡菜", "里菜"),  // りな (Rina)
        ("裡帆", "里帆"),  // りほ (Riho)
    ]

    private init() {
        converter = try! ChineseConverter(options: [.traditionalize, .twStandard, .twIdiom])
        scriptConverter = try! ChineseConverter(options: [.traditionalize, .twStandard])
    }

    // 已經是正體的片段不重套臺灣詞彙轉換，避免「文檔 → 文件 → 檔案」。
    func traditionalScript(_ text: String) -> String {
        convert(text, using: scriptConverter)
    }

    func scriptEquivalent(_ a: String, _ b: String) -> Bool {
        simplified.convert(a) == simplified.convert(b)
    }

    func convertIfNeeded(_ text: String) -> String {
        guard convert(text, using: scriptConverter) != text else { return text }
        return convert(text)
    }

    private func convert(_ text: String, using converter: ChineseConverter) -> String {
        let matches = Self.preservedCharacters.matches(in: text, range: NSRange(text.startIndex..., in: text))
        guard !matches.isEmpty else { return converter.convert(text) }

        var start = text.startIndex
        var result = ""
        for match in matches {
            guard let range = Range(match.range, in: text) else { continue }
            result += converter.convert(String(text[start..<range.lowerBound]))
            result += text[range]
            start = range.upperBound
        }
        result += converter.convert(String(text[start...]))
        return result
    }

    /// Convert Simplified Chinese to Traditional Chinese (Taiwan with phrases)
    func convert(_ text: String) -> String {
        var result = convert(text, using: converter)

        for (from, to) in Self.supplementaryMappings {
            result = result.replacingOccurrences(of: from, with: to)
        }

        for (from, to) in Self.japaneseNameReversions {
            result = result.replacingOccurrences(of: from, with: to)
        }

        return result
    }
}
