import Foundation
import Testing
@testable import Voco

struct Qwen3WordConfidenceTests {
    /// 測試詞表直接使用 byte-level BPE 表示法。相同片段可重複出現，分數依位置取用。
    private func decode(_ pieces: [(String, Double)]) throws -> (String, [WordConfidence], [UncertainWord]) {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("vocab.json")
        var vocab: [String: Int] = [:]
        for (piece, _) in pieces where vocab[piece] == nil { vocab[piece] = vocab.count }
        try JSONEncoder().encode(vocab).write(to: url)
        let tokenizer = Qwen3Tokenizer()
        try tokenizer.load(from: url)
        let tokens = pieces.map { (id: vocab[$0.0]!, logProb: $0.1) }
        let result = Qwen3ASRModel.decodeTranscript(tokens, tokenizer: tokenizer)
        #expect(result.text == tokenizer.decode(tokens: tokens.map(\.id)))
        return (result.text, result.wordConfidences, result.uncertainWords)
    }

    @Test func spacePrefixedSubwordsAndRepeatedWords() throws {
        let (text, words, low) = try decode([
            ("Ġplay", -0.1), ("ing", -0.3), ("Ġ", -8), ("Ġplay", -0.2), ("ing", -2.2), ("!", -5)
        ])
        #expect(text == "playing  playing!")
        #expect(words.map(\.word) == ["playing", "playing"])
        #expect(words.map(\.confidence) == [Float(exp(-0.2)), Float(exp(-1.2))])
        #expect(low.map(\.text) == ["playing"])
        #expect(abs((low.first?.logProb ?? 0) + 1.2) < 1e-6)
    }

    @Test func splitUTF8AndHiddenTokenKeepTheirOwnScores() throws {
        // 「中」的三個位元組依序是 E4 B8 AD，最後一個位元組對應 Ń。
        let (text, words, low) = try decode([
            ("ä¸", -0.4), ("<|endoftext|>", -7), ("Ń", -2.0), ("ĠOK", -0.1)
        ])
        #expect(text == "中 OK")
        #expect(words.map(\.word) == ["中", "OK"])
        #expect(words.map(\.confidence) == [Float(exp(-1.2)), Float(exp(-0.1))])
        #expect(low.map(\.text) == ["中"])
    }

    @Test func chineseWordsCanShareAToken() throws {
        // E4 B8 AD E6 96 87 E6 B8 AC E8 A9 A6
        let (text, words, low) = try decode([("ä¸Ńæĸĩæ¸¬", -0.2), ("è©¦", -2.2)])
        #expect(text == "中文測試")
        #expect(words.map(\.word) == ["中文", "測試"])
        #expect(words.map(\.confidence) == [Float(exp(-0.2)), Float(exp(-1.2))])
        #expect(low.map(\.text) == ["測試"])
    }

    @Test func mixedScriptsNumbersAndPunctuation() throws {
        let (text, words, low) = try decode([
            ("ä¸Ńæĸĩ", -0.1), ("Sw", -0.1), ("ift", -0.3), ("æ¸¬è©¦", -1.5),
            ("Ġ3", -0.2), (".", -0.1), ("14", -0.3), ("Ċ", -9), ("OK", -2)
        ])
        #expect(text == "中文Swift測試 3.14\nOK")
        #expect(words.map(\.word) == ["中文", "Swift", "測試", "3.14", "OK"])
        #expect(words.map(\.confidence) == [-0.1, -0.2, -1.5, -0.2, -2.0].map { Float(exp($0)) })
        #expect(low.map(\.text) == ["OK", "測試"])
    }

    @Test func omitNonwordsAndIncompleteBytes() throws {
        for pieces: [(String, Double)] in [[], [("Ġ", -2), ("!", -4), ("Ċ", -3)], [("word", -2), ("ä¸", -3)]] {
            let (_, words, low) = try decode(pieces)
            #expect(words.isEmpty)
            #expect(low.isEmpty)
        }
    }

    @Test func singleWordAndStrictUncertaintyThreshold() throws {
        let (_, words, low) = try decode([("test", -1.9), ("ing", -0.1)])
        #expect(words.map(\.word) == ["testing"])
        #expect(words.map(\.confidence) == [Float(exp(-1.0))])
        #expect(low.isEmpty)
    }

    @Test func markersAndMultibyteCharactersDoNotShiftLaterWords() throws {
        // U+1F600 後面接一個分成兩個 token 的「中」。
        let (text, words, low) = try decode([
            ("<asr_text>", -8), ("ðŁ", -5), ("ĺĢ", -7), ("ä¸", -2.5), ("Ń", -0.1),
            ("<|im_end|>", -9), ("Ġend", -0.1)
        ])
        #expect(text == "<asr_text>😀中 end")
        #expect(words.map(\.word) == ["中", "end"])
        #expect(words.map(\.confidence) == [Float(exp(-1.3)), Float(exp(-0.1))])
        #expect(low.map(\.text) == ["中"])
    }

    @Test func adjacentLowWordsStayDistinctAndAreRanked() throws {
        let pieces = (1...10).map { ("Ġitem" + String($0), -Double($0) - 1) }
        let (_, words, low) = try decode(pieces)
        #expect(words.count == 10)
        #expect(low.map(\.text) == (3...10).reversed().map { "item" + String($0) })
    }

    @Test func mergedTranscriptsOnlyUseMatchingWordEvidence() throws {
        func result(_ text: String, _ logProb: Double) -> Qwen3ASRModel.TranscriptionResult {
            .init(text: text, avgLogProb: logProb, tokenCount: 2, detectedLanguage: "English",
                  uncertainWords: [.init(text: text, logProb: logProb)],
                  wordConfidences: [.init(word: text, confidence: Float(exp(logProb)))])
        }
        let primary = result("blue", -1.2)
        let other = result("green", -2.2)
        let kept = primary.selectingTranscript("blue", alternative: other)
        #expect(kept.wordConfidences.map(\.word) == ["blue"])
        let selected = primary.selectingTranscript("green", alternative: other)
        #expect(selected.wordConfidences.map(\.word) == ["green"])
        #expect(selected.uncertainWords.map(\.logProb) == [-2.2])
        #expect(selected.avgLogProb == primary.avgLogProb)
        let merged = primary.selectingTranscript("blue green", alternative: other)
        #expect(merged.text == "blue green")
        #expect(merged.wordConfidences.isEmpty && merged.uncertainWords.isEmpty)
        #expect(merged.avgLogProb == primary.avgLogProb)
        #expect(other.selectingTranscript("green blue").wordConfidences.isEmpty)
    }

    @MainActor
    @Test func hintsFollowTheTextSentForEnhancement() {
        let hints = [
            UncertainWord(text: "\u{8BED}音", logProb: -2),
            UncertainWord(text: "Swift", logProb: -1.5),
            UncertainWord(text: "removed", logProb: -1.1)
        ]
        let matched = VocoTranscriptionProcessor.enhancementHints(hints, in: "Swift 語音測試")
        #expect(matched.map(\.text) == ["語音", "Swift"])
        #expect(matched.map(\.logProb) == [-2, -1.5])
        #expect(hints[0].text == "\u{8BED}音")
    }
}
