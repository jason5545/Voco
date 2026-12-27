import Foundation
import Testing
@testable import Voco

struct VocoPhraseProtectionTests {
    @Test func dictionaryUsesLocalContextForEachOccurrence() {
        let examples: [(String, String, String, String)] = [
            ("低一", "記憶", "音量低一點，低一體", "音量低一點，記憶體"),
            ("智商", "諮商", "實際智商與心理智商", "實際智商與心理諮商"),
            ("是第二", "Steer", "這是第二項，我是第二你", "這是第二項，我Steer你"),
            ("出差", "阻塞", "分不出差別", "分不出差別"),
            ("掉嗎", "呼叫嗎？", "能關掉嗎？要換掉嗎？", "能關掉嗎？要換掉嗎？"),
            ("裝載, 圖案", "專案", "裝載方式和新裝載", "裝載方式和新專案"),
            ("挑", "調整", "單挑就挑紅隊，挑亮度", "單挑就挑紅隊，調整亮度"),
            ("吉他", "Github", "🎸彈吉他，吉他 repo", "🎸彈吉他，Github repo"),
            ("綠色", "代辦清單", "檢查綠色區域", "檢查綠色區域"),
            ("刪除", "清空", "全部刪除。", "全部刪除。"),
        ]
        let service = VocoCanonicalizationService(contextPacks: [])
        for (source, target, input, expected) in examples {
            let terms = VocoCanonicalizationService.wordReplacementTerms(from: [
                WordReplacement(originalText: source, replacementText: target)
            ])
            let result = service.normalize(
                input, activeContextIDs: [], additionalTerms: terms,
                correctionPolicy: .skipPostASRCorrectionModels
            )
            #expect(result.normalizedText == expected)
            #expect(result.replacements.count == (input == expected ? 0 : 1))
            #expect(result.suggestions.isEmpty)
        }
    }

    @Test func instrumentAndRepositoryAreIndependentWithinSameText() {
        let service = VocoCanonicalizationService(contextPacks: [])
        let aliases = VocoCanonicalizationService.wordReplacementTerms(from: [
            WordReplacement(originalText: "吉他", replacementText: "GitHub")
        ])
        let pairs = [
            ("我在 GitHub 看他彈吉他", "我在 GitHub 看他彈吉他"),
            ("木吉他和電吉他", "木吉他和電吉他"),
            ("把吉他放回去，再推送到吉他", "把吉他放回去，再推送到GitHub"),
            ("練習吉他，記錄放在吉他 repo", "練習吉他，記錄放在GitHub repo"),
            ("吉他譜在吉他 repo", "吉他譜在GitHub repo"),
            ("彈 吉他 和練習曲", "彈 吉他 和練習曲"),
            ("我的吉他資料夾裡都是樂譜。", "我的吉他資料夾裡都是樂譜。"),
            ("吉他資料夾有專案。另一個資料夾有樂譜。", "GitHub資料夾有專案。另一個資料夾有樂譜。"),
            ("我的吉他資料夾有專案", "我的GitHub資料夾有專案")
        ]
        for (text, expected) in pairs {
            let result = service.normalize(
                text, activeContextIDs: [], additionalTerms: aliases, contextHints: ["repo"],
                correctionPolicy: .skipPostASRCorrectionModels
            )
            #expect(result.normalizedText == expected)
        }
    }

    @Test func explicitLongerAliasAndDifferentTargetStillWork() {
        let terms = VocoCanonicalizationService.wordReplacementTerms(from: [
            WordReplacement(originalText: "低一", replacementText: "記憶"),
            WordReplacement(originalText: "低一點", replacementText: "小聲些"),
            WordReplacement(originalText: "吉他", replacementText: "吉它"),
        ])
        let result = VocoCanonicalizationService(contextPacks: []).normalize(
            "低一點再彈吉他", activeContextIDs: [], additionalTerms: terms,
            correctionPolicy: .skipPostASRCorrectionModels
        )
        #expect(result.normalizedText == "小聲些再彈吉它")
    }

    @Test func spokenPunctuationCanFollowLiteralQuestionMarks() {
        let converter = PunctuationConverter.shared
        #expect(converter.convertSpokenPunctuation("滿頭問號，真的嗎問號") == "滿頭問號，真的嗎？")
        #expect(converter.convertSpokenPunctuation("問號一臉問號") == "？一臉問號")
        #expect(converter.convertSpokenPunctuation("問號") == "？")
    }

    @Test func narrowCorrectionDoesNotChangeOrdinaryWords() {
        let corrector = PinyinCorrector.shared
        #expect(corrector.correct("轉正人的不作太多").text == "轉真人的步驟太多")
        #expect(corrector.correct("試用期轉正後不做這件事").text == "試用期轉正後不做這件事")
    }
}
