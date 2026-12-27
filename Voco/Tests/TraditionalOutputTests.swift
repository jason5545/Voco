import Foundation
import Testing
@testable import Voco

@Suite(.serialized)
@MainActor
struct TraditionalOutputTests {
    @Test func keepsParticlesWithoutChangingCountersOrOtherWords() {
        let converter = OpenCCConverter.shared
        #expect(converter.convert("但是只有他能做") == "但是只有他能做")
        #expect(converter.convert("是不是只能等") == "是不是只能等")
        #expect(converter.convert("这只猫只有一只眼睛") == "這隻貓只有一隻眼睛")
        #expect(converter.convert("一隻能飛的鳥") == "一隻能飛的鳥")
        #expect(converter.convert("說明了原因") == "說明了原因")
        #expect(converter.convert("我想了解原因") == "我想了解原因")
        #expect(converter.convert("情況很明瞭") == "情況很明瞭")
    }

    @Test func preservesConvertedTextAndJapaneseWhenCheckingFinalOutput() {
        let service = ChinesePostProcessingService.shared
        let enabled = service.isEnabled
        let openCC = service.isOpenCCEnabled
        defer {
            service.isEnabled = enabled
            service.isOpenCCEnabled = openCC
        }
        service.isEnabled = true
        service.isOpenCCEnabled = true
        let raw = "请检查软件。新しい設定です。API v2.1, GitHub /tmp/log.txt"
        let final = service.finalChineseOutput(raw)
        #expect(final == "請檢查軟體。新しい設定です。API v2.1, GitHub /tmp/log.txt")
        #expect(service.finalChineseOutput(final) == final)
        let converted = service.process("使用文件夹，文件和文档").processedText
        #expect(converted == "使用資料夾，檔案和文件")
        #expect(service.finalChineseOutput(converted) == converted)
        #expect(service.finalChineseOutput("請看文件，后面还有记录") == "請看文件，後面還有記錄")
        service.isOpenCCEnabled = false
        #expect(service.finalChineseOutput(raw) == raw)
        service.isOpenCCEnabled = true
        service.isEnabled = false
        #expect(service.finalChineseOutput(raw) == raw)
    }

    @Test func protectedTermFallbackConvertsOnlyTheOutput() {
        let guardRecord = VocoReplacement(
            originalText: "原文", replacementText: "保護詞", termID: "guard.test",
            confidence: 0, reason: VocoAutoApplyModelService.protectedTermGuardReason,
            rangeStart: nil, rangeLength: nil
        )
        let normalization = VocoNormalizationResult(
            originalText: "保護詞", normalizedText: "保護詞",
            activeContextIDs: [], replacements: [], suggestions: [guardRecord]
        )
        let raw = "这段是原文"
        let result = VocoConfidenceGateService().assess(
            normalizationResult: normalization, rawTranscript: raw,
            prepareRawFallback: OpenCCConverter.shared.convertIfNeeded
        )
        #expect(result.selectedCandidate == "這段是原文")
        #expect(result.reasons.contains(VocoAutoApplyModelService.protectedTermGuardReason))
        #expect(VocoConfidenceGateService().assess(
            normalizationResult: normalization, rawTranscript: raw
        ).selectedCandidate == raw)
    }

    @Test func namesOnlyChangeInTheRightContext() {
        let service = VocoCanonicalizationService.shared
        func normalized(_ text: String) -> String {
            service.normalize(text, correctionPolicy: .skipPostASRCorrectionModels).normalizedText
        }
        #expect(normalized("《飛染天空》") == "《緋染天空》")
        #expect(normalized("飛染天空") == "飛染天空")
        #expect(normalized("用 Open CC 做繁簡轉換") == "用 OpenCC 做繁簡轉換")
        #expect(normalized("Open CC settings") == "Open CC settings")
    }
}
