import Foundation
import SwiftData
import Testing
@testable import Voco

@MainActor
struct UpstreamIntegrationTests {
    @Test func dashboardCountsVocoModelsAsLocalAudio() throws {
        let models = TranscriptionModelRegistry.models
        let localModels = models.filter { VocoModelCatalog.usesVocoCard($0) }
        #expect(localModels.contains { $0.provider == .qwen3CoreML })
        #expect(localModels.contains { $0.provider == .whisperMLX })
        for model in localModels {
            #expect(ModelLocality.isOnDevice(transcriptionModelName: model.name))
            #expect(ModelLocality.isOnDevice(transcriptionModelName: model.displayName))
        }
        // Whisper Core ML 只列在 iOS 目錄，歷史紀錄仍可依名稱辨識。
        #expect(ModelLocality.isOnDevice(transcriptionModelName: "Whisper Small (CoreML)"))
        let cloud = try #require(models.first { $0.provider == .groq })
        let share = try #require(InsightsLocalShare(usage: ModelUsageSummary(transcriptionModels: [
            TranscriptionModelUsage(name: "Qwen3-ASR 1.7B", sessionCount: 1, totalAudioDuration: 90),
            TranscriptionModelUsage(name: cloud.displayName, sessionCount: 1, totalAudioDuration: 10),
        ])))
        #expect(share.localAudio == 90)
        #expect(share.cloudAudio == 10)
        #expect(share.isWorthShowing)
    }

    @Test func preparedRulesRespectCandidateStateAndNeverCascade() throws {
        let container = try ModelContainer(
            for: WordReplacement.self,
            configurations: ModelConfiguration(isStoredInMemoryOnly: true, cloudKitDatabase: .none)
        )
        let context = container.mainContext
        let candidate = WordReplacement(
            originalText: "候選", replacementText: "確認", isEnabled: false, source: WordReplacement.sourceEditMode
        )
        context.insert(candidate)
        context.insert(WordReplacement(originalText: "起點", replacementText: "中途"))
        context.insert(WordReplacement(originalText: "中途", replacementText: "終點"))
        try context.save()
        let service = WordReplacementService.shared
        #expect(service.applyReplacements(to: "起點、候選、中途", using: context) == "中途、候選、終點")
        candidate.isEnabled = true
        try context.save()
        #expect(service.applyReplacements(to: "候選", using: context) == "確認")
        candidate.isEnabled = false
        try context.save()
        #expect(service.applyReplacements(to: "候選", using: context) == "候選")
    }

    @Test func backupPreservesModeAndDisabledLearningCandidate() throws {
        let mode = ModeConfig(
            name: "測試", isAIEnhancementEnabled: false, zoomTextPolishingEnabled: true,
            useClipboardContext: true, useSelectedTextContext: false, useScreenCapture: true,
            punctuationCleanupMode: .removeAll, lowercaseTranscription: true
        )
        let candidate = WordReplacement(
            originalText: "候選", replacementText: "確認", isEnabled: false, source: WordReplacement.sourceEditMode
        )
        let backup = BackupFile(
            version: "2.31", promptFormat: 1, customPrompts: [], modeConfigs: [mode],
            modeShortcuts: nil, vocabularyWords: nil, wordReplacements: nil,
            wordReplacementDetails: [WordReplacementBackup(replacement: candidate)],
            generalSettings: nil, customEmojis: nil, customCloudModels: nil
        )
        let decoded = try JSONDecoder().decode(BackupFile.self, from: JSONEncoder().encode(backup))
        #expect(decoded.promptFormat == 1)
        #expect(decoded.categories.contains(.dictionary))
        let restored = try #require(decoded.wordReplacementDetails?.first?.makeReplacement())
        #expect(!restored.isEnabled)
        #expect(restored.source == WordReplacement.sourceEditMode)
        let restoredMode = try #require(decoded.modeConfigs?.first)
        #expect(restoredMode.zoomTextPolishingEnabled)
        #expect(restoredMode.useClipboardContext)
        #expect(!restoredMode.useSelectedTextContext)
        #expect(restoredMode.useScreenCapture)
        #expect(restoredMode.punctuationCleanupMode == .removeAll)
        #expect(restoredMode.lowercaseTranscription)
    }

    @Test func legacyPromptKeepsEditorRulesAndUsesTranscriptVariablesOnce() throws {
        var old = CustomPrompt(title: "測試", promptText: "整理口述的 {{transcript}}，保留 100% 原意。")
        old.usesLegacyTemplate = true
        let migrated = try #require(AIEnhancementService.migrated(old, templates: []))
        #expect(migrated.id == old.id)
        #expect(migrated.systemText.contains("Voco"))
        #expect(migrated.systemText.contains("<TRANSCRIPT>"))
        #expect(migrated.systemText.contains("100%"))
        #expect(!migrated.systemText.contains("<USER_MESSAGE>"))
        #expect(migrated.uses(.vocabulary))
        #expect(AIEnhancementService.migrated(migrated, templates: []) == nil)
    }

    @Test func rawAndPastedTextStayDistinct() {
        let row = Transcription(text: "處理後", rawText: "原稿", duration: 1, finalPastedText: "貼上稿")
        #expect(row.rawText == "原稿")
        #expect(row.historyDisplayText == "貼上稿")
        row.markAsCanceledTranscription()
        #expect(row.rawText == nil)
        #expect(Transcription.storedRawText("原稿", processedText: "原稿") == nil)
    }
}
