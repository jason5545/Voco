import AVFoundation
import Foundation
import SwiftData
import SwiftUI
import os

struct AudioRetranscriptionResult {
    let transcription: Transcription
    let enhancementFailure: String?
}

@MainActor
class AudioTranscriptionService: ObservableObject {
    @Published var isTranscribing = false
    @Published var currentError: TranscriptionError?

    private let modelContext: ModelContext
    private let enhancementService: AIEnhancementService?
    private let logger = Logger(subsystem: AppIdentifiers.subsystem, category: "AudioTranscriptionService")
    private let serviceRegistry: TranscriptionServiceRegistry

    enum TranscriptionError: Error {
        case noAudioFile
        case transcriptionFailed
        case modelNotLoaded
        case invalidAudioFormat
    }

    init(modelContext: ModelContext, engine: VoiceInkEngine) {
        self.modelContext = modelContext
        self.enhancementService = engine.enhancementService
        self.serviceRegistry = engine.serviceRegistry
    }

    init(
        modelContext: ModelContext, serviceRegistry: TranscriptionServiceRegistry,
        enhancementService: AIEnhancementService?
    ) {
        self.modelContext = modelContext
        self.enhancementService = enhancementService
        self.serviceRegistry = serviceRegistry
    }

    func retranscribeAudio(
        from url: URL,
        using model: any TranscriptionModel,
        mode: ModeConfig? = nil,
        sourceTranscription: Transcription? = nil
    ) async throws -> AudioRetranscriptionResult {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw TranscriptionError.noAudioFile
        }

        await MainActor.run {
            isTranscribing = true
        }

        do {
            let mode = mode ?? ModeManager.shared.currentEffectiveConfiguration
            let language = TranscriptionLanguageSupport.validLanguageOrFallback(
                mode?.selectedLanguage,
                for: model,
                realtimeEnabled: mode?.isRealtimeTranscriptionEnabled
            )
            let vocabulary = CustomVocabularyService.shared.loadSavedVocabulary(from: modelContext)
            let requestContext = VocoASRRequestContext(
                base: TranscriptionRequestContext(
                    language: language,
                    prompt: model.provider == .whisper ? WhisperPrompt.resolvedPrompt(for: language) : nil,
                    vocabulary: vocabulary, zoomTextPolishingEnabled: mode?.zoomTextPolishingEnabled ?? false
                ),
                usesQwen3AudioAdapter: false
            )
            let modeName = (mode?.isEnabled == true) ? mode?.name : nil
            let modeEmoji = (mode?.isEnabled == true) ? mode?.icon.value : nil

            let transcriptionStart = Date()
            var text = try await serviceRegistry.transcribe(
                audioURL: url,
                model: model,
                context: requestContext
            )
            let rawASRText = text
            let transcriptionDuration = Date().timeIntervalSince(transcriptionStart)
            text = TranscriptionOutputFilter.filter(text, language: language)
            text = text.trimmingCharacters(in: .whitespacesAndNewlines)
            let formattingConfiguration = ModeRuntimeResolver.transcriptionFormattingConfiguration(mode: mode)

            if formattingConfiguration.isTextFormattingEnabled {
                text = ParagraphFormatter.format(text, keepingLineBreaks: model.provider == .speechify)
            }

            let cleanedText = TranscriptionOutputFilter.applyCleanupPreferences(
                text,
                punctuationMode: formattingConfiguration.punctuationCleanupMode,
                shouldLowercase: formattingConfiguration.lowercaseTranscription
            )
            let normalizedOutput = VocoCanonicalizationPipeline.normalizeWithAssessment(
                cleanedText,
                rawTranscript: rawASRText,
                model: model,
                modelContext: modelContext,
                correctionPolicy: .skipPostASRCorrectionModels
            )
            let normalizationResult = normalizedOutput.normalizationResult
            let confidenceAssessment = normalizedOutput.confidenceAssessment
            text = normalizationResult.normalizedText

            let audioAsset = AVURLAsset(url: url)
            let duration = CMTimeGetSeconds(try await audioAsset.load(.duration))
            let recordingsDirectory = AppDirectories.recordings

            let fileName = "retranscribed_\(UUID().uuidString).wav"
            let permanentURL = recordingsDirectory.appendingPathComponent(fileName)

            do {
                try FileManager.default.createDirectory(at: recordingsDirectory, withIntermediateDirectories: true)
                try FileManager.default.copyItem(at: url, to: permanentURL)
            } catch {
                logger.error("❌ Failed to create permanent copy of audio: \(error, privacy: .public)")
                isTranscribing = false
                throw error
            }

            let permanentURLString = permanentURL.absoluteString

            let originalText = text

            func styleGuardedEnhancedText(_ enhancedText: String) -> (acceptedText: String?, rejection: PersonalStyleGuardResult?) {
                guard PersonalStyleGuardService.isEnabled() else {
                    return (enhancedText, nil)
                }

                let result = PersonalStyleGuardService.shared.validate(
                    response: enhancedText,
                    original: originalText
                )
                return result.isValid ? (enhancedText, nil) : (nil, result)
            }

            func recordRetranscriptionSource(on transcription: Transcription) {
                guard let sourceTranscription else { return }
                let feedbackSignal = transcription.recordRetranscriptionAnalysis(source: sourceTranscription)
                CorrectionFeedbackLearningService.stageLearningCandidates(
                    from: feedbackSignal,
                    in: modelContext
                )
            }
            let enhancementConfiguration = enhancementService
                .flatMap { service in
                    service.getAIService().map { aiService in
                        ModeRuntimeResolver.currentEnhancementConfiguration(
                            mode: mode,
                            enhancementService: service,
                            aiService: aiService
                        )
                    }
                }

            // Apply AI enhancement if enabled
            if let enhancementService = enhancementService,
                let enhancementConfiguration,
                enhancementConfiguration.isEnabled,
                enhancementService.isConfigured(for: enhancementConfiguration)
            {
                do {
                    let enhancementResult = try await enhancementService.enhance(
                        text,
                        configuration: enhancementConfiguration
                    )
                    let styleGuard = styleGuardedEnhancedText(
                        ChinesePostProcessingService.shared.finalChineseOutput(enhancementResult.text)
                    )
                    let newTranscription = Transcription(
                        text: originalText,
                        duration: duration,
                        enhancedText: styleGuard.acceptedText,
                        audioFileURL: permanentURLString,
                        transcriptionModelName: model.displayName,
                        aiEnhancementModelName: enhancementConfiguration.modelName
                            ?? enhancementConfiguration.provider?.defaultModel,
                        promptName: enhancementResult.promptName
                            ?? enhancementConfiguration.prompt?.title,
                        transcriptionDuration: transcriptionDuration,
                        enhancementDuration: enhancementResult.duration,
                        aiRequestSystemMessage: enhancementResult.systemMessage,
                        aiRequestUserMessage: enhancementResult.userMessage,
                        modeName: modeName,
                        modeEmoji: modeEmoji,
                        rawTranscript: rawASRText,
                        normalizedTranscript: normalizationResult.normalizedText,
                        activeContextIDs: normalizationResult.activeContextIDs,
                        canonicalizationReplacements: normalizationResult.replacements,
                        canonicalizationSuggestions: normalizationResult.suggestions,
                        asrEngineID: VocoCanonicalizationPipeline.asrEngineID(for: model),
                        languageMode: VocoCanonicalizationPipeline.selectedLanguageMode(),
                        confidenceAssessment: confidenceAssessment,
                        styleGuardReasons: styleGuard.rejection?.reasons ?? [],
                        styleGuardRejectedText: styleGuard.rejection == nil ? nil : enhancementResult.text
                    )
                    recordRetranscriptionSource(on: newTranscription)
                    newTranscription.transcriptionStatus = TranscriptionStatus.completed.rawValue
                    modelContext.insert(newTranscription)
                    do {
                        try modelContext.save()
                        NotificationCenter.default.post(name: .transcriptionCreated, object: newTranscription)
                        NotificationCenter.default.post(name: .transcriptionCompleted, object: newTranscription)
                    } catch {
                        logger.error("❌ Failed to save transcription: \(error, privacy: .public)")
                    }
                    await MainActor.run {
                        isTranscribing = false
                    }

                    return AudioRetranscriptionResult(
                        transcription: newTranscription,
                        enhancementFailure: nil
                    )
                } catch {
                    let failureDescription = EnhancementFailureFormatter.description(for: error)
                    let failureMessage = EnhancementFailureFormatter.message(description: failureDescription)
                    let newTranscription = Transcription(
                        text: originalText,
                        duration: duration,
                        enhancedText: failureMessage,
                        audioFileURL: permanentURLString,
                        transcriptionModelName: model.displayName,
                        aiEnhancementModelName: enhancementConfiguration.modelName
                            ?? enhancementConfiguration.provider?.defaultModel,
                        promptName: enhancementConfiguration.prompt?.title,
                        transcriptionDuration: transcriptionDuration,
                        modeName: modeName,
                        modeEmoji: modeEmoji,
                        rawTranscript: rawASRText,
                        normalizedTranscript: normalizationResult.normalizedText,
                        activeContextIDs: normalizationResult.activeContextIDs,
                        canonicalizationReplacements: normalizationResult.replacements,
                        canonicalizationSuggestions: normalizationResult.suggestions,
                        asrEngineID: VocoCanonicalizationPipeline.asrEngineID(for: model),
                        languageMode: VocoCanonicalizationPipeline.selectedLanguageMode(),
                        confidenceAssessment: confidenceAssessment
                    )
                    recordRetranscriptionSource(on: newTranscription)
                    newTranscription.transcriptionStatus = TranscriptionStatus.completed.rawValue
                    modelContext.insert(newTranscription)
                    do {
                        try modelContext.save()
                        NotificationCenter.default.post(name: .transcriptionCreated, object: newTranscription)
                        NotificationCenter.default.post(name: .transcriptionCompleted, object: newTranscription)
                    } catch {
                        logger.error("❌ Failed to save transcription: \(error, privacy: .public)")
                    }

                    await MainActor.run {
                        isTranscribing = false
                    }

                    return AudioRetranscriptionResult(
                        transcription: newTranscription,
                        enhancementFailure: failureDescription
                    )
                }
            } else {
                let newTranscription = Transcription(
                    text: originalText,
                    duration: duration,
                    audioFileURL: permanentURLString,
                    transcriptionModelName: model.displayName,
                    promptName: nil,
                    transcriptionDuration: transcriptionDuration,
                    modeName: modeName,
                    modeEmoji: modeEmoji,
                    rawTranscript: rawASRText,
                    normalizedTranscript: normalizationResult.normalizedText,
                    activeContextIDs: normalizationResult.activeContextIDs,
                    canonicalizationReplacements: normalizationResult.replacements,
                    canonicalizationSuggestions: normalizationResult.suggestions,
                    asrEngineID: VocoCanonicalizationPipeline.asrEngineID(for: model),
                    languageMode: VocoCanonicalizationPipeline.selectedLanguageMode(),
                    confidenceAssessment: confidenceAssessment
                )
                recordRetranscriptionSource(on: newTranscription)
                newTranscription.transcriptionStatus = TranscriptionStatus.completed.rawValue
                modelContext.insert(newTranscription)
                do {
                    try modelContext.save()
                    NotificationCenter.default.post(name: .transcriptionCreated, object: newTranscription)
                    NotificationCenter.default.post(name: .transcriptionCompleted, object: newTranscription)
                } catch {
                    logger.error("❌ Failed to save transcription: \(error, privacy: .public)")
                }

                await MainActor.run {
                    isTranscribing = false
                }

                return AudioRetranscriptionResult(
                    transcription: newTranscription,
                    enhancementFailure: nil
                )
            }
        } catch {
            logger.error("❌ Transcription failed: \(error, privacy: .public)")
            currentError = .transcriptionFailed
            isTranscribing = false
            throw error
        }
    }
}
