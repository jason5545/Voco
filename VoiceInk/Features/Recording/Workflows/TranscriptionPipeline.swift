import Foundation
import SwiftData
import os

/// Handles the full post-recording pipeline:
/// transcribe → filter → format → word-replace → AI enhance → deliver → save
@MainActor
class TranscriptionPipeline {
    struct AssistantHooks {
        let isFollowUp: Bool
        let sendFollowUp: (String, Transcription) async -> Void
        let startResponse: (String, EnhancementRuntimeConfiguration) async -> Void
        let showResponse: (String, String?) async -> Void
        let failResponse: (String) async -> Void

        static let inactive = AssistantHooks(
            isFollowUp: false,
            sendFollowUp: { _, _ in },
            startResponse: { _, _ in },
            showResponse: { _, _ in },
            failResponse: { _ in }
        )
    }

    let modelContext: ModelContext
    private let serviceRegistry: VocoTranscriptionServiceRegistry
    let enhancementService: AIEnhancementService?
    private let delivery: TranscriptionDelivery
    private let dictationPrivacy: VocoDictationPrivacyController?
    private let shadowLogger: PhoneticShadowLogger
    let logger = Logger(subsystem: AppIdentifiers.subsystem, category: "TranscriptionPipeline")

    private var isEphemeral: Bool { dictationPrivacy?.isEphemeral ?? false }

    init(
        modelContext: ModelContext,
        serviceRegistry: VocoTranscriptionServiceRegistry,
        enhancementService: AIEnhancementService?,
        delivery: TranscriptionDelivery? = nil,
        dictationPrivacy: VocoDictationPrivacyController? = nil,
        shadowLogger: PhoneticShadowLogger? = nil
    ) {
        self.modelContext = modelContext
        self.serviceRegistry = serviceRegistry
        self.enhancementService = enhancementService
        self.delivery = delivery ?? TranscriptionDelivery()
        self.dictationPrivacy = dictationPrivacy
        self.shadowLogger = shadowLogger ?? .shared
    }

    func run(
        transcription: Transcription,
        audioURL: URL,
        transcriptionConfiguration: TranscriptionRuntimeConfiguration,
        contextStore: RecordingContextSnapshotStore? = nil,
        formattingConfiguration resolveFormattingConfiguration: @escaping () -> TranscriptionFormattingConfiguration,
        session: TranscriptionSession?,
        triggerWordModeSelection: @escaping (String) -> String? = { _ in nil },
        enhancementConfiguration: @escaping () -> EnhancementRuntimeConfiguration?,
        recordingContextSnapshot: @escaping () async -> RecordingContextSnapshot? = { nil },
        outputConfiguration: @escaping () -> OutputRuntimeConfiguration,
        refreshPrivacy: @escaping () async -> Void = {},
        editModeSelection: EditModeSelectionSnapshot? = nil,
        capturedAppPID: pid_t? = nil,
        sendAfterPaste: Bool = false,
        onStateChange: @escaping (RecordingState) -> Void,
        shouldCancel: @escaping () -> Bool,
        onCancel: @escaping () async -> Void,
        onDismiss: @escaping () async -> Void,
        onEditModeComplete: ((WordSubstitution?) -> Void)? = nil,
        assistant: AssistantHooks = .inactive
    ) async {
        let vocabularyPreparation = contextStore?.vocabularyPreparation ?? RecordingVocabularyPreparation(
            savedVocabulary: isEphemeral ? RecordingVocabulary() : CustomVocabularyService.shared.loadSavedVocabulary(from: modelContext)
        )
        defer { vocabularyPreparation.finish() }
        let evidenceBuffer = VocoEvidenceBuffer()
        var shouldCommitEvidence = false
        defer {
            if !shouldCommitEvidence {
                evidenceBuffer.discard()
            }
        }

        await VocoEvidenceScope.$current.withValue(evidenceBuffer) { @MainActor in
            await refreshPrivacy()
            let model = transcriptionConfiguration.model
            var finalText: String?
            var responseError: String?
            var outputForDelivery: OutputRuntimeConfiguration?
            var responseConfig: EnhancementRuntimeConfiguration?
            let vocoProcessor = VocoTranscriptionProcessor(
                modelContext: modelContext,
                serviceRegistry: serviceRegistry,
                enhancementService: enhancementService,
                dictationPrivacy: dictationPrivacy,
                shadowLogger: shadowLogger
            )

        @MainActor func finishCanceledTranscription() async {
            await onCancel()

            let canceledDuration: TimeInterval?
            if transcription.duration > 0 {
                canceledDuration = nil
            } else {
                let duration = await AudioFileMetadata.duration(for: audioURL)
                canceledDuration = duration > 0 ? duration : nil
            }

            transcription.markAsCanceledTranscription(
                duration: canceledDuration,
                modelName: transcription.transcriptionModelName ?? model.displayName
            )

            if !isEphemeral {
                do {
                    SessionMetricRecorder.recordOutcome(of: transcription, in: modelContext)
                    try modelContext.save()
                    DashboardStatsCache.statsDidChange()
                } catch {
                    logger.error("Failed to save canceled transcription: \(error, privacy: .public)")
                }
            }
        }

        if shouldCancel() {
            await finishCanceledTranscription()
            return
        }

        do {
            let transcriptionStart = Date()
            if VocoDictationASRPolicy.usesCloudASR(model) {
                dictationPrivacy?.markCloudASR()
            }
            var text: String
            if let session {
                text = try await session.transcribe(audioURL: audioURL, vocabulary: vocabularyPreparation.current)
            } else {
                text = try await serviceRegistry.transcribe(
                    audioURL: audioURL,
                    model: model,
                    context: transcriptionConfiguration.requestContext.withVocabulary(vocabularyPreparation.current)
                )
            }
            await refreshPrivacy()
            let vocabulary = vocabularyPreparation.finish()
            let modelOutput = text
            text = TranscriptionOutputFilter.filter(text, language: transcriptionConfiguration.language)
            if shouldCancel() {
                await finishCanceledTranscription()
                return
            }
            text = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !isEphemeral, !assistant.isFollowUp,
                let processedText = triggerWordModeSelection(text)
            {
                text = processedText
            }

            let formattingConfiguration = resolveFormattingConfiguration()
            let afterASR = await vocoProcessor.afterASR(
                text: text,
                transcription: transcription,
                audioURL: audioURL,
                model: model,
                transcriptionConfiguration: transcriptionConfiguration,
                formattingConfiguration: formattingConfiguration,
                transcriptionStart: transcriptionStart,
                editModeSelection: editModeSelection,
                onStateChange: onStateChange,
                shouldCancel: shouldCancel,
                onCancel: finishCanceledTranscription,
                onDismiss: onDismiss,
                onEditModeComplete: onEditModeComplete
            )
            guard afterASR.shouldContinue else { return }
            text = afterASR.text
            transcription.rawText = Transcription.storedRawText(modelOutput, processedText: text)

            let resolvedEnhancementConfiguration = enhancementConfiguration()
            let resolvedOutputConfiguration = outputConfiguration()
            let modeMetadata = metadata(
                for: formattingConfiguration.mode ?? resolvedEnhancementConfiguration?.mode
                    ?? resolvedOutputConfiguration.mode ?? transcriptionConfiguration.mode
            )
            // afterASR 已處理詞庫及候選。再套一次會覆蓋情境保護和已修正的文字。
            transcription.modeName = modeMetadata.name
            transcription.modeEmoji = modeMetadata.emoji
            finalText = text

            if !assistant.isFollowUp {
                let shouldRespondInRecorder =
                    !isEphemeral
                    && resolvedOutputConfiguration.outputMode == .respond
                    && resolvedEnhancementConfiguration?.isEnabled == true
                    && resolvedEnhancementConfiguration.map { configuration in
                        enhancementService?.isConfigured(for: configuration) == true
                    } == true
                outputForDelivery = resolvedOutputConfiguration
                responseConfig = shouldRespondInRecorder ? resolvedEnhancementConfiguration : nil

                let isSkipShortEnhancementEnabled = UserDefaults.standard.bool(forKey: "SkipShortEnhancement")
                let savedThreshold = UserDefaults.standard.integer(forKey: "ShortEnhancementWordThreshold")
                let shortEnhancementWordThreshold = savedThreshold > 0 ? savedThreshold : 3
                let shouldSkipEnhancement = !shouldRespondInRecorder && (
                    afterASR.skipEnhancement
                        || (isSkipShortEnhancementEnabled
                            && WordCounter.count(in: text) <= shortEnhancementWordThreshold)
                )

                await refreshPrivacy()
                if !isEphemeral,
                    let enhancementService,
                    let resolvedEnhancementConfiguration,
                    resolvedEnhancementConfiguration.isEnabled,
                    enhancementService.isConfigured(for: resolvedEnhancementConfiguration),
                    !shouldSkipEnhancement
                {
                    if shouldCancel() {
                        await finishCanceledTranscription()
                        return
                    }

                    onStateChange(.enhancing)
                    let textForAI = text
                    if shouldRespondInRecorder {
                        await assistant.startResponse(textForAI, resolvedEnhancementConfiguration)
                    }

                    do {
                        let contextSnapshot = await recordingContextSnapshot()
                        if shouldCancel() || Task.isCancelled {
                            await finishCanceledTranscription()
                            return
                        }
                        await refreshPrivacy()
                        if !isEphemeral {
                            transcription.aiEnhancementModelName =
                                resolvedEnhancementConfiguration.modelName
                                ?? resolvedEnhancementConfiguration.provider?.defaultModel
                            transcription.promptName = resolvedEnhancementConfiguration.prompt?.title
                            let enhancementResult = try await enhancementService.enhance(
                                textForAI,
                                configuration: resolvedEnhancementConfiguration,
                                contextSnapshot: contextSnapshot,
                                vocabulary: vocabulary
                            )
                            transcription.enhancementDuration = enhancementResult.duration
                            let acceptedText = await vocoProcessor.postEnhancement(
                                enhancementResult.text,
                                originalText: text,
                                transcription: transcription
                            )
                            transcription.enhancedText = acceptedText == text ? nil : acceptedText
                            transcription.promptName =
                                enhancementResult.promptName ?? resolvedEnhancementConfiguration.prompt?.title
                            transcription.aiRequestSystemMessage = enhancementResult.systemMessage
                            transcription.aiRequestUserMessage = enhancementResult.userMessage
                            finalText = acceptedText
                        }
                    } catch {
                        let errorDescription = EnhancementFailureFormatter.description(for: error)
                        let failureMessage = EnhancementFailureFormatter.message(description: errorDescription)
                        transcription.enhancedText = failureMessage
                        responseError = errorDescription
                        await MainActor.run {
                            _ = NotificationManager.shared.showNotification(
                                title: failureMessage,
                                type: .warning
                            )
                        }
                        if shouldCancel() {
                            await finishCanceledTranscription()
                            return
                        }
                    }
                }
            }

            transcription.transcriptionStatus = TranscriptionStatus.completed.rawValue
        } catch {
            let errorDescription = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription

            let failureMessage = String(format: String(localized: "Transcription Failed: %@"), errorDescription)

            // Stay quiet for cancels, silent recordings and accidental taps.
            let recordedDuration = await AudioFileMetadata.duration(for: audioURL)
            let isAccidentalTap = recordedDuration < 0.5
            var isSilentRecording = false
            if case .noSpeechDetected? = error as? CloudTranscriptionError { isSilentRecording = true }
            if !shouldCancel(), !(error is CancellationError), !isSilentRecording, !isAccidentalTap {
                await MainActor.run {
                    _ = NotificationManager.shared.showNotification(
                        title: failureMessage,
                        type: .error,
                        duration: 5.0
                    )
                }
            }

            transcription.text = failureMessage
            transcription.rawText = nil
            transcription.transcriptionStatus = TranscriptionStatus.failed.rawValue
        }

        @MainActor func saveTranscriptionAndPostCompletion(targetApp: SessionMetricRecorder.TargetApp?) {
            if isEphemeral {
                evidenceBuffer.discard()
                return
            }

            var didInsertSessionMetric = false
            if transcription.transcriptionStatus == TranscriptionStatus.completed.rawValue {
                didInsertSessionMetric = vocoProcessor.record(transcription: transcription, model: model, targetApp: targetApp)
            } else {
                SessionMetricRecorder.recordOutcome(of: transcription, in: modelContext)
            }

            do {
                try modelContext.save()
                if transcription.transcriptionStatus == TranscriptionStatus.completed.rawValue {
                    evidenceBuffer.commit()
                    shouldCommitEvidence = true
                }
                if didInsertSessionMetric || transcription.transcriptionStatus != TranscriptionStatus.completed.rawValue {
                    DashboardStatsCache.statsDidChange()
                }
                NotificationCenter.default.post(name: .transcriptionCompleted, object: transcription)
            } catch {
                logger.error("Failed to save transcription: \(error, privacy: .public)")
            }
        }

        if shouldCancel() {
            await finishCanceledTranscription()
            return
        }

        await refreshPrivacy()
        let configuredOutput = outputForDelivery ?? outputConfiguration()
        let resolvedOutput = isEphemeral
            ? OutputRuntimeConfiguration(
                mode: configuredOutput.mode,
                outputMode: .paste,
                autoSendKey: .none,
                customCommand: nil
            )
            : configuredOutput
        finalText = await vocoProcessor.preDelivery(
            text: finalText,
            transcription: transcription,
            audioURL: audioURL,
            model: model,
            output: resolvedOutput,
            isAssistantFollowUp: assistant.isFollowUp,
            capturedAppPID: capturedAppPID
        )

        var correction: PronunciationReviews.PendingCorrection?
        if !isEphemeral, !assistant.isFollowUp, resolvedOutput.outputMode == .paste,
           !sendAfterPaste, !resolvedOutput.autoSendKey.isEnabled, !shouldCancel(), !Task.isCancelled {
            correction = await vocoProcessor.prepareCorrection(
                transcription, audioURL: audioURL, target: capturedAppPID
            )
        }
        if shouldCancel() || Task.isCancelled {
            await finishCanceledTranscription()
            return
        }

        let targetApp = await delivery.deliver(
            TranscriptionDelivery.Request(
                transcription: transcription,
                text: finalText,
                output: resolvedOutput,
                responseConfig: responseConfig,
                responseError: responseError,
                isAssistantFollowUp: assistant.isFollowUp,
                sendAfterPaste: sendAfterPaste,
                pronunciationCorrection: correction,
                isEphemeral: isEphemeral,
                refreshPrivacy: {
                    await refreshPrivacy()
                    return self.isEphemeral
                }
            ),
            actions: TranscriptionDelivery.Actions(
                setState: onStateChange,
                dismiss: onDismiss,
                sendFollowUp: assistant.sendFollowUp,
                showResponse: assistant.showResponse,
                failResponse: assistant.failResponse
            )
        )

        saveTranscriptionAndPostCompletion(targetApp: targetApp)
        if shouldCommitEvidence, !isEphemeral, !shouldCancel(), !Task.isCancelled,
           resolvedOutput.outputMode == .paste, !assistant.isFollowUp {
            vocoProcessor.reviewDelivered(transcription, audioURL: audioURL, correction: correction)
        }
        }
    }

    private func metadata(for mode: ModeConfig?) -> (name: String?, emoji: String?) {
        guard let mode, mode.isEnabled else {
            return (nil, nil)
        }

        return (mode.name, mode.icon.value)
    }
}
