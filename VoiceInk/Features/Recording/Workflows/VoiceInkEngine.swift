import AVFoundation
import AppKit
import Foundation
import SwiftData
import SwiftUI
import os

@MainActor
class VoiceInkEngine: NSObject, ObservableObject {
    private enum RecordingUseCase {
        case newSession
        case assistantFollowUp

        var isAssistantFollowUp: Bool {
            self == .assistantFollowUp
        }
    }

    @Published var recordingState: RecordingState = .idle {
        didSet {
            guard oldValue != recordingState else { return }
            ShortcutDiagnostics.notice("recording-state old=\(oldValue) new=\(recordingState) visible=\(recorderUIManager?.isRecorderPanelVisible ?? false) startID=\(activeRecordingStartID?.uuidString ?? "none")")
        }
    }
    @Published var shouldCancelRecording = false
    @Published var partialTranscript: String = ""
    var currentSession: TranscriptionSession?
    private var currentSessionTranscriptionConfiguration: TranscriptionRuntimeConfiguration?
    private(set) var activeRecordingStartID: UUID?
    private var activePipelineTranscriptionID: UUID?
    private var canceledPipelineTranscriptionIDs = Set<UUID>()
    private var activeRecordingUseCase: RecordingUseCase = .newSession
    private var activePipelineUseCase: RecordingUseCase = .newSession
    private var activeRecordingContextStore: RecordingContextSnapshotStore?
    private var activeRecordingContextTasks: [Task<Void, Never>] = []
    private var voiceInkRefinePreparationTask: Task<Void, Never>?

    let vocoCoordinator = VocoEngineCoordinator()
    let recorder: Recorder
    let dictationPrivacy: VocoDictationPrivacyController
    var recordedFile: URL? = nil
    let recordingsDirectory: URL

    // Injected managers
    let whisperModelManager: WhisperModelManager
    let transcriptionModelManager: TranscriptionModelManager
    weak var recorderUIManager: RecorderPanelPresenting?
    weak var prewarmService: ModelPrewarmService?

    let modelContext: ModelContext
    internal let serviceRegistry: VocoTranscriptionServiceRegistry
    let enhancementService: AIEnhancementService?
    let assistantSession = AssistantSession()
    let assistantChat: AssistantChatService?
    private let pipeline: TranscriptionPipeline
    private let screenTextProvider: (@MainActor () async -> String?)?

    let logger = Logger(subsystem: AppIdentifiers.subsystem, category: "VoiceInkEngine")

    init(
        modelContext: ModelContext,
        whisperModelManager: WhisperModelManager,
        transcriptionModelManager: TranscriptionModelManager,
        enhancementService: AIEnhancementService? = nil,
        recorder: Recorder? = nil,
        recordingsDirectory: URL? = nil,
        serviceRegistry: VocoTranscriptionServiceRegistry? = nil,
        delivery: TranscriptionDelivery? = nil,
        dictationPrivacy: VocoDictationPrivacyController? = nil,
        screenTextProvider: (@MainActor () async -> String?)? = nil,
        shadowLogger: PhoneticShadowLogger? = nil
    ) {
        self.modelContext = modelContext
        self.whisperModelManager = whisperModelManager
        self.transcriptionModelManager = transcriptionModelManager
        self.enhancementService = enhancementService
        self.recorder = recorder ?? Recorder()
        self.dictationPrivacy = dictationPrivacy ?? VocoDictationPrivacyController(cleanStaleRecordings: !VoiceInkApp.isRunningTests)
        self.screenTextProvider = screenTextProvider
        if let aiService = enhancementService?.getAIService() {
            self.assistantChat = AssistantChatService(
                modelContext: modelContext,
                aiService: aiService
            )
        } else {
            self.assistantChat = nil
        }

        self.recordingsDirectory = recordingsDirectory
            ?? AppDirectories.recordings

        self.serviceRegistry = serviceRegistry ?? VocoTranscriptionServiceRegistry(
            modelProvider: whisperModelManager,
            modelsDirectory: whisperModelManager.modelsDirectory,
            modelContext: modelContext
        )
        self.pipeline = TranscriptionPipeline(
            modelContext: modelContext,
            serviceRegistry: self.serviceRegistry,
            enhancementService: enhancementService,
            delivery: delivery,
            dictationPrivacy: self.dictationPrivacy,
            shadowLogger: shadowLogger
        )

        super.init()

        self.dictationPrivacy.onStateChange = { [weak self] in
            self?.objectWillChange.send()
        }
        vocoCoordinator.forwardChanges(to: self)
        setupNotifications()
        createRecordingsDirectoryIfNeeded()
    }

    private func createRecordingsDirectoryIfNeeded() {
        do {
            try FileManager.default.createDirectory(
                at: recordingsDirectory, withIntermediateDirectories: true, attributes: nil)
        } catch {
            logger.error("❌ Error creating recordings directory: \(error, privacy: .public)")
        }
    }

    // MARK: - Toggle Record

    func toggleRecord(modeId: UUID? = nil, isAssistantFollowUp: Bool = false, sendAfterPaste: Bool = false) async {
        if recordingState == .starting {
            await cancelRecording()
            return
        }

        if recordingState == .recording {
            // 等待錄音裝置停止時，下一次錄音可能已經取代這一段的狀態。
            let audioURL = recordedFile
            let store = activeRecordingContextStore
            let tasks = activeRecordingContextTasks
            let session = currentSession
            let configuration = currentSessionTranscriptionConfiguration
                ?? ModeRuntimeResolver.transcriptionConfiguration(transcriptionModelManager: transcriptionModelManager)
            activePipelineUseCase = activeRecordingUseCase
            activeRecordingUseCase = .newSession
            activeRecordingStartID = nil
            partialTranscript = ""
            recordingState = .transcribing
            await recorder.stopRecording()
            if recordedFile == audioURL {
                dictationPrivacy.refreshSignal()
                await waitForEditModeDetectionIfNeeded()
            }
            guard recordedFile == audioURL else {
                tasks.forEach { $0.cancel() }
                store?.vocabularyPreparation.finish()
                session?.cancel()
                return
            }

            if let recordedFile = audioURL {
                if !shouldCancelRecording {
                    let transcription = makeRecordingTranscription(
                        for: recordedFile,
                        text: "",
                        duration: 0,
                        transcriptionStatus: .pending
                    )
                    let shouldInsertPendingTranscription = !isEphemeralDictation
                    dictationPrivacy.trackPendingTranscription(
                        transcription,
                        inserted: shouldInsertPendingTranscription
                    )
                    if shouldInsertPendingTranscription {
                        modelContext.insert(transcription)
                        try? modelContext.save()
                        NotificationCenter.default.post(name: .transcriptionCreated, object: transcription)
                    }

                    await runPipeline(
                        on: transcription,
                        audioURL: recordedFile,
                        transcriptionConfiguration: configuration,
                        session: session,
                        contextStore: store,
                        contextTasks: tasks,
                        sendAfterPaste: sendAfterPaste
                    )
                } else {
                    await finishActiveRecorderCancellation()
                }
            } else {
                cancelCurrentSession()
                if !shouldCancelRecording {
                    logger.error("❌ No recorded file found after stopping recording")
                }
                recordingState = .idle
                await cleanupResources()
                dictationPrivacy.endSession()
            }
        } else {
            let canContinueAssistantSession = isAssistantFollowUp && assistantSession.canSendFollowUp
            let recordingUseCase: RecordingUseCase = canContinueAssistantSession ? .assistantFollowUp : .newSession

            dictationPrivacy.beginSessionIfNeeded()
            if isEphemeralDictation {
                forkState.clearEditMode()
            }
            activePipelineTranscriptionID = nil
            shouldCancelRecording = false
            partialTranscript = ""
            activeRecordingUseCase = recordingUseCase
            clearActiveRecordingContext()

            if !recordingUseCase.isAssistantFollowUp {
                assistantSession.reset()
            }

            guard requestRecordPermission() else {
                logger.error("Recording permission denied")
                dictationPrivacy.endSession()
                return
            }
            StartupTracer.checkpoint("toggleRecord_permission_granted")
            let startID = UUID()
            activeRecordingStartID = startID
            self.recordingState = .starting
            guard await passesRecordingPreflight() else {
                if activeRecordingStartID == startID {
                    activeRecordingStartID = nil
                    dictationPrivacy.endSession()
                }
                return
            }
            guard activeRecordingStartID == startID, !shouldCancelRecording else { return }
            guard recorderUIManager?.isRecorderPanelVisible == true else {
                await cancelRecording()
                return
            }
            let capturedApp = NSWorkspace.shared.frontmostApplication
            capturedFrontAppPID = capturedApp?.processIdentifier
            cacheEditModeAppContext(capturedAppName: capturedApp?.localizedName)
            let activeModeTask = ActiveWindowService.shared.beginApplyingConfiguration(modeId: modeId) { [weak self] in
                guard let self else { return false }
                return self.activeRecordingStartID == startID && !self.shouldCancelRecording
            }

            if isEphemeralDictation {
                await activeModeTask.value
                guard activeRecordingStartID == startID, !shouldCancelRecording else { return }
                let resolution = ModeRuntimeResolver.transcriptionModelResolution(
                    transcriptionModelManager: transcriptionModelManager
                )
                if case .available(_, let model) = resolution,
                   VocoDictationASRPolicy.usesCloudASR(model)
                {
                    activeModeTask.cancel()
                    activeRecordingStartID = nil
                    activeRecordingUseCase = .newSession
                    recordingState = .idle
                    capturedFrontAppPID = nil
                    clearActiveRecordingContext()
                    dictationPrivacy.endSession()
                    NotificationManager.shared.showNotification(
                        title: VocoDictationPrivacyController.cloudASRRejectedMessage,
                        type: .error,
                        duration: 7.0
                    )
                    await recorderUIManager?.dismissRecorderPanel()
                    return
                }
            }

            do {
                let startFlow = try await VocoRecordingStartFlow.run(
                    makeRecordingURL: {
                        let fileName = "\(UUID().uuidString).wav"
                        return self.dictationPrivacy.makeRecordingURL(
                            default: self.recordingsDirectory.appendingPathComponent(fileName)
                        )
                    },
                    setRecordedFile: {
                        self.recordedFile = $0
                    },
                    setAudioChunkCallback: {
                        self.recorder.onAudioChunk = $0
                    },
                    setRecordingStateStarting: {
                        self.recordingState = .starting
                    },
                    scheduleSystemMute: {
                        self.recorder.scheduleSystemMute()
                    },
                    startRecording: {
                        try await self.recorder.startRecording(toOutputFile: $0)
                    }
                )
                let permanentURL = startFlow.recordingURL
                let realtimeAudioGate = startFlow.realtimeAudioGate

                            guard self.activeRecordingStartID == startID,
                                self.recorderUIManager?.isRecorderPanelVisible ?? false,
                                !self.shouldCancelRecording
                            else {
                                activeModeTask.cancel()
                                let shouldKeepRecordingFile = self.shouldCancelRecording
                                if self.activeRecordingStartID == startID {
                                    await self.recorder.stopRecording()
                                    if !shouldKeepRecordingFile {
                                        self.recordedFile = nil
                                    }
                                    self.recordingState = .idle
                                    self.activeRecordingStartID = nil
                                }
                                self.dictationPrivacy.removeRecordingIfNeeded(at: permanentURL)
                                self.dictationPrivacy.endSession()
                                return
                            }

                            self.recordingState = .recording

                            // Only retire the previous paste session once recording
                            // has actually started. Preflight/permission failures
                            // must leave it available for Auto Learn capture.
                            if !self.isEphemeralDictation, AutoLearnSettings.isEnabled {
                                await AutoLearnService.shared.recordingDidStart()
                            }

                            await activeModeTask.value

                            guard self.recordingState == .recording,
                                self.activeRecordingStartID == startID,
                                !self.shouldCancelRecording
                            else {
                                return
                            }

                            let modelResolution = ModeRuntimeResolver.transcriptionModelResolution(
                                transcriptionModelManager: self.transcriptionModelManager
                            )
                            guard
                                let transcriptionConfiguration = ModeRuntimeResolver.transcriptionConfiguration(
                                    from: modelResolution
                                )
                            else {
                                let failure = self.recordingModelFailure(for: modelResolution)
                                NotificationManager.shared.showNotification(
                                    title: failure.title,
                                    type: .error,
                                    duration: 7.0,
                                    actionButton: (failure.actionLabel, failure.action)
                                )
                                await self.recorder.stopRecording()
                                try? FileManager.default.removeItem(at: permanentURL)
                                self.recordedFile = nil
                                self.recordingState = .idle
                                self.activeRecordingStartID = nil
                                self.clearActiveRecordingContext()
                                await self.cleanupResources()
                                self.dictationPrivacy.endSession()
                                await self.recorderUIManager?.dismissRecorderPanel()
                                return
                            }

                            self.startRecordingContextCapture(language: transcriptionConfiguration.language)
                            if self.serviceRegistry.shouldUseRealtimeTranscription(for: transcriptionConfiguration) {
                                let session = self.serviceRegistry.createSession(
                                    for: transcriptionConfiguration,
                                    onPartialTranscript: { [weak self] partial in
                                        Task { @MainActor in
                                            guard let self,
                                                self.activeRecordingStartID == startID,
                                                self.recordingState == .recording
                                            else {
                                                return
                                            }
                                            self.partialTranscript = partial
                                        }
                                    }
                                )
                                self.currentSession = session
                                self.currentSessionTranscriptionConfiguration = transcriptionConfiguration
                                if VocoDictationASRPolicy.usesCloudASR(transcriptionConfiguration.model) {
                                    self.dictationPrivacy.markCloudASR()
                                }
                                let realCallback = try await session.prepare(
                                    configuration: transcriptionConfiguration,
                                    vocabulary: self.activeRecordingContextStore?.vocabularyPreparation.current ?? RecordingVocabulary()
                                )

                                guard self.activeRecordingStartID == startID,
                                    self.recordingState == .recording,
                                    !self.shouldCancelRecording
                                else {
                                    session.cancel()
                                    realtimeAudioGate.reset()
                                    if self.activeRecordingStartID == startID,
                                        self.currentSession === session
                                    {
                                        self.recorder.onAudioChunk = nil
                                        self.currentSession = nil
                                        self.currentSessionTranscriptionConfiguration = nil
                                    }
                                    return
                                }

                                if let realCallback {
                                    realtimeAudioGate.activate(realCallback)
                                    let droppedStartupChunks = realtimeAudioGate.takeDroppedChunkCount()
                                    if droppedStartupChunks > 0 {
                                        self.logger.warning(
                                            "Realtime startup audio gate dropped \(droppedStartupChunks, privacy: .public) chunks before streaming became active"
                                        )
                                    }
                                } else {
                                    realtimeAudioGate.reset()
                                    if self.activeRecordingStartID == startID,
                                        self.currentSession === session
                                    {
                                        self.recorder.onAudioChunk = nil
                                        self.currentSession = nil
                                        self.currentSessionTranscriptionConfiguration = nil
                                    }
                                }
                            } else {
                                self.currentSession = nil
                                self.currentSessionTranscriptionConfiguration = nil
                                self.recorder.onAudioChunk = nil
                                realtimeAudioGate.reset()
                            }

                            self.scheduleVoiceInkRefinePreparation(for: startID)

                            Task { @MainActor [weak self] in
                                guard let self else { return }

                                let currentModel = ModeRuntimeResolver.transcriptionConfiguration(
                                    transcriptionModelManager: self.transcriptionModelManager
                                )?.model

                                if let model = currentModel,
                                    model.provider == .whisper
                                {
                                    if let localWhisperModel = self.whisperModelManager.availableModels.first(where: {
                                        $0.name == model.name
                                    }),
                                        self.whisperModelManager.whisperContext == nil
                                    {
                                        do {
                                            try await self.whisperModelManager.loadModel(localWhisperModel)
                                        } catch {
                                            self.logger.error("❌ Model loading failed: \(error, privacy: .public)")
                                        }
                                    }
                                } else if let fluidAudioModel = currentModel as? FluidAudioModel {
                                    // Unified streaming does not need the offline encoder.
                                    if transcriptionConfiguration.isRealtimeEnabled,
                                        FluidAudioModelManager.isParakeetUnifiedModel(named: fluidAudioModel.name)
                                    {
                                        return
                                    }
                                    try? await self.serviceRegistry.fluidAudioTranscriptionService.loadModel(
                                        for: fluidAudioModel)
                                } else if let transcribeCppModel = currentModel as? TranscribeCppModel {
                                    try? await self.serviceRegistry.transcribeCppTranscriptionService.loadModel(
                                        for: transcribeCppModel)
                                } else if let mlxModel = currentModel as? WhisperMLXModel {
                                    try? await self.serviceRegistry.whisperMLXTranscriptionService.preloadModel(
                                        for: mlxModel
                                    )
                                }

                            }

                        } catch {
                            activeModeTask.cancel()
                            guard self.activeRecordingStartID == startID else { return }
                            self.logger.error("Recording failed to start: \(error, privacy: .public)")
                            let audioFailure = self.recordingAudioFailure(for: error)
                            if audioFailure == nil {
                                await self.recorder.stopRecording()
                            }
                            self.cancelCurrentSession()
                            if let recordedFile = self.recordedFile {
                                try? FileManager.default.removeItem(at: recordedFile)
                            }
                            self.recordingState = .idle
                            self.recordedFile = nil
                            self.activeRecordingStartID = nil
                            self.clearActiveRecordingContext()
                            await self.cleanupResources()
                            self.dictationPrivacy.endSession()
                            if let failure = audioFailure {
                                NotificationManager.shared.showNotification(
                                    title: failure.title,
                                    type: .error,
                                    duration: 7.0,
                                    actionButton: (failure.actionLabel, failure.action)
                                )
                            } else {
                                NotificationManager.shared.showNotification(
                                    title: String(localized: "Recording failed to start"), type: .error)
                            }
                            await self.recorderUIManager?.dismissRecorderPanel()
            }
        }
    }

    private func requestRecordPermission() -> Bool {
        true
    }

    @MainActor
    private func recordingModelFailure(
        for resolution: ModeTranscriptionModelResolution
    ) -> (title: String, actionLabel: String, action: () -> Void) {
        switch resolution {
        case .noMode:
            return (
                String(localized: "No mode configured"),
                String(localized: "Manage Modes"),
                ModeSetupNavigator.openModesSettings
            )
        case .noSelection(let mode):
            return (
                String(
                    format: String(localized: "No transcription model is selected for the '%@' mode"),
                    mode.name
                ),
                String(localized: "Manage Modes"),
                ModeSetupNavigator.openModesSettings
            )
        case .modelNotFound(let mode):
            return (
                String(
                    format: String(localized: "The transcription model selected for the '%@' mode is unavailable"),
                    mode.name
                ),
                String(localized: "Manage Modes"),
                ModeSetupNavigator.openModesSettings
            )
        case .unavailable(let mode, let model), .available(let mode, let model):
            return (
                String(
                    format: String(localized: "'%@' is not available for the %@ mode"),
                    model.displayName,
                    mode.name
                ),
                String(localized: "Manage AI Models"),
                ModeSetupNavigator.openModelsSettings
            )
        }
    }

    /// Checks requirements that do not depend on asynchronous app and URL mode resolution.
    @MainActor
    private func passesRecordingPreflight() async -> Bool {
        if !ModeManager.shared.hasEnabledConfiguration {
            await failRecordingPreflight(
                title: String(localized: "No mode configured"),
                actionLabel: String(localized: "Manage Modes"),
                action: ModeSetupNavigator.openModesSettings
            )
            return false
        }

        return true
    }

    @MainActor
    private func failRecordingPreflight(
        title: String,
        actionLabel: String,
        action: @escaping () -> Void
    ) async {
        logger.error("❌ Recording preflight failed: \(title, privacy: .public)")
        recordingState = .idle
        NotificationManager.shared.showNotification(
            title: title,
            type: .error,
            duration: 7.0,
            actionButton: (actionLabel, action)
        )
        await recorderUIManager?.dismissRecorderPanel()
    }

    // MARK: - Recording Context

    private func startRecordingContextCapture(language: String) {
        clearActiveRecordingContext()
        guard !isEphemeralDictation else { return }

        let store = RecordingContextSnapshotStore(savedVocabulary: CustomVocabularyService.shared.loadSavedVocabulary(from: modelContext))
        let editModeDetectionTask = forkState.editModeDetectionTask
        let targetPID = capturedFrontAppPID
        activeRecordingContextStore = store
        activeRecordingContextTasks = RecordingContextCaptureService.startCapture(
            into: store,
            language: language,
            selectedTextProvider: { [weak self] in
                guard let self else { return nil }
                if let editModeDetectionTask {
                    await editModeDetectionTask.value
                }
                guard !Task.isCancelled else { return nil }
                if let selection = self.forkState.editModeSelection,
                    selection.pid == targetPID
                {
                    return selection.text
                }
                guard NSWorkspace.shared.frontmostApplication?.processIdentifier == targetPID else {
                    return nil
                }
                let selectedText = await SelectedTextService.fetchSelectedText()
                guard NSWorkspace.shared.frontmostApplication?.processIdentifier == targetPID else {
                    return nil
                }
                return selectedText
            },
            screenTextProvider: screenTextProvider
        )
    }

    private func clearActiveRecordingContext() {
        activeRecordingContextTasks.forEach { $0.cancel() }
        activeRecordingContextTasks.removeAll()
        activeRecordingContextStore?.vocabularyPreparation.finish()
        activeRecordingContextStore = nil
    }

    private func waitForEditModeDetectionIfNeeded(timeoutNanoseconds: UInt64 = 500_000_000) async {
        guard let task = forkState.editModeDetectionTask else { return }
        _ = await EditModeDetectionWaiter.wait(
            for: task,
            timeoutNanoseconds: timeoutNanoseconds
        )
        forkState.editModeDetectionTask = nil
    }

    // MARK: - Pipeline Dispatch

    private func runPipeline(
        on transcription: Transcription,
        audioURL: URL,
        transcriptionConfiguration: TranscriptionRuntimeConfiguration?,
        session: TranscriptionSession?,
        contextStore: RecordingContextSnapshotStore?,
        contextTasks: [Task<Void, Never>],
        sendAfterPaste: Bool
    ) async {
        dictationPrivacy.refreshSignal()
        defer {
            contextTasks.forEach { $0.cancel() }
            contextStore?.vocabularyPreparation.finish()
            dictationPrivacy.discardPendingTranscriptionIfNeeded(in: modelContext)
            dictationPrivacy.removeRecordingIfNeeded(at: audioURL)
            dictationPrivacy.endSession()
        }

        guard let transcriptionConfiguration else {
            transcription.text = String(localized: "Transcription Failed: No model selected")
            transcription.transcriptionStatus = TranscriptionStatus.failed.rawValue
            if !isEphemeralDictation {
                SessionMetricRecorder.recordOutcome(of: transcription, in: modelContext)
                try? modelContext.save()
                DashboardStatsCache.statsDidChange()
                NotificationManager.shared.showNotification(title: transcription.text, type: .error, duration: 5.0)
            }
            recordingState = .idle
            activePipelineUseCase = .newSession
            return
        }

        let transcriptionID = transcription.id
        activePipelineTranscriptionID = transcriptionID

        let editModeSelection = isEphemeralDictation
            ? nil
            : EditModeSelectionSnapshotPolicy.validated(
                forkState.editModeSelection,
                capturedAppPID: capturedFrontAppPID
            )

        await pipeline.run(
            transcription: transcription,
            audioURL: audioURL,
            transcriptionConfiguration: transcriptionConfiguration,
            contextStore: contextStore,
            formattingConfiguration: {
                ModeRuntimeResolver.transcriptionFormattingConfiguration()
            },
            session: session,
            triggerWordModeSelection: { [weak self] text in
                guard let self, !self.isEphemeralDictation else { return nil }
                return self.selectTriggerWordModeIfNeeded(for: text)
            },
            enhancementConfiguration: { [weak self] in
                guard let self,
                    let enhancementService = self.enhancementService,
                    let aiService = enhancementService.getAIService()
                else {
                    return nil
                }
                return ModeRuntimeResolver.currentEnhancementConfiguration(
                    enhancementService: enhancementService,
                    aiService: aiService
                )
            },
            recordingContextSnapshot: {
                await MainActor.run {
                    contextStore?.snapshot
                }
            },
            outputConfiguration: {
                ModeRuntimeResolver.outputConfiguration()
            },
            refreshPrivacy: { [weak self] in
                self?.dictationPrivacy.refreshSignal()
            },
            editModeSelection: editModeSelection,
            capturedAppPID: capturedFrontAppPID,
            sendAfterPaste: sendAfterPaste,
            onStateChange: { [weak self] state in
                guard let self, self.activePipelineTranscriptionID == transcriptionID else { return }
                self.recordingState = state
            },
            shouldCancel: { [weak self] in
                guard let self else { return false }
                return self.canceledPipelineTranscriptionIDs.contains(transcriptionID)
                    || (self.activePipelineTranscriptionID == transcriptionID && self.shouldCancelRecording)
            },
            onCancel: { [weak self, session] in
                guard let self else { return }
                self.cancelPipelineSession(transcriptionID: transcriptionID, session: session)
            },
            onDismiss: { [weak self] in
                guard let self, self.activePipelineTranscriptionID == transcriptionID else { return }
                self.forkState.clearEditMode()
                await self.recorderUIManager?.dismissRecorderPanel()
            },
            onEditModeComplete: { [weak self] substitution in
                guard let self else { return }
                self.forkState.pendingDictionaryEntry = substitution
                self.forkState.clearEditMode()
                self.recordingState = .idle
                self.startDictionaryDismissTimer()
            },
            assistant: TranscriptionPipeline.AssistantHooks(
                isFollowUp: !isEphemeralDictation && activePipelineUseCase.isAssistantFollowUp,
                sendFollowUp: { [weak self] text, transcription in
                    guard let self, self.activePipelineTranscriptionID == transcriptionID else { return }
                    await self.sendAssistantFollowUp(text, transcription: transcription)
                },
                startResponse: { [weak self] transcript, configuration in
                    guard let self, self.activePipelineTranscriptionID == transcriptionID else { return }
                    self.assistantSession.beginInitialResponse(
                        transcript: transcript,
                        provider: configuration.provider,
                        modelName: configuration.modelName ?? configuration.provider?.defaultModel,
                        modeName: configuration.mode?.name,
                        modeEmoji: configuration.mode?.icon.value,
                        promptName: configuration.prompt?.title
                    )
                },
                showResponse: { [weak self] response, systemPrompt in
                    guard let self, self.activePipelineTranscriptionID == transcriptionID else { return }
                    await self.completeAssistantResponse(response, systemPrompt: systemPrompt)
                },
                failResponse: { [weak self] message in
                    guard let self, self.activePipelineTranscriptionID == transcriptionID else { return }
                    self.assistantSession.fail(message)
                }
            )
        )

        defer {
            canceledPipelineTranscriptionIDs.remove(transcriptionID)
        }

        guard activePipelineTranscriptionID == transcriptionID else { return }
        await finishRecorderSession()
        scheduleModelResourceCleanup()
        guard activePipelineTranscriptionID == transcriptionID else { return }

        activePipelineTranscriptionID = nil
        currentSession = nil
        currentSessionTranscriptionConfiguration = nil
        recordedFile = nil
        shouldCancelRecording = false
        activePipelineUseCase = .newSession
        clearActiveRecordingContext()
        capturedFrontAppPID = nil

        if recordingState == .transcribing || recordingState == .enhancing || recordingState == .busy {
            recordingState = .idle
        }
    }

    private func selectTriggerWordModeIfNeeded(for text: String) -> String? {
        guard let (triggeredMode, processedText) = ModeManager.shared.getConfigurationForTriggerWord(text) else {
            return nil
        }

        ModeManager.shared.setActiveConfiguration(triggeredMode)
        return processedText
    }

    // MARK: - Cancellation

    func cancelRecording() async {
        let shouldFinishSessionImmediately: Bool
        switch recordingState {
        case .starting, .recording:
            requestRecordingCancellation()
            await finishActiveRecorderCancellation()
            shouldFinishSessionImmediately = false
        case .transcribing, .enhancing:
            requestRecordingCancellation()
            partialTranscript = ""
            recordingState = .idle
            shouldFinishSessionImmediately = false
        case .idle, .busy:
            partialTranscript = ""
            shouldCancelRecording = false
            recordingState = .idle
            shouldFinishSessionImmediately = true
        }

        if shouldFinishSessionImmediately {
            await finishRecorderSession()
            dictationPrivacy.endSession()
        }
    }

    func resetRecordingSession() async {
        cancelCurrentSession()
        activeRecordingStartID = nil
        activePipelineTranscriptionID = nil
        canceledPipelineTranscriptionIDs.removeAll()
        shouldCancelRecording = false
        partialTranscript = ""
        assistantSession.reset()
        activeRecordingUseCase = .newSession
        activePipelineUseCase = .newSession
        clearActiveRecordingContext()
        forkState.clearEditMode()
        capturedFrontAppPID = nil
        await recorder.stopRecording()
        if let recordedFile {
            dictationPrivacy.removeRecordingIfNeeded(at: recordedFile)
        }
        recordedFile = nil
        recordingState = .idle
        await cleanupResources()
        dictationPrivacy.endSession()
    }

    private func requestRecordingCancellation() {
        shouldCancelRecording = true

        if (recordingState == .transcribing || recordingState == .enhancing),
            let activePipelineTranscriptionID
        {
            canceledPipelineTranscriptionIDs.insert(activePipelineTranscriptionID)
        }

        cancelCurrentSession()
    }

    private func finishActiveRecorderCancellation() async {
        activeRecordingStartID = nil
        clearActiveRecordingContext()
        forkState.clearEditMode()
        capturedFrontAppPID = nil
        await recorder.stopRecording()
        await saveCanceledRecording()
        if let recordedFile {
            dictationPrivacy.removeRecordingIfNeeded(at: recordedFile)
        }
        recordedFile = nil
        partialTranscript = ""
        recordingState = .idle
        await cleanupResources()
        dictationPrivacy.endSession()
    }

    private func saveCanceledRecording() async {
        guard !isEphemeralDictation, let recordedFile,
            FileManager.default.fileExists(atPath: recordedFile.path)
        else { return }

        let duration = await AudioFileMetadata.duration(for: recordedFile)
        let transcription = makeRecordingTranscription(
            for: recordedFile,
            text: Transcription.canceledTranscriptionText,
            duration: duration,
            transcriptionStatus: .canceled
        )

        modelContext.insert(transcription)
        SessionMetricRecorder.recordOutcome(of: transcription, in: modelContext)

        do {
            try modelContext.save()
            DashboardStatsCache.statsDidChange()
            NotificationCenter.default.post(name: .transcriptionCreated, object: transcription)
        } catch {
            logger.error("Failed to save canceled recording: \(error, privacy: .public)")
        }
    }

    private func makeRecordingTranscription(
        for audioURL: URL,
        text: String,
        duration: TimeInterval,
        transcriptionStatus: TranscriptionStatus
    ) -> Transcription {
        let modeMetadata = currentModeMetadata()

        return Transcription(
            text: text,
            duration: duration,
            audioFileURL: audioURL.absoluteString,
            transcriptionModelName: ModeRuntimeResolver.transcriptionConfiguration(
                transcriptionModelManager: transcriptionModelManager
            )?.model.displayName,
            modeName: modeMetadata.name,
            modeEmoji: modeMetadata.emoji,
            transcriptionStatus: transcriptionStatus
        )
    }

    private func currentModeMetadata() -> (name: String?, emoji: String?) {
        guard let mode = ModeManager.shared.currentEffectiveConfiguration,
            mode.isEnabled
        else {
            return (nil, nil)
        }

        return (mode.name, mode.icon.value)
    }

    private func scheduleVoiceInkRefinePreparation(for recordingStartID: UUID) {
        voiceInkRefinePreparationTask?.cancel()
        guard !isEphemeralDictation else { return }

        voiceInkRefinePreparationTask = Task { @MainActor [weak self] in
            guard let self,
                self.recordingState == .recording,
                self.activeRecordingStartID == recordingStartID,
                !self.shouldCancelRecording,
                !self.isEphemeralDictation,
                let enhancementService = self.enhancementService,
                let aiService = enhancementService.getAIService()
            else {
                return
            }

            let initialConfiguration = ModeRuntimeResolver.currentEnhancementConfiguration(
                enhancementService: enhancementService,
                aiService: aiService
            )
            guard initialConfiguration.isEnabled,
                initialConfiguration.provider == .voiceInkRefine
            else {
                return
            }

            // Preserve an already-warm XPC model immediately, while retaining the
            // debounce below before any new model preparation begins.
            await VoiceInkRefineService.keepPreparedModelWarmForRecording()

            do {
                try await Task.sleep(for: .milliseconds(450))
            } catch {
                return
            }

            guard self.recordingState == .recording,
                self.activeRecordingStartID == recordingStartID,
                !self.shouldCancelRecording,
                !self.isEphemeralDictation
            else {
                return
            }

            let configuration = ModeRuntimeResolver.currentEnhancementConfiguration(
                enhancementService: enhancementService,
                aiService: aiService
            )
            guard configuration.isEnabled, configuration.provider == .voiceInkRefine else {
                return
            }

            await VoiceInkRefineService.service(named: configuration.modelName)?.prepareForRecording()
        }
    }

    // MARK: - Resource Cleanup

    private func cancelPipelineSession(transcriptionID: UUID, session: TranscriptionSession?) {
        session?.cancel()

        guard activePipelineTranscriptionID == transcriptionID else {
            logger.notice("Skipping stale pipeline cleanup")
            return
        }

        currentSession = nil
        currentSessionTranscriptionConfiguration = nil
    }

    private func cancelCurrentSession() {
        currentSession?.cancel()
        currentSession = nil
        currentSessionTranscriptionConfiguration = nil
    }

    private func finishRecorderSession() async {
        let preparationTask = voiceInkRefinePreparationTask
        voiceInkRefinePreparationTask = nil
        preparationTask?.cancel()
        enhancementService?.clearCapturedContexts()

        await preparationTask?.value
        if !dictationPrivacy.shouldSkipRefineCleanup {
            await VoiceInkRefineService.unloadPreparedModelIfNeeded()
        }
    }

    func cleanupResources() async {
        logger.notice("cleanupResources: releasing model resources")
        activeRecordingStartID = nil
        activeRecordingUseCase = .newSession
        await finishRecorderSession()
        await whisperModelManager.cleanupResources()
        await serviceRegistry.cleanup()
        logger.notice("cleanupResources: completed")
    }

    // MARK: - Notification Handling

    func setupNotifications() {
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(handlePromptChange),
            name: .promptDidChange,
            object: nil
        )
    }

    @objc func handlePromptChange() {
        Task {
            let currentPrompt =
                UserDefaults.standard.string(forKey: "TranscriptionPrompt")
                ?? whisperModelManager.whisperPrompt.transcriptionPrompt
            if let context = whisperModelManager.whisperContext {
                await context.setPrompt(currentPrompt)
            }
        }
    }
}

enum AudioFileMetadata {
    static func duration(for url: URL) async -> TimeInterval {
        let asset = AVURLAsset(url: url)
        guard let duration = try? await asset.load(.duration) else { return 0 }
        let seconds = CMTimeGetSeconds(duration)
        return seconds.isFinite ? seconds : 0
    }
}
