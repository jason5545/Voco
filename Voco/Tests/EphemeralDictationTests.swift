import AppKit
import OSLog
import ObjectiveC
import SwiftData
import Testing
@testable import Voco

@MainActor
private final class FakeEphemeralDetector: VocoEphemeralSignalDetecting {
    var value = false

    func isEphemeral() -> Bool { value }
}

@MainActor
private final class FakeRecorder: Recorder {
    var startCount = 0
    var stopCount = 0

    override func startRecording(toOutputFile url: URL) async throws {
        startCount += 1
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try Data().write(to: url)
    }

    override func stopRecording() async {
        stopCount += 1
    }
}

@MainActor
private final class FakeTranscriptionService: TranscriptionService {
    let text: String
    var callCount = 0
    var onTranscribe: (() -> Void)?

    init(text: String) {
        self.text = text
    }

    func transcribe(
        audioURL: URL,
        model: any TranscriptionModel,
        context: TranscriptionRequestContext
    ) async throws -> String {
        callCount += 1
        onTranscribe?()
        return text
    }
}

@MainActor
private final class FakeTranscriptionRegistry: VocoTranscriptionServiceRegistry {
    let fakeService: FakeTranscriptionService

    init(
        modelProvider: any WhisperModelProvider,
        modelsDirectory: URL,
        modelContext: ModelContext,
        text: String
    ) {
        self.fakeService = FakeTranscriptionService(text: text)
        super.init(
            modelProvider: modelProvider,
            modelsDirectory: modelsDirectory,
            modelContext: modelContext
        )
    }

    override func shouldUseRealtimeTranscription(for configuration: TranscriptionRuntimeConfiguration) -> Bool {
        false
    }

    override func createSession(
        for configuration: TranscriptionRuntimeConfiguration,
        onPartialTranscript: ((String) -> Void)? = nil
    ) -> TranscriptionSession {
        FileTranscriptionSession(service: fakeService)
    }

    override func transcribe(
        audioURL: URL,
        model: any TranscriptionModel,
        context: TranscriptionRequestContext = .currentDefaults
    ) async throws -> String {
        try await fakeService.transcribe(audioURL: audioURL, model: model, context: context)
    }

    override func cleanup() async {}
}

private final class SpyAIService: AIService {
    override var connectedProviders: [AIProvider] { [.custom] }
    override func availableModels(for provider: AIProvider) -> [String] { ["test-model"] }
}

@MainActor
private final class SpyEnhancementService: AIEnhancementService {
    var enhanceCount = 0
    var onConfigurationCheck: (() -> Void)?
    var onEnhance: (() -> Void)?

    override func isConfigured(for configuration: EnhancementRuntimeConfiguration) -> Bool {
        onConfigurationCheck?()
        return true
    }

    override func enhance(
        _ text: String,
        configuration: EnhancementRuntimeConfiguration,
        contextSnapshot: RecordingContextSnapshot? = nil,
        vocabulary: RecordingVocabulary? = nil
    ) async throws -> AIEnhancementResult {
        enhanceCount += 1
        onEnhance?()
        return AIEnhancementResult(
            text: "\(text)X",
            duration: 0.01,
            promptName: "test-prompt",
            systemMessage: "system",
            userMessage: "user"
        )
    }
}

@MainActor
private final class FakeRecorderPanel: RecorderPanelPresenting {
    var isRecorderPanelVisible = true
    var dismissCount = 0

    func dismissRecorderPanel() async {
        dismissCount += 1
        isRecorderPanelVisible = false
    }
}

private struct DeliveryRecord {
    let text: String
    let isEphemeral: Bool
    let sendKey: FinishAndSendKey
}

private final class DeliveryBox {
    var records: [DeliveryRecord] = []
}

private final class NoticeBox {
    var titles: [String] = []
}

private final class ScreenCallBox {
    var count = 0
}

private enum ScopedDefaultsError: Error {
    case isolatedDefaultsUnavailable
    case standardDefaultsMethodUnavailable
    case standardDefaultsIsolationFailed
}

@MainActor
private final class ScopedDefaults {
    private static let protectedKeys = [
        "ChinesePostProcessingEnabled",
        "ChinesePostProcessingOpenCC",
        "ContextAwareInsertionEnabled",
        "ContextAwareLLMMergeEnabled",
        "VocoRuntimeCorrectionModelEnabled",
        "VocoAutoApplyModelEnabled",
        "VocoPhoneticShadowLoggingEnabled",
        "SkipShortEnhancement",
        "AppendTrailingSpace",
        "IsTextFormattingEnabled",
        "IsAutoLearnDictionaryEnabled",
        "IsAudioCleanupEnabled",
        "IsTranscriptionCleanupEnabled",
        "modeConfigurationsV2",
        "activeConfigurationId",
        "customPrompts",
    ]

    private let defaults: UserDefaults
    private let productionDefaults: UserDefaults
    private let suiteName: String
    private let method: Method
    private let originalImplementation: IMP
    private let replacementImplementation: IMP
    private let originalProductionValues: [String: Any]
    private var isRestored = false

    init() throws {
        let productionDefaults = UserDefaults.standard
        let originalProductionValues = Self.snapshot(productionDefaults)
        let suiteName = "Voco.EphemeralDictationTests.\(UUID().uuidString)"
        guard let defaults = UserDefaults(suiteName: suiteName) else {
            throw ScopedDefaultsError.isolatedDefaultsUnavailable
        }
        defaults.removePersistentDomain(forName: suiteName)

        guard let method = class_getClassMethod(
            UserDefaults.self,
            Selector(("standardUserDefaults"))
        ) else {
            throw ScopedDefaultsError.standardDefaultsMethodUnavailable
        }
        let originalImplementation = method_getImplementation(method)
        let block: @convention(block) () -> UserDefaults = { defaults }
        let replacementImplementation = imp_implementationWithBlock(block)
        method_setImplementation(method, replacementImplementation)

        guard UserDefaults.standard === defaults else {
            method_setImplementation(method, originalImplementation)
            imp_removeBlock(replacementImplementation)
            defaults.removePersistentDomain(forName: suiteName)
            throw ScopedDefaultsError.standardDefaultsIsolationFailed
        }

        self.defaults = defaults
        self.productionDefaults = productionDefaults
        self.suiteName = suiteName
        self.method = method
        self.originalImplementation = originalImplementation
        self.replacementImplementation = replacementImplementation
        self.originalProductionValues = originalProductionValues
    }

    func set(_ value: Any?, forKey key: String) {
        defaults.set(value, forKey: key)
    }

    func restore() {
        guard !isRestored else { return }
        isRestored = true
        method_setImplementation(method, originalImplementation)
        imp_removeBlock(replacementImplementation)
        defaults.removePersistentDomain(forName: suiteName)

        #expect(UserDefaults.standard === productionDefaults, "測試結束後必須還原真實 standard UserDefaults")
        let currentProductionValues = Self.snapshot(productionDefaults)
        #expect(
            (originalProductionValues as NSDictionary).isEqual(currentProductionValues as NSDictionary),
            "測試不得改動真實 com.jasonchien.Voco UserDefaults domain"
        )
    }

    private static func snapshot(_ defaults: UserDefaults) -> [String: Any] {
        protectedKeys.reduce(into: [String: Any]()) { result, key in
            result[key] = defaults.object(forKey: key) ?? NSNull()
        }
    }
}

@MainActor
private final class EphemeralTestFixture {
    let container: ModelContainer
    let modelContext: ModelContext
    let model: any TranscriptionModel
    let detector = FakeEphemeralDetector()
    let recorder = FakeRecorder()
    let registry: FakeTranscriptionRegistry
    let enhancement: SpyEnhancementService
    let privacy: VocoDictationPrivacyController
    let engine: VoiceInkEngine
    let panel = FakeRecorderPanel()
    let deliveryBox = DeliveryBox()
    let noticeBox = NoticeBox()
    let screenCallBox = ScreenCallBox()
    let shadowLogger: PhoneticShadowLogger
    let recordingsDirectory: URL
    let evidenceDirectory: URL

    private let root: URL
    private let defaults: ScopedDefaults
    private let modeManager: ModeManager
    private var oldConfigurations: [ModeConfig] = []
    private var oldActiveConfiguration: ModeConfig?
    private var oldPostProcessingEnabled = true
    private var oldOpenCCEnabled = true

    init(
        enhancementEnabled: Bool = false,
        useCloudModel: Bool = false,
        transcriptionText: String = "raw",
        chinesePostProcessingEnabled: Bool = false
    ) throws {
        let postProcessor = ChinesePostProcessingService.shared
        let modeManager = ModeManager.shared
        self.modeManager = modeManager

        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("EphemeralDictationTests-\(UUID().uuidString)", isDirectory: true)
        recordingsDirectory = root.appendingPathComponent("Recordings", isDirectory: true)
        evidenceDirectory = root.appendingPathComponent("ShadowLogs", isDirectory: true)
        try FileManager.default.createDirectory(at: recordingsDirectory, withIntermediateDirectories: true)

        defaults = try ScopedDefaults()
        oldPostProcessingEnabled = postProcessor.isEnabled
        oldOpenCCEnabled = postProcessor.isOpenCCEnabled
        postProcessor.isEnabled = chinesePostProcessingEnabled
        postProcessor.isOpenCCEnabled = true

        for (key, value) in [
            "ChinesePostProcessingEnabled": chinesePostProcessingEnabled,
            "VocoPhoneticShadowLoggingEnabled": true,
            "VocoRuntimeCorrectionModelEnabled": false,
            "VocoAutoApplyModelEnabled": false,
            "ContextAwareInsertionEnabled": false,
            "ContextAwareLLMMergeEnabled": false,
            "SkipShortEnhancement": false,
            "AppendTrailingSpace": false,
            "IsTextFormattingEnabled": false,
            "IsAutoLearnDictionaryEnabled": false,
        ] {
            defaults.set(value, forKey: key)
        }

        let schema = Schema([
            Transcription.self,
            SessionMetric.self,
            RecordingOutcome.self,
            VocabularyWord.self,
            WordReplacement.self,
        ])
        let configuration = ModelConfiguration(
            "ephemeral-tests-\(UUID().uuidString)",
            schema: schema,
            isStoredInMemoryOnly: true,
            cloudKitDatabase: .none
        )
        do {
            container = try ModelContainer(for: schema, configurations: [configuration])
        } catch {
            postProcessor.isEnabled = oldPostProcessingEnabled
            postProcessor.isOpenCCEnabled = oldOpenCCEnabled
            defaults.restore()
            try? FileManager.default.removeItem(at: root)
            throw error
        }
        modelContext = ModelContext(container)

        if useCloudModel {
            model = CustomCloudModel(
                name: "cloud-test",
                displayName: "Cloud Test",
                description: "Cloud test model",
                apiEndpoint: "https://example.invalid/transcribe",
                modelName: "cloud-test"
            )
        } else {
            model = NativeAppleModel(
                name: "apple-speech",
                displayName: "Apple Speech",
                description: "Local test model",
                isMultilingualModel: true,
                supportedLanguages: ["auto": "Auto"]
            )
        }

        let modelsDirectory = root.appendingPathComponent("Models", isDirectory: true)
        let whisperManager = WhisperModelManager(modelsDirectory: modelsDirectory)
        let fluidManager = FluidAudioModelManager()
        let modelManager = TranscriptionModelManager(
            whisperModelManager: whisperManager,
            fluidAudioModelManager: fluidManager
        )
        modelManager.allAvailableModels = [model]
        modelManager.currentTranscriptionModel = model

        registry = FakeTranscriptionRegistry(
            modelProvider: whisperManager,
            modelsDirectory: modelsDirectory,
            modelContext: modelContext,
            text: transcriptionText
        )
        enhancement = SpyEnhancementService(
            aiService: SpyAIService(),
            modelContext: modelContext
        )
        enhancement.customPrompts = [
            CustomPrompt(title: "test-prompt", promptText: "test")
        ]

        let detector = self.detector
        privacy = VocoDictationPrivacyController(
            detector: detector,
            onPrivacyNotice: { [noticeBox] title in
                noticeBox.titles.append(title)
            }
        )
        shadowLogger = PhoneticShadowLogger(logDirectory: evidenceDirectory)
        let deliveryBox = self.deliveryBox
        let delivery = TranscriptionDelivery(pasteOverride: {
            text,
            transcription,
            _,
            sendKey,
            isEphemeral,
            dismiss in
            deliveryBox.records.append(
                DeliveryRecord(text: text, isEphemeral: isEphemeral, sendKey: sendKey)
            )
            if !isEphemeral {
                transcription.recordPasteAttempt(text: text, didPostCommand: true)
            }
            await dismiss()
        })
        let screenCallBox = self.screenCallBox
        engine = VoiceInkEngine(
            modelContext: modelContext,
            whisperModelManager: whisperManager,
            transcriptionModelManager: modelManager,
            enhancementService: enhancement,
            recorder: recorder,
            recordingsDirectory: recordingsDirectory,
            serviceRegistry: registry,
            delivery: delivery,
            dictationPrivacy: privacy,
            screenTextProvider: {
                screenCallBox.count += 1
                return "screen-context"
            },
            shadowLogger: shadowLogger
        )
        engine.recorderUIManager = panel

        oldConfigurations = modeManager.configurations
        oldActiveConfiguration = modeManager.activeConfiguration
        let promptID = enhancement.customPrompts.first?.id.uuidString
        let mode = ModeConfig(
            name: "EphemeralTests",
            isAIEnhancementEnabled: enhancementEnabled,
            selectedPrompt: enhancementEnabled ? promptID : nil,
            selectedTranscriptionModelName: model.name,
            isRealtimeTranscriptionEnabled: false,
            selectedLanguage: "auto",
            useScreenCapture: true,
            selectedAIProvider: AIProvider.custom.rawValue,
            selectedAIModel: "test-model",
            outputMode: .paste,
            isDefault: true
        )
        modeManager.replaceConfigurations([mode])
        modeManager.setActiveConfiguration(mode)
    }

    func completeDictation() async {
        panel.isRecorderPanelVisible = true
        await engine.toggleRecord()
        await engine.toggleRecord()
    }

    @discardableResult
    func insertLegacySession() throws -> (transcription: Transcription, audioURL: URL) {
        let audioURL = recordingsDirectory.appendingPathComponent("legacy.wav")
        try Data([1, 2, 3]).write(to: audioURL)
        let transcription = Transcription(
            text: "legacy",
            duration: 1,
            audioFileURL: audioURL.absoluteString,
            transcriptionStatus: .completed
        )
        modelContext.insert(transcription)
        try modelContext.save()
        return (transcription, audioURL)
    }

    func insertReplacement() {
        let replacement = WordReplacement(
            originalText: "raw",
            replacementText: "corrected",
            isEnabled: true,
            source: WordReplacement.sourceUser
        )
        modelContext.insert(replacement)
        try? modelContext.save()
    }

    func count<T: PersistentModel>(of type: T.Type) -> Int {
        (try? modelContext.fetchCount(FetchDescriptor<T>())) ?? -1
    }

    func audioFiles() -> [URL] {
        (try? FileManager.default.contentsOfDirectory(
            at: recordingsDirectory,
            includingPropertiesForKeys: nil
        )) ?? []
    }

    func evidenceFiles() -> [URL] {
        shadowLogger.flush()
        return (try? FileManager.default.contentsOfDirectory(
            at: evidenceDirectory,
            includingPropertiesForKeys: nil
        )) ?? []
    }

    func tearDown() {
        shadowLogger.flush()
        modeManager.replaceConfigurations(oldConfigurations)
        modeManager.setActiveConfiguration(oldActiveConfiguration)
        ChinesePostProcessingService.shared.isEnabled = oldPostProcessingEnabled
        ChinesePostProcessingService.shared.isOpenCCEnabled = oldOpenCCEnabled
        defaults.restore()
        try? FileManager.default.removeItem(at: root)
    }
}

@Suite(.serialized)
@MainActor
struct EphemeralDictationTests {
    @Test func wordConfidenceCanRouteWithoutChangingText() throws {
        let defaults = try ScopedDefaults()
        defer { defaults.restore() }
        let service = ChinesePostProcessingService.shared
        let previous = (service.lastModelProvider, service.lastAvgLogProb, service.lastWordConfidences,
                        service.lastUncertainWords, service.isConfidenceRoutingEnabled, service.logProbThreshold)
        defer {
            (service.lastModelProvider, service.lastAvgLogProb, service.lastWordConfidences,
             service.lastUncertainWords, service.isConfidenceRoutingEnabled, service.logProbThreshold) = previous
        }
        service.lastModelProvider = .qwen3
        service.isConfidenceRoutingEnabled = true
        service.logProbThreshold = -0.3
        service.lastAvgLogProb = -0.2
        // 先滿足既有標點檢查，才會進入詞級分流。
        let text = "今天下午散步。"
        let high = WordConfidence(word: "今天", confidence: 0.96)
        let middle = WordConfidence(word: "下午", confidence: 0.94)
        service.lastWordConfidences = [high, middle, WordConfidence(word: "散步", confidence: 0.99)]
        let highResult = service.process(text)
        #expect(!highResult.needsLLMCorrection)
        #expect(highResult.processedText == text)
        service.lastWordConfidences = [high, middle, WordConfidence(word: "散步", confidence: 0.32)]
        let result = service.process(text)
        #expect(result.needsLLMCorrection)
        #expect(result.processedText == text)
    }

    @Test func anotherProviderDoesNotInheritQwenHints() async throws {
        let fixture = try EphemeralTestFixture()
        defer { fixture.tearDown() }
        let service = ChinesePostProcessingService.shared
        let previous = (service.lastWordConfidences, service.lastUncertainWords)
        defer { (service.lastWordConfidences, service.lastUncertainWords) = previous }
        service.lastWordConfidences = [WordConfidence(word: "prior", confidence: 0.1)]
        service.lastUncertainWords = [UncertainWord(text: "prior", logProb: -2.3)]
        await fixture.completeDictation()
        #expect(service.lastWordConfidences.isEmpty)
        #expect(service.lastUncertainWords.isEmpty)
    }

    @Test func postProcessingSettingsStayInMemoryInTestHost() throws {
        // 用替身模擬原本開著的日用設定。即使隔離失效，也不寫到真正的偏好設定。
        let scope = try ScopedDefaults()
        defer { scope.restore() }
        let defaults = UserDefaults.standard
        scope.set(true, forKey: "ChinesePostProcessingEnabled")
        scope.set(false, forKey: "ChinesePostProcessingOpenCC")
        scope.set(-0.75, forKey: "ChinesePostProcessingLogProbThreshold")

        let service = ChinesePostProcessingService.shared
        let original = (service.isEnabled, service.isOpenCCEnabled, service.logProbThreshold)
        defer { (service.isEnabled, service.isOpenCCEnabled, service.logProbThreshold) = original }

        service.isEnabled = false
        service.isOpenCCEnabled = true
        service.logProbThreshold = -0.3
        #expect(!service.isEnabled)
        #expect(service.isOpenCCEnabled)
        #expect(defaults.bool(forKey: "ChinesePostProcessingEnabled"))
        #expect(!defaults.bool(forKey: "ChinesePostProcessingOpenCC"))
        #expect(defaults.double(forKey: "ChinesePostProcessingLogProbThreshold") == -0.75)
    }

    @Test func correctionServicesFollowCurrentDefaultsUnlessInjected() throws {
        let first = try ScopedDefaults()
        first.set(true, forKey: VocoAutoApplyModelService.enabledKey)
        first.set(false, forKey: VocoRuntimeCorrectionModelService.enabledKey)
        let auto = VocoAutoApplyModelService()
        let runtime = VocoRuntimeCorrectionModelService()
        let pinned = UserDefaults.standard
        let explicitAuto = VocoAutoApplyModelService(defaults: pinned)
        let explicitRuntime = VocoRuntimeCorrectionModelService(defaults: pinned)
        #expect(auto.isUserEnabled)
        #expect(!runtime.isUserEnabled)
        first.restore()

        let second = try ScopedDefaults()
        defer { second.restore() }
        second.set(false, forKey: VocoAutoApplyModelService.enabledKey)
        second.set(true, forKey: VocoRuntimeCorrectionModelService.enabledKey)
        #expect(!auto.isUserEnabled)
        #expect(runtime.isUserEnabled)
        #expect(explicitAuto.isUserEnabled)
        #expect(!explicitRuntime.isUserEnabled)
    }

    @Test func signalMatcherRequiresT3BundleAndMarker() {
        let bundleIDs: Set<String> = ["com.jason5545.t3code.nightly"]
        let marked = VocoEphemeralAXContent(windowText: ["無痕對話 — test"])
        #expect(VocoEphemeralSignalMatcher.isEphemeral(
            bundleID: "com.jason5545.t3code.nightly",
            installedT3BundleIDs: bundleIDs,
            content: marked
        ))
        #expect(!VocoEphemeralSignalMatcher.isEphemeral(
            bundleID: "com.example.other",
            installedT3BundleIDs: bundleIDs,
            content: marked
        ))
        #expect(!VocoEphemeralSignalMatcher.isEphemeral(
            bundleID: "com.jason5545.t3code.nightly",
            installedT3BundleIDs: bundleIDs,
            content: VocoEphemeralAXContent(windowText: ["T3 Code (Nightly)"])
        ))
        #expect(!VocoEphemeralSignalMatcher.isEphemeral(
            bundleID: nil,
            installedT3BundleIDs: bundleIDs,
            content: marked
        ))
    }

    @Test func detectorAcceptsWindowAndWebAreaTitleOrDescription() {
        let bundleID = "com.jason5545.t3code.nightly"
        let cases = [
            VocoEphemeralAXContent(windowText: ["prefix 無痕對話 suffix"]),
            VocoEphemeralAXContent(windowText: [], webAreaText: ["無痕對話 — thread"]),
            VocoEphemeralAXContent(windowText: [], webAreaText: ["title", "desc 無痕對話"]),
        ]
        for content in cases {
            let detector = VocoEphemeralSignalDetector(
                frontmostApplication: { (1234, bundleID) },
                installedT3BundleIDs: { [bundleID] },
                readAX: { _ in content }
            )
            #expect(detector.isEphemeral())
        }
    }

    @Test func sessionLatchesEphemeralUntilEndAndPresentsCloudNoticeOnce() {
        let detector = FakeEphemeralDetector()
        let notices = NoticeBox()
        let privacy = VocoDictationPrivacyController(
            detector: detector,
            onPrivacyNotice: { notices.titles.append($0) }
        )
        privacy.beginSessionIfNeeded()
        #expect(!privacy.isEphemeral)

        detector.value = true
        privacy.refreshSignal()
        #expect(privacy.isEphemeral)
        detector.value = false
        privacy.refreshSignal()
        #expect(privacy.isEphemeral)

        privacy.markCloudASR()
        privacy.markCloudASR()
        #expect(privacy.didUseCloudASR)
        #expect(privacy.privacyNotice != nil)
        #expect(notices.titles.count == 1)

        privacy.endSession()
        #expect(!privacy.isEphemeral)
        privacy.beginSessionIfNeeded()
        #expect(!privacy.isEphemeral)
        privacy.endSession()
    }

    @Test func ephemeralDictationLeavesNoPersistentSideEffects() async throws {
        let fixture = try EphemeralTestFixture(enhancementEnabled: true)
        defer { fixture.tearDown() }
        let legacy = try fixture.insertLegacySession()
        fixture.insertReplacement()
        fixture.detector.value = true

        await fixture.completeDictation()

        #expect(fixture.deliveryBox.records.count == 1)
        #expect(fixture.deliveryBox.records.first?.text == "corrected")
        #expect(fixture.deliveryBox.records.first?.isEphemeral == true)
        #expect(fixture.deliveryBox.records.first?.sendKey == FinishAndSendKey.none)
        #expect(fixture.count(of: Transcription.self) == 1)
        #expect(fixture.count(of: SessionMetric.self) == 0)
        #expect(fixture.count(of: VocabularyWord.self) == 0)
        #expect(fixture.count(of: WordReplacement.self) == 1)
        #expect(fixture.audioFiles().map(\.lastPathComponent) == ["legacy.wav"])
        #expect(fixture.evidenceFiles().isEmpty)
        #expect(fixture.enhancement.enhanceCount == 0)
        #expect(fixture.screenCallBox.count == 0)
        #expect(fixture.registry.fakeService.callCount == 1)
        #expect(legacy.transcription.text == "legacy")
        #expect(FileManager.default.fileExists(atPath: legacy.audioURL.path))
        #expect(!fixture.privacy.hasActiveSession)
        #expect(!fixture.privacy.isEphemeral)
    }

    @Test func normalDictationKeepsPersistentBehavior() async throws {
        let fixture = try EphemeralTestFixture(enhancementEnabled: true)
        defer { fixture.tearDown() }
        fixture.insertReplacement()

        await fixture.completeDictation()

        #expect(fixture.count(of: Transcription.self) == 1)
        #expect(fixture.count(of: SessionMetric.self) == 1)
        #expect(fixture.audioFiles().count == 1)
        #expect(fixture.evidenceFiles().count == 1)
        #expect(fixture.enhancement.enhanceCount == 1)
        #expect(fixture.screenCallBox.count == 1)
        #expect(fixture.deliveryBox.records.first?.isEphemeral == false)
        #expect(fixture.deliveryBox.records.first?.text == "correctedX")
        let row = try #require(fixture.modelContext.fetch(FetchDescriptor<Transcription>()).first)
        #expect(row.transcriptionStatus == TranscriptionStatus.completed.rawValue)
        #expect(row.enhancedText == "correctedX")
        #expect(row.finalPastedText == "correctedX")
    }

    @Test func dictationAppliesDictionaryOnceAndDeliversSelectedCandidate() async throws {
        let fixture = try EphemeralTestFixture(transcriptionText: "試著彈吉他和練習曲")
        defer { fixture.tearDown() }
        fixture.modelContext.insert(WordReplacement(originalText: "吉他", replacementText: "Github"))
        fixture.modelContext.insert(WordReplacement(originalText: "練習曲", replacementText: "前奏曲"))
        fixture.modelContext.insert(WordReplacement(originalText: "前奏曲", replacementText: "交響曲"))
        try fixture.modelContext.save()

        await fixture.completeDictation()

        let row = try #require(fixture.modelContext.fetch(FetchDescriptor<Transcription>()).first)
        #expect(row.rawTranscript == "試著彈吉他和練習曲")
        #expect(row.selectedCandidate == "試著彈吉他和前奏曲")
        #expect(row.text == row.selectedCandidate)
        #expect(row.finalPastedText == row.selectedCandidate)
        #expect(fixture.deliveryBox.records.first?.text == row.selectedCandidate)
        #expect(row.canonicalizationReplacements.map(\.originalText) == ["練習曲"])
    }

    @Test func normalDictationConvertsSimplifiedChineseToTraditional() async throws {
        let fixture = try EphemeralTestFixture(
            transcriptionText: "这个软件的设置在哪里",
            chinesePostProcessingEnabled: true
        )
        defer { fixture.tearDown() }

        await fixture.completeDictation()

        let expected = "這個軟體的設定在哪裡"
        #expect(fixture.deliveryBox.records.count == 1)
        #expect(fixture.deliveryBox.records.first?.text == expected)
        #expect(fixture.deliveryBox.records.first?.isEphemeral == false)
        #expect(fixture.count(of: Transcription.self) == 1)
        #expect(fixture.audioFiles().count == 1)
        #expect(fixture.enhancement.enhanceCount == 0)
        let row = try #require(fixture.modelContext.fetch(FetchDescriptor<Transcription>()).first)
        #expect(row.text == expected)
        #expect(row.finalPastedText == expected)
    }

    @Test func ephemeralDictationAlsoConvertsSimplifiedChineseToTraditional() async throws {
        let fixture = try EphemeralTestFixture(
            transcriptionText: "这个软件的设置在哪里",
            chinesePostProcessingEnabled: true
        )
        defer { fixture.tearDown() }
        fixture.detector.value = true

        await fixture.completeDictation()

        #expect(fixture.deliveryBox.records.count == 1)
        #expect(fixture.deliveryBox.records.first?.text == "這個軟體的設定在哪裡")
        #expect(fixture.deliveryBox.records.first?.isEphemeral == true)
        #expect(fixture.count(of: Transcription.self) == 0)
        #expect(fixture.audioFiles().isEmpty)
        #expect(fixture.evidenceFiles().isEmpty)
        #expect(fixture.enhancement.enhanceCount == 0)
        #expect(fixture.screenCallBox.count == 0)
    }

    @Test func ephemeralDictationStillExecutesDeleteAllCommand() async throws {
        let fixture = try EphemeralTestFixture(transcriptionText: "全部刪除。")
        defer { fixture.tearDown() }
        var executed: [VoiceCommand] = []
        let originalExecutor = VocoTranscriptionProcessor.executeVoiceCommand
        VocoTranscriptionProcessor.executeVoiceCommand = { executed.append($0) }
        defer { VocoTranscriptionProcessor.executeVoiceCommand = originalExecutor }
        fixture.detector.value = true

        await fixture.completeDictation()
        try await Task.sleep(nanoseconds: 200_000_000)

        #expect(executed == [.deleteAll])
        #expect(fixture.deliveryBox.records.isEmpty)
        #expect(fixture.count(of: Transcription.self) == 0)
        #expect(fixture.audioFiles().isEmpty)
        #expect(fixture.evidenceFiles().isEmpty)
        #expect(!fixture.privacy.hasActiveSession)
    }

    @Test func normalDictationExecutesDeleteAllCommandAndKeepsRow() async throws {
        let fixture = try EphemeralTestFixture(transcriptionText: "全部刪除")
        defer { fixture.tearDown() }
        var executed: [VoiceCommand] = []
        let originalExecutor = VocoTranscriptionProcessor.executeVoiceCommand
        VocoTranscriptionProcessor.executeVoiceCommand = { executed.append($0) }
        defer { VocoTranscriptionProcessor.executeVoiceCommand = originalExecutor }

        await fixture.completeDictation()
        try await Task.sleep(nanoseconds: 200_000_000)

        #expect(executed == [.deleteAll])
        #expect(fixture.deliveryBox.records.isEmpty)
        #expect(fixture.count(of: Transcription.self) == 1)
    }

    @Test func previousNormalSessionIsUntouchedWhenNextTurnsEphemeral() async throws {
        let fixture = try EphemeralTestFixture()
        defer { fixture.tearDown() }
        fixture.detector.value = false
        await fixture.completeDictation()

        let firstRow = try #require(fixture.modelContext.fetch(FetchDescriptor<Transcription>()).first)
        let firstAudio = try #require(firstRow.audioFileURL.flatMap(URL.init(string:)))
        #expect(fixture.count(of: Transcription.self) == 1)
        #expect(fixture.audioFiles().count == 1)
        #expect(fixture.evidenceFiles().count == 1)

        fixture.detector.value = true
        await fixture.completeDictation()

        #expect(fixture.count(of: Transcription.self) == 1)
        #expect(firstRow.text == "raw")
        #expect(FileManager.default.fileExists(atPath: firstAudio.path))
        #expect(fixture.audioFiles().count == 1)
        #expect(fixture.evidenceFiles().count == 1)
        #expect(fixture.recorder.startCount == 2)
        #expect(fixture.deliveryBox.records.map(\.isEphemeral) == [false, true])
    }

    @Test func signalBeforeEnhancementSkipsRequestAndDiscardsPendingData() async throws {
        let fixture = try EphemeralTestFixture(enhancementEnabled: true)
        defer { fixture.tearDown() }
        fixture.enhancement.onConfigurationCheck = { [detector = fixture.detector] in detector.value = true }

        await fixture.completeDictation()

        #expect(fixture.enhancement.enhanceCount == 0)
        #expect(fixture.deliveryBox.records.first?.isEphemeral == true)
        #expect(fixture.count(of: Transcription.self) == 0)
        #expect(fixture.count(of: SessionMetric.self) == 0)
        #expect(fixture.count(of: RecordingOutcome.self) == 0)
        #expect(fixture.audioFiles().isEmpty)
        #expect(fixture.evidenceFiles().isEmpty)
    }

    @Test func signalAtPasteDeletesOnlyCurrentPendingRowAndAudio() async throws {
        let fixture = try EphemeralTestFixture(enhancementEnabled: true)
        defer { fixture.tearDown() }
        _ = try fixture.insertLegacySession()
        // 依增強完成的時點切換，避免把隱私訊號綁在查詢次數上。
        fixture.enhancement.onEnhance = { [detector = fixture.detector] in detector.value = true }

        await fixture.completeDictation()

        #expect(fixture.count(of: Transcription.self) == 1)
        #expect(fixture.audioFiles().map(\.lastPathComponent) == ["legacy.wav"])
        #expect(fixture.evidenceFiles().isEmpty)
        #expect(fixture.deliveryBox.records.first?.isEphemeral == true)
        #expect(fixture.enhancement.enhanceCount == 1)
        #expect(fixture.screenCallBox.count == 1)
    }

    @Test func cloudASRIsRejectedBeforeRecordingStarts() async throws {
        let fixture = try EphemeralTestFixture(useCloudModel: true)
        defer { fixture.tearDown() }
        fixture.detector.value = true

        await fixture.engine.toggleRecord()

        #expect(fixture.recorder.startCount == 0)
        #expect(fixture.count(of: Transcription.self) == 0)
        #expect(fixture.deliveryBox.records.isEmpty)
        #expect(!fixture.privacy.hasActiveSession)
        #expect(fixture.registry.fakeService.callCount == 0)
    }

    @Test func lateCloudASRStillPastesAndPresentsNotice() async throws {
        let fixture = try EphemeralTestFixture(useCloudModel: true)
        defer { fixture.tearDown() }
        fixture.registry.fakeService.onTranscribe = { [detector = fixture.detector] in detector.value = true }

        await fixture.completeDictation()

        #expect(fixture.recorder.startCount == 1)
        #expect(fixture.registry.fakeService.callCount == 1)
        #expect(fixture.deliveryBox.records.first?.isEphemeral == true)
        #expect(fixture.count(of: Transcription.self) == 0)
        #expect(fixture.noticeBox.titles.count == 1)
    }

    @Test func cancelEphemeralRecordingLeavesNoCanceledRowOrAudio() async throws {
        let fixture = try EphemeralTestFixture()
        defer { fixture.tearDown() }
        fixture.detector.value = true

        await fixture.engine.toggleRecord()
        await fixture.engine.cancelRecording()

        #expect(fixture.count(of: Transcription.self) == 0)
        #expect(fixture.audioFiles().isEmpty)
        #expect(fixture.evidenceFiles().isEmpty)
        #expect(!fixture.privacy.hasActiveSession)
    }

    @Test func clipboardMarkersAreOnlyAddedForEphemeralWrites() {
        let pasteboard = NSPasteboard.general
        let oldItems = (pasteboard.pasteboardItems ?? []).map { item in
            item.types.compactMap { type in
                item.data(forType: type).map { (type, $0) }
            }
        }
        defer {
            pasteboard.clearContents()
            let restored = oldItems.map { item -> NSPasteboardItem in
                let restoredItem = NSPasteboardItem()
                for (type, data) in item {
                    restoredItem.setData(data, forType: type)
                }
                return restoredItem
            }
            if !restored.isEmpty {
                pasteboard.writeObjects(restored)
            }
        }

        #expect(ClipboardManager.setClipboard("secret", transient: false, concealed: true))
        #expect(pasteboard.data(forType: NSPasteboard.PasteboardType("org.nspasteboard.ConcealedType")) != nil)
        #expect(pasteboard.data(forType: NSPasteboard.PasteboardType("org.nspasteboard.TransientType")) != nil)

        #expect(ClipboardManager.setClipboard("ordinary", transient: false, concealed: false))
        #expect(pasteboard.data(forType: NSPasteboard.PasteboardType("org.nspasteboard.ConcealedType")) == nil)
        #expect(pasteboard.data(forType: NSPasteboard.PasteboardType("org.nspasteboard.TransientType")) == nil)
    }

    @Test func evidenceBufferWritesOnlyAfterCommit() {
        let buffer = VocoEvidenceBuffer()
        var writes = 0
        buffer.append { writes += 1 }
        #expect(writes == 0)
        buffer.commit()
        #expect(writes == 1)
        buffer.append { writes += 1 }
        buffer.discard()
        #expect(writes == 1)
    }

    @Test func outputFilterUnifiedLogContainsMetadataNotTranscript() async throws {
        let marker = "sensitive-marker-\(UUID().uuidString)"
        let since = Date().addingTimeInterval(-2)
        _ = TranscriptionOutputFilter.filter(marker)
        try await Task.sleep(nanoseconds: 100_000_000)

        let store = try OSLogStore(scope: .system)
        let entries = try store.getEntries(
            at: store.position(date: since),
            matching: NSPredicate(format: "subsystem == %@", AppIdentifiers.subsystem)
        )
        let messages = entries.compactMap { entry -> String? in
            guard let log = entry as? OSLogEntryLog,
                  log.category == "TranscriptionOutputFilter" else {
                return nil
            }
            return log.composedMessage
        }
        let latest = try #require(messages.last { $0.contains("outputChars") })
        #expect(latest.contains("outputChars"))
        #expect(!latest.contains(marker))
    }
}

extension EphemeralDictationTests {
    @Test func convertsLateChineseBeforeDeliveryWithoutReplacingRawEvidence() async throws {
        let fixture = try EphemeralTestFixture(chinesePostProcessingEnabled: true)
        defer { fixture.tearDown() }
        let processor = VocoTranscriptionProcessor(
            modelContext: fixture.modelContext, serviceRegistry: fixture.registry,
            enhancementService: nil, shadowLogger: fixture.shadowLogger
        )
        let (row, url) = try fixture.insertLegacySession()
        let raw = "请检查这个软件的设置"
        row.rawTranscript = raw
        let output = OutputRuntimeConfiguration(mode: nil, outputMode: .paste, autoSendKey: .none, customCommand: nil)
        let delivered = await processor.preDelivery(
            text: raw, transcription: row, audioURL: url, model: fixture.model, output: output,
            isAssistantFollowUp: false, capturedAppPID: nil
        )
        #expect(delivered == "請檢查這個軟體的設定")
        #expect(row.finalPastedText == delivered)
        #expect(row.rawTranscript == raw)
    }

    @Test func userDictionaryCannotReintroduceSimplifiedChinese() async throws {
        let fixture = try EphemeralTestFixture(
            transcriptionText: "请检查测试目标", chinesePostProcessingEnabled: true
        )
        defer { fixture.tearDown() }
        fixture.modelContext.insert(WordReplacement(originalText: "測試目標", replacementText: "语音记录"))
        try fixture.modelContext.save()
        await fixture.completeDictation()
        let row = try #require(fixture.modelContext.fetch(FetchDescriptor<Transcription>()).first)
        #expect(row.rawTranscript == "请检查测试目标")
        #expect(row.text == "請檢查語音記錄")
        #expect(fixture.deliveryBox.records.first?.text == row.text)
        #expect(row.finalPastedText == row.text)
    }
}

extension EphemeralDictationTests {
    @Test func simplifiedEnhancementAndNonPasteOutputAreConverted() async throws {
        let fixture = try EphemeralTestFixture(chinesePostProcessingEnabled: true)
        defer { fixture.tearDown() }
        let processor = VocoTranscriptionProcessor(
            modelContext: fixture.modelContext, serviceRegistry: fixture.registry,
            enhancementService: nil, shadowLogger: fixture.shadowLogger
        )
        let (row, url) = try fixture.insertLegacySession()
        let raw = "请更新语音记录"
        let enhanced = await processor.postEnhancement(raw, originalText: "原文", transcription: row)
        #expect(enhanced == "請更新語音記錄")
        let output = OutputRuntimeConfiguration(mode: nil, outputMode: .customCommand, autoSendKey: .none, customCommand: nil)
        let delivered = await processor.preDelivery(
            text: raw, transcription: row, audioURL: url, model: fixture.model, output: output,
            isAssistantFollowUp: false, capturedAppPID: nil
        )
        #expect(delivered == enhanced)
        #expect(row.finalPastedText == nil)
    }

    @Test func convertedReplacementNeverTriggersDeleteAll() async throws {
        let fixture = try EphemeralTestFixture(
            transcriptionText: "测试指令", chinesePostProcessingEnabled: true
        )
        defer { fixture.tearDown() }
        let oldCommand = VocoTranscriptionProcessor.executeVoiceCommand
        VocoTranscriptionProcessor.executeVoiceCommand = { _ in Issue.record("詞庫輸出不應觸發操作指令") }
        defer { VocoTranscriptionProcessor.executeVoiceCommand = oldCommand }
        fixture.modelContext.insert(WordReplacement(originalText: "測試指令", replacementText: "全部删除"))
        try fixture.modelContext.save()
        await fixture.completeDictation()
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(fixture.deliveryBox.records.first?.text == "全部刪除")
    }
}
