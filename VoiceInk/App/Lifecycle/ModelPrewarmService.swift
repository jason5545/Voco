import AppKit
import Foundation
import IOKit.ps
import os

@MainActor
protocol ModelPrewarmTranscribing: AnyObject {
    func prewarmQwen3(_ model: Qwen3Model) async throws

    func transcribe(
        audioURL: URL,
        model: any TranscriptionModel,
        context: TranscriptionRequestContext
    ) async throws -> String
}

extension TranscriptionServiceRegistry: ModelPrewarmTranscribing {
    func prewarmQwen3(_ model: Qwen3Model) async throws {
        guard let service = service(for: .qwen3) as? Qwen3TranscriptionService else {
            throw Qwen3ServiceError.invalidModel
        }
        try await service.prepareModel(model, usesAudioAdapter: true)
    }
}

@MainActor
final class ModelPrewarmService: ObservableObject {
    private let resolveConfiguration: () -> TranscriptionRuntimeConfiguration?
    private let serviceRegistry: any ModelPrewarmTranscribing
    private let logger = Logger(subsystem: AppIdentifiers.subsystem, category: "ModelPrewarm")
    private let prewarmEnabledKey = "PrewarmModelOnWake"
    private let prewarmAudioURL: URL?
    private let prewarmDelay: Duration
    private let userDefaults: UserDefaults

    private var scheduledPrewarmTask: Task<Void, Never>?
    private var activePrewarmTask: Task<Void, Never>?

    static let keepAliveEnabledKey = "KeepModelAlive"
    static let keepAliveOnBatteryKey = "KeepModelAliveOnBattery"
    private let keepAliveInterval: TimeInterval = 5 * 60
    private var keepAliveTask: Task<Void, Never>?

    var isKeepAliveActive: Bool { keepAliveTask != nil }

    init(
        transcriptionModelManager: TranscriptionModelManager,
        serviceRegistry: any ModelPrewarmTranscribing,
        prewarmAudioURL: URL? = Bundle.main.url(forResource: "sound7", withExtension: "wav"),
        prewarmDelay: Duration = .seconds(3),
        userDefaults: UserDefaults = .standard,
        observeWorkspaceNotifications: Bool = true,
        scheduleInitialPrewarm: Bool = true,
        resolveConfiguration: (() -> TranscriptionRuntimeConfiguration?)? = nil
    ) {
        self.resolveConfiguration = resolveConfiguration ?? {
            ModeRuntimeResolver.transcriptionConfiguration(transcriptionModelManager: transcriptionModelManager)
        }
        self.serviceRegistry = serviceRegistry
        self.prewarmAudioURL = prewarmAudioURL
        self.prewarmDelay = prewarmDelay
        self.userDefaults = userDefaults

        if observeWorkspaceNotifications {
            setupNotifications()
        }

        if scheduleInitialPrewarm {
            schedulePrewarm(trigger: "app launch")
        }
    }

    private func setupNotifications() {
        let center = NSWorkspace.shared.notificationCenter
        center.addObserver(
            self,
            selector: #selector(handleWakeNotification),
            name: NSWorkspace.didWakeNotification,
            object: nil
        )
        logger.notice("ModelPrewarmService initialized - listening for wake and app launch")
    }

    // MARK: - Trigger Handlers

    /// Trigger on wake from sleep or screen unlock
    @objc private func handleWakeNotification() {
        schedulePrewarm(trigger: "wake")
    }

    func schedulePrewarm(trigger: String) {
        if activePrewarmTask != nil {
            logger.notice("Prewarm already in progress, ignoring \(trigger, privacy: .public) trigger")
            return
        }

        scheduledPrewarmTask?.cancel()
        let delay = prewarmDelay
        let delayDescription = String(describing: delay)
        logger.notice("Scheduling prewarm for \(trigger, privacy: .public) in \(delayDescription, privacy: .public)")

        scheduledPrewarmTask = Task { [weak self] in
            guard let self else { return }

            do {
                try await Task.sleep(for: delay)
            } catch {
                await self.handleScheduledPrewarmCancellation(trigger: trigger)
                return
            }

            await self.startPrewarmIfNeeded(trigger: trigger)
        }
    }

    private func handleScheduledPrewarmCancellation(trigger: String) {
        logger.notice("Cancelled scheduled prewarm for \(trigger, privacy: .public)")
    }

    private func startPrewarmIfNeeded(trigger: String) {
        scheduledPrewarmTask = nil

        guard activePrewarmTask == nil else {
            logger.notice("Prewarm already in progress, skipping \(trigger, privacy: .public) trigger")
            return
        }

        let task = Task { [weak self] in
            guard let self else { return }
            await self.performPrewarm(trigger: trigger)
        }
        activePrewarmTask = task

        Task { [weak self] in
            await task.value
            guard let self else { return }
            self.clearActivePrewarmTask()
            // (Re)start keep-alive after prewarm completes from launch or wake
            self.startKeepAlive()
        }
    }

    private func clearActivePrewarmTask() {
        activePrewarmTask = nil
    }

    // MARK: - Core Prewarming Logic

    private func performPrewarm(trigger: String) async {
        guard let transcriptionConfiguration = resolveConfiguration() else {
            logger.notice("No model selected, skipping prewarm")
            return
        }
        let currentModel = transcriptionConfiguration.model
        guard shouldPrewarm(currentModel) else { return }

        logger.notice("Prewarming \(currentModel.displayName, privacy: .public) from \(trigger, privacy: .public)")
        let startTime = Date()

        do {
            if let qwen = currentModel as? Qwen3Model {
                // 引擎載入時已完成預熱。提示音為雙聲道，不能當作單聲道口述送進辨識器。
                try await serviceRegistry.prewarmQwen3(qwen)
            } else if currentModel.provider == .fluidAudio,
                FluidAudioModelManager.isParakeetUnifiedModel(named: currentModel.name),
                let registry = serviceRegistry as? TranscriptionServiceRegistry
            {
                try await registry.fluidAudioTranscriptionService.prewarmUnifiedModel(
                    isRealtime: transcriptionConfiguration.isRealtimeEnabled
                )
            } else {
                guard let audioURL = prewarmAudioURL else {
                    logger.error("❌ Prewarm audio file (sound7.wav) not found")
                    return
                }
                let _ = try await serviceRegistry.transcribe(
                    audioURL: audioURL,
                    model: currentModel,
                    context: transcriptionConfiguration.requestContext
                )
            }
            let duration = Date().timeIntervalSince(startTime)

            logger.notice("Prewarm completed in \(String(format: "%.2f", duration), privacy: .public)s")

        } catch {
            logger.error("❌ Prewarm failed: \(error, privacy: .public)")
        }
    }

    // MARK: - Validation

    private func shouldPrewarm(_ model: any TranscriptionModel) -> Bool {
        // Check if user has enabled prewarming
        let isEnabled = userDefaults.bool(forKey: prewarmEnabledKey)
        guard isEnabled else {
            logger.notice("Prewarm disabled by user")
            return false
        }

        // Prewarm only local runtimes that benefit from retained preparation.
        switch model.provider {
        case .whisper, .fluidAudio, .whisperMLX, .qwen3, .qwen3CoreML:
            return true
        default:
            logger.notice("Skipping prewarm - cloud models don't need it")
            return false
        }
    }

    func startKeepAlive() {
        keepAliveTask?.cancel()
        guard userDefaults.bool(forKey: Self.keepAliveEnabledKey) else {
            keepAliveTask = nil
            logger.notice("Keep-alive disabled")
            return
        }
        guard let model = resolveConfiguration()?.model, shouldPrewarm(model) else {
            keepAliveTask = nil
            return
        }

        logger.notice("Keep-alive started (interval: \(String(format: "%.0f", self.keepAliveInterval))s)")
        keepAliveTask = Task { [weak self] in
            guard let self else { return }
            while !Task.isCancelled {
                do {
                    try await Task.sleep(for: .seconds(self.keepAliveInterval))
                } catch {
                    break
                }
                guard !Task.isCancelled else { break }
                if self.isOnBattery && !self.userDefaults.bool(forKey: Self.keepAliveOnBatteryKey) {
                    self.logger.notice("Keep-alive ping skipped (on battery)")
                    continue
                }
                await self.performPrewarm(trigger: "keep-alive")
            }
        }
    }

    func stopKeepAlive() {
        keepAliveTask?.cancel()
        keepAliveTask = nil
        logger.notice("Keep-alive stopped")
    }

    private var isOnBattery: Bool {
        guard let snapshot = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let sources = IOPSCopyPowerSourcesList(snapshot)?.takeRetainedValue() as? [CFTypeRef],
              !sources.isEmpty else {
            return false
        }
        for source in sources {
            if let desc = IOPSGetPowerSourceDescription(snapshot, source)?.takeUnretainedValue() as? [String: Any],
               let state = desc[kIOPSPowerSourceStateKey] as? String {
                if state == kIOPSBatteryPowerValue {
                    return true
                }
            }
        }
        return false
    }

    deinit {
        scheduledPrewarmTask?.cancel()
        activePrewarmTask?.cancel()
        keepAliveTask?.cancel()
        NSWorkspace.shared.notificationCenter.removeObserver(self)
        logger.notice("ModelPrewarmService deinitialized")
    }
}
