import AppKit
import Foundation
import os

@MainActor
final class TranscriptionDelivery {
    typealias PasteOverride = @MainActor (
        String,
        Transcription,
        OutputRuntimeConfiguration,
        FinishAndSendKey,
        Bool,
        () async -> Void
    ) async -> Void

    private let logger = Logger(subsystem: "com.prakashjoshipax.voiceink", category: "TranscriptionDelivery")
    private let pasteOverride: PasteOverride?

    init(pasteOverride: PasteOverride? = nil) {
        self.pasteOverride = pasteOverride
    }

    struct Request {
        let transcription: Transcription
        let text: String?
        let output: OutputRuntimeConfiguration
        let responseConfig: EnhancementRuntimeConfiguration?
        let responseError: String?
        let isAssistantFollowUp: Bool
        let sendAfterPaste: Bool
        var pronunciationCorrection: PronunciationReviews.PendingCorrection? = nil
        var isEphemeral: Bool = false
        var refreshPrivacy: (@MainActor () async -> Bool)? = nil
    }

    struct Actions {
        let setState: (RecordingState) -> Void
        let dismiss: () async -> Void
        let sendFollowUp: (String, Transcription) async -> Void
        let showResponse: (String, String?) async -> Void
        let failResponse: (String) async -> Void
    }

    @discardableResult
    func deliver(_ request: Request, actions: Actions) async -> SessionMetricRecorder.TargetApp? {
        guard request.transcription.transcriptionStatus == TranscriptionStatus.completed.rawValue else {
            await actions.dismiss()
            return nil
        }

        let isEphemeral = await request.refreshPrivacy?() ?? request.isEphemeral
        if isEphemeral {
            if let text = request.text {
                await paste(
                    text,
                    transcription: request.transcription,
                    output: request.output,
                    sendKey: .none,
                    isEphemeral: true,
                    actions: actions
                )
            } else {
                await actions.dismiss()
            }
            return nil
        }

        if request.isAssistantFollowUp {
            await deliverFollowUp(request, actions: actions)
            return nil
        }

        if request.output.outputMode == .respond,
            request.responseConfig != nil || request.responseError != nil
        {
            await deliverResponse(request, actions: actions)
            return nil
        }

        if request.output.outputMode == .customCommand {
            return await deliverCustomCommand(request, actions: actions)
        }

        if let text = request.text {
            let targetApp = Self.frontmostTargetApp()
            let sendKey = request.sendAfterPaste ? FinishAndSendSettings.selectedKey : request.output.autoSendKey
            // Keep the original until the last privacy and target checks have passed.
            var outputText = text
            if request.output.outputMode == .paste, !sendKey.isEnabled, !request.sendAfterPaste,
               let correction = request.pronunciationCorrection {
                outputText = PronunciationReviews.shared.replacement(
                    correction, for: request.transcription, original: text
                ) ?? text
            }
            await paste(
                outputText,
                transcription: request.transcription,
                output: request.output,
                sendKey: sendKey,
                actions: actions
            )
            return targetApp
        } else {
            await actions.dismiss()
            return nil
        }
    }

    private func deliverFollowUp(_ item: Request, actions: Actions) async {
        SoundManager.shared.playStopSound()

        guard let text = item.text?.trimmingCharacters(in: .whitespacesAndNewlines),
            !text.isEmpty
        else {
            return
        }

        actions.setState(.enhancing)
        await actions.sendFollowUp(text, item.transcription)
    }

    private func deliverResponse(_ item: Request, actions: Actions) async {
        SoundManager.shared.playStopSound()

        if let responseError = item.responseError {
            await actions.failResponse("Enhancement failed: \(responseError)")
        } else if let text = item.text,
            item.responseConfig != nil
        {
            await actions.showResponse(text, item.transcription.aiRequestSystemMessage)
        } else {
            await actions.failResponse("No response was generated.")
        }
    }

    private func deliverCustomCommand(_ item: Request, actions: Actions) async -> SessionMetricRecorder.TargetApp? {
        guard let text = item.text else {
            notifyCustomCommandFailure(CustomCommandDeliveryError.noTextToDeliver)
            SoundManager.shared.playStopSound()
            await actions.dismiss()
            return nil
        }

        guard let customCommand = item.output.customCommand,
            let command = customCommand.trimmedCommand
        else {
            notifyCustomCommandFailure(CustomCommandDeliveryError.commandNotConfigured)
            SoundManager.shared.playStopSound()
            await actions.dismiss()
            return nil
        }

        let commandText = deliverableText(from: text)
        let finishAndSendKey: FinishAndSendKey = item.sendAfterPaste ? FinishAndSendSettings.selectedKey : .none
        SoundManager.shared.playStopSound()
        await actions.dismiss()

        // Same as paste: credit the app in front.
        let targetApp = Self.frontmostTargetApp()
        Task {
            await runCustomCommand(command: command, commandText: commandText, finishAndSendKey: finishAndSendKey)
        }
        return targetApp
    }

    private func runCustomCommand(command: String, commandText: String, finishAndSendKey: FinishAndSendKey) async {
        let startTime = Date()
        logger.notice("Custom command started")

        do {
            let result = try await CustomCommandDeliveryRunner.run(
                command: command,
                timeout: 10,
                context: CustomCommandDeliveryContext(transcript: commandText)
            )

            let duration = Date().timeIntervalSince(startTime)
            let stdoutBytes = result.stdout.utf8.count
            let stderrBytes = result.stderr.utf8.count

            logger.notice(
                "Custom command succeeded duration=\(Self.formattedDuration(duration), privacy: .public)s stdoutBytes=\(stdoutBytes, privacy: .public) stderrBytes=\(stderrBytes, privacy: .public)"
            )

            if finishAndSendKey.isEnabled {
                // Let the target app finish pasting before sending.
                try await Task.sleep(nanoseconds: 150_000_000)
                CursorPaster.performSendKey(finishAndSendKey)
            }
        } catch {
            notifyCustomCommandFailure(error, duration: Date().timeIntervalSince(startTime))
        }
    }

    private func notifyCustomCommandFailure(_ error: Error, duration: TimeInterval? = nil) {
        let errorType = String(describing: type(of: error))
        if let duration {
            logger.error(
                "Custom command failed duration=\(Self.formattedDuration(duration), privacy: .public)s errorType=\(errorType, privacy: .public)"
            )
        } else {
            logger.error("Custom command failed errorType=\(errorType, privacy: .public)")
        }
    }

    private static func formattedDuration(_ duration: TimeInterval) -> String {
        String(format: "%.3f", duration)
    }

    private func paste(
        _ text: String,
        transcription: Transcription,
        output: OutputRuntimeConfiguration,
        sendKey: FinishAndSendKey,
        isEphemeral: Bool = false,
        actions: Actions
    ) async {
        actions.setState(.idle)
        if let pasteOverride {
            await pasteOverride(text, transcription, output, sendKey, isEphemeral, actions.dismiss)
            return
        }
        await VocoDelivery.paste(
            text,
            transcription: transcription,
            output: output,
            sendKey: sendKey,
            isEphemeral: isEphemeral,
            dismiss: actions.dismiss
        )
    }

    private static func frontmostTargetApp() -> SessionMetricRecorder.TargetApp? {
        guard let app = NSWorkspace.shared.frontmostApplication,
            let bundleID = app.bundleIdentifier,
            !bundleID.isEmpty,
            bundleID != Bundle.main.bundleIdentifier
        else {
            return nil
        }

        let name = app.localizedName?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return SessionMetricRecorder.TargetApp(bundleID: bundleID, name: name.isEmpty ? bundleID : name)
    }

    private func deliverableText(from text: String) -> String {
        var textToDeliver = text
        if let restrictionMessage = LicenseViewModel.shared.usageRestrictionMessage {
            textToDeliver = """
                \(restrictionMessage)
                \n\(textToDeliver)
                """
        }

        return textToDeliver
    }
}
