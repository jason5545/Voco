import AppKit
import Carbon
import Foundation
import os

class CursorPaster {
    private static let logger = Logger(subsystem: "com.prakashjoshipax.voiceink", category: "CursorPaster")

    enum PasteResult: Equatable {
        case commandPosted
        case commandNotPosted
        case commandPartiallyPosted

        var didPostPasteCommand: Bool {
            self == .commandPosted
        }
    }

    struct PasteOutcome {
        let result: PasteResult
        let autoLearnGeneration: UInt64?
        let deliveredText: String
    }

    private static let prePasteDelay: TimeInterval = 0.05
    @MainActor private static var pasteQueueTask: Task<Void, Never>?
    private static let textContextReader = PasteTextContextReader()

    static func pasteAtCursor(_ text: String) {
        Task {
            let pasteTask = await MainActor.run {
                startPasteAtCursor(text)
            }
            _ = await pasteTask.value
        }
    }

    @MainActor
    @discardableResult
    static func startPasteAtCursor(_ text: String, sendKey: FinishAndSendKey = .none, isEphemeral: Bool = false) -> Task<PasteOutcome, Never> {
        let previous = pasteQueueTask
        let task = Task { @MainActor in
            _ = await previous?.value
            return await performPasteSession(text, sendKey: sendKey, isEphemeral: isEphemeral)
        }
        pasteQueueTask = Task { _ = await task.value }
        return task
    }

    @MainActor
    private static func performPasteSession(
        _ text: String, sendKey: FinishAndSendKey, isEphemeral: Bool
    ) async -> PasteOutcome {
        let sessionID = UUID().uuidString
        let method = PasteMethod.current()
        // Every paste method sends keystrokes, which macOS drops without full control access.
        // Keep the text on the clipboard so people can still paste it themselves.
        guard ControlPermission.isGranted else {
            logger.error("Paste skipped: no full control permission id=\(sessionID, privacy: .public) controlPermission=\(ControlPermission.diagnosticValue, privacy: .public)")
            showControlPermissionNotice(copied: !isEphemeral && ClipboardManager.copyToClipboard(text))
            return PasteOutcome(result: .commandNotPosted, autoLearnGeneration: nil, deliveredText: text)
        }
        let originalText = method.usesClipboard ? text : DirectTextTyper.normalizedText(text)
        var textToDeliver = originalText
        let smartPunctuation = !isEphemeral && UserDefaults.standard.bool(forKey: SmartPunctuation.settingsKey)
        if smartPunctuation {
            // Settle focus before reading, rather than retaining context across the paste delay.
            if method.usesClipboard || method == .remoteTyping { await wait(prePasteDelay) }
            if let processID = NSWorkspace.shared.frontmostApplication?.processIdentifier,
                let snapshot = await textContextReader.read(processID: processID) {
                let adjusted = SmartPunctuation.adjusted(originalText, context: snapshot.context)
                if adjusted != originalText {
                    let current = await textContextReader.read(processID: processID)
                    if NSWorkspace.shared.frontmostApplication?.processIdentifier == processID,
                        PasteTextContextReader.matches(snapshot, current) {
                        textToDeliver = adjusted
                    }
                }
            }
        }
        if method == .remoteTyping, let prepared = RemoteTextTyper.textForTyping(textToDeliver) {
            // Auto Learn should observe what was actually typed, while history
            // keeps the original transcript unchanged.
            textToDeliver = prepared
        }
        if method == .remoteTyping && !smartPunctuation { await wait(prePasteDelay) }
        let application = NSWorkspace.shared.frontmostApplication
        let result = await deliverText(
            textToDeliver, method: method, sendKey: sendKey, targetPID: application?.processIdentifier,
            isEphemeral: isEphemeral
        )
        var generation: UInt64?
        if !isEphemeral, AutoLearnSettings.isEnabled {
            generation = await AutoLearnService.shared.pasteDidFinish(
                text: textToDeliver, processID: application?.processIdentifier, commandPosted: result.didPostPasteCommand
            )
        }
        return PasteOutcome(result: result, autoLearnGeneration: generation, deliveredText: textToDeliver)
    }

    @MainActor
    private static func deliverText(
        _ text: String, method: PasteMethod, sendKey: FinishAndSendKey, targetPID: pid_t?, isEphemeral: Bool
    ) async -> PasteResult {
        switch method {
        case .standard, .appleScript:
            return await VocoPasteService.pasteAtCursorAndWaitUntilPosted(
                text, targetPID: targetPID, isEphemeral: isEphemeral
            )
        case .remoteTyping:
            switch await RemoteTextTyper.type(text, sendKey: sendKey) {
            case .posted:
                return .commandPosted
            case .notPosted:
                if !text.isEmpty {
                    NotificationManager.shared.showNotification(
                        title: String(localized: "Remote typing could not start. Check Accessibility access and keyboard layout."),
                        type: .error
                    )
                }
                return .commandNotPosted
            case .unsupportedCharacters:
                NotificationManager.shared.showNotification(
                    title: String(localized: "Remote typing could not find any characters it can type."),
                    type: .error
                )
                return .commandNotPosted
            case .partiallyPosted:
                NotificationManager.shared.showNotification(
                    title: String(localized: "Remote typing was interrupted. Check the destination before retrying."),
                    type: .error
                )
                return .commandPartiallyPosted
            }
        case .directTyping:
            // Never retry partial typing: a retry could duplicate text.
            let result: PasteResult
            switch await DirectTextTyper.type(text) {
            case .posted: result = .commandPosted
            case .notPosted: result = .commandNotPosted
            case .partiallyPosted: result = .commandPartiallyPosted
            }
            return result
        }
    }

    private static func wait(_ seconds: TimeInterval) async {
        guard seconds > 0 else { return }
        let nanoseconds = UInt64(seconds * 1_000_000_000)
        try? await Task.sleep(nanoseconds: nanoseconds)
    }

    @MainActor
    private static func showControlPermissionNotice(copied: Bool) {
        NotificationManager.shared.showNotification(
            title: copied
                ? String(localized: "Copied to clipboard. VoiceInk needs full access to paste.")
                : String(localized: "Couldn't paste. Allow VoiceInk in \(ControlPermission.settingsName)."),
            type: .error,
            duration: 7.0,
            actionButton: (String(localized: "Open Settings"), { PermissionGuideController.shared.start(for: .accessibility) })
        )
    }

    @MainActor
    static func pasteAtCursorAndWaitUntilPosted(
        _ text: String,
        targetPID: pid_t? = nil,
        isEphemeral: Bool = false,
        beforePosting: (@MainActor () async -> Bool)? = nil
    ) async -> PasteResult {
        guard ControlPermission.isGranted else { return .commandNotPosted }
        let method = PasteMethod.current()
        if method.usesClipboard {
            return await VocoPasteService.pasteAtCursorAndWaitUntilPosted(
                text, targetPID: targetPID, isEphemeral: isEphemeral, beforePosting: beforePosting
            )
        }
        guard await beforePosting?() ?? true, !Task.isCancelled,
              targetPID == nil || targetPID == NSWorkspace.shared.frontmostApplication?.processIdentifier
        else { return .commandNotPosted }
        return await deliverText(
            DirectTextTyper.normalizedText(text), method: method, sendKey: .none,
            targetPID: targetPID, isEphemeral: isEphemeral
        )
    }

    static func deleteSelection() {
        VocoPasteService.deleteSelection()
    }

    static func selectAllAndDelete() {
        VocoPasteService.selectAllAndDelete()
    }

    static func performSendKey(_ key: FinishAndSendKey) {
        guard key.isEnabled else { return }
        guard ControlPermission.isGranted else { return }

        let source = CGEventSource(stateID: .privateState)
        let enterDown = CGEvent(keyboardEventSource: source, virtualKey: 0x24, keyDown: true)
        let enterUp = CGEvent(keyboardEventSource: source, virtualKey: 0x24, keyDown: false)

        switch key {
        case .none: return
        case .enter: break
        case .shiftEnter:
            enterDown?.flags = .maskShift
            enterUp?.flags = .maskShift
        case .commandEnter:
            enterDown?.flags = .maskCommand
            enterUp?.flags = .maskCommand
        }

        enterDown?.post(tap: .cghidEventTap)
        enterUp?.post(tap: .cghidEventTap)
    }
}
