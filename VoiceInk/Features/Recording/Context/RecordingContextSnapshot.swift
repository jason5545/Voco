import AppKit
import Foundation

struct RecordingContextSnapshot {
    var selectedText: String?
    var clipboardText: String?
    var screenText: String?
}

@MainActor
final class RecordingContextSnapshotStore {
    private(set) var snapshot = RecordingContextSnapshot()
    let vocabularyPreparation: RecordingVocabularyPreparation

    func updateSelectedText(_ text: String?) {
        snapshot.selectedText = Self.normalized(text)
    }

    init(savedVocabulary: RecordingVocabulary = RecordingVocabulary()) {
        vocabularyPreparation = RecordingVocabularyPreparation(savedVocabulary: savedVocabulary)
    }

    func updateClipboardText(_ text: String?) {
        snapshot.clipboardText = Self.normalized(text)
    }

    func updateScreenText(_ text: String?) {
        snapshot.screenText = Self.normalized(text)
    }

    private static func normalized(_ text: String?) -> String? {
        guard let text else { return nil }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
}

@MainActor
enum RecordingContextCaptureService {
    static func startCapture(
        into store: RecordingContextSnapshotStore,
        language: String? = nil,
        selectedTextProvider: @escaping @MainActor () async -> String?,
        screenTextProvider: (@MainActor () async -> String?)? = nil
    ) -> [Task<Void, Never>] {
        [
            Task { @MainActor in
                let clipboardText = await ClipboardManager.getUserClipboardContentForRecordingContext()
                guard !Task.isCancelled else { return }
                store.updateClipboardText(clipboardText)
            },
            Task { @MainActor in
                guard !Task.isCancelled else { return }
                let selectedText = await selectedTextProvider()
                guard !Task.isCancelled else { return }
                store.updateSelectedText(selectedText)
            },
            Task { @MainActor in
                guard screenTextProvider != nil || CGPreflightScreenCaptureAccess(), !Task.isCancelled else { return }
                let screenText: String?
                if let screenTextProvider {
                    screenText = await screenTextProvider()
                } else {
                    screenText = await ScreenCaptureService().captureAndExtractText()
                }
                guard !Task.isCancelled else { return }
                store.updateScreenText(screenText)
                if ScreenVocabularySettings.isEnabled, let text = store.snapshot.screenText {
                    store.vocabularyPreparation.prepareScreenNames(in: text, language: language)
                }
            },
        ]
    }
}
