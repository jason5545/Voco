import Foundation
import SwiftData

@MainActor
final class CustomVocabularyService {
    static let shared = CustomVocabularyService()

    private init() {}

    func loadSavedVocabulary(from context: ModelContext) -> RecordingVocabulary {
        // Newest first, so caps keep recent words.
        let descriptor = FetchDescriptor<VocabularyWord>(
            sortBy: [SortDescriptor(\VocabularyWord.dateAdded, order: .reverse), SortDescriptor(\VocabularyWord.word)]
        )
        let words = (try? context.fetch(descriptor)) ?? []
        return RecordingVocabulary(savedTerms: VocoVocabularyProvider.merging(words.map(\.word)))
    }
    func getCustomVocabulary(from context: ModelContext) -> String {
        let customWords = getCustomVocabularyWords(from: context)
        guard !customWords.isEmpty else {
            return ""
        }

        let wordsText = customWords.joined(separator: ", ")
        return "Important Vocabulary: \(wordsText)"
    }

    func getCustomVocabularyWords(from context: ModelContext) -> [String] {
        let descriptor = FetchDescriptor<VocabularyWord>(sortBy: [SortDescriptor(\VocabularyWord.word)])

        do {
            let items = try context.fetch(descriptor)
            return VocoVocabularyProvider.merging(items.map { $0.word })
        } catch {
            return VocoVocabularyProvider.defaultWords
        }
    }
}
