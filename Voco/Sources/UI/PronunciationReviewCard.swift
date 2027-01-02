import SwiftUI

struct PronunciationReviewSettings: View {
    @ObservedObject private var reviews = PronunciationReviews.shared

    var body: some View {
        Toggle(isOn: $reviews.enabled) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Personal pronunciation review")
                Text("After you dictate with Qwen3, a local listener checks saved recordings. Suggestions appear in History until you quit. Nothing is replaced automatically.")
                    .font(.caption).foregroundStyle(.secondary)
                if reviews.enabled && reviews.unavailable {
                    Label("Local listener unavailable. Dictation will continue as usual.", systemImage: "exclamationmark.triangle")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
        }
    }
}

struct PronunciationReviewBadge: View {
    let transcription: Transcription
    @ObservedObject private var reviews = PronunciationReviews.shared

    var body: some View {
        if let review = reviews.suggestion(for: transcription) {
            Label {
                Text("Review pronunciation") + Text(verbatim: "  \(review.before) → \(review.after)")
            } icon: {
                Image(systemName: "ear")
            }
            .lineLimit(1)
            .font(.caption.weight(.medium))
            .foregroundStyle(Color.accentColor)
        }
    }
}

struct PronunciationReviewCard: View {
    let transcription: Transcription
    @ObservedObject private var reviews = PronunciationReviews.shared
    @State private var copied = false
    @State private var copyFailed = false

    var body: some View {
        if let review = reviews.suggestion(for: transcription) {
            VStack(alignment: .leading, spacing: 10) {
                Label("Review pronunciation", systemImage: "ear").font(.headline)
                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 6) {
                    GridRow {
                        Text("Pasted text").foregroundStyle(.secondary)
                        marked(review, suggested: false)
                    }
                    GridRow {
                        Text("Suggested text").foregroundStyle(.secondary)
                        marked(review, suggested: true)
                    }
                }
                .textSelection(.enabled)
                ViewThatFits(in: .horizontal) {
                    HStack { actions(review) }
                    VStack(alignment: .leading) { actions(review) }
                }
                if copyFailed {
                    Text("Couldn’t copy the suggestion.").foregroundStyle(.secondary)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(14)
            .background(Color.accentColor.opacity(0.07), in: RoundedRectangle(cornerRadius: 12))
            .padding(.vertical, 10)
        } else if copied {
            Label("Suggestion copied", systemImage: "checkmark").foregroundStyle(.secondary).padding(.vertical, 10)
        }
    }

    private func marked(_ review: PronunciationReview, suggested: Bool) -> Text {
        let text = review.snapshot.text
        guard let range = text.range(of: review.before) else { return Text(verbatim: text) }
        var word = AttributedString(suggested ? review.after : review.before)
        word.inlinePresentationIntent = .stronglyEmphasized
        word.foregroundColor = .accentColor
        return Text(AttributedString(text[..<range.lowerBound]) + word + AttributedString(text[range.upperBound...]))
    }

    @ViewBuilder private func actions(_ review: PronunciationReview) -> some View {
        Button("Use and copy") {
            copied = reviews.decide(.acceptedCopy, review: review, row: transcription)
            copyFailed = !copied
        }
        .buttonStyle(.borderedProminent)
        Button("Skip suggestion") {
            _ = reviews.decide(.skipped, review: review, row: transcription)
        }
        Button("I dictated it again") {
            _ = reviews.decide(.repeated, review: review, row: transcription)
        }
    }
}
