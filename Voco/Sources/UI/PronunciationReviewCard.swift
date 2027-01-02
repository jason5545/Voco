import SwiftUI

struct PronunciationReviewSettings: View {
    @ObservedObject private var reviews = PronunciationReviews.shared

    var body: some View {
        Toggle(isOn: $reviews.enabled) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Personal pronunciation review")
                Text("Check Qwen3 dictation locally. Review suggestions and corrections in History until you quit.")
                    .font(.caption).foregroundStyle(.secondary)
                if reviews.enabled && reviews.unavailable {
                    Label("Local listener unavailable. Dictation will continue as usual.", systemImage: "exclamationmark.triangle")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
        }
        if reviews.enabled {
            Toggle(isOn: $reviews.automatic) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Automatically correct before pasting")
                    Text("Change one character only when all three readings and prior usage agree. Otherwise keep the original.")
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
        let applied = reviews.appliedReview(for: transcription)
        if let review = applied ?? reviews.suggestion(for: transcription) {
            Label {
                (applied == nil ? Text("Review pronunciation") : Text("Automatically corrected")) + Text(verbatim: "  \(review.before) → \(review.after)")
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
    @State private var copiedOriginal = false
    @State private var copied = false
    @State private var copyFailed = false

    var body: some View {
        let applied = reviews.appliedReview(for: transcription)
        if let review = applied ?? reviews.suggestion(for: transcription) {
            VStack(alignment: .leading, spacing: 10) {
                if applied != nil {
                    Label("Automatically corrected", systemImage: "checkmark.circle").font(.headline)
                } else {
                    Label("Review pronunciation", systemImage: "ear").font(.headline)
                }
                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 6) {
                    GridRow {
                        (applied == nil ? Text("Pasted text") : Text("Before correction")).foregroundStyle(.secondary)
                        marked(review, suggested: false)
                    }
                    GridRow {
                        (applied == nil ? Text("Suggested text") : Text("Pasted text")).foregroundStyle(.secondary)
                        marked(review, suggested: true)
                    }
                }
                .textSelection(.enabled)
                if applied != nil {
                    Button("Copy original and stop this correction") {
                        guard reviews.appliedReview(for: transcription) == review else { return }
                        copiedOriginal = ClipboardManager.setClipboard(review.snapshot.text, transient: true)
                        copyFailed = !copiedOriginal
                        if copiedOriginal { reviews.reject(review, row: transcription) }
                    }
                } else {
                    ViewThatFits(in: .horizontal) {
                        HStack { actions(review) }
                        VStack(alignment: .leading) { actions(review) }
                    }
                }
                if copyFailed {
                    Text("Couldn’t copy the text.").foregroundStyle(.secondary)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(14)
            .background(Color.accentColor.opacity(0.07), in: RoundedRectangle(cornerRadius: 12))
            .padding(.vertical, 10)
        } else if copiedOriginal {
            Label("Original copied. This correction is off.", systemImage: "checkmark").foregroundStyle(.secondary)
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
