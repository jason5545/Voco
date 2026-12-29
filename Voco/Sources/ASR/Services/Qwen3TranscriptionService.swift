// Qwen3TranscriptionService.swift
// TranscriptionService implementation for Qwen3-ASR
// [AI-Claude: 2025-02-18]

import Foundation
import os

enum Qwen3ServiceError: Error, LocalizedError {
    case invalidModel
    case invalidAudioData
    case emptyAudioData

    var errorDescription: String? {
        switch self {
        case .invalidModel:
            return "Invalid Qwen3 model."
        case .invalidAudioData:
            return "Invalid audio data."
        case .emptyAudioData:
            return "No audio samples were captured."
        }
    }
}

enum WAVSampleReaderError: Error, LocalizedError {
    case invalidAudioData
    case emptyAudioData
    case unsupportedAudioFormat

    var errorDescription: String? {
        switch self {
        case .invalidAudioData:
            return "Invalid WAV audio data."
        case .emptyAudioData:
            return "No audio samples were captured."
        case .unsupportedAudioFormat:
            return "Unsupported WAV audio format."
        }
    }
}

/// Read Int16 PCM samples from a WAV file, correctly parsing chunk structure.
/// macOS Core Audio writes a FLLR padding chunk between fmt and data,
/// so the data chunk typically starts at byte 4096, not the naive 44.
func readWAVSamples(from url: URL) throws -> [Float] {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }

    func readExact(_ count: Int) throws -> Data {
        guard let data = try handle.read(upToCount: count), data.count == count else {
            throw WAVSampleReaderError.invalidAudioData
        }
        return data
    }

    func readUInt16(_ d: Data, at offset: Int) -> UInt16 {
        UInt16(d[offset])
            | (UInt16(d[offset + 1]) << 8)
    }

    func readUInt32(_ d: Data, at offset: Int) -> UInt32 {
        UInt32(d[offset])
            | (UInt32(d[offset + 1]) << 8)
            | (UInt32(d[offset + 2]) << 16)
            | (UInt32(d[offset + 3]) << 24)
    }

    let riffHeader = try readExact(12)
    guard riffHeader.starts(with: [0x52, 0x49, 0x46, 0x46]), // RIFF
          riffHeader[8] == 0x57, riffHeader[9] == 0x41,
          riffHeader[10] == 0x56, riffHeader[11] == 0x45 else { // WAVE
        throw WAVSampleReaderError.invalidAudioData
    }

    var audioFormat: UInt16?
    var channelCount: UInt16?
    var bitsPerSample: UInt16?
    var dataOffset: UInt64?
    var dataSize: UInt32?

    while true {
        guard let chunkHeader = try handle.read(upToCount: 8), !chunkHeader.isEmpty else {
            break
        }
        guard chunkHeader.count == 8 else {
            throw WAVSampleReaderError.invalidAudioData
        }

        let chunkID = Array(chunkHeader[0..<4])
        let chunkSize = readUInt32(chunkHeader, at: 4)
        let chunkDataOffset = try handle.offset()
        let paddedSize = UInt64(chunkSize) + UInt64(chunkSize % 2)

        switch chunkID {
        case [0x66, 0x6d, 0x74, 0x20]: // fmt
            guard chunkSize >= 16 else {
                throw WAVSampleReaderError.invalidAudioData
            }

            let bytesToRead = min(Int(chunkSize), 40)
            let formatData = try readExact(bytesToRead)
            audioFormat = readUInt16(formatData, at: 0)
            channelCount = readUInt16(formatData, at: 2)
            bitsPerSample = readUInt16(formatData, at: 14)
            try handle.seek(toOffset: chunkDataOffset + paddedSize)

        case [0x64, 0x61, 0x74, 0x61]: // data
            dataOffset = chunkDataOffset
            dataSize = chunkSize
            break

        default:
            try handle.seek(toOffset: chunkDataOffset + paddedSize)
        }

        if dataOffset != nil {
            break
        }
    }

    guard let offset = dataOffset, let size = dataSize else {
        throw WAVSampleReaderError.invalidAudioData
    }
    guard size > 0 else {
        throw WAVSampleReaderError.emptyAudioData
    }
    guard size >= 2, size.isMultiple(of: 2) else {
        throw WAVSampleReaderError.invalidAudioData
    }

    if let audioFormat, let channelCount, let bitsPerSample {
        let isPCM = audioFormat == 1 || audioFormat == 0xFFFE
        guard isPCM, channelCount == 1, bitsPerSample == 16 else {
            throw WAVSampleReaderError.unsupportedAudioFormat
        }
    }

    try handle.seek(toOffset: offset)

    var samples: [Float] = []
    samples.reserveCapacity(Int(size / 2))

    var remainingBytes = Int(size)
    let readChunkSize = 1_048_576
    while remainingBytes > 0 {
        let byteCount = min(remainingBytes, readChunkSize)
        guard let data = try handle.read(upToCount: byteCount), !data.isEmpty else {
            throw WAVSampleReaderError.invalidAudioData
        }

        data.withUnsafeBytes { rawBuffer in
            guard let baseAddress = rawBuffer.bindMemory(to: UInt8.self).baseAddress else {
                return
            }

            var offset = 0
            while offset + 1 < data.count {
                let sample = UInt16(baseAddress[offset])
                    | (UInt16(baseAddress[offset + 1]) << 8)
                let value = Int16(bitPattern: sample)
                samples.append(max(-1.0, min(Float(value) / 32767.0, 1.0)))
                offset += 2
            }
        }

        remainingBytes -= data.count
    }

    return samples
}

class Qwen3TranscriptionService: TranscriptionService {
    private let engine = Qwen3ASREngine()
    private let modelDirectory: (String) -> URL
    private(set) var lastConditionalPlan: Qwen3ConditionalAdapters?

    init(modelDirectory: @escaping (String) -> URL = Qwen3ModelManager.modelDirectory(for:)) {
        self.modelDirectory = modelDirectory
    }

    private let logger = Logger(subsystem: AppIdentifiers.subsystem, category: "Qwen3TranscriptionService")

    /// Temporary language override for retry (e.g. "Japanese"). Takes priority over request context.
    var languageOverride: String?

    /// Average log-probability from the last transcription (for confidence routing)
    var lastAvgLogProb: Double = 0.0

    /// Detected language from the last auto-mode transcription (e.g. "Japanese", "Chinese")
    var lastDetectedLanguage: String?

    /// Low-confidence words from the last transcription (for LLM prompt injection)
    var lastUncertainWords: [UncertainWord] = []

    /// Per-word confidence scores from the last transcription (for post-processing routing)
    var lastWordConfidences: [WordConfidence] = []

    /// Audio-side LoRA adapter status from the last Qwen3-ASR model load.
    private(set) var lastAdapterMetadata: Qwen3ASRAdapterMetadata = .unavailable
    private(set) var lastSpecialistRoutingMetadata: Qwen3ASRSpecialistRoutingMetadata?

    func prepareModel(_ model: Qwen3Model, usesAudioAdapter: Bool) async throws {
        try await engine.loadModel(
            from: modelDirectory(model.modelId),
            modelSize: model.modelSize,
            usesAudioAdapter: usesAudioAdapter
        )
    }

    func transcribe(
        audioURL: URL,
        model: any TranscriptionModel,
        context: TranscriptionRequestContext
    ) async throws -> String {
        try await transcribe(
            audioURL: audioURL,
            model: model,
            context: VocoASRRequestContext(base: context)
        )
    }

    func transcribe(
        audioURL: URL,
        model: any TranscriptionModel,
        context: VocoASRRequestContext
    ) async throws -> String {
        guard let qwen3Model = model as? Qwen3Model else {
            throw Qwen3ServiceError.invalidModel
        }
        lastSpecialistRoutingMetadata = nil
        lastConditionalPlan = nil

        try await prepareModel(qwen3Model, usesAudioAdapter: context.usesQwen3AudioAdapter)
        self.lastAdapterMetadata = await engine.currentAdapterMetadata()

        // Read audio samples from WAV file
        let audioSamples = try readAudioSamples(from: audioURL)

        let selectedLanguage = languageOverride ?? context.language
        let prompt = context.prompt

        logger.info("Transcribing with Qwen3-ASR, samples: \(audioSamples.count), language: \(selectedLanguage ?? "auto"), promptChars: \(prompt?.count ?? 0)")

        var activeDecodingOptions = Qwen3DecodingOptions()
        let pinnedContext = await pinnedBiasContext()
        if let pinnedContext {
            logger.info("Qwen3-ASR pinned hotword bias termCount=\(pinnedContext.options.hotwordBiasTerms.count, privacy: .public) boost=\(pinnedContext.options.hotwordBiasBoost, privacy: .public)")
            activeDecodingOptions = pinnedContext.options
        }
        var result = try await engine.transcribe(
            samples: audioSamples,
            language: selectedLanguage,
            prompt: prompt,
            decodingOptions: activeDecodingOptions
        )
        if let biasOptions = await contextBiasOptions(
            forBaselineTranscript: result.text,
            prompt: prompt,
            pinned: pinnedContext?.pinned
        ) {
            logger.info("Qwen3-ASR context hotword bias retry termCount=\(biasOptions.hotwordBiasTerms.count, privacy: .public) boost=\(biasOptions.hotwordBiasBoost, privacy: .public)")
            activeDecodingOptions = biasOptions
            result = try await engine.transcribe(
                samples: audioSamples,
                language: selectedLanguage,
                prompt: prompt,
                decodingOptions: biasOptions
            )
        }
        let audioDurationSeconds = Double(audioSamples.count) / 16_000.0
        if Qwen3ASRAdapterRuntimeGuard.shouldProbeBaseFallback(
            adapterTranscript: result.text,
            adapterMetadata: lastAdapterMetadata,
            audioDurationSeconds: audioDurationSeconds
        ) {
            do {
                let baseResult = try await engine.transcribeBaseOnlyForAdapterGuard(
                    samples: audioSamples,
                    language: selectedLanguage,
                    prompt: prompt,
                    decodingOptions: activeDecodingOptions
                )
                self.lastAdapterMetadata = await engine.currentAdapterMetadata()
                if Qwen3ASRAdapterRuntimeGuard.shouldUseBaseFallback(
                    adapterTranscript: result.text,
                    baseTranscript: baseResult.text
                ) {
                    logger.warning("Qwen3-ASR adapter guard used base fallback for long action-command transcript (duration: \(audioDurationSeconds, format: .fixed(precision: 3), privacy: .public)s)")
                    result = baseResult
                } else {
                    logger.info("Qwen3-ASR adapter guard kept adapter action-command transcript after base probe")
                }
            } catch {
                self.lastAdapterMetadata = await engine.currentAdapterMetadata()
                logger.error("Qwen3-ASR adapter guard base probe failed: \(error.localizedDescription, privacy: .public)")
            }
        }
        let recentTranscriptions = await MainActor.run {
            ChinesePostProcessingService.shared.contextMemory.getRecent(count: 3)
        }
        let specialistTrigger = Qwen3ASRSpecialistRouter.triggerDecision(
            baselineTranscript: result.text,
            recentTranscriptions: recentTranscriptions,
            prompt: prompt
        )
        if specialistTrigger.triggered {
            let baselineResult = result
            do {
                let probe = try await engine.transcribeWithSpecialistAdapter(
                    samples: audioSamples,
                    language: selectedLanguage,
                    prompt: prompt,
                    specialistID: Qwen3ASRSpecialistRouter.specialistID
                )
                let selection = Qwen3ASRSpecialistRouter.selectionDecision(
                    baselineTranscript: baselineResult.text,
                    specialistTranscript: probe.result.text,
                    trigger: specialistTrigger
                )
                if selection.selectSpecialist {
                    let mergedText = Qwen3ASRSpecialistRouter.mergeSelectedTarget(
                        baselineTranscript: baselineResult.text,
                        trigger: specialistTrigger,
                        selection: selection
                    )
                    result = probe.result.selectingTranscript(mergedText)
                    logger.info("Qwen3-ASR specialist selected reasons=\(specialistTrigger.reasons.joined(separator: ","), privacy: .public)")
                } else {
                    logger.info("Qwen3-ASR specialist rejected reason=\(selection.reason, privacy: .public)")
                }
                lastSpecialistRoutingMetadata = Qwen3ASRSpecialistRoutingMetadata(
                    specialistID: Qwen3ASRSpecialistRouter.specialistID,
                    baselineTranscript: baselineResult.text,
                    specialistTranscript: probe.result.text,
                    chosenTranscript: result.text,
                    trigger: specialistTrigger,
                    selection: selection,
                    specialistAdapter: probe.metadata
                )
            } catch {
                let selection = Qwen3ASRSpecialistSelectionDecision(
                    selectSpecialist: false,
                    reason: "specialistUnavailable:\(error.localizedDescription)",
                    editDistance: nil,
                    editBudget: nil,
                    residualEditDistance: nil,
                    residualEditBudget: nil
                )
                lastSpecialistRoutingMetadata = Qwen3ASRSpecialistRoutingMetadata(
                    specialistID: Qwen3ASRSpecialistRouter.specialistID,
                    baselineTranscript: baselineResult.text,
                    specialistTranscript: nil,
                    chosenTranscript: baselineResult.text,
                    trigger: specialistTrigger,
                    selection: selection,
                    specialistAdapter: nil
                )
                logger.warning("Qwen3-ASR specialist probe unavailable: \(error.localizedDescription, privacy: .public)")
            }
            self.lastAdapterMetadata = await engine.currentAdapterMetadata()
        }
        // 既有專用辨識優先。匯入、歷史重轉和指定外語都不啟動個人第二遍。
        if !specialistTrigger.triggered, context.usesQwen3AudioAdapter,
           ["", "auto", "chinese", "zh", "zh-tw", "zh-hant"].contains(selectedLanguage?.lowercased() ?? ""),
           let plan = Qwen3ConditionalAdapters.load(in: modelDirectory(qwen3Model.modelId), primary: lastAdapterMetadata) {
            lastConditionalPlan = plan
            if let branch = plan.branch(for: result.text) {
                result = await conditionalResult(
                    primary: result, plan: plan, branch: branch, audio: audioSamples,
                    language: selectedLanguage, prompt: prompt
                )
            }
        }
        self.lastAvgLogProb = result.avgLogProb
        self.lastDetectedLanguage = result.detectedLanguage
        self.lastUncertainWords = result.uncertainWords
        self.lastWordConfidences = result.wordConfidences
        await MainActor.run { [result] in
            ChinesePostProcessingService.shared.lastAvgLogProb = result.avgLogProb
            ChinesePostProcessingService.shared.lastUncertainWords = result.uncertainWords
            ChinesePostProcessingService.shared.lastWordConfidences = result.wordConfidences
        }

        logger.info("Qwen3-ASR transcription complete (avgLogProb: \(String(format: "%.3f", result.avgLogProb)), tokens: \(result.tokenCount), chars: \(result.text.count))")
        return result.text
    }

    private func conditionalResult(
        primary: Qwen3ASRModel.TranscriptionResult,
        plan: Qwen3ConditionalAdapters,
        branch: Qwen3ConditionalAdapters.Branch,
        audio: [Float],
        language: String?,
        prompt: String?
    ) async -> Qwen3ASRModel.TranscriptionResult {
        let baseline = primary.text
        let start = Date()
        let trigger = Qwen3ASRSpecialistTriggerDecision(
            triggered: true, reasons: ["confirmedContext"], requiredSurfaces: []
        )
        var candidate: Qwen3ASRModel.TranscriptionResult?
        var metadata: Qwen3ASRAdapterMetadata?
        var accepted: String?
        var reason = "specialistUnavailable"
        do {
            let probe = try await engine.transcribeWithSpecialistAdapter(
                samples: audio, language: language, prompt: prompt, specialistID: branch.specialistID
            )
            candidate = probe.result
            metadata = probe.metadata
            let restored = await engine.currentAdapterMetadata()
            if !restored.adapterApplied || restored.adapterSHA256 != plan.baseline {
                reason = "primaryRestoreFailed"
            } else if !probe.metadata.adapterApplied || probe.metadata.adapterSHA256 != branch.sha256 {
                reason = "specialistMismatch"
            } else {
                accepted = plan.merge(baseline, with: probe.result.text, branch: branch)
                reason = accepted == nil ? "noApprovedDifference" : "localCandidate"
            }
        } catch {
            logger.warning("Conditional ASR probe failed, keeping the first pass")
        }
        let chosen = accepted ?? baseline
        lastSpecialistRoutingMetadata = Qwen3ASRSpecialistRoutingMetadata(
            specialistID: branch.specialistID, baselineTranscript: baseline,
            specialistTranscript: candidate?.text, chosenTranscript: chosen, trigger: trigger,
            selection: Qwen3ASRSpecialistSelectionDecision(
                selectSpecialist: accepted != nil, reason: reason, editDistance: nil, editBudget: nil,
                residualEditDistance: nil, residualEditBudget: nil
            ), specialistAdapter: metadata
        )
        logger.info("Conditional ASR decision=\(reason, privacy: .public) seconds=\(Date().timeIntervalSince(start), privacy: .public)")
        return primary.selectingTranscript(chosen, alternative: candidate)
    }

    private func readAudioSamples(from url: URL) throws -> [Float] {
        return try readWAVSamples(from: url)
    }

    private struct PinnedBiasContext {
        let pinned: Qwen3ASRPinnedHotwords
        let options: Qwen3DecodingOptions
    }

    @MainActor
    private func pinnedBiasContext() -> PinnedBiasContext? {
        let store = Qwen3ASRContextBiasStore.shared
        guard store.isEnabled, let pinned = store.activePinnedHotwords() else { return nil }
        let profile = store.activeProfile()
        let options = Qwen3DecodingOptions(
            hotwordBiasTerms: pinned.terms,
            hotwordBiasBoost: pinned.boost ?? (store.boostOverride ?? profile.boost),
            repeatNgramSize: profile.repeatNgramSize,
            repeatNgramMaxCount: profile.repeatNgramMaxCount
        )
        return PinnedBiasContext(pinned: pinned, options: options)
    }

    @MainActor
    private func contextBiasOptions(
        forBaselineTranscript baseline: String,
        prompt: String?,
        pinned: Qwen3ASRPinnedHotwords?
    ) -> Qwen3DecodingOptions? {
        let store = Qwen3ASRContextBiasStore.shared
        guard store.isEnabled else { return nil }
        let profile = store.activeProfile()
        let recent = ChinesePostProcessingService.shared.contextMemory.getRecent(count: 5)
        let selected = Qwen3ContextHotwordBias.selectedTerms(
            profile: profile,
            baselineTranscript: baseline,
            prompt: prompt,
            recentTranscriptions: recent
        )
        let pinnedTerms = pinned?.terms ?? []
        guard Qwen3ContextHotwordBias.needsSecondPass(pinned: pinnedTerms, contextSelected: selected) else {
            return nil
        }
        let merged = Qwen3ContextHotwordBias.mergedTerms(
            pinned: pinnedTerms,
            contextSelected: selected,
            maxTermsPerDecode: profile.maxTermsPerDecode
        )
        return Qwen3DecodingOptions(
            hotwordBiasTerms: merged,
            hotwordBiasBoost: pinned?.boost ?? (store.boostOverride ?? profile.boost),
            repeatNgramSize: profile.repeatNgramSize,
            repeatNgramMaxCount: profile.repeatNgramMaxCount
        )
    }

    func cleanup() async {
        await engine.unloadModel()
    }
}

extension Qwen3ASRModel.TranscriptionResult {
    /// 保留原本的句級統計。只有整段吻合的解碼回合能提供詞級分數。
    /// 合併稿可能只取了重聽中的幾個字，不能把任一遍的詞級提示套到整句。
    func selectingTranscript(_ chosen: String, alternative: Self? = nil) -> Self {
        guard chosen != text else { return self }
        let match = alternative?.text == chosen ? alternative : nil
        return Self(
            text: chosen, avgLogProb: avgLogProb, tokenCount: tokenCount, detectedLanguage: detectedLanguage,
            uncertainWords: match?.uncertainWords ?? [], wordConfidences: match?.wordConfidences ?? []
        )
    }
}
