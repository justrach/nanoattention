import Foundation

/// Supported Cohere Transcribe 2.0 spoken languages (plus automatic language ID).
public enum CohereLanguage: String, CaseIterable, Codable, Sendable {
    case auto
    case ar
    case de
    case el
    case en
    case es
    case fr
    case it
    case ja
    case ko
    case nl
    case pl
    case pt
    case vi
    case zh
}

/// Output formatting mode supported by Cohere Transcribe 2.0.
public enum CohereTranscriptMode: String, CaseIterable, Codable, Sendable {
    case clean
    case verbatim
}

/// Per-transcription options.
public struct CohereTranscribeOptions: Equatable, Sendable {
    public var language: CohereLanguage
    public var mode: CohereTranscriptMode
    public var punctuation: Bool
    public var timestamps: Bool

    public init(
        language: CohereLanguage = .auto,
        mode: CohereTranscriptMode = .clean,
        punctuation: Bool = true,
        timestamps: Bool = false
    ) {
        self.language = language
        self.mode = mode
        self.punctuation = punctuation
        self.timestamps = timestamps
    }
}

/// Single word with start/end timestamps in seconds from audio start.
public struct CohereWord: Equatable, Codable, Sendable {
    public var text: String
    public var start: Double
    public var end: Double

    public init(text: String, start: Double, end: Double) {
        self.text = text
        self.start = start
        self.end = end
    }
}

/// Full result returned by `CohereTranscriber`.
public struct CohereTranscript: Equatable, Sendable {
    public var text: String
    public var words: [CohereWord]
    public var unalignedWords: Int
    public var alignmentError: String?
    public var melSeconds: Double
    public var encodeSeconds: Double
    public var decodeSeconds: Double
    public var headsSeconds: Double
    public var headsWaitSeconds: Double
    public var alignSeconds: Double
    public var backendName: String
    public var deviceName: String
    public var elapsedSeconds: Double

    public var elapsedMilliseconds: Int {
        Int(elapsedSeconds * 1000.0)
    }

    public var isEmpty: Bool {
        text.isEmpty
    }

    public init(
        text: String,
        words: [CohereWord] = [],
        unalignedWords: Int = 0,
        alignmentError: String? = nil,
        melSeconds: Double = 0,
        encodeSeconds: Double = 0,
        decodeSeconds: Double = 0,
        headsSeconds: Double = 0,
        headsWaitSeconds: Double = 0,
        alignSeconds: Double = 0,
        backendName: String = "",
        deviceName: String = "",
        elapsedSeconds: Double = 0
    ) {
        self.text = text
        self.words = words
        self.unalignedWords = unalignedWords
        self.alignmentError = alignmentError
        self.melSeconds = melSeconds
        self.encodeSeconds = encodeSeconds
        self.decodeSeconds = decodeSeconds
        self.headsSeconds = headsSeconds
        self.headsWaitSeconds = headsWaitSeconds
        self.alignSeconds = alignSeconds
        self.backendName = backendName
        self.deviceName = deviceName
        self.elapsedSeconds = elapsedSeconds
    }
}

/// Errors thrown by `CohereTranscriber`.
public enum CohereASRError: LocalizedError, Equatable, Sendable {
    case openFailed(String)
    case transcribeFailed(String)
    case emptyAudio
    case insufficientMemory(requiredMiB: UInt64, availableMiB: UInt64)
    case noCheckpointConfigured

    public var errorDescription: String? {
        switch self {
        case .openFailed(let detail):
            return detail.isEmpty ? "Could not load on-device Cohere model." : "Could not load Cohere model: \(detail)"
        case .transcribeFailed(let detail):
            return detail.isEmpty ? "On-device transcription failed." : "Transcription failed: \(detail)"
        case .emptyAudio:
            return "No audio samples captured."
        case .insufficientMemory(let requiredMiB, let availableMiB):
            return "Not enough free memory on this device to load this model (need ~\(requiredMiB) MiB free, \(availableMiB) MiB available; try Cohere Transcribe Nano)."
        case .noCheckpointConfigured:
            return "No Cohere checkpoint directory configured."
        }
    }
}
