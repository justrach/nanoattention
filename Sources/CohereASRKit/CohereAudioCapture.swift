#if canImport(AVFoundation)
@preconcurrency import AVFoundation
import Foundation

/// Lightweight 16 kHz mono float32 microphone recorder for feeding `CohereTranscriber`.
public final class CohereAudioCapture: @unchecked Sendable {
    public enum CaptureError: LocalizedError, Sendable {
        case alreadyRecording
        case invalidInputFormat
        case converterUnavailable

        public var errorDescription: String? {
            switch self {
            case .alreadyRecording: return "Audio capture is already active."
            case .invalidInputFormat: return "Microphone input format is unavailable."
            case .converterUnavailable: return "Could not configure 16 kHz mono audio converter."
            }
        }
    }

    private final class TapBuffer: @unchecked Sendable {
        private let lock = NSLock()
        private var samples: [Float] = []

        func append(_ chunk: [Float]) {
            lock.lock()
            samples.append(contentsOf: chunk)
            lock.unlock()
        }

        func drain() -> [Float] {
            lock.lock()
            let out = samples
            samples.removeAll(keepingCapacity: false)
            lock.unlock()
            return out
        }
    }

    private var engine: AVAudioEngine?
    private var tapBuffer = TapBuffer()

    public init() {}

    /// Requests microphone recording permission from the user.
    public static func requestMicrophonePermission() async -> Bool {
        #if os(iOS)
        return await AVAudioApplication.requestRecordPermission()
        #else
        return true
        #endif
    }

    /// Starts capturing microphone audio at 16 kHz mono float32, reporting normalized RMS levels `[0, 1]`.
    public func start(onLevel: (@Sendable (Float) -> Void)? = nil) throws {
        guard engine == nil else {
            throw CaptureError.alreadyRecording
        }

        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker, .allowBluetooth])
        try session.setActive(true)
        #endif

        let audioEngine = AVAudioEngine()
        let inputNode = audioEngine.inputNode
        let inputFormat = inputNode.outputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            throw CaptureError.invalidInputFormat
        }
        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            channels: 1,
            interleaved: false
        ),
        let converter = AVAudioConverter(from: inputFormat, to: targetFormat) else {
            throw CaptureError.converterUnavailable
        }

        let buffer = TapBuffer()
        tapBuffer = buffer
        let ratio = targetFormat.sampleRate / inputFormat.sampleRate

        inputNode.installTap(onBus: 0, bufferSize: 2048, format: inputFormat) { pcmBuffer, _ in
            let frameCapacity = AVAudioFrameCount(max(256, ceil(Double(pcmBuffer.frameLength) * ratio) + 64))
            guard let converted = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: frameCapacity) else {
                return
            }
            var error: NSError?
            var didSupplyInput = false
            let status = converter.convert(to: converted, error: &error) { _, outStatus in
                if didSupplyInput {
                    outStatus.pointee = .noDataNow
                    return nil
                }
                didSupplyInput = true
                outStatus.pointee = .haveData
                return pcmBuffer
            }
            guard status != .error,
                  converted.frameLength > 0,
                  let channelData = converted.floatChannelData?[0] else {
                return
            }
            let count = Int(converted.frameLength)
            let chunk = Array(UnsafeBufferPointer(start: channelData, count: count))
            buffer.append(chunk)

            if let onLevel {
                var sumSq: Float = 0
                for sample in chunk {
                    sumSq += sample * sample
                }
                let rms = sqrt(sumSq / Float(max(1, count)))
                onLevel(min(1.0, rms * 8.0))
            }
        }

        audioEngine.prepare()
        try audioEngine.start()
        engine = audioEngine
    }

    /// Stops recording and returns all captured 16 kHz mono float32 samples.
    public func stop() -> [Float] {
        teardown()
        return tapBuffer.drain()
    }

    /// Stops recording and discards captured audio.
    public func cancel() {
        teardown()
        _ = tapBuffer.drain()
    }

    private func teardown() {
        if let audioEngine = engine {
            audioEngine.inputNode.removeTap(onBus: 0)
            audioEngine.stop()
            engine = nil
        }
        #if os(iOS)
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        #endif
    }
}
#endif
