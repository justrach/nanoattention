import CCohereASR
import Foundation
#if canImport(UIKit)
import UIKit
#endif

/// Thread-safe, plug-and-play on-device Cohere Transcribe 2.0 (Nano and 2B) inference engine.
/// Automatically selects Metal 4 (+ MPP NAX on Apple10+ iOS 26+) or Metal 3, enforces iOS process
/// memory headroom guards before loading multi-gigabyte checkpoints, and serializes GPU calls.
public final class CohereTranscriber: @unchecked Sendable {
    public struct Configuration: Equatable, Sendable {
        public var unloadOnMemoryWarning: Bool
        public var unloadOnBackground: Bool
        public var memoryHeadroomBytes: UInt64

        public init(
            unloadOnMemoryWarning: Bool = true,
            unloadOnBackground: Bool = true,
            memoryHeadroomBytes: UInt64 = 300_000_000
        ) {
            self.unloadOnMemoryWarning = unloadOnMemoryWarning
            self.unloadOnBackground = unloadOnBackground
            self.memoryHeadroomBytes = memoryHeadroomBytes
        }
    }

    /// Semantic version of the underlying native `libcohere` C runtime (e.g. `"0.3.82"`).
    public static var libraryVersion: String {
        String(cString: cohere_asr_version())
    }

    private let queue = DispatchQueue(label: "cohere.asr.metal", qos: .userInitiated)
    private let configuration: Configuration
    private let defaultCheckpointDirectory: URL?
    private var modelPtr: OpaquePointer?
    private var loadedModelKey: String?
    private var activeDeviceName: String = ""
    private var activeBackendName: String = ""
    private var activeAvailableMemoryBytes: UInt64 = 0
    private var lastUnloadTimeNs: UInt64 = 0
    private var observers: [NSObjectProtocol] = []

    /// Creates a transcriber bound to a specific checkpoint folder (`config.json` + `model.safetensors`).
    public convenience init(checkpointDirectory: URL, configuration: Configuration = .init()) {
        self.init(defaultCheckpointDirectory: checkpointDirectory, configuration: configuration)
    }

    /// Creates a reusable transcriber where callers supply a checkpoint directory per request
    /// (ideal for switching between Nano and 2B models).
    public convenience init(configuration: Configuration = .init()) {
        self.init(defaultCheckpointDirectory: nil, configuration: configuration)
    }

    private init(defaultCheckpointDirectory: URL?, configuration: Configuration) {
        self.defaultCheckpointDirectory = defaultCheckpointDirectory
        self.configuration = configuration
        #if canImport(UIKit)
        let center = NotificationCenter.default
        if configuration.unloadOnMemoryWarning {
            observers.append(
                center.addObserver(
                    forName: UIApplication.didReceiveMemoryWarningNotification,
                    object: nil,
                    queue: nil
                ) { [weak self] _ in
                    self?.unloadAsync()
                }
            )
        }
        if configuration.unloadOnBackground {
            observers.append(
                center.addObserver(
                    forName: UIApplication.didEnterBackgroundNotification,
                    object: nil,
                    queue: nil
                ) { [weak self] _ in
                    self?.unloadAsync()
                }
            )
        }
        #endif
    }

    deinit {
        for token in observers {
            NotificationCenter.default.removeObserver(token)
        }
        if let modelPtr {
            cohere_asr_close(modelPtr)
        }
    }

    /// Snapshot of currently loaded backend metadata, if any model is resident.
    public func activeBackendInfo() async -> (deviceName: String, backendName: String, availableMemoryBytes: UInt64)? {
        await withCheckedContinuation { cont in
            queue.async { [weak self] in
                guard let self, self.modelPtr != nil else {
                    cont.resume(returning: nil)
                    return
                }
                cont.resume(returning: (self.activeDeviceName, self.activeBackendName, self.activeAvailableMemoryBytes))
            }
        }
    }

    /// Schedules asynchronous release of GPU buffers and mapped weights.
    public func unloadAsync() {
        queue.async { [weak self] in
            self?.closeLoadedModelOnQueue()
        }
    }

    /// Releases GPU buffers and mapped weights and waits until cleanup completes.
    public func unload() async {
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            queue.async { [weak self] in
                self?.closeLoadedModelOnQueue()
                cont.resume()
            }
        }
    }

    /// Preloads the configured default checkpoint into Metal memory.
    public func warmUp() async throws {
        guard let dir = defaultCheckpointDirectory else {
            throw CohereASRError.noCheckpointConfigured
        }
        try await warmUp(checkpointDirectory: dir, modelKey: dir.standardizedFileURL.path)
    }

    /// Preloads a specific checkpoint into Metal memory (no-op if already loaded with the same `modelKey`).
    public func warmUp(checkpointDirectory: URL, modelKey: String? = nil) async throws {
        let key = modelKey ?? checkpointDirectory.standardizedFileURL.path
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            queue.async { [weak self] in
                guard let self else {
                    cont.resume(throwing: CohereASRError.openFailed("Transcriber released"))
                    return
                }
                do {
                    _ = try self.ensureLoadedOnQueue(checkpointDirectory: checkpointDirectory, modelKey: key)
                    cont.resume()
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    /// Returns true if the default checkpoint contains word-timestamp alignment heads and tokenizers.
    public func supportsTimestamps() async throws -> Bool {
        guard let dir = defaultCheckpointDirectory else {
            throw CohereASRError.noCheckpointConfigured
        }
        return try await supportsTimestamps(checkpointDirectory: dir, modelKey: dir.standardizedFileURL.path)
    }

    /// Returns true if the given checkpoint contains word-timestamp alignment heads and tokenizers.
    public func supportsTimestamps(checkpointDirectory: URL, modelKey: String? = nil) async throws -> Bool {
        let key = modelKey ?? checkpointDirectory.standardizedFileURL.path
        return try await withCheckedThrowingContinuation { cont in
            queue.async { [weak self] in
                guard let self else {
                    cont.resume(throwing: CohereASRError.openFailed("Transcriber released"))
                    return
                }
                do {
                    let model = try self.ensureLoadedOnQueue(checkpointDirectory: checkpointDirectory, modelKey: key)
                    cont.resume(returning: cohere_asr_supports_timestamps(model) != 0)
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    /// Transcribes 16 kHz mono float32 PCM samples using the default checkpoint.
    public func transcribe(
        samples: [Float],
        options: CohereTranscribeOptions = .init()
    ) async throws -> CohereTranscript {
        guard let dir = defaultCheckpointDirectory else {
            throw CohereASRError.noCheckpointConfigured
        }
        return try await transcribe(
            samples: samples,
            checkpointDirectory: dir,
            modelKey: dir.standardizedFileURL.path,
            options: options
        )
    }

    /// Transcribes 16 kHz mono signed 16-bit little-endian PCM data using the default checkpoint.
    public func transcribe(
        pcm16: Data,
        options: CohereTranscribeOptions = .init()
    ) async throws -> CohereTranscript {
        guard let dir = defaultCheckpointDirectory else {
            throw CohereASRError.noCheckpointConfigured
        }
        return try await transcribe(
            pcm16: pcm16,
            checkpointDirectory: dir,
            modelKey: dir.standardizedFileURL.path,
            options: options
        )
    }

    /// Transcribes a WAV file on disk using the default checkpoint.
    public func transcribe(
        wavURL: URL,
        options: CohereTranscribeOptions = .init()
    ) async throws -> CohereTranscript {
        guard let dir = defaultCheckpointDirectory else {
            throw CohereASRError.noCheckpointConfigured
        }
        return try await transcribe(
            wavURL: wavURL,
            checkpointDirectory: dir,
            modelKey: dir.standardizedFileURL.path,
            options: options
        )
    }

    /// Transcribes 16 kHz mono float32 PCM samples using an explicit checkpoint directory.
    public func transcribe(
        samples: [Float],
        checkpointDirectory: URL,
        modelKey: String? = nil,
        options: CohereTranscribeOptions = .init()
    ) async throws -> CohereTranscript {
        guard !samples.isEmpty else {
            throw CohereASRError.emptyAudio
        }
        let key = modelKey ?? checkpointDirectory.standardizedFileURL.path
        return try await withCheckedThrowingContinuation { cont in
            queue.async { [weak self] in
                guard let self else {
                    cont.resume(throwing: CohereASRError.transcribeFailed("Transcriber released"))
                    return
                }
                do {
                    let result = try self.transcribeSamplesOnQueue(
                        samples: samples,
                        checkpointDirectory: checkpointDirectory,
                        modelKey: key,
                        options: options
                    )
                    cont.resume(returning: result)
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    /// Transcribes 16 kHz mono signed 16-bit little-endian PCM data using an explicit checkpoint directory.
    public func transcribe(
        pcm16: Data,
        checkpointDirectory: URL,
        modelKey: String? = nil,
        options: CohereTranscribeOptions = .init()
    ) async throws -> CohereTranscript {
        guard pcm16.count >= 2 else {
            throw CohereASRError.emptyAudio
        }
        let samples = Self.pcm16ToFloat32(pcm16)
        return try await transcribe(
            samples: samples,
            checkpointDirectory: checkpointDirectory,
            modelKey: modelKey,
            options: options
        )
    }

    /// Transcribes a WAV file on disk using an explicit checkpoint directory.
    public func transcribe(
        wavURL: URL,
        checkpointDirectory: URL,
        modelKey: String? = nil,
        options: CohereTranscribeOptions = .init()
    ) async throws -> CohereTranscript {
        let key = modelKey ?? checkpointDirectory.standardizedFileURL.path
        return try await withCheckedThrowingContinuation { cont in
            queue.async { [weak self] in
                guard let self else {
                    cont.resume(throwing: CohereASRError.transcribeFailed("Transcriber released"))
                    return
                }
                do {
                    let result = try self.transcribeWavOnQueue(
                        wavURL: wavURL,
                        checkpointDirectory: checkpointDirectory,
                        modelKey: key,
                        options: options
                    )
                    cont.resume(returning: result)
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    /// Converts signed 16-bit little-endian PCM bytes to normalized `[-1, 1)` float32 samples.
    public static func pcm16ToFloat32(_ data: Data) -> [Float] {
        let count = data.count / 2
        guard count > 0 else { return [] }
        var out = [Float](repeating: 0, count: count)
        data.withUnsafeBytes { raw in
            for i in 0..<count {
                let lo = UInt16(raw[i * 2])
                let hi = UInt16(raw[i * 2 + 1]) << 8
                let sample = Int16(bitPattern: lo | hi)
                out[i] = Float(sample) / 32768.0
            }
        }
        return out
    }

    // MARK: - Queue-confined Native Runtime

    private func closeLoadedModelOnQueue() {
        if let ptr = modelPtr {
            cohere_asr_close(ptr)
            modelPtr = nil
            lastUnloadTimeNs = DispatchTime.now().uptimeNanoseconds
        }
        loadedModelKey = nil
        activeDeviceName = ""
        activeBackendName = ""
        activeAvailableMemoryBytes = 0
    }

    private func ensureLoadedOnQueue(checkpointDirectory: URL, modelKey: String) throws -> OpaquePointer {
        if let ptr = modelPtr, loadedModelKey == modelKey {
            return ptr
        }
        closeLoadedModelOnQueue()

        let weightsPath = checkpointDirectory.appendingPathComponent("model.safetensors").path
        let attrs = try? FileManager.default.attributesOfItem(atPath: weightsPath)
        let weightsBytes = (attrs?[.size] as? NSNumber)?.uint64Value ?? 0
        if weightsBytes > 0 && configuration.memoryHeadroomBytes > 0 {
            let requiredBytes = weightsBytes + configuration.memoryHeadroomBytes
            var available = CohereDeviceCapability.processAvailableMemoryBytes()
            let recentlyUnloaded = lastUnloadTimeNs > 0 &&
                (DispatchTime.now().uptimeNanoseconds &- lastUnloadTimeNs) < 1_000_000_000
            if recentlyUnloaded && available > 0 && available < requiredBytes {
                for _ in 0..<20 {
                    Thread.sleep(forTimeInterval: 0.025)
                    available = CohereDeviceCapability.processAvailableMemoryBytes()
                    if available >= requiredBytes {
                        break
                    }
                }
            }
            if available > 0 && available < requiredBytes {
                throw CohereASRError.insufficientMemory(
                    requiredMiB: requiredBytes / (1024 * 1024),
                    availableMiB: available / (1024 * 1024)
                )
            }
        }

        guard let opened = checkpointDirectory.path.withCString({ cohere_asr_open($0) }) else {
            let detail = String(cString: cohere_asr_last_error())
            throw CohereASRError.openFailed(detail)
        }
        modelPtr = opened
        loadedModelKey = modelKey
        activeDeviceName = String(cString: cohere_asr_device_name(opened))
        activeBackendName = String(cString: cohere_asr_backend_name(opened))
        activeAvailableMemoryBytes = cohere_asr_available_memory_bytes(opened)
        return opened
    }

    private func transcribeSamplesOnQueue(
        samples: [Float],
        checkpointDirectory: URL,
        modelKey: String,
        options: CohereTranscribeOptions
    ) throws -> CohereTranscript {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let model = try ensureLoadedOnQueue(checkpointDirectory: checkpointDirectory, modelKey: modelKey)
        var raw = CohereAsrTranscript()
        defer { cohere_asr_free_transcript(&raw) }

        let rc: Int32 = options.language.rawValue.withCString { langPtr in
            options.mode.rawValue.withCString { modePtr in
                var cOpts = CohereAsrOptions(
                    language: langPtr,
                    mode: modePtr,
                    punctuation: options.punctuation ? 1 : 0
                )
                return samples.withUnsafeBufferPointer { buf in
                    cohere_asr_transcribe_detailed(
                        model,
                        buf.baseAddress,
                        buf.count,
                        &cOpts,
                        options.timestamps ? 1 : 0,
                        &raw
                    )
                }
            }
        }
        return try buildTranscript(rc: rc, raw: raw, startedAtNs: t0)
    }

    private func transcribeWavOnQueue(
        wavURL: URL,
        checkpointDirectory: URL,
        modelKey: String,
        options: CohereTranscribeOptions
    ) throws -> CohereTranscript {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let model = try ensureLoadedOnQueue(checkpointDirectory: checkpointDirectory, modelKey: modelKey)
        var raw = CohereAsrTranscript()
        defer { cohere_asr_free_transcript(&raw) }

        let rc: Int32 = wavURL.path.withCString { wavPtr in
            options.language.rawValue.withCString { langPtr in
                options.mode.rawValue.withCString { modePtr in
                    var cOpts = CohereAsrOptions(
                        language: langPtr,
                        mode: modePtr,
                        punctuation: options.punctuation ? 1 : 0
                    )
                    return cohere_asr_transcribe_wav_detailed(
                        model,
                        wavPtr,
                        &cOpts,
                        options.timestamps ? 1 : 0,
                        &raw
                    )
                }
            }
        }
        return try buildTranscript(rc: rc, raw: raw, startedAtNs: t0)
    }

    private func buildTranscript(
        rc: Int32,
        raw: CohereAsrTranscript,
        startedAtNs: UInt64
    ) throws -> CohereTranscript {
        guard rc == 0 else {
            let detail = String(cString: cohere_asr_last_error())
            throw CohereASRError.transcribeFailed(detail)
        }
        let text = raw.text.map { String(cString: $0).trimmingCharacters(in: .whitespacesAndNewlines) } ?? ""
        var words: [CohereWord] = []
        if let rawWords = raw.words, raw.word_count > 0 {
            words.reserveCapacity(raw.word_count)
            for i in 0..<raw.word_count {
                let item = rawWords[i]
                let wordText = item.text.map { String(cString: $0) } ?? ""
                words.append(CohereWord(text: wordText, start: item.start_s, end: item.end_s))
            }
        }
        let alignError = raw.alignment_error.map { String(cString: $0) }
        let elapsedSeconds = Double(DispatchTime.now().uptimeNanoseconds &- startedAtNs) / 1_000_000_000.0
        return CohereTranscript(
            text: text,
            words: words,
            unalignedWords: Int(raw.unaligned_words),
            alignmentError: alignError,
            melSeconds: raw.mel_s,
            encodeSeconds: raw.encode_s,
            decodeSeconds: raw.decode_s,
            headsSeconds: raw.heads_s,
            headsWaitSeconds: raw.heads_wait_s,
            alignSeconds: raw.align_s,
            backendName: activeBackendName,
            deviceName: activeDeviceName,
            elapsedSeconds: elapsedSeconds
        )
    }
}
