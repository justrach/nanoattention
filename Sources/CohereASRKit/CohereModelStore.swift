import CryptoKit
import Foundation

/// Single downloadable file belonging to a Cohere Transcribe 2.0 checkpoint.
public struct CohereFileSpec: Equatable, Sendable {
    public let fileName: String
    public let url: URL
    public let bytes: UInt64
    public let sha256: String

    public init(fileName: String, url: URL, bytes: UInt64, sha256: String) {
        self.fileName = fileName
        self.url = url
        self.bytes = bytes
        self.sha256 = sha256
    }
}

/// Checkpoint descriptor for on-device Cohere Transcribe 2.0 downloads and verification.
public struct CohereModelSpec: Equatable, Sendable {
    public let id: String
    public let title: String
    public let engineTag: String
    public let weights: CohereFileSpec
    public let config: CohereFileSpec
    public let additionalFiles: [CohereFileSpec]

    public var files: [CohereFileSpec] {
        [weights, config] + additionalFiles
    }

    public var totalBytes: UInt64 {
        files.reduce(0) { $0 + $1.bytes }
    }

    public init(
        id: String,
        title: String,
        engineTag: String,
        weights: CohereFileSpec,
        config: CohereFileSpec,
        additionalFiles: [CohereFileSpec] = []
    ) {
        self.id = id
        self.title = title
        self.engineTag = engineTag
        self.weights = weights
        self.config = config
        self.additionalFiles = additionalFiles
    }

    /// Pre-converted Q8_0 (`group_size=64`) Cohere Transcribe 2.0 Nano (Apache-2.0, ~451 MiB).
    public static let nano = CohereModelSpec(
        id: "cohere-transcribe-2.0-nano",
        title: "Cohere Transcribe 2.0 Nano (14 languages)",
        engineTag: "nanoattention-cohere-1",
        weights: CohereFileSpec(
            fileName: "model.safetensors",
            url: URL(string: "https://codegraff.com/cohere-transcribe/files/weights/model.safetensors")!,
            bytes: 472_493_568,
            sha256: "32f9d8a6f586f5972cc31357ef2125c3f9e48d97b935bd5c834154883da48c62"
        ),
        config: CohereFileSpec(
            fileName: "config.json",
            url: URL(string: "https://codegraff.com/cohere-transcribe/files/weights/config.json")!,
            bytes: 154_797,
            sha256: "f81b6980ce488b6c4be9ffa61f0bb815e4a4bf57cc218a83d9a5b4a822bcda45"
        ),
        additionalFiles: [
            CohereFileSpec(
                fileName: "LICENSE",
                url: URL(string: "https://codegraff.com/cohere-transcribe/files/weights/LICENSE")!,
                bytes: 11_358,
                sha256: "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
            ),
            CohereFileSpec(
                fileName: "NOTICE",
                url: URL(string: "https://codegraff.com/cohere-transcribe/files/weights/NOTICE")!,
                bytes: 698,
                sha256: "cea9330f0bb9d8b550c26f4824740c8a18f7064d3cd7ffb558781ad4cdeff269"
            ),
        ]
    )

    /// Pre-converted Q8_0 (`group_size=32`) Cohere Transcribe 2.0 2B (Apache-2.0, ~2.23 GiB).
    public static let twoB = CohereModelSpec(
        id: "cohere-transcribe-2.0",
        title: "Cohere Transcribe 2.0 (2B, 14 languages)",
        engineTag: "nanoattention-cohere-2",
        weights: CohereFileSpec(
            fileName: "model.safetensors",
            url: URL(string: "https://codegraff.com/cohere-transcribe/files/weights-2b/model.safetensors")!,
            bytes: 2_398_041_920,
            sha256: "a63681352815930f00908af476b94e99c1813e0f9067be6f131626bc30c364f9"
        ),
        config: CohereFileSpec(
            fileName: "config.json",
            url: URL(string: "https://codegraff.com/cohere-transcribe/files/weights-2b/config.json")!,
            bytes: 154_794,
            sha256: "c8f2a71ecacd588349db0a4fa97bb012e2a63b09d3943cff812ecbe26b8eb8ca"
        ),
        additionalFiles: [
            CohereFileSpec(
                fileName: "LICENSE",
                url: URL(string: "https://codegraff.com/cohere-transcribe/files/weights-2b/LICENSE")!,
                bytes: 11_358,
                sha256: "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
            ),
            CohereFileSpec(
                fileName: "NOTICE",
                url: URL(string: "https://codegraff.com/cohere-transcribe/files/weights-2b/NOTICE")!,
                bytes: 692,
                sha256: "32686ea3adf7d81bc05fdc4c92e6f6aa8bd7e2ec711faf74de2775ea08149e84"
            ),
        ]
    )

    public static func builtIn(id: String) -> CohereModelSpec? {
        switch id {
        case nano.id: return nano
        case twoB.id: return twoB
        default: return nil
        }
    }
}

public enum CohereModelPhase: String, Equatable, Sendable {
    case idle
    case downloading
    case paused
    case installed
}

public struct CohereModelStatus: Equatable, Sendable {
    public let modelId: String
    public let title: String
    public let installed: Bool
    public let phase: CohereModelPhase
    public let downloadedBytes: UInt64
    public let totalBytes: UInt64
    public let failure: String?

    public var fractionCompleted: Double {
        guard totalBytes > 0 else { return installed ? 1 : 0 }
        return min(1.0, Double(downloadedBytes) / Double(totalBytes))
    }

    public init(
        modelId: String,
        title: String,
        installed: Bool,
        phase: CohereModelPhase,
        downloadedBytes: UInt64,
        totalBytes: UInt64,
        failure: String?
    ) {
        self.modelId = modelId
        self.title = title
        self.installed = installed
        self.phase = phase
        self.downloadedBytes = downloadedBytes
        self.totalBytes = totalBytes
        self.failure = failure
    }
}

public enum CohereModelStoreError: LocalizedError, Equatable, Sendable {
    case unsupportedModel(String)
    case httpStatus(Int, String)
    case sizeMismatch(fileName: String, expected: UInt64, actual: UInt64)
    case sha256Mismatch(fileName: String)
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .unsupportedModel(let id):
            return "Unknown on-device model: \(id)"
        case .httpStatus(let code, let fileName):
            return "Download failed for \(fileName) (HTTP \(code))."
        case .sizeMismatch(let fileName, let expected, let actual):
            return "\(fileName) size mismatch (expected \(expected) bytes, got \(actual))."
        case .sha256Mismatch(let fileName):
            return "Checksum verification failed for \(fileName)."
        case .cancelled:
            return "Download cancelled."
        }
    }
}

/// Resumable, SHA-256 verified checkpoint manager for Cohere Transcribe 2.0 on iOS.
@MainActor
public final class CohereModelStore {
    public static let shared = CohereModelStore()

    public let baseDirectory: URL
    private let fileManager: FileManager
    private let sessionConfiguration: URLSessionConfiguration

    private var activeModelId: String?
    private var downloadTask: Task<Void, Never>?
    private var pausedModels: Set<String> = []
    private var failures: [String: String] = [:]

    public init(
        baseDirectory: URL? = nil,
        fileManager: FileManager = .default,
        sessionConfiguration: URLSessionConfiguration = .default
    ) {
        self.baseDirectory = baseDirectory ?? Self.defaultBaseDirectory()
        self.fileManager = fileManager
        self.sessionConfiguration = sessionConfiguration
    }

    public nonisolated static func defaultBaseDirectory() -> URL {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return appSupport
            .appendingPathComponent("CohereASRKit", isDirectory: true)
            .appendingPathComponent("models", isDirectory: true)
    }

    public func modelDirectory(for modelId: String) -> URL {
        baseDirectory.appendingPathComponent(modelId, isDirectory: true)
    }

    public func stagingDirectory(for modelId: String) -> URL {
        baseDirectory.appendingPathComponent("\(modelId).staging", isDirectory: true)
    }

    public func installedCheckpointDirectory(for spec: CohereModelSpec) -> URL? {
        isInstalled(spec) ? modelDirectory(for: spec.id) : nil
    }

    public func isInstalled(_ spec: CohereModelSpec) -> Bool {
        let dir = modelDirectory(for: spec.id)
        for file in spec.files {
            let path = dir.appendingPathComponent(file.fileName).path
            guard let attrs = try? fileManager.attributesOfItem(atPath: path),
                  let size = (attrs[.size] as? NSNumber)?.uint64Value,
                  size == file.bytes else {
                return false
            }
        }
        let markerURL = dir.appendingPathComponent("verified")
        guard let marker = try? String(contentsOf: markerURL, encoding: .utf8) else {
            return false
        }
        return Self.verifyMarkerText(
            marker,
            weightsBytes: spec.weights.bytes,
            configBytes: spec.config.bytes,
            spec: spec
        )
    }

    public static func verifyMarkerText(
        _ text: String,
        weightsBytes: UInt64?,
        configBytes: UInt64?,
        spec: CohereModelSpec
    ) -> Bool {
        guard let weightsBytes, let configBytes else { return false }
        var sha: String?
        var weights: UInt64?
        var config: UInt64?
        var engine: String?
        for rawLine in text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: CharacterSet.whitespaces.union(.init(charactersIn: "\r")))
            if line.isEmpty { continue }
            guard let spaceIdx = line.firstIndex(of: " ") else { return false }
            let key = String(line[..<spaceIdx])
            let val = line[line.index(after: spaceIdx)...].trimmingCharacters(in: .whitespaces)
            switch key {
            case "sha256": sha = val
            case "weights":
                guard let parsed = UInt64(val) else { return false }
                weights = parsed
            case "config":
                guard let parsed = UInt64(val) else { return false }
                config = parsed
            case "engine": engine = val
            default: return false
            }
        }
        return sha == spec.weights.sha256
            && weights == spec.weights.bytes
            && weights == weightsBytes
            && config == spec.config.bytes
            && config == configBytes
            && engine == spec.engineTag
    }

    public func status(for spec: CohereModelSpec) -> CohereModelStatus {
        let installed = isInstalled(spec)
        let part = installed ? spec.totalBytes : stagedBytes(for: spec)
        let phase: CohereModelPhase
        if installed {
            phase = .installed
        } else if activeModelId == spec.id && downloadTask != nil {
            phase = .downloading
        } else if pausedModels.contains(spec.id) || part > 0 {
            phase = .paused
        } else {
            phase = .idle
        }
        return CohereModelStatus(
            modelId: spec.id,
            title: spec.title,
            installed: installed,
            phase: phase,
            downloadedBytes: part,
            totalBytes: spec.totalBytes,
            failure: failures[spec.id]
        )
    }

    /// One-liner helper for apps: ensures `spec` is downloaded, SHA-256 verified, and returns its directory.
    public func ensureInstalled(
        _ spec: CohereModelSpec,
        pollIntervalNanoseconds: UInt64 = 250_000_000,
        onProgress: (@MainActor (CohereModelStatus) -> Void)? = nil
    ) async throws -> URL {
        if let dir = installedCheckpointDirectory(for: spec) {
            onProgress?(status(for: spec))
            return dir
        }
        var current = try await startDownload(spec)
        onProgress?(current)
        while !current.installed {
            if let failure = current.failure {
                throw NSError(
                    domain: "CohereModelStore",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey: failure]
                )
            }
            if current.phase == .paused {
                throw CohereModelStoreError.cancelled
            }
            try await Task.sleep(nanoseconds: pollIntervalNanoseconds)
            current = status(for: spec)
            onProgress?(current)
        }
        return modelDirectory(for: spec.id)
    }

    @discardableResult
    public func startDownload(_ spec: CohereModelSpec) async throws -> CohereModelStatus {
        if isInstalled(spec) {
            return status(for: spec)
        }
        if activeModelId == spec.id, downloadTask != nil {
            return status(for: spec)
        }
        downloadTask?.cancel()
        downloadTask = nil
        pausedModels.remove(spec.id)
        failures.removeValue(forKey: spec.id)
        activeModelId = spec.id

        try ensureDirectoryExcludedFromBackup(baseDirectory)
        let stagingDir = stagingDirectory(for: spec.id)
        try ensureDirectoryExcludedFromBackup(stagingDir)

        let config = sessionConfiguration
        let task = Task { [weak self] in
            guard let self else { return }
            do {
                try await Self.downloadAndInstall(
                    spec: spec,
                    stagingDir: stagingDir,
                    modelDir: self.modelDirectory(for: spec.id),
                    sessionConfig: config
                )
                self.failures.removeValue(forKey: spec.id)
                self.pausedModels.remove(spec.id)
            } catch is CancellationError {
                self.pausedModels.insert(spec.id)
            } catch let err as CohereModelStoreError {
                if case .cancelled = err {
                    self.pausedModels.insert(spec.id)
                } else {
                    self.failures[spec.id] = err.localizedDescription
                    self.pausedModels.insert(spec.id)
                }
            } catch {
                self.failures[spec.id] = error.localizedDescription
                self.pausedModels.insert(spec.id)
            }
            if self.activeModelId == spec.id {
                self.activeModelId = nil
                self.downloadTask = nil
            }
        }
        downloadTask = task
        return status(for: spec)
    }

    @discardableResult
    public func cancelDownload(modelId: String) async -> CohereModelStatus? {
        if activeModelId == modelId {
            downloadTask?.cancel()
            await downloadTask?.value
            downloadTask = nil
            activeModelId = nil
        }
        pausedModels.insert(modelId)
        guard let spec = CohereModelSpec.builtIn(id: modelId) else { return nil }
        return status(for: spec)
    }

    @discardableResult
    public func removeModel(modelId: String) async -> CohereModelStatus? {
        if activeModelId == modelId {
            downloadTask?.cancel()
            await downloadTask?.value
            downloadTask = nil
            activeModelId = nil
        }
        pausedModels.remove(modelId)
        failures.removeValue(forKey: modelId)
        try? fileManager.removeItem(at: modelDirectory(for: modelId))
        try? fileManager.removeItem(at: stagingDirectory(for: modelId))
        guard let spec = CohereModelSpec.builtIn(id: modelId) else { return nil }
        return status(for: spec)
    }

    public func stagedBytes(for spec: CohereModelSpec) -> UInt64 {
        let dir = stagingDirectory(for: spec.id)
        var total: UInt64 = 0
        for file in spec.files {
            let finalPath = dir.appendingPathComponent(file.fileName).path
            let partPath = dir.appendingPathComponent("\(file.fileName).part").path
            if let attrs = try? fileManager.attributesOfItem(atPath: finalPath),
               let size = (attrs[.size] as? NSNumber)?.uint64Value {
                total += min(size, file.bytes)
            } else if let attrs = try? fileManager.attributesOfItem(atPath: partPath),
                      let size = (attrs[.size] as? NSNumber)?.uint64Value {
                total += min(size, file.bytes)
            }
        }
        return total
    }

    private func ensureDirectoryExcludedFromBackup(_ url: URL) throws {
        try fileManager.createDirectory(at: url, withIntermediateDirectories: true)
        var mutableURL = url
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? mutableURL.setResourceValues(values)
    }

    private static func downloadAndInstall(
        spec: CohereModelSpec,
        stagingDir: URL,
        modelDir: URL,
        sessionConfig: URLSessionConfiguration
    ) async throws {
        let fm = FileManager.default
        for file in spec.files {
            try Task.checkCancellation()
            let finalURL = stagingDir.appendingPathComponent(file.fileName)
            let partURL = stagingDir.appendingPathComponent("\(file.fileName).part")

            if let attrs = try? fm.attributesOfItem(atPath: finalURL.path),
               let size = (attrs[.size] as? NSNumber)?.uint64Value,
               size == file.bytes,
               try verifyFileSHA256(at: finalURL, expected: file.sha256) {
                continue
            } else if fm.fileExists(atPath: finalURL.path) {
                try? fm.removeItem(at: finalURL)
            }

            try await StreamingFileDownloader.download(
                from: file.url,
                toPart: partURL,
                expectedBytes: file.bytes,
                fileName: file.fileName,
                configuration: sessionConfig
            )

            guard let attrs = try? fm.attributesOfItem(atPath: partURL.path),
                  let actualSize = (attrs[.size] as? NSNumber)?.uint64Value else {
                throw CohereModelStoreError.sizeMismatch(fileName: file.fileName, expected: file.bytes, actual: 0)
            }
            guard actualSize == file.bytes else {
                try? fm.removeItem(at: partURL)
                throw CohereModelStoreError.sizeMismatch(fileName: file.fileName, expected: file.bytes, actual: actualSize)
            }
            guard try verifyFileSHA256(at: partURL, expected: file.sha256) else {
                try? fm.removeItem(at: partURL)
                throw CohereModelStoreError.sha256Mismatch(fileName: file.fileName)
            }
            if fm.fileExists(atPath: finalURL.path) {
                try? fm.removeItem(at: finalURL)
            }
            try fm.moveItem(at: partURL, to: finalURL)
        }

        let marker = "sha256 \(spec.weights.sha256)\nweights \(spec.weights.bytes)\nconfig \(spec.config.bytes)\nengine \(spec.engineTag)\n"
        try marker.write(to: stagingDir.appendingPathComponent("verified"), atomically: true, encoding: .utf8)

        if fm.fileExists(atPath: modelDir.path) {
            try fm.removeItem(at: modelDir)
        }
        try fm.moveItem(at: stagingDir, to: modelDir)
        var mutableModelDir = modelDir
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? mutableModelDir.setResourceValues(values)
    }

    public static func verifyFileSHA256(at url: URL, expected: String) throws -> Bool {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while true {
            try Task.checkCancellation()
            let chunk: Data? = try autoreleasepool {
                try handle.read(upToCount: 1_048_576)
            }
            guard let chunk, !chunk.isEmpty else { break }
            hasher.update(data: chunk)
        }
        let hex = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        return hex.lowercased() == expected.lowercased()
    }
}

private final class StreamingFileDownloader: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let partURL: URL
    private let expectedBytes: UInt64
    private let fileName: String
    private var resumeOffset: UInt64
    private var fileHandle: FileHandle?
    private var continuation: CheckedContinuation<Void, Error>?
    private let lock = NSLock()
    private var resumed = false
    private weak var dataTask: URLSessionDataTask?
    private weak var urlSession: URLSession?

    private init(partURL: URL, expectedBytes: UInt64, fileName: String, resumeOffset: UInt64) {
        self.partURL = partURL
        self.expectedBytes = expectedBytes
        self.fileName = fileName
        self.resumeOffset = resumeOffset
    }

    static func download(
        from remoteURL: URL,
        toPart partURL: URL,
        expectedBytes: UInt64,
        fileName: String,
        configuration: URLSessionConfiguration
    ) async throws {
        let fm = FileManager.default
        var offset: UInt64 = 0
        if let attrs = try? fm.attributesOfItem(atPath: partURL.path),
           let size = (attrs[.size] as? NSNumber)?.uint64Value {
            if size == expectedBytes {
                return
            } else if size < expectedBytes {
                offset = size
            } else {
                try? fm.removeItem(at: partURL)
            }
        }
        if !fm.fileExists(atPath: partURL.path) {
            fm.createFile(atPath: partURL.path, contents: nil)
            offset = 0
        }

        let delegate = StreamingFileDownloader(
            partURL: partURL,
            expectedBytes: expectedBytes,
            fileName: fileName,
            resumeOffset: offset
        )
        let session = URLSession(configuration: configuration, delegate: delegate, delegateQueue: nil)
        delegate.urlSession = session
        defer { session.finishTasksAndInvalidate() }

        var request = URLRequest(url: remoteURL)
        request.httpMethod = "GET"
        if offset > 0 {
            request.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range")
        }

        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
                delegate.lock.lock()
                delegate.continuation = cont
                let task = session.dataTask(with: request)
                delegate.dataTask = task
                delegate.lock.unlock()
                task.resume()
            }
        } onCancel: {
            delegate.cancel()
        }
    }

    private func cancel() {
        lock.lock()
        let task = dataTask
        lock.unlock()
        task?.cancel()
    }

    private func finish(_ result: Result<Void, Error>) {
        lock.lock()
        guard !resumed else {
            lock.unlock()
            return
        }
        resumed = true
        let cont = continuation
        continuation = nil
        let fh = fileHandle
        fileHandle = nil
        lock.unlock()
        try? fh?.close()
        cont?.resume(with: result)
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let http = response as? HTTPURLResponse else {
            completionHandler(.cancel)
            finish(.failure(CohereModelStoreError.httpStatus(0, fileName)))
            return
        }
        guard http.statusCode == 200 || http.statusCode == 206 else {
            completionHandler(.cancel)
            finish(.failure(CohereModelStoreError.httpStatus(http.statusCode, fileName)))
            return
        }
        do {
            let handle = try FileHandle(forWritingTo: partURL)
            if http.statusCode == 206 && resumeOffset > 0 {
                try handle.seekToEnd()
            } else {
                try handle.truncate(atOffset: 0)
            }
            lock.lock()
            self.fileHandle = handle
            lock.unlock()
            completionHandler(.allow)
        } catch {
            completionHandler(.cancel)
            finish(.failure(error))
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        lock.lock()
        let handle = fileHandle
        lock.unlock()
        guard let handle else { return }
        do {
            try handle.write(contentsOf: data)
        } catch {
            dataTask.cancel()
            finish(.failure(error))
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let error {
            let ns = error as NSError
            if ns.domain == NSURLErrorDomain && ns.code == NSURLErrorCancelled {
                finish(.failure(CancellationError()))
            } else {
                finish(.failure(error))
            }
        } else {
            finish(.success(()))
        }
    }
}
