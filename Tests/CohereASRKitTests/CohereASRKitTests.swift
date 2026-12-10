import XCTest
@testable import CohereASRKit

final class CohereASRKitTests: XCTestCase {
    func testLibraryVersionMatchesV0382() {
        XCTAssertEqual(CohereTranscriber.libraryVersion, "0.3.82")
    }

    func testDeviceCapabilityReportsMetalDevice() {
        let cap = CohereDeviceCapability.current()
        XCTAssertFalse(cap.deviceName.isEmpty)
        XCTAssertFalse(cap.summaryLabel.isEmpty)
    }

    func testPcm16ToFloat32Conversion() {
        // 0, 32767, -32768 in little-endian Int16, plus 1 trailing odd byte ignored
        let bytes: [UInt8] = [0x00, 0x00, 0xFF, 0x7F, 0x00, 0x80, 0x42]
        let floats = CohereTranscriber.pcm16ToFloat32(Data(bytes))
        XCTAssertEqual(floats.count, 3)
        XCTAssertEqual(floats[0], 0.0, accuracy: 1e-6)
        XCTAssertEqual(floats[1], 32767.0 / 32768.0, accuracy: 1e-6)
        XCTAssertEqual(floats[2], -1.0, accuracy: 1e-6)
    }

    func testTranscriberRejectsEmptyAudioAndMissingCheckpoint() async {
        let missingDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("missing-cohere-ckpt-\(UUID().uuidString)", isDirectory: true)
        let transcriber = CohereTranscriber(checkpointDirectory: missingDir)

        do {
            _ = try await transcriber.transcribe(samples: [])
            XCTFail("Expected CohereASRError.emptyAudio")
        } catch let error as CohereASRError {
            XCTAssertEqual(error, .emptyAudio)
        } catch {
            XCTFail("Unexpected error: \(error)")
        }

        do {
            _ = try await transcriber.transcribe(samples: [Float](repeating: 0, count: 320))
            XCTFail("Expected CohereASRError.openFailed")
        } catch let error as CohereASRError {
            guard case .openFailed(let detail) = error else {
                return XCTFail("Expected openFailed, got \(error)")
            }
            XCTAssertFalse(detail.isEmpty)
        } catch {
            XCTFail("Unexpected error: \(error)")
        }

        await transcriber.unload()
    }

    @MainActor
    func testModelStoreCatalogMarkerAndStagingTransitions() throws {
        let nano = try XCTUnwrap(CohereModelSpec.builtIn(id: "cohere-transcribe-2.0-nano"))
        XCTAssertEqual(nano.weights.bytes, 472_493_568)
        XCTAssertEqual(nano.config.bytes, 154_797)

        let twoB = try XCTUnwrap(CohereModelSpec.builtIn(id: "cohere-transcribe-2.0"))
        XCTAssertEqual(twoB.weights.bytes, 2_398_041_920)
        XCTAssertEqual(twoB.config.bytes, 154_794)

        let marker = "sha256 \(nano.weights.sha256)\nweights \(nano.weights.bytes)\nconfig \(nano.config.bytes)\nengine \(nano.engineTag)\n"
        XCTAssertTrue(CohereModelStore.verifyMarkerText(marker, weightsBytes: nano.weights.bytes, configBytes: nano.config.bytes, spec: nano))
        XCTAssertFalse(CohereModelStore.verifyMarkerText(marker + "extra 1\n", weightsBytes: nano.weights.bytes, configBytes: nano.config.bytes, spec: nano))
        XCTAssertFalse(CohereModelStore.verifyMarkerText(marker, weightsBytes: nano.weights.bytes + 1, configBytes: nano.config.bytes, spec: nano))

        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("coherekit-store-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: root) }

        let store = CohereModelStore(baseDirectory: root)
        let idle = store.status(for: nano)
        XCTAssertFalse(idle.installed)
        XCTAssertEqual(idle.phase, .idle)
        XCTAssertEqual(idle.downloadedBytes, 0)
        XCTAssertEqual(idle.totalBytes, nano.totalBytes)

        let stagingDir = store.stagingDirectory(for: nano.id)
        try fm.createDirectory(at: stagingDir, withIntermediateDirectories: true)
        try Data(repeating: 0xAA, count: 4096).write(to: stagingDir.appendingPathComponent("model.safetensors.part"))

        let paused = store.status(for: nano)
        XCTAssertFalse(paused.installed)
        XCTAssertEqual(paused.phase, .paused)
        XCTAssertEqual(paused.downloadedBytes, 4096)
    }
}
