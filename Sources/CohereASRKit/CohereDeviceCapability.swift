import Foundation
import Metal
import os

/// Snapshot of the host device's Metal capabilities and process memory headroom.
public struct CohereDeviceCapability: Equatable, Sendable {
    public let deviceName: String
    public let recommendedWorkingSetBytes: UInt64
    public let availableMemoryBytes: UInt64
    public let supportsMetal4: Bool
    public let supportsApple10: Bool

    public init(
        deviceName: String,
        recommendedWorkingSetBytes: UInt64,
        availableMemoryBytes: UInt64,
        supportsMetal4: Bool,
        supportsApple10: Bool
    ) {
        self.deviceName = deviceName
        self.recommendedWorkingSetBytes = recommendedWorkingSetBytes
        self.availableMemoryBytes = availableMemoryBytes
        self.supportsMetal4 = supportsMetal4
        self.supportsApple10 = supportsApple10
    }

    public static var isMetalSupported: Bool {
        MTLCreateSystemDefaultDevice() != nil
    }

    public static func processAvailableMemoryBytes() -> UInt64 {
        #if os(iOS) && !targetEnvironment(simulator)
        return UInt64(os_proc_available_memory())
        #else
        return 0
        #endif
    }

    public static func current() -> CohereDeviceCapability {
        guard let device = MTLCreateSystemDefaultDevice() else {
            return CohereDeviceCapability(
                deviceName: "Unavailable",
                recommendedWorkingSetBytes: 0,
                availableMemoryBytes: 0,
                supportsMetal4: false,
                supportsApple10: false
            )
        }
        var m4 = false
        var apple10 = false
        #if os(iOS) && !targetEnvironment(simulator)
        if #available(iOS 26.0, *) {
            if let famM4 = MTLGPUFamily(rawValue: 5002) {
                m4 = device.supportsFamily(famM4)
            }
            if let famA10 = MTLGPUFamily(rawValue: 1010) {
                apple10 = device.supportsFamily(famA10)
            }
        }
        #endif
        return CohereDeviceCapability(
            deviceName: device.name,
            recommendedWorkingSetBytes: UInt64(device.recommendedMaxWorkingSetSize),
            availableMemoryBytes: processAvailableMemoryBytes(),
            supportsMetal4: m4,
            supportsApple10: apple10
        )
    }

    public var summaryLabel: String {
        if deviceName == "Unavailable" { return "Metal unavailable" }
        #if targetEnvironment(simulator)
        return "\(deviceName) · Simulator Metal 3"
        #else
        if supportsMetal4 && supportsApple10 {
            return "\(deviceName) · Metal 4 + MPP ready"
        } else if supportsMetal4 {
            return "\(deviceName) · Metal 4 ready"
        } else {
            return "\(deviceName) · Metal 3"
        }
        #endif
    }
}
