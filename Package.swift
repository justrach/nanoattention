// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "nanoattention",
    platforms: [
        .iOS("18.0"),
    ],
    products: [
        .library(name: "CohereASRKit", targets: ["CohereASRKit"]),
        .library(name: "CCohereASR", targets: ["CCohereASR"]),
    ],
    targets: [
        .binaryTarget(
            name: "CohereASR",
            url: "https://github.com/justrach/nanoattention/releases/download/v0.3.82/CohereASR.xcframework.zip",
            checksum: "a7236dc02b6136c43287542f0cc6fdf76ac3d649e64f5898ed3ba239bd287efa"
        ),
        .target(
            name: "CCohereASR",
            dependencies: ["CohereASR"],
            path: "Sources/CCohereASR",
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("Accelerate"),
                .linkedFramework("Foundation"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("ImageIO"),
            ]
        ),
        .target(
            name: "CohereASRKit",
            dependencies: ["CCohereASR"],
            path: "Sources/CohereASRKit"
        ),
        .testTarget(
            name: "CohereASRKitTests",
            dependencies: ["CohereASRKit"],
            path: "Tests/CohereASRKitTests"
        ),
    ]
)
