// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "OmniQuantSwift",
    platforms: [
        .macOS(.v13),
        .iOS(.v16),
    ],
    products: [
        .library(name: "OmniQuantSwift", targets: ["OmniQuantSwift"]),
        .executable(name: "swift-quant-bench", targets: ["BenchCLI"]),
    ],
    targets: [
        .target(name: "OmniQuantSwift"),
        .executableTarget(
            name: "BenchCLI",
            dependencies: ["OmniQuantSwift"]
        ),
        .testTarget(
            name: "OmniQuantSwiftTests",
            dependencies: ["OmniQuantSwift"]
        ),
    ]
)
