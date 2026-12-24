// swift-tools-version: 6.2
// Parakeet TDT v3 on the Apple Neural Engine, as a small stdin/stdout process for the Python brain.
import PackageDescription

let package = Package(
    name: "parakeet-helper",
    platforms: [.macOS(.v14)],
    dependencies: [
        // traits: [] leaves out text-to-speech, diarization and the text normalizer.
        .package(url: "https://github.com/FluidInference/FluidAudio.git", exact: "0.18.7", traits: [])
    ],
    targets: [
        .executableTarget(
            name: "parakeet-helper",
            dependencies: [.product(name: "FluidAudio", package: "FluidAudio")],
            swiftSettings: [.swiftLanguageMode(.v5)]
        )
    ]
)
