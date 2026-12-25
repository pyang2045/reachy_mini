// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "ReachyPet",
    platforms: [.macOS(.v14)],
    targets: [
        .target(name: "PetControl"),
        .executableTarget(name: "ReachyPet", dependencies: ["PetControl"]),
        .testTarget(name: "PetControlTests", dependencies: ["PetControl"]),
    ]
)
