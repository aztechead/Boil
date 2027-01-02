// swift-tools-version: 6.2
// Boil Physics Engine — Swift Package Manifest (Boil/BoilC: macOS 15+ / iOS 18+; Metal 4+ targets: @available macOS 26+ / iOS 26+)
// SPDX-License-Identifier: MIT

import PackageDescription

let package = Package(
	name: "Boil",
	platforms: [
		.macOS(.v15),
		.iOS(.v18),
	],
	products: [
		.library(name: "Boil", targets: ["Boil"]),
		.library(name: "BoilC", targets: ["BoilC"]),
		.library(name: "BoilMetal4", targets: ["BoilMetal4"]),
		.library(name: "BoilExemplars", targets: ["BoilExemplars"]),
		.executable(name: "BoilShowcaseApp", targets: ["BoilShowcaseApp"]),
	],
	targets: [
		.binaryTarget(
			name: "BoilC",
			path: "dist/Boil.xcframework"
		),
		.target(
			name: "Boil",
			dependencies: ["BoilC"],
			path: "swift/Sources/Boil",
			linkerSettings: [
				.linkedFramework("Metal"),
				.linkedFramework("Foundation"),
				.linkedLibrary("c++"),
			]
		),
		.target(
			name: "BoilMetal4",
			dependencies: ["Boil", "BoilC"],
			path: "swift/Sources/BoilMetal4",
			linkerSettings: [
				.linkedFramework("Metal"),
				.linkedFramework("QuartzCore"),
			]
		),
		.target(
			name: "BoilExemplars",
			dependencies: ["Boil", "BoilC", "BoilMetal4"],
			path: "swift/Sources/BoilExemplars"
		),
		.executableTarget(
			name: "BoilShowcaseApp",
			dependencies: ["Boil", "BoilMetal4", "BoilExemplars"],
			path: "swift/Sources/BoilShowcaseApp",
			linkerSettings: [
				.linkedFramework("Metal"),
				.linkedFramework("QuartzCore"),
				.linkedFramework("SwiftUI"),
			]
		),
		.testTarget(
			name: "BoilTests",
			dependencies: ["Boil", "BoilC", "BoilMetal4", "BoilExemplars"],
			path: "swift/Tests/BoilTests"
		),
	],
	swiftLanguageModes: [.v6]
)
