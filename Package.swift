// swift-tools-version: 6.0
// Boil Physics Engine — Swift Package Manifest (Apple Silicon macOS / iOS)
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
			]
		),
	]
)
