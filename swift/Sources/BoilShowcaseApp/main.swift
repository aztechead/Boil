// Boil Physics Engine — Cross-Platform Showcase App Entry Point & Headless Verifier
// SPDX-License-Identifier: MIT

import Boil
import BoilExemplars
import BoilMetal4
import Darwin
import Foundation
import SwiftUI

@available(macOS 26.0, iOS 26.0, *)
struct BoilShowcaseSwiftUIApp: App {
	private let viewModel: ShowcaseViewModel?
	private let startupError: String?

	init() {
		do {
			self.viewModel = try ShowcaseViewModel()
			self.startupError = nil
		} catch {
			self.viewModel = nil
			self.startupError = String(describing: error)
		}
	}

	var body: some Scene {
		WindowGroup("Boil Metal 4 Showcase") {
			if let viewModel {
				ShowcaseContentView(viewModel: viewModel)
			} else {
				VStack(spacing: 12) {
					Image(systemName: "exclamationmark.triangle.fill")
						.font(.largeTitle)
						.foregroundStyle(.orange)
					Text("Metal 4 Initialization Failed")
						.font(.headline)
					Text(startupError ?? "Unknown error")
						.font(.caption.monospaced())
						.foregroundStyle(.secondary)
						.multilineTextAlignment(.center)
				}
				.padding(32)
			}
		}
		#if os(macOS)
		.defaultSize(width: 1360, height: 860)
		#endif
	}
}

private struct HeadlessOptions {
	var headless: Bool = false
	var showHelp: Bool = false
	var exemplarID: BoilExemplarID?
	var steps: Int = 120
}

private struct CLIParseError: Error {
	let message: String
}

private func parseOptions(from args: [String]) throws(CLIParseError) -> HeadlessOptions {
	var opts = HeadlessOptions()
	var i = 1
	while i < args.count {
		let arg = args[i]
		switch arg {
		case "--headless":
			opts.headless = true
		case "-h", "--help":
			opts.showHelp = true
		case "--exemplar":
			i += 1
			guard i < args.count else {
				throw CLIParseError(message: "Missing value after --exemplar")
			}
			guard let id = BoilExemplarID(rawValue: args[i]) else {
				let valid = BoilExemplarID.allCases.map(\.rawValue).joined(separator: ", ")
				throw CLIParseError(message: "Unknown exemplar '\(args[i])'. Valid IDs: \(valid)")
			}
			opts.exemplarID = id
		case "--steps":
			i += 1
			guard i < args.count, let parsed = Int(args[i]), parsed > 0 else {
				throw CLIParseError(message: "--steps requires a positive integer")
			}
			opts.steps = parsed
		default:
			if opts.headless {
				throw CLIParseError(message: "Unknown argument '\(arg)'")
			}
		}
		i += 1
	}
	return opts
}

private func printUsage() {
	let valid = BoilExemplarID.allCases.map(\.rawValue).joined(separator: ", ")
	print("""
	Usage: BoilShowcaseApp [--headless [--exemplar <id>] [--steps <n>]]

	Options:
	  --headless        Run offscreen Metal 4 + physics invariant verification and exit.
	  --exemplar <id>   Run only the specified exemplar (\(valid)).
	  --steps <n>       Pre-action fixed physics steps per exemplar (default: 120).
	  -h, --help        Show this help text.
	""")
}

private func padRight(_ text: String, width: Int) -> String {
	if text.count >= width { return text }
	return text + String(repeating: " ", count: width - text.count)
}

private func padLeft(_ text: String, width: Int) -> String {
	if text.count >= width { return text }
	return String(repeating: " ", count: width - text.count) + text
}

@available(macOS 26.0, iOS 26.0, *)
private func runHeadlessVerification(options: HeadlessOptions) -> Int32 {
	let targets: [BoilExemplarID] = options.exemplarID.map { [$0] } ?? BoilExemplarID.allCases
	let context: Metal4DeviceContext
	let renderer: Metal4SceneRenderer
	do {
		context = try Metal4DeviceContext(label: "BoilShowcaseHeadless")
		renderer = try Metal4SceneRenderer(context: context)
	} catch {
		fputs("ERROR: Failed to initialize Metal 4 renderer: \(error)\n", stderr)
		return 1
	}

	let metallibStatus = BoilMetallibLocator.locate() ?? "not found"
	print("Boil Metal 4 Headless Showcase Verification")
	print("Device: \(context.device.name) | Metallib: \(metallibStatus) | Pre/Post steps: \(options.steps)/15")
	print("")

	let header = [
		padRight("EXEMPLAR", width: 24),
		padRight("PHYS", width: 6),
		padLeft("STEP ms", width: 9),
		padLeft("GPU ms", width: 9),
		padLeft("INST", width: 6),
		padLeft("NON-BG", width: 8),
		padLeft("BUCKETS", width: 8),
	].joined(separator: "  ")
	print(header)
	print(String(repeating: "-", count: header.count))

	let clock = ContinuousClock()
	var allPassed = true
	var failures: [(id: String, message: String)] = []

	for id in targets {
		renderer.clearCaches()
		do {
			let config = ExemplarConfig(powerProfile: .balanced, gpuRenderActive: true)
			let exemplar = try BoilExemplarRegistry.make(id: id, config: config)
			_ = Metal4PowerCoordinator.apply(
				to: exemplar.world,
				gpuRenderActive: true,
				preferredProfile: .balanced
			)

			var totalNs: Double = 0
			var totalSteps = 0

			for _ in 0..<options.steps {
				let start = clock.now
				try exemplar.step()
				let elapsed = start.duration(to: clock.now)
				totalNs += Double(elapsed.components.seconds) * 1.0e9
					+ Double(elapsed.components.attoseconds) * 1.0e-9
				totalSteps += 1
			}

			try exemplar.triggerPrimaryAction()

			for _ in 0..<15 {
				let start = clock.now
				try exemplar.step()
				let elapsed = start.duration(to: clock.now)
				totalNs += Double(elapsed.components.seconds) * 1.0e9
					+ Double(elapsed.components.attoseconds) * 1.0e-9
				totalSteps += 1
			}

			let avgStepMs = (totalSteps > 0) ? (totalNs / Double(totalSteps)) * 1.0e-6 : 0.0
			let verification = exemplar.verifyInvariants()
			let capture = try renderer.renderOffscreen(
				world: exemplar.world,
				frame: exemplar.makeFrameDescriptor(),
				width: 320,
				height: 180
			)

			let rowPassed = verification.passed && capture.nonBackgroundPixelCount > 0
			if !rowPassed {
				allPassed = false
				if !verification.passed {
					failures.append((id.rawValue, verification.summary))
				} else {
					failures.append((id.rawValue, "Offscreen Metal 4 capture had 0 non-background pixels."))
				}
			}

			let row = [
				padRight(id.rawValue, width: 24),
				padRight(verification.passed ? "PASS" : "FAIL", width: 6),
				padLeft(String(format: "%.3f", avgStepMs), width: 9),
				padLeft(String(format: "%.3f", capture.stats.gpuTimeMs), width: 9),
				padLeft("\(capture.stats.instanceCount)", width: 6),
				padLeft("\(capture.nonBackgroundPixelCount)", width: 8),
				padLeft("\(capture.distinctColorBuckets)", width: 8),
			].joined(separator: "  ")
			print(row)
		} catch {
			allPassed = false
			failures.append((id.rawValue, "Exception: \(error)"))
			let row = [
				padRight(id.rawValue, width: 24),
				padRight("FAIL", width: 6),
				padLeft("-", width: 9),
				padLeft("-", width: 9),
				padLeft("-", width: 6),
				padLeft("-", width: 8),
				padLeft("-", width: 8),
			].joined(separator: "  ")
			print(row)
		}
	}

	renderer.clearCaches()
	print("")
	if !failures.isEmpty {
		print("Failures:")
		for failure in failures {
			print("  - \(failure.id): \(failure.message)")
		}
	}
	print("Overall: \(allPassed ? "PASS" : "FAIL") (\(targets.count - failures.count)/\(targets.count) passed)")
	return allPassed ? 0 : 1
}

do {
	let options = try parseOptions(from: CommandLine.arguments)
	if options.showHelp {
		printUsage()
		exit(0)
	}
	guard #available(macOS 26.0, iOS 26.0, *) else {
		fputs("ERROR: BoilShowcaseApp requires macOS 26.0+ / iOS 26.0+ (pure Metal 4+).\n", stderr)
		exit(1)
	}
	if options.headless {
		exit(runHeadlessVerification(options: options))
	}
	BoilShowcaseSwiftUIApp.main()
} catch {
	fputs("ERROR: \(error.message)\n", stderr)
	printUsage()
	exit(1)
}
