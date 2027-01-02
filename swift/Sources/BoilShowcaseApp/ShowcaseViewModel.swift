// Boil Physics Engine — Showcase App Observable View Model (Swift 6 + Metal 4+)
// SPDX-License-Identifier: MIT

import Boil
import BoilExemplars
import BoilMetal4
import Foundation
import Observation
import QuartzCore

public extension PowerProfile {
	static let showcaseOrder: [PowerProfile] = [.performance, .balanced, .batterySaver, .cpuOnly]

	var showcaseLabel: String {
		switch self {
		case .performance: return "Performance"
		case .balanced: return "Balanced"
		case .batterySaver: return "Battery"
		case .cpuOnly: return "CPU"
		}
	}
}

public extension ThermalState {
	var showcaseLabel: String {
		switch self {
		case .nominal: return "Nominal"
		case .fair: return "Fair"
		case .serious: return "Serious"
		case .critical: return "Critical"
		}
	}
}

/// Main-actor owner pairing a live `BoilExemplar` with pure Metal 4+ rendering and telemetry.
@available(macOS 26.0, iOS 26.0, *)
@MainActor
@Observable
public final class ShowcaseViewModel {
	public private(set) var selectedID: BoilExemplarID
	public private(set) var powerProfile: PowerProfile
	public var isPlaying: Bool = true {
		didSet {
			if oldValue != isPlaying {
				clock.reset()
				if !isPlaying {
					lastInterpolationAlpha = 1.0
				}
			}
		}
	}
	public private(set) var exemplar: any BoilExemplar
	public let metalContext: Metal4DeviceContext
	public let renderer: Metal4SceneRenderer
	public private(set) var latestTelemetry: Telemetry?
	public private(set) var latestRenderStats: Metal4RenderStats?
	public private(set) var latestVerification: ExemplarVerificationResult?
	public private(set) var liveMetrics: [ExemplarMetric] = []
	public private(set) var hasSavedCheckpoint: Bool = false
	public var statusBanner: String?
	public private(set) var gpuDeviceInfo: GpuDeviceInfo?
	public private(set) var lastInterpolationAlpha: Float = 1.0
	public private(set) var physicsHz: Int
	public private(set) var droppedSeconds: Double = 0.0

	private var clock: FixedTimestepClock
	private let poseInterpolator = PoseInterpolator()
	private var savedCheckpoint: Data?
	private var savedCheckpointHash: UInt64 = 0
	private var lastAllows3DGpuWater: Bool
	private var lastReportedRenderError: String?

	public init(
		initialExemplar: BoilExemplarID = .rigidCcdJoints,
		powerProfile: PowerProfile = .balanced
	) throws {
		let effectiveProfile = Metal4PowerCoordinator.recommendedProfile(preferred: powerProfile)
		let config = ExemplarConfig(powerProfile: effectiveProfile, gpuRenderActive: true)
		let initial = try BoilExemplarRegistry.make(id: initialExemplar, config: config)
		let appliedProfile = Metal4PowerCoordinator.apply(
			to: initial.world,
			gpuRenderActive: true,
			preferredProfile: powerProfile
		)
		let context = try Metal4DeviceContext(world: initial.world, label: "BoilShowcase")
		let sceneRenderer = try Metal4SceneRenderer(context: context)

		self.selectedID = initialExemplar
		self.powerProfile = powerProfile
		self.metalContext = context
		self.renderer = sceneRenderer
		self.exemplar = initial
		self.clock = FixedTimestepClock(fixedDt: initial.preferredDt)
		self.physicsHz = max(Int((1.0 / initial.preferredDt).rounded()), 1)
		self.lastAllows3DGpuWater = Metal4PowerCoordinator.allows3DGpuWater(for: appliedProfile)
		try? self.poseInterpolator.captureInitial(world: initial.world, cameraOrigin: initial.camera.origin)
		self.refreshDiagnostics()
	}

	/// Switches to another exemplar scene cleanly, clearing checkpoint state and renderer caches.
	public func selectExemplar(_ id: BoilExemplarID) {
		guard id != selectedID else { return }
		loadExemplar(id: id, announcementPrefix: "Loaded")
	}

	/// Recreates the currently selected exemplar from its initial conditions.
	public func resetCurrent() {
		loadExemplar(id: selectedID, announcementPrefix: "Reset")
	}

	/// Updates the world power profile and rebuilds `oceanHydrodynamics` if 3D GPU water availability flips.
	public func applyPowerProfile(_ profile: PowerProfile) {
		powerProfile = profile
		exemplar.world.setPowerProfile(profile)
		let effective = Metal4PowerCoordinator.apply(
			to: exemplar.world,
			gpuRenderActive: true,
			preferredProfile: profile
		)
		let allows3D = Metal4PowerCoordinator.allows3DGpuWater(for: effective)
		let waterModeChanged = (selectedID == .oceanHydrodynamics) && (allows3D != lastAllows3DGpuWater)
		lastAllows3DGpuWater = allows3D

		if waterModeChanged {
			let modeText = allows3D ? "Metal 4 3D GPU water" : "shallow-water fallback"
			loadExemplar(
				id: selectedID,
				announcementPrefix: "Rebuilt for \(modeText):"
			)
			return
		}

		refreshDiagnostics()
		if effective == profile {
			statusBanner = "Power profile: \(effective.showcaseLabel)"
		} else {
			statusBanner = "Requested \(profile.showcaseLabel) • governor applied \(effective.showcaseLabel)"
		}
	}

	/// Advances physics on a fixed-timestep accumulator when playing and presents an interpolated Metal 4 frame.
	public func tickFrame(layer: CAMetalLayer?, nowSeconds: Double = CACurrentMediaTime()) {
		if isPlaying {
			let tick = clock.advance(nowSeconds: nowSeconds)
			if tick.stepsToRun > 0 {
				do {
					for i in 0..<tick.stepsToRun {
						try exemplar.step()
						if i >= tick.stepsToRun - 2 {
							try poseInterpolator.captureAfterStep(
								world: exemplar.world,
								cameraOrigin: exemplar.camera.origin
							)
						}
					}
					refreshTelemetryAndMetrics()
				} catch {
					statusBanner = "Step error: \(error)"
					isPlaying = false
				}
			}
			lastInterpolationAlpha = isPlaying ? tick.interpolationAlpha : 1.0
			droppedSeconds = clock.totalDroppedSeconds
		} else {
			lastInterpolationAlpha = 1.0
		}

		guard let layer else { return }
		guard layer.drawableSize.width >= 1.0, layer.drawableSize.height >= 1.0 else { return }

		var frame = exemplar.makeFrameDescriptor()
		frame.interpolationAlpha = isPlaying ? lastInterpolationAlpha : 1.0

		do {
			let stats = try renderer.renderToLayer(
				layer,
				world: exemplar.world,
				frame: frame,
				poseInterpolator: poseInterpolator
			)
			latestRenderStats = stats
			lastReportedRenderError = nil
		} catch {
			let msg = "Metal 4 render error: \(error)"
			if lastReportedRenderError != msg {
				lastReportedRenderError = msg
				statusBanner = msg
			}
		}
	}

	/// Advances exactly one fixed physics step (pausing continuous playback if active).
	public func stepOnce() {
		if isPlaying {
			isPlaying = false
		}
		clock.reset()
		do {
			try exemplar.step()
			try? poseInterpolator.captureAfterStep(world: exemplar.world, cameraOrigin: exemplar.camera.origin)
			poseInterpolator.snap()
			lastInterpolationAlpha = 1.0
			refreshTelemetryAndMetrics()
		} catch {
			statusBanner = "Step error: \(error)"
		}
	}

	/// Triggers the active exemplar's interactive primary action.
	public func triggerAction() {
		do {
			try exemplar.triggerPrimaryAction()
			try? poseInterpolator.captureAfterStep(world: exemplar.world, cameraOrigin: exemplar.camera.origin)
			poseInterpolator.snap()
			refreshTelemetryAndMetrics()
			statusBanner = "Action: \(exemplar.actionLabel)"
		} catch {
			statusBanner = "Action failed: \(error)"
		}
	}

	/// Exports a deterministic binary checkpoint of the active world and records size + state hash.
	public func saveCheckpoint() {
		do {
			let data = try exemplar.world.exportCheckpoint()
			let hash = exemplar.world.stateHash
			savedCheckpoint = data
			savedCheckpointHash = hash
			hasSavedCheckpoint = true
			statusBanner = String(
				format: "Saved checkpoint: %d bytes • stateHash 0x%016llx",
				data.count,
				hash
			)
		} catch {
			statusBanner = "Checkpoint save failed: \(error)"
		}
	}

	/// Restores the previously saved checkpoint and verifies the resulting state hash.
	public func restoreCheckpoint() {
		guard let data = savedCheckpoint else {
			statusBanner = "No saved checkpoint to restore."
			return
		}
		do {
			try exemplar.world.importCheckpoint(data)
			let restoredHash = exemplar.world.stateHash
			clock.reset()
			lastInterpolationAlpha = 1.0
			try? poseInterpolator.captureInitial(world: exemplar.world, cameraOrigin: exemplar.camera.origin)
			refreshTelemetryAndMetrics()
			let hashMatch = (restoredHash == savedCheckpointHash) ? "match" : "updated"
			statusBanner = String(
				format: "Restored checkpoint: %d bytes • stateHash 0x%016llx (%@)",
				data.count,
				restoredHash,
				hashMatch
			)
		} catch {
			statusBanner = "Checkpoint restore failed: \(error)"
		}
	}

	/// Executes the active exemplar's quantitative invariant checks and publishes the report.
	public func runVerification() {
		let result = exemplar.verifyInvariants()
		latestVerification = result
		refreshDiagnostics()
		let tag = result.passed ? "VERIFY PASS" : "VERIFY FAIL"
		statusBanner = "\(tag): \(result.summary)"
	}

	/// Orbits the active exemplar's floating-origin camera.
	public func orbitCamera(deltaYaw: Float, deltaPitch: Float) {
		exemplar.camera.orbit(deltaYaw: deltaYaw, deltaPitch: deltaPitch)
	}

	/// Multiplies the active exemplar's camera orbit distance by `factor`.
	public func zoomCamera(factor: Float) {
		exemplar.camera.zoom(factor: factor)
	}

	// MARK: - Private Helpers

	private func loadExemplar(id: BoilExemplarID, announcementPrefix: String) {
		let effectiveProfile = Metal4PowerCoordinator.recommendedProfile(preferred: powerProfile)
		let config = ExemplarConfig(powerProfile: effectiveProfile, gpuRenderActive: true)
		do {
			let next = try BoilExemplarRegistry.make(id: id, config: config)
			renderer.clearCaches()
			clearCheckpoint()
			selectedID = id
			exemplar = next
			latestVerification = nil
			lastReportedRenderError = nil

			let applied = Metal4PowerCoordinator.apply(
				to: next.world,
				gpuRenderActive: true,
				preferredProfile: powerProfile
			)
			clock = FixedTimestepClock(fixedDt: next.preferredDt)
			physicsHz = max(Int((1.0 / next.preferredDt).rounded()), 1)
			droppedSeconds = 0.0
			lastInterpolationAlpha = 1.0
			try? poseInterpolator.captureInitial(world: next.world, cameraOrigin: next.camera.origin)
			lastAllows3DGpuWater = Metal4PowerCoordinator.allows3DGpuWater(for: applied)
			refreshDiagnostics()
			statusBanner = "\(announcementPrefix) \(next.title)"
		} catch {
			statusBanner = "Failed to load \(id.rawValue): \(error)"
		}
	}

	private func clearCheckpoint() {
		savedCheckpoint = nil
		savedCheckpointHash = 0
		hasSavedCheckpoint = false
	}

	private func refreshTelemetryAndMetrics() {
		latestTelemetry = try? exemplar.world.telemetry()
		liveMetrics = exemplar.liveMetrics()
	}

	private func refreshDiagnostics() {
		refreshTelemetryAndMetrics()
		gpuDeviceInfo = try? exemplar.world.gpuDeviceInfo()
	}
}
