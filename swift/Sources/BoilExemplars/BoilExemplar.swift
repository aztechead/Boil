// Boil Physics Engine — Swift 6 + Metal 4+ Exemplar Protocol & Shared Helpers
// SPDX-License-Identifier: MIT

import Boil
import BoilMetal4
import Foundation
import simd

/// Identifiers for all eight Boil Swift 6 + Metal 4+ primitive exemplars.
public enum BoilExemplarID: String, CaseIterable, Sendable, Identifiable {
	case rigidCcdJoints = "rigid-ccd-joints"
	case planetaryRoverSoil = "planetary-rover-soil"
	case oceanHydrodynamics = "ocean-hydrodynamics"
	case aeroRocketThermal = "aero-rocket-thermal"
	case continuumSoftFemHair = "continuum-soft-fem-hair"
	case spaceEvaFields = "space-eva-fields"
	case actorsRagdollQueries = "actors-ragdoll-queries"
	case unifiedAppleSilicon = "unified-apple-silicon"

	public var id: String { rawValue }
}

/// Key-value telemetry / physics metric displayed in the interactive HUD and test reports.
public struct ExemplarMetric: Sendable, Equatable {
	public let name: String
	public let value: String

	public init(_ name: String, _ value: String) {
		self.name = name
		self.value = value
	}
}

/// Quantitative invariant verification result for a Boil exemplar.
public struct ExemplarVerificationResult: Sendable, Equatable {
	public let passed: Bool
	public let summary: String
	public let metrics: [ExemplarMetric]

	public init(passed: Bool, summary: String, metrics: [ExemplarMetric] = []) {
		self.passed = passed
		self.summary = summary
		self.metrics = metrics
	}
}

/// Common runtime configuration passed when constructing any exemplar.
public struct ExemplarConfig: Sendable {
	public var powerProfile: PowerProfile
	public var enableMetalGPU: Bool
	public var gpuRenderActive: Bool
	public var metallibPath: String?

	public init(
		powerProfile: PowerProfile = .balanced,
		enableMetalGPU: Bool = true,
		gpuRenderActive: Bool = true,
		metallibPath: String? = BoilMetallibLocator.locate()
	) {
		self.powerProfile = powerProfile
		self.enableMetalGPU = enableMetalGPU
		self.gpuRenderActive = gpuRenderActive
		self.metallibPath = metallibPath
	}

	/// Builds a `WorldDesc` seeded with this configuration's Apple Silicon power & Metal settings.
	public func makeWorldDesc(
		maxBodies: UInt32 = 8_192,
		maxContacts: UInt32 = 32_768,
		gravity: Vec3d = Vec3d(x: 0, y: -9.80665, z: 0)
	) -> WorldDesc {
		var desc = WorldDesc()
		desc.maxBodies = maxBodies
		desc.maxContacts = maxContacts
		desc.powerProfile = powerProfile
		desc.enableMetalGPU = enableMetalGPU
		desc.gpuRenderActive = gpuRenderActive
		desc.metallibPath = metallibPath
		desc.uniformGravity = gravity
		return desc
	}
}

/// Contract implemented by every Boil Swift 6 + Metal 4+ primitive exemplar.
public protocol BoilExemplar: AnyObject {
	var exemplarID: BoilExemplarID { get }
	var title: String { get }
	var subtitle: String { get }
	var actionLabel: String { get }
	var preferredDt: Double { get }
	var preferredSubsteps: UInt32 { get }
	var world: BoilWorld { get }
	var camera: FloatingOriginCamera { get set }
	var simTime: Double { get }
	var stepCount: UInt64 { get }

	func step() throws
	func triggerPrimaryAction() throws
	func makeFrameDescriptor() -> Metal4FrameDescriptor
	func liveMetrics() -> [ExemplarMetric]
	func verifyInvariants() -> ExemplarVerificationResult
}

public extension BoilExemplar {
	/// Steps the exemplar forward by `count` fixed steps.
	func advance(steps count: Int) throws {
		for _ in 0..<count {
			try step()
		}
	}
}

/// Packs an sRGB color into the low 24 bits of `BodyDesc.userData` recognized by `BoilMetal4`'s shader.
@inline(__always)
public func boilUserColor(_ r: UInt8, _ g: UInt8, _ b: UInt8) -> UInt64 {
	let packed = (UInt64(r) << 16) | (UInt64(g) << 8) | UInt64(b)
	return packed == 0 ? 1 : packed
}

/// Formats a floating-point number to fixed decimal places without Foundation locale overhead.
public func boilFormat(_ value: Double, decimals: Int = 2) -> String {
	String(format: "%.\(decimals)f", value)
}
