// Boil Physics Engine — Exemplar Factory & Catalog Registry
// SPDX-License-Identifier: MIT

import Boil
import BoilMetal4
import Foundation

/// Metadata descriptor for each runnable Boil Swift 6 + Metal 4+ exemplar.
public struct BoilExemplarInfo: Sendable, Equatable, Identifiable {
	public let id: BoilExemplarID
	public let title: String
	public let shortLabel: String
	public let summary: String
	public let primitives: [String]

	public init(
		id: BoilExemplarID,
		title: String,
		shortLabel: String,
		summary: String,
		primitives: [String]
	) {
		self.id = id
		self.title = title
		self.shortLabel = shortLabel
		self.summary = summary
		self.primitives = primitives
	}
}

/// Central factory & catalog for all eight Boil Swift 6 + Metal 4+ exemplars.
public enum BoilExemplarRegistry {
	public static let catalog: [BoilExemplarInfo] = [
		BoilExemplarInfo(
			id: .rigidCcdJoints,
			title: "Rigid, CCD & All 12 Joints",
			shortLabel: "Rigid & Joints",
			summary: "Box pyramid, LinearCast cannonball, compound/offset-COM/mesh/hull gallery, all 12 joint kinds, breakage & contact drain.",
			primitives: ["Shapes", "Compounds", "LinearCast CCD", "12 Joints", "Motors & Limits", "Rolling/Spin Friction"]
		),
		BoilExemplarInfo(
			id: .planetaryRoverSoil,
			title: "Planetary Rover, Soil & Plume",
			shortLabel: "Rover & Soil",
			summary: "6WD Ackermann/ABS/Bekker rover, deformable heightfield craters, ruts, talus, level pad, plume scour, SDF tunnel & BCK1 v5 rewind.",
			primitives: ["HeightField", "Craters & Talus", "SDF Tunnels", "Plume Scour", "6WD Vehicle", "BCK1 v5 Checkpoint"]
		),
		BoilExemplarInfo(
			id: .oceanHydrodynamics,
			title: "Ocean Hydrodynamics & Buoyancy",
			shortLabel: "Ocean & Water",
			summary: "Metal 4 3D GPU water, exact Archimedes submerged volume, Lamb-Kirchhoff added-mass drop race, bow waves & buoyant cloth.",
			primitives: ["Metal 4 3D Water", "Archimedes Volume", "Added Mass", "Buoyant Cloth", "Shallow Waves"]
		),
		BoilExemplarInfo(
			id: .aeroRocketThermal,
			title: "Stratospheric Aero & Re-Entry",
			shortLabel: "Aero & Rocket",
			summary: "Hydrostatic atmosphere, coupled sailplane lift/drag, Magnus spin, 50:1 rocket staging, wake occlusion & Sutton-Graves ablation.",
			primitives: ["Stratified Air", "Aero Surfaces", "Magnus Effect", "Rocket Split", "Wake Occlusion", "Thermal Ablation"]
		),
		BoilExemplarInfo(
			id: .continuumSoftFemHair,
			title: "Continuum: FEM, Cloth, Hair & Moon",
			shortLabel: "FEM & Soft",
			summary: "Von Mises ductile FEM bar + convex hammer, tearing sailcloth, adiabatic gas membrane, parachute shrouds, Cosserat hair & spherical Moon.",
			primitives: ["FEM Solids", "Convex-FEM Coupling", "Tearing Cloth", "Parachute Tethers", "Cosserat Hair", "Spherical Planet"]
		),
		BoilExemplarInfo(
			id: .spaceEvaFields,
			title: "Space 10¹⁵ m, EVA, Relativity & Fields",
			shortLabel: "Space & Fields",
			summary: "Interstellar WorldPos raycast, rotating ReferenceFrame, N-body J2 gravity, Kepler rails, 0.85c relativity, EM cyclotron, eclipse & solar sail.",
			primitives: ["WorldPos 10¹⁵ m", "ReferenceFrame", "N-Body + J2", "Orbital Rails", "Relativity", "EM & Thermal"]
		),
		BoilExemplarInfo(
			id: .actorsRagdollQueries,
			title: "Characters, Ragdolls & Spatial Queries",
			shortLabel: "Actors & Queries",
			summary: "Parallel CharacterVirtual (stairs, 65° ramp, crate push, moving frame), 2×16-bone humanoid ragdolls & lock-free spatial queries.",
			primitives: ["CharacterVirtual", "16-Bone Ragdoll", "RayCast", "Capsule Cast", "Sphere Overlap", "Closest Point"]
		),
		BoilExemplarInfo(
			id: .unifiedAppleSilicon,
			title: "Unified 120 Hz Apple Silicon Budget",
			shortLabel: "Unified 120 Hz",
			summary: "120 Hz multi-domain showcase combining terrain, water, 120 rigids, vehicle, character, glider, cloth & live PowerProfile telemetry.",
			primitives: ["120 Hz Budget", "Batch Spawn", "PowerProfile", "Thermal Governor", "Multi-Domain Sync"]
		),
	]

	public static func info(for id: BoilExemplarID) -> BoilExemplarInfo {
		catalog.first(where: { $0.id == id })!
	}

	public static func make(id: BoilExemplarID, config: ExemplarConfig = ExemplarConfig()) throws -> any BoilExemplar {
		switch id {
		case .rigidCcdJoints:
			return try RigidCcdJointsExemplar(config: config)
		case .planetaryRoverSoil:
			return try PlanetaryRoverSoilExemplar(config: config)
		case .oceanHydrodynamics:
			return try OceanHydrodynamicsExemplar(config: config)
		case .aeroRocketThermal:
			return try AeroRocketThermalExemplar(config: config)
		case .continuumSoftFemHair:
			return try ContinuumSoftFemHairExemplar(config: config)
		case .spaceEvaFields:
			return try SpaceEvaFieldsExemplar(config: config)
		case .actorsRagdollQueries:
			return try ActorsRagdollQueriesExemplar(config: config)
		case .unifiedAppleSilicon:
			return try UnifiedAppleSiliconExemplar(config: config)
		}
	}
}
