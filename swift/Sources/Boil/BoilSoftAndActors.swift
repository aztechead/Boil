// Boil Physics Engine — Swift 6 Soft Bodies, FEM Solids, Hair, Characters, Vehicles & Ragdolls
// SPDX-License-Identifier: MIT

import BoilC

/// Ground contact classification mirroring `boil::CharacterGroundState`.
public enum CharacterGroundState: UInt8, Sendable {
	case onGround = 0
	case onSteepGround = 1
	case notSupported = 2
	case inAir = 3
}

/// Character controller creation descriptor mirroring `BoilCharacterDesc`.
public struct CharacterDesc: Sendable {
	public var position: WorldPos
	public var halfHeight: Float
	public var radius: Float
	public var mass: Float
	public var maxSlopeRad: Float
	public var maxStepHeight: Float
	public var pushStrength: Float
	public var collisionMask: UInt64
	public var up: Vec3f
	public var applyGravity: Bool

	public init(
		position: WorldPos = .origin,
		halfHeight: Float = 0.6,
		radius: Float = 0.35,
		mass: Float = 75.0,
		maxSlopeRad: Float = 0.8726646,
		maxStepHeight: Float = 0.35,
		pushStrength: Float = 100.0,
		collisionMask: UInt64 = .max,
		up: Vec3f = Vec3f(x: 0, y: 1, z: 0),
		applyGravity: Bool = true
	) {
		self.position = position
		self.halfHeight = halfHeight
		self.radius = radius
		self.mass = mass
		self.maxSlopeRad = maxSlopeRad
		self.maxStepHeight = maxStepHeight
		self.pushStrength = pushStrength
		self.collisionMask = collisionMask
		self.up = up
		self.applyGravity = applyGravity
	}

	func toRaw() -> BoilCharacterDesc {
		var c = boil_character_desc_default()
		c.position = position.raw
		c.half_height = halfHeight
		c.radius = radius
		c.mass = mass
		c.max_slope_rad = maxSlopeRad
		c.max_step_height = maxStepHeight
		c.push_strength = pushStrength
		c.collision_mask = collisionMask
		c.up = up.raw
		c.apply_gravity = applyGravity
		return c
	}
}

/// Character simulation state mirroring `BoilCharacterState`.
public struct CharacterState: Sendable {
	public let position: WorldPos
	public let velocity: Vec3d
	public let groundNormal: Vec3f
	public let groundState: CharacterGroundState
	public let supportBody: Handle
	public let walkedStairs: Bool

	init(_ c: BoilCharacterState) {
		self.position = WorldPos(c.position)
		self.velocity = Vec3d(c.velocity)
		self.groundNormal = Vec3f(c.ground_normal)
		self.groundState = CharacterGroundState(rawValue: c.ground_state) ?? .inAir
		self.supportBody = Handle(c.support_body)
		self.walkedStairs = c.walked_stairs
	}
}

/// Extended character state with EVA, seating, and contact reaction mirroring `BoilCharacterStateEx`.
public struct CharacterStateEx: Sendable {
	public let position: WorldPos
	public let velocity: Vec3d
	public let groundNormal: Vec3f
	public let groundState: CharacterGroundState
	public let supportBody: Handle
	public let walkedStairs: Bool
	public let groundPoint: WorldPos
	public let groundVelocity: Vec3d
	public let groundMaterial: UInt32
	public let hardestImpactSpeed: Float
	public let reactionImpulse: Vec3f
	public let zeroG: Bool
	public let seated: Bool

	init(_ c: BoilCharacterStateEx) {
		self.position = WorldPos(c.position)
		self.velocity = Vec3d(c.velocity)
		self.groundNormal = Vec3f(c.ground_normal)
		self.groundState = CharacterGroundState(rawValue: c.ground_state) ?? .inAir
		self.supportBody = Handle(c.support_body)
		self.walkedStairs = c.walked_stairs
		self.groundPoint = WorldPos(c.ground_point)
		self.groundVelocity = Vec3d(c.ground_velocity)
		self.groundMaterial = c.ground_material
		self.hardestImpactSpeed = c.hardest_impact_speed
		self.reactionImpulse = Vec3f(c.reaction_impulse)
		self.zeroG = c.zero_g
		self.seated = c.seated
	}
}

/// Authored character reference-frame attachment mirroring `BoilCharacterFrameDesc`.
public struct CharacterFrameDesc: Sendable, Equatable {
	public var refBody: Handle
	public var localPos: Vec3f
	public var localRot: Quatf
	public var localVel: Vec3f
	public var attached: Bool
	public var seated: Bool
	public var zeroG: Bool

	public init(
		refBody: Handle = .invalid,
		localPos: Vec3f = .zero,
		localRot: Quatf = .identity,
		localVel: Vec3f = .zero,
		attached: Bool = true,
		seated: Bool = false,
		zeroG: Bool = false
	) {
		self.refBody = refBody
		self.localPos = localPos
		self.localRot = localRot
		self.localVel = localVel
		self.attached = attached
		self.seated = seated
		self.zeroG = zeroG
	}

	init(_ c: BoilCharacterFrameDesc) {
		self.refBody = Handle(c.ref_body)
		self.localPos = Vec3f(c.local_pos)
		self.localRot = Quatf(c.local_rot)
		self.localVel = Vec3f(c.local_vel)
		self.attached = c.attached
		self.seated = c.seated
		self.zeroG = c.zero_g
	}

	var raw: BoilCharacterFrameDesc {
		BoilCharacterFrameDesc(
			ref_body: refBody.raw,
			local_pos: localPos.raw,
			local_rot: localRot.raw,
			local_vel: localVel.raw,
			attached: attached,
			seated: seated,
			zero_g: zeroG
		)
	}
}

/// Vehicle locomotion archetype mirroring `boil::VehicleKind`.
public enum VehicleKind: UInt8, Sendable {
	case wheeled = 0
	case tracked = 1
	case motorcycle = 2
}

/// Suspension and tire descriptor mirroring `BoilWheelDesc`.
public struct WheelDesc: Sendable {
	public var localAttach: Vec3f
	public var suspensionDir: Vec3f
	public var minLen: Float
	public var maxLen: Float
	public var springK: Float
	public var damperC: Float
	public var bumpStopK: Float
	public var wheelRadius: Float
	public var wheelInertia: Float
	public var maxSteerRad: Float
	public var maxBrakeTorque: Float
	public var gripLong: Float
	public var gripLat: Float
	public var isDriven: Bool
	public var isSteerable: Bool

	public init(
		localAttach: Vec3f = .zero,
		suspensionDir: Vec3f = Vec3f(x: 0, y: -1, z: 0),
		minLen: Float = 0.15,
		maxLen: Float = 0.55,
		springK: Float = 35_000.0,
		damperC: Float = 4_500.0,
		bumpStopK: Float = 120_000.0,
		wheelRadius: Float = 0.35,
		wheelInertia: Float = 1.2,
		maxSteerRad: Float = 0.55,
		maxBrakeTorque: Float = 2_500.0,
		gripLong: Float = 1.2,
		gripLat: Float = 1.2,
		isDriven: Bool = true,
		isSteerable: Bool = false
	) {
		self.localAttach = localAttach
		self.suspensionDir = suspensionDir
		self.minLen = minLen
		self.maxLen = maxLen
		self.springK = springK
		self.damperC = damperC
		self.bumpStopK = bumpStopK
		self.wheelRadius = wheelRadius
		self.wheelInertia = wheelInertia
		self.maxSteerRad = maxSteerRad
		self.maxBrakeTorque = maxBrakeTorque
		self.gripLong = gripLong
		self.gripLat = gripLat
		self.isDriven = isDriven
		self.isSteerable = isSteerable
	}

	func toRaw() -> BoilWheelDesc {
		var c = boil_wheel_desc_default()
		c.local_attach = localAttach.raw
		c.suspension_dir = suspensionDir.raw
		c.min_len = minLen
		c.max_len = maxLen
		c.spring_k = springK
		c.damper_c = damperC
		c.bump_stop_k = bumpStopK
		c.wheel_radius = wheelRadius
		c.wheel_inertia = wheelInertia
		c.max_steer_rad = maxSteerRad
		c.max_brake_torque = maxBrakeTorque
		c.grip_long = gripLong
		c.grip_lat = gripLat
		c.is_driven = isDriven
		c.is_steerable = isSteerable
		return c
	}
}

/// Per-wheel telemetry mirroring `BoilWheelState`.
public struct WheelState: Sendable {
	public let grounded: Bool
	public let suspensionLen: Float
	public let steerAngleRad: Float
	public let spinAngleRad: Float
	public let suspensionForce: Float
	public let forceLong: Float
	public let forceLat: Float

	init(_ c: BoilWheelState) {
		self.grounded = c.grounded
		self.suspensionLen = c.suspension_len
		self.steerAngleRad = c.steer_angle_rad
		self.spinAngleRad = c.spin_angle_rad
		self.suspensionForce = c.suspension_force
		self.forceLong = c.force_long
		self.forceLat = c.force_lat
	}
}

/// Driver control inputs mirroring `BoilVehicleInput`.
public struct VehicleInput: Sendable {
	public var throttle: Float
	public var brake: Float
	public var steer: Float
	public var handbrake: Float

	public init(throttle: Float = 0, brake: Float = 0, steer: Float = 0, handbrake: Float = 0) {
		self.throttle = throttle
		self.brake = brake
		self.steer = steer
		self.handbrake = handbrake
	}

	var raw: BoilVehicleInput {
		BoilVehicleInput(throttle: throttle, brake: brake, steer: steer, handbrake: handbrake)
	}
}

/// Finite-element elastoplastic solid descriptor mirroring `BoilFemSolidDesc`.
public struct FemSolidDesc: Sendable {
	public var youngsModulusPa: Float
	public var poissonsRatio: Float
	public var densityKgM3: Float
	public var yieldStressPa: Float
	public var hardeningModulus: Float
	public var damping: Float
	public var maxPlasticStrain: Float
	public var substeps: UInt32
	public var hasFloor: Bool
	public var floorY: Float
	public var pinMinX: Bool

	public init(
		youngsModulusPa: Float = 2.0e6,
		poissonsRatio: Float = 0.30,
		densityKgM3: Float = 2700.0,
		yieldStressPa: Float = 0.0,
		hardeningModulus: Float = 0.1,
		damping: Float = 0.04,
		maxPlasticStrain: Float = 0.45,
		substeps: UInt32 = 8,
		hasFloor: Bool = false,
		floorY: Float = 0.0,
		pinMinX: Bool = false
	) {
		self.youngsModulusPa = youngsModulusPa
		self.poissonsRatio = poissonsRatio
		self.densityKgM3 = densityKgM3
		self.yieldStressPa = yieldStressPa
		self.hardeningModulus = hardeningModulus
		self.damping = damping
		self.maxPlasticStrain = maxPlasticStrain
		self.substeps = substeps
		self.hasFloor = hasFloor
		self.floorY = floorY
		self.pinMinX = pinMinX
	}

	func toRaw() -> BoilFemSolidDesc {
		var c = boil_fem_solid_desc_default()
		c.youngs_modulus_pa = youngsModulusPa
		c.poissons_ratio = poissonsRatio
		c.density_kg_m3 = densityKgM3
		c.yield_stress_pa = yieldStressPa
		c.hardening_modulus = hardeningModulus
		c.damping = damping
		c.max_plastic_strain = maxPlasticStrain
		c.substeps = substeps
		c.has_floor = hasFloor
		c.floor_y = floorY
		c.pin_min_x = pinMinX
		return c
	}
}

/// Finite-element solid diagnostics mirroring `BoilFemSolidStats`.
public struct FemSolidStats: Sendable {
	public let vertexCount: UInt32
	public let tetCount: UInt32
	public let maxPlasticStrain: Float
	public let meanPlasticStrain: Float
	public let elasticEnergyJ: Double

	init(_ c: BoilFemSolidStats) {
		self.vertexCount = c.vertex_count
		self.tetCount = c.tet_count
		self.maxPlasticStrain = c.max_plastic_strain
		self.meanPlasticStrain = c.mean_plastic_strain
		self.elasticEnergyJ = c.elastic_energy_j
	}
}

/// Extended custom soft-body mesh descriptor mirroring `BoilSoftMeshDesc`.
public struct SoftMeshDesc: Sendable, Equatable {
	/// Dihedral bend compliance (`< 0` disables auto dihedral bends; `>= 0` auto-generates interior triangle bends).
	public var bendCompliance: Float
	/// Aerodynamic face drag coefficient (`>= 0`).
	public var dragCoeff: Float
	/// Linear velocity damping (`1/s`, `>= 0`).
	public var linearDamping: Float
	/// XPBD substeps (`0` selects default `2`, max `16`).
	public var substeps: UInt32
	/// XPBD constraint iterations (`0` selects default `4`, max `32`).
	public var iterations: UInt32
	/// Fallback tension-only flag used when `edgeTensionOnly` is `nil`.
	public var defaultTensionOnly: Bool

	public init(
		bendCompliance: Float = 1.0e-4,
		dragCoeff: Float = 1.0,
		linearDamping: Float = 0.05,
		substeps: UInt32 = 2,
		iterations: UInt32 = 4,
		defaultTensionOnly: Bool = false
	) {
		self.bendCompliance = bendCompliance
		self.dragCoeff = dragCoeff
		self.linearDamping = linearDamping
		self.substeps = substeps
		self.iterations = iterations
		self.defaultTensionOnly = defaultTensionOnly
	}

	internal var raw: BoilSoftMeshDesc {
		BoilSoftMeshDesc(
			bend_compliance: bendCompliance,
			drag_coeff: dragCoeff,
			linear_damping: linearDamping,
			substeps: substeps,
			iterations: iterations,
			default_tension_only: defaultTensionOnly
		)
	}
}

/// Aggregated or body-filtered soft-body pin reaction telemetry mirroring `BoilSoftPinReaction`.
public struct SoftPinReaction: Sendable, Equatable {
	public let forceN: Vec3d
	public let torqueNm: Vec3d
	public let impulseNs: Vec3d
	public let angularImpulseNms: Vec3d
	public let maxPinForceN: Float
	public let activePinCount: UInt32
	public let tautPinCount: UInt32

	internal init(_ raw: BoilSoftPinReaction) {
		self.forceN = Vec3d(raw.force_n)
		self.torqueNm = Vec3d(raw.torque_nm)
		self.impulseNs = Vec3d(raw.impulse_ns)
		self.angularImpulseNms = Vec3d(raw.angular_impulse_nms)
		self.maxPinForceN = raw.max_pin_force_n
		self.activePinCount = raw.active_pin_count
		self.tautPinCount = raw.taut_pin_count
	}
}

public extension BoilWorld {
	// MARK: - Soft Bodies (Cloth & Cables)

	func createCloth(
		origin: WorldPos = .origin,
		nx: UInt32,
		nz: UInt32,
		spacing: Float,
		totalMass: Float,
		pinTopCorners: Bool = true,
		horizontalXZ: Bool = false
	) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_soft_create_cloth(ptr, origin.raw, nx, nz, spacing, totalMass, pinTopCorners, horizontalXZ, &h))
		return Handle(h)
	}

	func createCable(
		origin: WorldPos = .origin,
		vertexCount: UInt32,
		startLocal: Vec3f,
		endLocal: Vec3f,
		totalMass: Float,
		stretchCompliance: Float,
		bendCompliance: Float,
		tensionOnly: Bool = true
	) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_soft_create_cable(
			ptr, origin.raw, vertexCount, startLocal.raw, endLocal.raw,
			totalMass, stretchCompliance, bendCompliance, tensionOnly, &h
		))
		return Handle(h)
	}

	func createSoftMesh(
		origin: WorldPos,
		vertices: [Vec3f],
		invMasses: [Float],
		edgeIndices: [UInt32],
		edgeCompliances: [Float]? = nil,
		triangleIndices: [UInt32] = []
	) throws(BoilError) -> Handle {
		guard vertices.count <= Int(UInt32.max),
			  invMasses.count == vertices.count,
			  edgeIndices.count % 2 == 0,
			  (edgeIndices.count / 2) <= Int(UInt32.max),
			  triangleIndices.count % 3 == 0,
			  (triangleIndices.count / 3) <= Int(UInt32.max)
		else { throw .invalidArgument }
		let edgeCount = edgeIndices.count / 2
		let triCount = triangleIndices.count / 3
		if let edgeCompliances, edgeCompliances.count != edgeCount { throw .invalidArgument }
		let rawVerts = vertices.map(\.raw)
		var h = BoilHandle()
		let st = rawVerts.withUnsafeBufferPointer { vBuf in
			invMasses.withUnsafeBufferPointer { mBuf in
				edgeIndices.withUnsafeBufferPointer { eBuf in
					withOptionalBuffer(edgeCompliances) { cPtr in
						triangleIndices.withUnsafeBufferPointer { tBuf in
							boil_soft_create_mesh(
								ptr,
								origin.raw,
								vertices.isEmpty ? nil : vBuf.baseAddress,
								invMasses.isEmpty ? nil : mBuf.baseAddress,
								UInt32(vertices.count),
								edgeIndices.isEmpty ? nil : eBuf.baseAddress,
								cPtr,
								UInt32(edgeCount),
								triangleIndices.isEmpty ? nil : tBuf.baseAddress,
								UInt32(triCount),
								&h
							)
						}
					}
				}
			}
		}
		try BoilError.check(st)
		return Handle(h)
	}

	func createSoftMeshEx(
		origin: WorldPos = .origin,
		vertices: [Vec3f],
		invMasses: [Float],
		edgeIndices: [UInt32],
		edgeCompliances: [Float]? = nil,
		edgeTensionOnly: [UInt8]? = nil,
		triangleIndices: [UInt32] = [],
		desc: SoftMeshDesc = SoftMeshDesc()
	) throws(BoilError) -> Handle {
		guard vertices.count <= Int(UInt32.max),
			  invMasses.count == vertices.count,
			  edgeIndices.count % 2 == 0,
			  (edgeIndices.count / 2) <= Int(UInt32.max),
			  triangleIndices.count % 3 == 0,
			  (triangleIndices.count / 3) <= Int(UInt32.max)
		else { throw .invalidArgument }
		let edgeCount = edgeIndices.count / 2
		let triCount = triangleIndices.count / 3
		if let edgeCompliances, edgeCompliances.count != edgeCount { throw .invalidArgument }
		if let edgeTensionOnly, edgeTensionOnly.count != edgeCount { throw .invalidArgument }
		let rawVerts = vertices.map(\.raw)
		var rawDesc = desc.raw
		var h = BoilHandle()
		let st = rawVerts.withUnsafeBufferPointer { vBuf in
			invMasses.withUnsafeBufferPointer { mBuf in
				edgeIndices.withUnsafeBufferPointer { eBuf in
					withOptionalBuffer(edgeCompliances) { cPtr in
						withOptionalBuffer(edgeTensionOnly) { tOnlyPtr in
							triangleIndices.withUnsafeBufferPointer { tBuf in
								boil_soft_create_mesh_ex(
									ptr,
									origin.raw,
									vertices.isEmpty ? nil : vBuf.baseAddress,
									invMasses.isEmpty ? nil : mBuf.baseAddress,
									UInt32(vertices.count),
									edgeIndices.isEmpty ? nil : eBuf.baseAddress,
									cPtr,
									tOnlyPtr,
									UInt32(edgeCount),
									triangleIndices.isEmpty ? nil : tBuf.baseAddress,
									UInt32(triCount),
									&rawDesc,
									&h
								)
							}
						}
					}
				}
			}
		}
		try BoilError.check(st)
		return Handle(h)
	}

	func setSoftFloor(_ softBody: Handle, enabled: Bool, floorY: Float) throws(BoilError) {
		try BoilError.check(boil_soft_set_floor(ptr, softBody.raw, enabled, floorY))
	}

	func pinSoftVertex(
		_ softBody: Handle,
		vertex: UInt32,
		body: Handle,
		localAnchor: Vec3f,
		compliance: Float = 0
	) throws(BoilError) {
		try BoilError.check(boil_soft_pin_vertex(ptr, softBody.raw, vertex, body.raw, localAnchor.raw, compliance))
	}

	func tetherSoftVertex(
		_ softBody: Handle,
		vertex: UInt32,
		body: Handle,
		localAnchor: Vec3f,
		restLength: Float,
		compliance: Float,
		tensionOnly: Bool = true
	) throws(BoilError) {
		try BoilError.check(boil_soft_tether_vertex(
			ptr, softBody.raw, vertex, body.raw, localAnchor.raw, restLength, compliance, tensionOnly
		))
	}

	func setSoftParams(
		_ softBody: Handle,
		bendCompliance: Float,
		stretchCompliance: Float,
		dragCoeff: Float,
		linearDamping: Float,
		substeps: UInt32,
		iterations: UInt32
	) throws(BoilError) {
		try BoilError.check(boil_soft_set_params(
			ptr, softBody.raw, bendCompliance, stretchCompliance, dragCoeff, linearDamping, substeps, iterations
		))
	}

	func setSoftEdgeRestLengths(
		_ softBody: Handle,
		edgeIndices: [UInt32]? = nil,
		restLengths: [Float]
	) throws(BoilError) {
		guard restLengths.count <= Int(UInt32.max) else { throw .invalidArgument }
		if let edgeIndices, edgeIndices.count != restLengths.count { throw .invalidArgument }
		let st = withOptionalBuffer(edgeIndices) { idxPtr in
			restLengths.withUnsafeBufferPointer { lenBuf in
				boil_soft_set_edge_rest_lengths(
					ptr,
					softBody.raw,
					restLengths.isEmpty ? nil : idxPtr,
					restLengths.isEmpty ? nil : lenBuf.baseAddress,
					UInt32(restLengths.count)
				)
			}
		}
		try BoilError.check(st)
	}

	func setSoftVelocity(_ softBody: Handle, velocity: Vec3f) throws(BoilError) {
		try BoilError.check(boil_soft_set_velocity(ptr, softBody.raw, velocity.raw))
	}

	func softOrigin(_ softBody: Handle) throws(BoilError) -> WorldPos {
		var origin = BoilWorldPos()
		try BoilError.check(boil_soft_get_origin(ptr, softBody.raw, &origin))
		return WorldPos(origin)
	}

	func softVertices(_ softBody: Handle) throws(BoilError) -> [Vec3f] {
		var total: UInt32 = 0
		try BoilError.check(boil_soft_get_vertices(ptr, softBody.raw, nil, 0, &total))
		if total == 0 { return [] }
		var raw = [BoilVec3f](repeating: BoilVec3f(), count: Int(total))
		var count: UInt32 = 0
		let st = raw.withUnsafeMutableBufferPointer { buf in
			boil_soft_get_vertices(ptr, softBody.raw, buf.baseAddress, total, &count)
		}
		try BoilError.check(st)
		let n = min(Int(count), raw.count)
		return raw.prefix(n).map(Vec3f.init)
	}

	func applySoftImpulse(_ softBody: Handle, vertex: UInt32, impulse: Vec3f) throws(BoilError) {
		try BoilError.check(boil_soft_apply_impulse(ptr, softBody.raw, vertex, impulse.raw))
	}

	func detachSoftPins(_ softBody: Handle, from body: Handle) throws(BoilError) -> UInt32 {
		var removed: UInt32 = 0
		try BoilError.check(boil_soft_detach_pins(ptr, softBody.raw, body.raw, &removed))
		return removed
	}

	func softPinReaction(
		_ softBody: Handle,
		bodyFilter: Handle = .invalid
	) throws(BoilError) -> SoftPinReaction {
		var raw = BoilSoftPinReaction()
		try BoilError.check(boil_soft_get_pin_reaction(ptr, softBody.raw, bodyFilter.raw, &raw))
		return SoftPinReaction(raw)
	}

	func setSoftTetherLength(_ softBody: Handle, pinIndex: UInt32, newRestLength: Float) throws(BoilError) {
		try BoilError.check(boil_soft_set_tether_length(ptr, softBody.raw, pinIndex, newRestLength))
	}

	func setSoftAdiabaticGas(
		_ softBody: Handle, enabled: Bool, gamma: Float, basePressurePa: Float, ambientPa: Float
	) throws(BoilError) {
		try BoilError.check(boil_soft_set_adiabatic_gas(ptr, softBody.raw, enabled, gamma, basePressurePa, ambientPa))
	}

	func setSoftTearStrain(_ softBody: Handle, breakStrain: Float) throws(BoilError) {
		try BoilError.check(boil_soft_set_tear_strain(ptr, softBody.raw, breakStrain))
	}

	func softTornEdgeCount(_ softBody: Handle) -> UInt32 {
		boil_soft_get_torn_edge_count(ptr, softBody.raw)
	}

	func setSoftWaterBuoyancy(_ softBody: Handle, volumePerKg: Float, waterDrag: Float) throws(BoilError) {
		try BoilError.check(boil_soft_set_water_buoyancy(ptr, softBody.raw, volumePerKg, waterDrag))
	}

	func softVertexCount(_ sb: Handle) throws(BoilError) -> UInt32 {
		var count: UInt32 = 0
		try BoilError.check(boil_soft_vertex_count(ptr, sb.raw, &count))
		return count
	}

	func setSoftSleeping(_ sb: Handle, sleeping: Bool) throws(BoilError) {
		try BoilError.check(boil_soft_set_sleeping(ptr, sb.raw, sleeping))
	}

	func isSoftSleeping(_ sb: Handle) -> Bool {
		boil_soft_is_sleeping(ptr, sb.raw)
	}

	func addSoftIgnoredBody(_ sb: Handle, body: Handle) throws(BoilError) {
		try BoilError.check(boil_soft_add_ignored_body(ptr, sb.raw, body.raw))
	}

	func clearSoftIgnoredBodies(_ softBody: Handle) throws(BoilError) {
		try BoilError.check(boil_soft_clear_ignored_bodies(ptr, softBody.raw))
	}

	func setSoftVertexInvMass(_ softBody: Handle, vertex: UInt32, invMass: Float) throws(BoilError) {
		try BoilError.check(boil_soft_set_vertex_inv_mass(ptr, softBody.raw, vertex, invMass))
	}

	func softVelocities(_ softBody: Handle) throws(BoilError) -> [Vec3f] {
		var total: UInt32 = 0
		try BoilError.check(boil_soft_get_velocities(ptr, softBody.raw, nil, 0, &total))
		if total == 0 { return [] }
		var raw = [BoilVec3f](repeating: BoilVec3f(), count: Int(total))
		var count: UInt32 = 0
		let st = raw.withUnsafeMutableBufferPointer { buf in
			boil_soft_get_velocities(ptr, softBody.raw, buf.baseAddress, total, &count)
		}
		try BoilError.check(st)
		let n = min(Int(count), raw.count)
		return raw.prefix(n).map(Vec3f.init)
	}

	@discardableResult
	func copySoftVelocities(
		_ softBody: Handle,
		into buffer: UnsafeMutableBufferPointer<Vec3f>
	) throws(BoilError) -> Int {
		guard let base = buffer.baseAddress, buffer.count > 0 else { return 0 }
		precondition(MemoryLayout<Vec3f>.stride >= MemoryLayout<BoilVec3f>.stride)
		precondition(MemoryLayout<Vec3f>.alignment >= MemoryLayout<BoilVec3f>.alignment)
		let dstStride = MemoryLayout<Vec3f>.stride
		let srcStride = MemoryLayout<BoilVec3f>.stride
		let rawPtr = UnsafeMutableRawPointer(base)
		let rawBase = rawPtr.bindMemory(to: BoilVec3f.self, capacity: buffer.count)
		defer { _ = rawPtr.bindMemory(to: Vec3f.self, capacity: buffer.count) }
		let rawBuf = UnsafeMutableBufferPointer(start: rawBase, count: buffer.count)
		let n = try copySoftVelocities(softBody, into: rawBuf)
		for i in stride(from: n - 1, through: 0, by: -1) {
			let rawV = rawPtr.load(fromByteOffset: i * srcStride, as: BoilVec3f.self)
			rawPtr.storeBytes(of: Vec3f(rawV), toByteOffset: i * dstStride, as: Vec3f.self)
		}
		return n
	}

	func setSoftVelocities(_ softBody: Handle, velocities: [Vec3f]) throws(BoilError) {
		guard velocities.count <= Int(UInt32.max) else { throw .invalidArgument }
		if velocities.isEmpty {
			try BoilError.check(boil_soft_set_velocities(ptr, softBody.raw, nil, 0))
			return
		}
		let raw = velocities.map(\.raw)
		let st = raw.withUnsafeBufferPointer { buf in
			boil_soft_set_velocities(ptr, softBody.raw, buf.baseAddress, UInt32(raw.count))
		}
		try BoilError.check(st)
	}

	func transformSoftBody(
		_ softBody: Handle,
		oldPivot: WorldPos,
		newPivot: WorldPos,
		turnRotation: Quatd = .identity,
		oldVelocity: Vec3d = .zero,
		newVelocity: Vec3d = .zero,
		spinDelta: Vec3d = .zero
	) throws(BoilError) {
		try BoilError.check(boil_soft_transform(
			ptr, softBody.raw, oldPivot.raw, newPivot.raw,
			turnRotation.raw, oldVelocity.raw, newVelocity.raw, spinDelta.raw
		))
	}

	func setSoftVertices(_ softBody: Handle, origin: WorldPos, localPositions: [Vec3f]) throws(BoilError) {
		guard localPositions.count <= Int(UInt32.max) else { throw .invalidArgument }
		if localPositions.isEmpty {
			try BoilError.check(boil_soft_set_vertices(ptr, softBody.raw, origin.raw, nil, 0))
			return
		}
		let raw = localPositions.map(\.raw)
		let st = raw.withUnsafeBufferPointer { buf in
			boil_soft_set_vertices(ptr, softBody.raw, origin.raw, buf.baseAddress, UInt32(raw.count))
		}
		try BoilError.check(st)
	}

	@discardableResult
	func destroySoftBody(_ softBody: Handle) -> Bool {
		boil_soft_destroy(ptr, softBody.raw)
	}

	// MARK: - FEM Solids

	func createFemBox(
		origin: WorldPos = .origin,
		nx: UInt32,
		ny: UInt32,
		nz: UInt32,
		halfExtents: Vec3f,
		desc: FemSolidDesc = FemSolidDesc()
	) throws(BoilError) -> Handle {
		var c = desc.toRaw()
		var h = BoilHandle()
		try BoilError.check(boil_fem_create_box(ptr, origin.raw, nx, ny, nz, halfExtents.raw, &c, &h))
		return Handle(h)
	}

	func applyFemImpulseSphere(
		_ fem: Handle, localCenter: Vec3f, radius: Float, impulse: Vec3f
	) throws(BoilError) {
		try BoilError.check(boil_fem_apply_impulse_sphere(ptr, fem.raw, localCenter.raw, radius, impulse.raw))
	}

	func femOrigin(_ fem: Handle) throws(BoilError) -> WorldPos {
		var origin = BoilWorldPos()
		try BoilError.check(boil_fem_get_origin(ptr, fem.raw, &origin))
		return WorldPos(origin)
	}

	func femVertices(_ fem: Handle) throws(BoilError) -> [Vec3f] {
		var total: UInt32 = 0
		try BoilError.check(boil_fem_get_vertices(ptr, fem.raw, nil, 0, &total))
		if total == 0 { return [] }
		var raw = [BoilVec3f](repeating: BoilVec3f(), count: Int(total))
		var count: UInt32 = 0
		let st = raw.withUnsafeMutableBufferPointer { buf in
			boil_fem_get_vertices(ptr, fem.raw, buf.baseAddress, total, &count)
		}
		try BoilError.check(st)
		let n = min(Int(count), raw.count)
		return raw.prefix(n).map(Vec3f.init)
	}

	func femStats(_ fem: Handle) throws(BoilError) -> FemSolidStats {
		var stats = BoilFemSolidStats()
		try BoilError.check(boil_fem_get_stats(ptr, fem.raw, &stats))
		return FemSolidStats(stats)
	}

	@discardableResult
	func destroyFemSolid(_ fem: Handle) -> Bool {
		boil_fem_destroy(ptr, fem.raw)
	}

	// MARK: - Strand Hair

	func createHairGrid(
		origin: WorldPos = .origin,
		strandCount: UInt32,
		vertsPerStrand: UInt32,
		segmentLength: Float,
		massPerVertex: Float
	) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_hair_create_grid(ptr, origin.raw, strandCount, vertsPerStrand, segmentLength, massPerVertex, &h))
		return Handle(h)
	}

	func setHairHeadCollider(_ hair: Handle, localCenter: Vec3f, radius: Float) throws(BoilError) {
		try BoilError.check(boil_hair_set_head_collider(ptr, hair.raw, localCenter.raw, radius))
	}

	func hairOrigin(_ hair: Handle) throws(BoilError) -> WorldPos {
		var origin = BoilWorldPos()
		try BoilError.check(boil_hair_get_origin(ptr, hair.raw, &origin))
		return WorldPos(origin)
	}

	func hairVertices(_ hair: Handle) throws(BoilError) -> [Vec3f] {
		var total: UInt32 = 0
		try BoilError.check(boil_hair_get_vertices(ptr, hair.raw, nil, 0, &total))
		if total == 0 { return [] }
		var raw = [BoilVec3f](repeating: BoilVec3f(), count: Int(total))
		var count: UInt32 = 0
		let st = raw.withUnsafeMutableBufferPointer { buf in
			boil_hair_get_vertices(ptr, hair.raw, buf.baseAddress, total, &count)
		}
		try BoilError.check(st)
		let n = min(Int(count), raw.count)
		return raw.prefix(n).map(Vec3f.init)
	}

	@discardableResult
	func destroyHair(_ hair: Handle) -> Bool {
		boil_hair_destroy(ptr, hair.raw)
	}

	// MARK: - Characters

	func createCharacter(_ desc: CharacterDesc = CharacterDesc()) throws(BoilError) -> Handle {
		var c = desc.toRaw()
		var h = BoilHandle()
		try BoilError.check(boil_character_create(ptr, &c, &h))
		return Handle(h)
	}

	func setCharacterVelocity(
		_ character: Handle, velocity: Vec3d, preserveVertical: Bool = false
	) throws(BoilError) {
		try BoilError.check(boil_character_set_velocity(ptr, character.raw, velocity.raw, preserveVertical))
	}

	func jumpCharacter(_ character: Handle, jumpSpeed: Double) throws(BoilError) {
		try BoilError.check(boil_character_jump(ptr, character.raw, jumpSpeed))
	}

	func characterState(_ character: Handle) throws(BoilError) -> CharacterState {
		var state = BoilCharacterState()
		try BoilError.check(boil_character_get_state(ptr, character.raw, &state))
		return CharacterState(state)
	}

	func characterStateEx(_ character: Handle) throws(BoilError) -> CharacterStateEx {
		var state = BoilCharacterStateEx()
		try BoilError.check(boil_character_get_state_ex(ptr, character.raw, &state))
		return CharacterStateEx(state)
	}

	func applyCharacterImpulse(_ character: Handle, impulse: Vec3d) throws(BoilError) {
		try BoilError.check(boil_character_apply_impulse(ptr, character.raw, impulse.raw))
	}

	func applyCharacterForce(_ ch: Handle, force: Vec3d) throws(BoilError) {
		try BoilError.check(boil_character_apply_force(ptr, ch.raw, force.raw))
	}

	func setCharacterMass(_ ch: Handle, massKg: Float) throws(BoilError) {
		try BoilError.check(boil_character_set_mass(ptr, ch.raw, massKg))
	}

	func setCharacterIgnoredBodies(_ ch: Handle, bodies: [Handle]) throws(BoilError) {
		guard bodies.count <= Int(UInt32.max) else { throw .invalidArgument }
		if bodies.isEmpty {
			try BoilError.check(boil_character_set_ignored_bodies(ptr, ch.raw, nil, 0))
			return
		}
		let rawBodies = bodies.map(\.raw)
		let st = rawBodies.withUnsafeBufferPointer { buf in
			boil_character_set_ignored_bodies(ptr, ch.raw, buf.baseAddress, UInt32(buf.count))
		}
		try BoilError.check(st)
	}

	func setCharacterUp(_ character: Handle, upUnit: Vec3f, useOverride: Bool = true) throws(BoilError) {
		try BoilError.check(boil_character_set_up(ptr, character.raw, upUnit.raw, useOverride))
	}

	func setCharacterZeroG(_ character: Handle, zeroG: Bool) throws(BoilError) {
		try BoilError.check(boil_character_set_zero_g(ptr, character.raw, zeroG))
	}

	func setCharacterFrame(
		_ character: Handle, refBody: Handle, seated: Bool = false, preserveWorldPose: Bool = true
	) throws(BoilError) {
		try BoilError.check(boil_character_set_frame(ptr, character.raw, refBody.raw, seated, preserveWorldPose))
	}

	func setCharacterPose(
		_ character: Handle, position: WorldPos, velocity: Vec3d = .zero
	) throws(BoilError) {
		try BoilError.check(boil_character_set_pose(ptr, character.raw, position.raw, velocity.raw))
	}

	func setCharacterFrameEx(
		_ character: Handle, frame: CharacterFrameDesc, preserveWorldPose: Bool = false
	) throws(BoilError) {
		var raw = frame.raw
		try BoilError.check(boil_character_set_frame_ex(ptr, character.raw, &raw, preserveWorldPose))
	}

	func characterFrame(_ character: Handle) throws(BoilError) -> CharacterFrameDesc {
		var raw = BoilCharacterFrameDesc()
		try BoilError.check(boil_character_get_frame(ptr, character.raw, &raw))
		return CharacterFrameDesc(raw)
	}

	func detachCharacterFrame(_ character: Handle) throws(BoilError) {
		try BoilError.check(boil_character_detach_frame(ptr, character.raw))
	}

	@discardableResult
	func setCharacterShape(
		_ character: Handle, halfHeight: Float, radius: Float
	) throws(BoilError) -> Bool {
		var resized = false
		try BoilError.check(boil_character_set_shape(ptr, character.raw, halfHeight, radius, &resized))
		return resized
	}

	func solveCharacterTether(
		_ character: Handle,
		anchorBody: Handle,
		localAnchor: Vec3f,
		maxLength: Float,
		compliance: Float,
		dt: Double
	) throws(BoilError) {
		try BoilError.check(boil_character_solve_tether(
			ptr, character.raw, anchorBody.raw, localAnchor.raw, maxLength, compliance, dt
		))
	}

	@discardableResult
	func destroyCharacter(_ character: Handle) -> Bool {
		boil_character_destroy(ptr, character.raw)
	}

	// MARK: - Vehicles

	func createVehicle(
		kind: VehicleKind = .wheeled,
		chassis: Handle,
		wheels: [WheelDesc],
		maxDriveTorque: Float = 1800.0
	) throws(BoilError) -> Handle {
		guard wheels.count <= Int(UInt32.max) else { throw .invalidArgument }
		let rawWheels = wheels.map { $0.toRaw() }
		var h = BoilHandle()
		let st = rawWheels.withUnsafeBufferPointer { buf in
			boil_vehicle_create(ptr, kind.rawValue, chassis.raw, buf.baseAddress, UInt32(buf.count), maxDriveTorque, &h)
		}
		try BoilError.check(st)
		return Handle(h)
	}

	func createVehicleEx(
		kind: VehicleKind = .wheeled,
		chassis: Handle,
		wheels: [WheelDesc],
		contactWidths: [Float]? = nil,
		isHandbraked: [Bool]? = nil,
		steerScales: [Float]? = nil,
		maxDriveTorque: Float = 1800.0,
		enableAckermann: Bool = true,
		enableAbs: Bool = false,
		bekkerCompactionResistance: Float = 0.0
	) throws(BoilError) -> Handle {
		guard wheels.count <= Int(UInt32.max) else { throw .invalidArgument }
		if let w = contactWidths, w.count != wheels.count { throw .invalidArgument }
		if let hb = isHandbraked, hb.count != wheels.count { throw .invalidArgument }
		if let ss = steerScales, ss.count != wheels.count { throw .invalidArgument }
		let rawWheels = wheels.map { $0.toRaw() }
		var h = BoilHandle()
		let st = rawWheels.withUnsafeBufferPointer { wBuf in
			withOptionalBuffer(contactWidths) { cwPtr in
				withOptionalBuffer(isHandbraked) { hbPtr in
					withOptionalBuffer(steerScales) { ssPtr in
						boil_vehicle_create_ex(
							ptr, kind.rawValue, chassis.raw,
							wBuf.baseAddress, cwPtr, hbPtr, ssPtr,
							UInt32(wBuf.count), maxDriveTorque,
							enableAckermann, enableAbs, bekkerCompactionResistance, &h
						)
					}
				}
			}
		}
		try BoilError.check(st)
		return Handle(h)
	}

	func setVehicleInput(_ vehicle: Handle, input: VehicleInput) throws(BoilError) {
		try BoilError.check(boil_vehicle_set_input(ptr, vehicle.raw, input.raw))
	}

	func vehicleWheels(_ vehicle: Handle) throws(BoilError) -> [WheelState] {
		var total: UInt32 = 0
		try BoilError.check(boil_vehicle_get_wheels(ptr, vehicle.raw, nil, 0, &total))
		if total == 0 { return [] }
		var raw = [BoilWheelState](repeating: BoilWheelState(), count: Int(total))
		var count: UInt32 = 0
		let st = raw.withUnsafeMutableBufferPointer { buf in
			boil_vehicle_get_wheels(ptr, vehicle.raw, buf.baseAddress, total, &count)
		}
		try BoilError.check(st)
		let n = min(Int(count), raw.count)
		return raw.prefix(n).map(WheelState.init)
	}

	@discardableResult
	func destroyVehicle(_ vehicle: Handle) -> Bool {
		boil_vehicle_destroy(ptr, vehicle.raw)
	}

	// MARK: - Ragdolls

	func createHumanoidRagdoll16(
		rootPose: WorldPose = .identity,
		layer: UInt16 = 0,
		mask: UInt64 = .max,
		selfCollide: Bool = false
	) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_ragdoll_create_humanoid_16(ptr, rootPose.raw, layer, mask, selfCollide, &h))
		return Handle(h)
	}

	func ragdollBones(_ ragdoll: Handle) throws(BoilError) -> [Handle] {
		var total: UInt32 = 0
		try BoilError.check(boil_ragdoll_get_bones(ptr, ragdoll.raw, nil, 0, &total))
		if total == 0 { return [] }
		var raw = [BoilHandle](repeating: Handle.invalid.raw, count: Int(total))
		var count: UInt32 = 0
		let st = raw.withUnsafeMutableBufferPointer { buf in
			boil_ragdoll_get_bones(ptr, ragdoll.raw, buf.baseAddress, total, &count)
		}
		try BoilError.check(st)
		let n = min(Int(count), raw.count)
		return raw.prefix(n).map(Handle.init)
	}

	@discardableResult
	func destroyRagdoll(_ ragdoll: Handle) -> Bool {
		boil_ragdoll_destroy(ptr, ragdoll.raw)
	}
}

private func withOptionalBuffer<T, R>(
	_ array: [T]?,
	_ body: (UnsafePointer<T>?) -> R
) -> R {
	guard let array else { return body(nil) }
	return array.withUnsafeBufferPointer { buf in body(buf.baseAddress) }
}
