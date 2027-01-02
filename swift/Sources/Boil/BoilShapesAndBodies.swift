// Boil Physics Engine — Swift 6 Shapes, Materials & Rigid Bodies
// SPDX-License-Identifier: MIT

import BoilC

/// Mass-property update mode mirroring `BoilMassUpdateMode`.
public enum MassUpdateMode: UInt8, Sendable, Equatable {
	case galileanFuelBurn = 0
	case galileanConserveAngular = 1
	case conserveLinearAndAngular = 2
}

/// Physical surface material descriptor mirroring `BoilMaterialDesc`.
public struct MaterialDesc: Sendable {
	public var frictionStatic: Float
	public var frictionKinetic: Float
	public var restitution: Float
	public var density: Float
	public var hardness: Float
	public var compaction: Float
	public var angleOfReposeRad: Float
	public var dragCoeff: Float

	public init(
		frictionStatic: Float = 0.5,
		frictionKinetic: Float = 0.45,
		restitution: Float = 0.0,
		density: Float = 1000.0,
		hardness: Float = 1.0e5,
		compaction: Float = 0.2,
		angleOfReposeRad: Float = 0.55,
		dragCoeff: Float = 0.47
	) {
		self.frictionStatic = frictionStatic
		self.frictionKinetic = frictionKinetic
		self.restitution = restitution
		self.density = density
		self.hardness = hardness
		self.compaction = compaction
		self.angleOfReposeRad = angleOfReposeRad
		self.dragCoeff = dragCoeff
	}

	var raw: BoilMaterialDesc {
		BoilMaterialDesc(
			friction_static: frictionStatic,
			friction_kinetic: frictionKinetic,
			restitution: restitution,
			density: density,
			hardness: hardness,
			compaction: compaction,
			angle_of_repose_rad: angleOfReposeRad,
			drag_coeff: dragCoeff
		)
	}
}

/// Child entry for compound shape construction mirroring `BoilCompoundChildDesc`.
public struct CompoundChildDesc: Sendable {
	public var shape: Handle
	public var localPos: Vec3f
	public var localRot: Quatf
	public var localScale: Vec3f

	public init(
		shape: Handle,
		localPos: Vec3f = .zero,
		localRot: Quatf = .identity,
		localScale: Vec3f = Vec3f(x: 1, y: 1, z: 1)
	) {
		self.shape = shape
		self.localPos = localPos
		self.localRot = localRot
		self.localScale = localScale
	}

	var raw: BoilCompoundChildDesc {
		BoilCompoundChildDesc(
			shape: shape.raw,
			local_pos: localPos.raw,
			local_rot: localRot.raw,
			local_scale: localScale.raw
		)
	}
}

/// Extended child entry for compound shape construction mirroring `BoilCompoundChildExDesc`.
public struct CompoundChildExDesc: Sendable, Equatable {
	public var shape: Handle
	public var localPos: Vec3f
	public var localRot: Quatf
	public var localScale: Vec3f
	public var materialId: UInt32
	public var partTag: UInt32

	public init(
		shape: Handle,
		localPos: Vec3f = .zero,
		localRot: Quatf = .identity,
		localScale: Vec3f = Vec3f(x: 1, y: 1, z: 1),
		materialId: UInt32 = .max,
		partTag: UInt32 = 0
	) {
		self.shape = shape
		self.localPos = localPos
		self.localRot = localRot
		self.localScale = localScale
		self.materialId = materialId
		self.partTag = partTag
	}

	var raw: BoilCompoundChildExDesc {
		BoilCompoundChildExDesc(
			shape: shape.raw,
			local_pos: localPos.raw,
			local_rot: localRot.raw,
			local_scale: localScale.raw,
			material_id: materialId,
			part_tag: partTag
		)
	}
}

/// Decoded compound sub-shape metadata returned by `BoilWorld.decodeSubShape(_:subShapeId:)`.
public struct SubShapeDecodeReport: Sendable, Equatable {
	public let childIndex: UInt32
	public let partTag: UInt32
	public let materialId: UInt32

	public init(childIndex: UInt32, partTag: UInt32, materialId: UInt32) {
		self.childIndex = childIndex
		self.partTag = partTag
		self.materialId = materialId
	}
}

/// Rigid body creation descriptor mirroring `BoilBodyDesc`.
public struct BodyDesc: Sendable {
	public var position: WorldPos
	public var rotation: Quatd
	public var linearVelocity: Vec3d
	public var angularVelocity: Vec3d
	public var shape: Handle
	public var frame: Handle
	public var materialId: UInt32
	public var layer: UInt16
	public var collisionMask: UInt64
	public var motionType: MotionType
	public var motionQuality: MotionQuality
	public var dofMask: DofMask
	public var mass: Float
	public var inertiaDiag: Vec3f
	public var linearDamping: Float
	public var angularDamping: Float
	public var startActive: Bool
	public var userData: UInt64

	public init(
		shape: Handle,
		position: WorldPos = .origin,
		rotation: Quatd = .identity,
		linearVelocity: Vec3d = .zero,
		angularVelocity: Vec3d = .zero,
		frame: Handle = .invalid,
		materialId: UInt32 = 0,
		layer: UInt16 = 0,
		collisionMask: UInt64 = .max,
		motionType: MotionType = .dynamic,
		motionQuality: MotionQuality = .discrete,
		dofMask: DofMask = .all,
		mass: Float = 0,
		inertiaDiag: Vec3f = .zero,
		linearDamping: Float = 0.05,
		angularDamping: Float = 0.05,
		startActive: Bool = true,
		userData: UInt64 = 0
	) {
		self.position = position
		self.rotation = rotation
		self.linearVelocity = linearVelocity
		self.angularVelocity = angularVelocity
		self.shape = shape
		self.frame = frame
		self.materialId = materialId
		self.layer = layer
		self.collisionMask = collisionMask
		self.motionType = motionType
		self.motionQuality = motionQuality
		self.dofMask = dofMask
		self.mass = mass
		self.inertiaDiag = inertiaDiag
		self.linearDamping = linearDamping
		self.angularDamping = angularDamping
		self.startActive = startActive
		self.userData = userData
	}

	func toRaw() -> BoilBodyDesc {
		var c = boil_body_desc_default()
		c.position = position.raw
		c.rotation = rotation.raw
		c.linear_velocity = linearVelocity.raw
		c.angular_velocity = angularVelocity.raw
		c.shape = shape.raw
		c.frame = frame.raw
		c.material_id = materialId
		c.layer = layer
		c.collision_mask = collisionMask
		c.motion_type = motionType.raw
		c.motion_quality = motionQuality.raw
		c.dof_mask = dofMask.rawValue
		c.mass = mass
		c.inertia_diag = inertiaDiag.raw
		c.linear_damping = linearDamping
		c.angular_damping = angularDamping
		c.start_active = startActive
		c.user_data = userData
		return c
	}
}

/// Contact event drained from the simulation mirroring `BoilContactEvent`.
public struct ContactEvent: Sendable, Equatable {
	public let bodyA: Handle
	public let bodyB: Handle
	public let subShapeA: UInt64
	public let subShapeB: UInt64
	public let materialA: UInt32
	public let materialB: UInt32
	public let worldPoint: WorldPos
	public let worldNormal: Vec3f
	public let normalImpulse: Float
	public let tangentImpulse: Float
	public let dissipatedEnergyJ: Float
	public let penetrationDepth: Float
	public let closingSpeed: Float
	public let isSensor: Bool
	public let isNew: Bool

	init(_ c: BoilContactEvent) {
		self.bodyA = Handle(c.body_a)
		self.bodyB = Handle(c.body_b)
		self.subShapeA = c.sub_shape_a
		self.subShapeB = c.sub_shape_b
		self.materialA = c.material_a
		self.materialB = c.material_b
		self.worldPoint = WorldPos(c.world_point)
		self.worldNormal = Vec3f(c.world_normal)
		self.normalImpulse = c.normal_impulse
		self.tangentImpulse = c.tangent_impulse
		self.dissipatedEnergyJ = c.dissipated_energy_j
		self.penetrationDepth = c.penetration_depth
		self.closingSpeed = c.closing_speed
		self.isSensor = c.is_sensor
		self.isNew = c.is_new
	}
}

/// Symmetric 3x3 matrix stored as `(xx, yy, zz, xy, xz, yz)`.
public struct SymMat3f: Sendable, Equatable {
	public var xx: Float
	public var yy: Float
	public var zz: Float
	public var xy: Float
	public var xz: Float
	public var yz: Float

	public static let zero = SymMat3f()

	public init(xx: Float = 0, yy: Float = 0, zz: Float = 0, xy: Float = 0, xz: Float = 0, yz: Float = 0) {
		self.xx = xx
		self.yy = yy
		self.zz = zz
		self.xy = xy
		self.xz = xz
		self.yz = yz
	}

	init(_ c: (Float, Float, Float, Float, Float, Float)) {
		self.init(xx: c.0, yy: c.1, zz: c.2, xy: c.3, xz: c.4, yz: c.5)
	}
}

/// Live body mass and world-space inertia report mirroring `BoilBodyMassPropsReport`.
public struct BodyMassPropsReport: Sendable, Equatable {
	public let mass: Double
	public let invMass: Double
	public let inertiaDiag: Vec3f
	public let inertiaRot: Quatf
	public let worldInertiaSym6: SymMat3f

	init(_ c: BoilBodyMassPropsReport) {
		self.mass = c.mass
		self.invMass = c.inv_mass
		self.inertiaDiag = Vec3f(c.inertia_diag)
		self.inertiaRot = Quatf(c.inertia_rot)
		self.worldInertiaSym6 = SymMat3f(c.world_inertia_sym6)
	}
}

/// Shape mass, local center of mass, and inertia tensor report mirroring `BoilShapeMassPropsReport`.
public struct ShapeMassPropsReport: Sendable, Equatable {
	public let mass: Float
	public let centerOfMass: Vec3f
	public let inertia: SymMat3f

	init(_ c: BoilShapeMassPropsReport) {
		self.mass = c.mass
		self.centerOfMass = Vec3f(c.center_of_mass)
		self.inertia = SymMat3f(c.inertia_sym6)
	}
}

/// Interstellar world-space axis-aligned bounding box mirroring `BoilWorldBounds`.
public struct WorldBounds: Sendable, Equatable {
	public let min: WorldPos
	public let max: WorldPos
	public let valid: Bool

	init(_ c: BoilWorldBounds) {
		self.min = WorldPos(c.min)
		self.max = WorldPos(c.max)
		self.valid = c.valid
	}
}

/// Aerothermal heating and ablation state for a rigid body mirroring `BoilBodyThermalState`.
public struct BodyThermalState: Sendable {
	public let surfaceTempK: Float
	public let dynamicPressurePa: Float
	public let heatDoseJM2: Float
	public let totalAblatedKg: Float

	init(_ c: BoilBodyThermalState) {
		self.surfaceTempK = c.surface_temp_k
		self.dynamicPressurePa = c.dynamic_pressure_pa
		self.heatDoseJM2 = c.heat_dose_j_m2
		self.totalAblatedKg = c.total_ablated_kg
	}
}

public extension BoilWorld {
	// MARK: - Shapes

	func createSphereShape(radius: Float) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_shape_create_sphere(ptr, radius, &h))
		return Handle(h)
	}

	func createBoxShape(halfExtents: Vec3f, convexRadius: Float = 0.02) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_shape_create_box(ptr, halfExtents.raw, convexRadius, &h))
		return Handle(h)
	}

	func createCapsuleShape(halfHeight: Float, radius: Float) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_shape_create_capsule(ptr, halfHeight, radius, &h))
		return Handle(h)
	}

	func createTaperedCapsuleShape(
		halfHeight: Float, topRadius: Float, bottomRadius: Float
	) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_shape_create_tapered_capsule(ptr, halfHeight, topRadius, bottomRadius, &h))
		return Handle(h)
	}

	func createCylinderShape(
		halfHeight: Float, radius: Float, convexRadius: Float = 0.02
	) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_shape_create_cylinder(ptr, halfHeight, radius, convexRadius, &h))
		return Handle(h)
	}

	func createTaperedCylinderShape(
		halfHeight: Float, topRadius: Float, bottomRadius: Float, convexRadius: Float = 0.02
	) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_shape_create_tapered_cylinder(ptr, halfHeight, topRadius, bottomRadius, convexRadius, &h))
		return Handle(h)
	}

	func createPlaneShape(normal: Vec3f, constant: Float) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_shape_create_plane(ptr, normal.raw, constant, &h))
		return Handle(h)
	}

	func createConvexHullShape(points: [Vec3f], convexRadius: Float = 0.02) throws(BoilError) -> Handle {
		let rawPoints = points.map(\.raw)
		var h = BoilHandle()
		let st = rawPoints.withUnsafeBufferPointer { buf in
			boil_shape_create_convex_hull(ptr, buf.baseAddress, buf.count, convexRadius, &h)
		}
		try BoilError.check(st)
		return Handle(h)
	}

	func createMeshShape(
		vertices: [Vec3f], indices: [UInt32], materialId: UInt32 = 0
	) throws(BoilError) -> Handle {
		let rawVerts = vertices.map(\.raw)
		var h = BoilHandle()
		let st = rawVerts.withUnsafeBufferPointer { vBuf in
			indices.withUnsafeBufferPointer { iBuf in
				boil_shape_create_mesh(ptr, vBuf.baseAddress, vBuf.count, iBuf.baseAddress, iBuf.count, materialId, &h)
			}
		}
		try BoilError.check(st)
		return Handle(h)
	}

	func createMeshShapeEx(
		vertices: [Vec3f], indices: [UInt32], triangleMaterials: [UInt32]? = nil
	) throws(BoilError) -> Handle {
		if let triangleMaterials {
			guard indices.count % 3 == 0, triangleMaterials.count == indices.count / 3 else {
				throw .invalidArgument
			}
		}
		let rawVerts = vertices.map(\.raw)
		var h = BoilHandle()
		let st = rawVerts.withUnsafeBufferPointer { vBuf in
			indices.withUnsafeBufferPointer { iBuf in
				if let triangleMaterials {
					return triangleMaterials.withUnsafeBufferPointer { mBuf in
						boil_shape_create_mesh_ex(
							ptr, vBuf.baseAddress, vBuf.count, iBuf.baseAddress, iBuf.count, mBuf.baseAddress, &h
						)
					}
				}
				return boil_shape_create_mesh_ex(
					ptr, vBuf.baseAddress, vBuf.count, iBuf.baseAddress, iBuf.count, nil, &h
				)
			}
		}
		try BoilError.check(st)
		return Handle(h)
	}

	func createCompoundShape(children: [CompoundChildDesc]) throws(BoilError) -> Handle {
		guard children.count <= Int(UInt32.max) else { throw .invalidArgument }
		let rawChildren = children.map(\.raw)
		var h = BoilHandle()
		let st = rawChildren.withUnsafeBufferPointer { buf in
			boil_shape_create_compound(ptr, buf.baseAddress, UInt32(buf.count), &h)
		}
		try BoilError.check(st)
		return Handle(h)
	}

	func createCompoundShapeEx(_ children: [CompoundChildExDesc]) throws(BoilError) -> Handle {
		guard children.count <= Int(UInt32.max) else { throw .invalidArgument }
		let rawChildren = children.map(\.raw)
		var h = BoilHandle()
		let st = rawChildren.withUnsafeBufferPointer { buf in
			boil_shape_create_compound_ex(ptr, buf.baseAddress, UInt32(buf.count), &h)
		}
		try BoilError.check(st)
		return Handle(h)
	}

	func decodeSubShape(_ shape: Handle, subShapeId: UInt64) throws(BoilError) -> SubShapeDecodeReport {
		var childIndex: UInt32 = 0
		var partTag: UInt32 = 0
		var materialId: UInt32 = 0
		try BoilError.check(boil_shape_decode_sub_shape(
			ptr, shape.raw, subShapeId, &childIndex, &partTag, &materialId
		))
		return SubShapeDecodeReport(childIndex: childIndex, partTag: partTag, materialId: materialId)
	}

	func setCompoundChildEnabled(
		_ compound: Handle, childIndex: UInt32, enabled: Bool
	) throws(BoilError) {
		try BoilError.check(boil_shape_set_compound_child_enabled(ptr, compound.raw, childIndex, enabled))
	}

	func createOffsetComShape(child: Handle, comOffset: Vec3f) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_shape_create_offset_com(ptr, child.raw, comOffset.raw, &h))
		return Handle(h)
	}

	func createScaledShape(child: Handle, scale: Vec3f) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_shape_create_scaled(ptr, child.raw, scale.raw, &h))
		return Handle(h)
	}

	func createTransformedShape(
		child: Handle, localPos: Vec3f, localRot: Quatf
	) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_shape_create_transformed(ptr, child.raw, localPos.raw, localRot.raw, &h))
		return Handle(h)
	}

	@discardableResult
	func destroyShape(_ shape: Handle) -> Bool {
		boil_shape_destroy(ptr, shape.raw)
	}

	// MARK: - Materials

	func registerMaterial(_ desc: MaterialDesc) throws(BoilError) -> UInt32 {
		var raw = desc.raw
		var id: UInt32 = 0
		try BoilError.check(boil_material_register(ptr, &raw, &id))
		return id
	}

	func setMaterialRollingSpin(
		materialId: UInt32, frictionRolling: Float, frictionSpin: Float
	) throws(BoilError) {
		try BoilError.check(boil_material_set_rolling_spin(ptr, materialId, frictionRolling, frictionSpin))
	}

	// MARK: - Bodies

	func createBody(_ desc: BodyDesc) throws(BoilError) -> Handle {
		var c = desc.toRaw()
		var h = BoilHandle()
		try BoilError.check(boil_body_create(ptr, &c, &h))
		return Handle(h)
	}

	func createBodiesBatch(_ descs: [BodyDesc]) throws(BoilError) -> [Handle] {
		if descs.isEmpty { return [] }
		let rawDescs = descs.map { $0.toRaw() }
		var rawOut = [BoilHandle](repeating: Handle.invalid.raw, count: rawDescs.count)
		let st = rawDescs.withUnsafeBufferPointer { dBuf in
			rawOut.withUnsafeMutableBufferPointer { oBuf in
				boil_body_create_batch(ptr, dBuf.baseAddress, dBuf.count, oBuf.baseAddress)
			}
		}
		try BoilError.check(st)
		return rawOut.map(Handle.init)
	}

	@discardableResult
	func destroyBody(_ body: Handle) -> Bool {
		boil_body_destroy(ptr, body.raw)
	}

	@discardableResult
	func destroyBodiesBatch(_ bodies: [Handle], quietNoWake: Bool = false) -> UInt32 {
		if bodies.isEmpty || bodies.count > Int(UInt32.max) { return 0 }
		let rawBodies = bodies.map(\.raw)
		var destroyed: UInt32 = 0
		let st = rawBodies.withUnsafeBufferPointer { buf in
			boil_body_destroy_batch(ptr, buf.baseAddress, UInt32(buf.count), quietNoWake, &destroyed)
		}
		return st == BOIL_OK ? destroyed : 0
	}

	func isBodyAlive(_ body: Handle) -> Bool {
		boil_body_is_alive(ptr, body.raw)
	}

	func bodyPose(_ body: Handle) throws(BoilError) -> WorldPose {
		var p = BoilWorldPose()
		try BoilError.check(boil_body_get_pose(ptr, body.raw, &p))
		return WorldPose(p)
	}

	func setBodyPose(_ body: Handle, pose: WorldPose, activate: Bool = true) throws(BoilError) {
		try BoilError.check(boil_body_set_pose(ptr, body.raw, pose.raw, activate))
	}

	func bodyVelocity(_ body: Handle) throws(BoilError) -> (linear: Vec3d, angular: Vec3d) {
		var lin = BoilVec3d()
		var ang = BoilVec3d()
		try BoilError.check(boil_body_get_velocity(ptr, body.raw, &lin, &ang))
		return (linear: Vec3d(lin), angular: Vec3d(ang))
	}

	func setBodyVelocity(
		_ body: Handle, linear: Vec3d, angular: Vec3d, activate: Bool = true
	) throws(BoilError) {
		try BoilError.check(boil_body_set_velocity(ptr, body.raw, linear.raw, angular.raw, activate))
	}

	func applyForce(_ body: Handle, force: Vec3d) throws(BoilError) {
		try BoilError.check(boil_body_apply_force(ptr, body.raw, force.raw))
	}

	func applyForceAtOffset(_ body: Handle, forceWorld: Vec3d, localOffset: Vec3d) throws(BoilError) {
		try BoilError.check(boil_body_apply_force_at_offset(ptr, body.raw, forceWorld.raw, localOffset.raw))
	}

	func applyTorque(_ body: Handle, torque: Vec3d) throws(BoilError) {
		try BoilError.check(boil_body_apply_torque(ptr, body.raw, torque.raw))
	}

	func applyImpulse(_ body: Handle, impulse: Vec3d) throws(BoilError) {
		try BoilError.check(boil_body_apply_impulse(ptr, body.raw, impulse.raw))
	}

	func applyImpulseAtOffset(_ body: Handle, impulse: Vec3d, localOffset: Vec3d) throws(BoilError) {
		try BoilError.check(boil_body_apply_impulse_at_offset(ptr, body.raw, impulse.raw, localOffset.raw))
	}

	func setBodyMotionType(
		_ body: Handle,
		motionType: MotionType,
		massIfDynamic: Float = 1.0,
		inertiaIfDynamic: Vec3f = Vec3f(x: 1.0, y: 1.0, z: 1.0)
	) throws(BoilError) {
		try BoilError.check(boil_body_set_motion_type(ptr, body.raw, motionType.raw, massIfDynamic, inertiaIfDynamic.raw))
	}

	func setBodyShape(_ body: Handle, shape: Handle) throws(BoilError) {
		try BoilError.check(boil_body_set_shape(ptr, body.raw, shape.raw))
	}

	func setBodyActive(_ body: Handle, active: Bool) throws(BoilError) {
		try BoilError.check(boil_body_set_active(ptr, body.raw, active))
	}

	func isBodyActive(_ body: Handle) -> Bool {
		boil_body_is_active(ptr, body.raw)
	}

	func setBodyCanSleep(_ body: Handle, canSleep: Bool) throws(BoilError) {
		try BoilError.check(boil_body_set_can_sleep(ptr, body.raw, canSleep))
	}

	func setBodyIsSensor(_ body: Handle, isSensor: Bool) throws(BoilError) {
		try BoilError.check(boil_body_set_is_sensor(ptr, body.raw, isSensor))
	}

	func setBodyCollisionGroup(
		_ body: Handle, group: UInt32, subgroup: UInt32 = 0
	) throws(BoilError) {
		try BoilError.check(boil_body_set_collision_group(ptr, body.raw, group, subgroup))
	}

	func configureCollisionGroup(_ group: UInt32, enableSubgroups: Bool = true) throws(BoilError) {
		try BoilError.check(boil_collision_group_configure(ptr, group, enableSubgroups))
	}

	func setCollisionGroupPair(
		_ group: UInt32,
		subgroupA: UInt32,
		subgroupB: UInt32,
		collide: Bool
	) throws(BoilError) {
		try BoilError.check(boil_collision_group_set_pair(ptr, group, subgroupA, subgroupB, collide))
	}

	func setCollisionGroupIgnoreSubgroup(
		_ group: UInt32,
		subgroup: UInt32,
		ignored: Bool
	) throws(BoilError) {
		try BoilError.check(boil_collision_group_ignore_subgroup(ptr, group, subgroup, ignored))
	}

	func releaseCollisionGroup(_ group: UInt32) throws(BoilError) {
		try BoilError.check(boil_collision_group_release(ptr, group))
	}

	func setBodyDofMask(_ body: Handle, mask: DofMask) throws(BoilError) {
		try BoilError.check(boil_body_set_dof_mask(ptr, body.raw, mask.rawValue))
	}

	func setBodySolverOverrides(
		_ body: Handle,
		minVelocityIters: UInt8,
		minPositionIters: UInt8,
		minSubsteps: UInt8
	) throws(BoilError) {
		try BoilError.check(boil_body_set_solver_overrides(ptr, body.raw, minVelocityIters, minPositionIters, minSubsteps))
	}

	func setBodyMassPropsConserving(
		_ body: Handle,
		newMass: Float,
		newInertiaDiag: Vec3f,
		comShiftLocal: Vec3d = .zero
	) throws(BoilError) {
		try BoilError.check(boil_body_set_mass_props_conserving(ptr, body.raw, newMass, newInertiaDiag.raw, comShiftLocal.raw))
	}

	func setBodyMassPropsEx(
		_ body: Handle,
		newMass: Float,
		comShiftLocal: Vec3d = .zero,
		ixx: Float,
		iyy: Float,
		izz: Float,
		ixy: Float = 0,
		ixz: Float = 0,
		iyz: Float = 0,
		mode: MassUpdateMode = .galileanFuelBurn
	) throws(BoilError) {
		try BoilError.check(boil_body_set_mass_props_ex(
			ptr, body.raw, newMass, comShiftLocal.raw, ixx, iyy, izz, ixy, ixz, iyz, mode.rawValue
		))
	}

	func setBodyInertiaTensor3x3(
		_ body: Handle,
		ixx: Float, iyy: Float, izz: Float,
		ixy: Float, ixz: Float, iyz: Float
	) throws(BoilError) {
		try BoilError.check(boil_body_set_inertia_tensor_3x3(ptr, body.raw, ixx, iyy, izz, ixy, ixz, iyz))
	}

	func setBodyInternalAngularMomentum(_ body: Handle, localL: Vec3d) throws(BoilError) {
		try BoilError.check(boil_body_set_internal_angular_momentum(ptr, body.raw, localL.raw))
	}

	func bodyInternalAngularMomentum(_ body: Handle) throws(BoilError) -> Vec3d {
		var out = BoilVec3d()
		try BoilError.check(boil_body_get_internal_angular_momentum(ptr, body.raw, &out))
		return Vec3d(out)
	}

	func setBodyThermalAblation(
		_ body: Handle,
		enabled: Bool,
		noseRadiusMeters: Float,
		areaM2: Float,
		ablationTempK: Float,
		heatOfAblation: Float,
		specificHeat: Float,
		emissivity: Float,
		minDryMassKg: Float
	) throws(BoilError) {
		try BoilError.check(boil_body_set_thermal_ablation(
			ptr, body.raw, enabled, noseRadiusMeters, areaM2, ablationTempK,
			heatOfAblation, specificHeat, emissivity, minDryMassKg
		))
	}

	func bodyThermalState(_ body: Handle) throws(BoilError) -> BodyThermalState {
		var out = BoilBodyThermalState()
		try BoilError.check(boil_body_get_thermal_state(ptr, body.raw, &out))
		return BodyThermalState(out)
	}

	func ejectBodyMass(
		_ body: Handle, massKg: Double, localOffset: Vec3d, exhaustVelocityWorld: Vec3d
	) throws(BoilError) {
		try BoilError.check(boil_body_eject_mass(ptr, body.raw, massKg, localOffset.raw, exhaustVelocityWorld.raw))
	}

	func captureBodyMass(
		_ body: Handle, massKg: Double, localOffset: Vec3d, packetVelocityWorld: Vec3d
	) throws(BoilError) {
		try BoilError.check(boil_body_capture_mass(ptr, body.raw, massKg, localOffset.raw, packetVelocityWorld.raw))
	}

	func splitBodyConserving(
		_ parent: Handle,
		massFractionA: Double,
		localOffsetA: Vec3d,
		separationImpulseWorld: Vec3d,
		shapeA: Handle,
		shapeB: Handle
	) throws(BoilError) -> (childA: Handle, childB: Handle) {
		var a = BoilHandle()
		var b = BoilHandle()
		try BoilError.check(boil_body_split_conserving(
			ptr, parent.raw, massFractionA, localOffsetA.raw, separationImpulseWorld.raw,
			shapeA.raw, shapeB.raw, &a, &b
		))
		return (childA: Handle(a), childB: Handle(b))
	}

	func weldBodiesConserving(bodyA: Handle, bodyB: Handle, weldedShape: Handle) throws(BoilError) {
		try BoilError.check(boil_body_weld_conserving(ptr, bodyA.raw, bodyB.raw, weldedShape.raw))
	}

	func bodyProperTime(_ body: Handle) throws(BoilError) -> Double {
		var out: Double = 0
		try BoilError.check(boil_body_get_proper_time(ptr, body.raw, &out))
		return out
	}

	func bodyMassProps(_ body: Handle) throws(BoilError) -> BodyMassPropsReport {
		var report = BoilBodyMassPropsReport()
		try BoilError.check(boil_body_get_mass_props(ptr, body.raw, &report))
		return BodyMassPropsReport(report)
	}

	func bodyBounds(_ body: Handle) throws(BoilError) -> WorldBounds {
		var bounds = BoilWorldBounds()
		try BoilError.check(boil_body_get_bounds(ptr, body.raw, &bounds))
		return WorldBounds(bounds)
	}

	func computeShapeMassProps(_ shape: Handle, densityKgM3: Float) throws(BoilError) -> ShapeMassPropsReport {
		var report = BoilShapeMassPropsReport()
		try BoilError.check(boil_shape_compute_mass_props(ptr, shape.raw, densityKgM3, &report))
		return ShapeMassPropsReport(report)
	}
}
