// Boil Physics Engine — Swift 6 Joints & Constraints
// SPDX-License-Identifier: MIT

import BoilC

/// Constraint joint archetype mirroring `boil::JointKind`.
public enum JointKind: UInt8, Sendable {
	case fixed = 0
	case point = 1
	case distance = 2
	case hinge = 3
	case slider = 4
	case cone = 5
	case swingTwist = 6
	case sixDof = 7
	case gear = 8
	case rackAndPinion = 9
	case pulley = 10
	case path = 11
}

/// Joint motor control mode mirroring `boil::JointMotorMode`.
public enum JointMotorMode: UInt8, Sendable {
	case off = 0
	case velocity = 1
	case position = 2
}

/// Joint 6-DOF lock mask (bit = 1 means LOCKED; distinct from `DofMask` where bit = 1 means FREE).
public struct JointDofLockMask: OptionSet, Sendable {
	public let rawValue: UInt8

	public init(rawValue: UInt8) { self.rawValue = rawValue }

	public static let tx = JointDofLockMask(rawValue: 1 << 0)
	public static let ty = JointDofLockMask(rawValue: 1 << 1)
	public static let tz = JointDofLockMask(rawValue: 1 << 2)
	public static let rx = JointDofLockMask(rawValue: 1 << 3)
	public static let ry = JointDofLockMask(rawValue: 1 << 4)
	public static let rz = JointDofLockMask(rawValue: 1 << 5)
	public static let none: JointDofLockMask = []
	public static let all = JointDofLockMask(rawValue: 0x3F)
}

/// Joint creation descriptor mirroring `BoilJointDesc`.
public struct JointDesc: Sendable {
	public var kind: JointKind
	public var bodyA: Handle
	public var bodyB: Handle
	public var localPosA: Vec3f
	public var localPosB: Vec3f
	public var localAxisA: Vec3f
	public var localAxisB: Vec3f
	public var localNormalA: Vec3f
	public var localNormalB: Vec3f
	public var refRelRot: Quatf
	public var minLimit: Float
	public var maxLimit: Float
	public var twistMin: Float
	public var twistMax: Float
	public var ratio: Float
	public var frequencyHz: Float
	public var dampingRatio: Float
	public var motorMode: JointMotorMode
	public var motorTarget: Float
	public var motorKp: Float
	public var motorKd: Float
	public var motorMaxEffort: Float
	public var breakForce: Float
	public var breakTorque: Float
	public var dofLockedMask: JointDofLockMask
	public var hasLimits: Bool
	public var worldAnchor: WorldPos
	public var hasWorldAnchor: Bool
	public var fixedPointA: WorldPos
	public var fixedPointB: WorldPos
	public var hasFixedPoints: Bool
	public var pathP0: Vec3f
	public var pathP1: Vec3f
	public var pathIsArc: Bool

	public init(
		kind: JointKind = .fixed,
		bodyA: Handle = .invalid,
		bodyB: Handle = .invalid,
		localPosA: Vec3f = .zero,
		localPosB: Vec3f = .zero,
		localAxisA: Vec3f = Vec3f(x: 1, y: 0, z: 0),
		localAxisB: Vec3f = Vec3f(x: 1, y: 0, z: 0),
		localNormalA: Vec3f = Vec3f(x: 0, y: 1, z: 0),
		localNormalB: Vec3f = Vec3f(x: 0, y: 1, z: 0),
		refRelRot: Quatf = .identity,
		minLimit: Float = 0,
		maxLimit: Float = 0,
		twistMin: Float = -.pi,
		twistMax: Float = .pi,
		ratio: Float = 1,
		frequencyHz: Float = 0,
		dampingRatio: Float = 0,
		motorMode: JointMotorMode = .off,
		motorTarget: Float = 0,
		motorKp: Float = 0,
		motorKd: Float = 0,
		motorMaxEffort: Float = 1.0e20,
		breakForce: Float = 1.0e30,
		breakTorque: Float = 1.0e30,
		dofLockedMask: JointDofLockMask = .all,
		hasLimits: Bool = false,
		worldAnchor: WorldPos = .origin,
		hasWorldAnchor: Bool = false,
		fixedPointA: WorldPos = .origin,
		fixedPointB: WorldPos = .origin,
		hasFixedPoints: Bool = false,
		pathP0: Vec3f = .zero,
		pathP1: Vec3f = .zero,
		pathIsArc: Bool = false
	) {
		self.kind = kind
		self.bodyA = bodyA
		self.bodyB = bodyB
		self.localPosA = localPosA
		self.localPosB = localPosB
		self.localAxisA = localAxisA
		self.localAxisB = localAxisB
		self.localNormalA = localNormalA
		self.localNormalB = localNormalB
		self.refRelRot = refRelRot
		self.minLimit = minLimit
		self.maxLimit = maxLimit
		self.twistMin = twistMin
		self.twistMax = twistMax
		self.ratio = ratio
		self.frequencyHz = frequencyHz
		self.dampingRatio = dampingRatio
		self.motorMode = motorMode
		self.motorTarget = motorTarget
		self.motorKp = motorKp
		self.motorKd = motorKd
		self.motorMaxEffort = motorMaxEffort
		self.breakForce = breakForce
		self.breakTorque = breakTorque
		self.dofLockedMask = dofLockedMask
		self.hasLimits = hasLimits
		self.worldAnchor = worldAnchor
		self.hasWorldAnchor = hasWorldAnchor
		self.fixedPointA = fixedPointA
		self.fixedPointB = fixedPointB
		self.hasFixedPoints = hasFixedPoints
		self.pathP0 = pathP0
		self.pathP1 = pathP1
		self.pathIsArc = pathIsArc
	}

	func toRaw() -> BoilJointDesc {
		var c = boil_joint_desc_default()
		c.kind = kind.rawValue
		c.body_a = bodyA.raw
		c.body_b = bodyB.raw
		c.local_pos_a = localPosA.raw
		c.local_pos_b = localPosB.raw
		c.local_axis_a = localAxisA.raw
		c.local_axis_b = localAxisB.raw
		c.local_normal_a = localNormalA.raw
		c.local_normal_b = localNormalB.raw
		c.ref_rel_rot = refRelRot.raw
		c.min_limit = minLimit
		c.max_limit = maxLimit
		c.twist_min = twistMin
		c.twist_max = twistMax
		c.ratio = ratio
		c.frequency_hz = frequencyHz
		c.damping_ratio = dampingRatio
		c.motor_mode = motorMode.rawValue
		c.motor_target = motorTarget
		c.motor_kp = motorKp
		c.motor_kd = motorKd
		c.motor_max_effort = motorMaxEffort
		c.break_force = breakForce
		c.break_torque = breakTorque
		c.dof_locked_mask = dofLockedMask.rawValue
		c.has_limits = hasLimits
		c.world_anchor = worldAnchor.raw
		c.has_world_anchor = hasWorldAnchor
		c.fixed_point_a = fixedPointA.raw
		c.fixed_point_b = fixedPointB.raw
		c.has_fixed_points = hasFixedPoints
		c.path_p0 = pathP0.raw
		c.path_p1 = pathP1.raw
		c.path_is_arc = pathIsArc
		return c
	}
}

/// Scalar reaction impulse magnitudes returned by `BoilWorld.jointReaction(_:)`.
public struct JointReaction: Sendable {
	public let linearImpulse: Float
	public let angularImpulse: Float
}

/// Extended joint reaction, motor work, and overload report mirroring `BoilJointReactionEx`.
public struct JointReactionEx: Sendable {
	public let linearImpulse: Float
	public let angularImpulse: Float
	public let broken: Bool
	public let motorWorkJoules: Float
	public let positiveMotorWorkJoules: Float
	public let linearImpulseVec: Vec3f
	public let angularImpulseVec: Vec3f
	public let peakSubstepImpulse: Float
	public let overloadFraction: Float
	public let yieldWorkJoules: Float
	public let solved: Bool

	init(_ c: BoilJointReactionEx) {
		self.linearImpulse = c.linear_impulse
		self.angularImpulse = c.angular_impulse
		self.broken = c.broken
		self.motorWorkJoules = c.motor_work_joules
		self.positiveMotorWorkJoules = c.positive_motor_work_joules
		self.linearImpulseVec = Vec3f(c.linear_impulse_vec)
		self.angularImpulseVec = Vec3f(c.angular_impulse_vec)
		self.peakSubstepImpulse = c.peak_substep_impulse
		self.overloadFraction = c.overload_fraction
		self.yieldWorkJoules = c.yield_work_joules
		self.solved = c.solved
	}
}

/// Per-DOF joint motor impulse and work telemetry `[Tx, Ty, Tz, Rx, Ry, Rz]` mirroring `BoilJointDofMotorTelemetry`.
public struct JointDofMotorTelemetry: Sendable, Equatable {
	public let impulse: [Float]
	public let workJoules: [Float]
	public let positiveWorkJoules: [Float]
	public let impulseSqOverDt: [Float]
	public let solved: Bool

	init(_ c: BoilJointDofMotorTelemetry) {
		self.impulse = [c.impulse.0, c.impulse.1, c.impulse.2, c.impulse.3, c.impulse.4, c.impulse.5]
		self.workJoules = [c.work_joules.0, c.work_joules.1, c.work_joules.2, c.work_joules.3, c.work_joules.4, c.work_joules.5]
		self.positiveWorkJoules = [
			c.positive_work_joules.0, c.positive_work_joules.1, c.positive_work_joules.2,
			c.positive_work_joules.3, c.positive_work_joules.4, c.positive_work_joules.5,
		]
		self.impulseSqOverDt = [
			c.impulse_sq_over_dt.0, c.impulse_sq_over_dt.1, c.impulse_sq_over_dt.2,
			c.impulse_sq_over_dt.3, c.impulse_sq_over_dt.4, c.impulse_sq_over_dt.5,
		]
		self.solved = c.solved
	}
}

public extension BoilWorld {
	/// Create a constraint joint between two bodies (or one body and the world anchor).
	func createJoint(_ desc: JointDesc) throws(BoilError) -> Handle {
		var c = desc.toRaw()
		var h = BoilHandle()
		try BoilError.check(boil_joint_create(ptr, &c, &h))
		return Handle(h)
	}

	@discardableResult
	func destroyJoint(_ joint: Handle) -> Bool {
		boil_joint_destroy(ptr, joint.raw)
	}

	/// Total live constraint joints in the world.
	var jointCount: UInt32 { boil_world_joint_count(ptr) }

	func isJointBroken(_ joint: Handle) -> Bool {
		boil_joint_is_broken(ptr, joint.raw)
	}

	func jointReaction(_ joint: Handle) throws(BoilError) -> JointReaction {
		var lin: Float = 0
		var ang: Float = 0
		try BoilError.check(boil_joint_get_reaction(ptr, joint.raw, &lin, &ang))
		return JointReaction(linearImpulse: lin, angularImpulse: ang)
	}

	func jointReactionEx(_ joint: Handle) throws(BoilError) -> JointReactionEx {
		var r = BoilJointReactionEx()
		try BoilError.check(boil_joint_get_reaction_ex(ptr, joint.raw, &r))
		return JointReactionEx(r)
	}

	func jointDofMotorTelemetry(_ joint: Handle) throws(BoilError) -> JointDofMotorTelemetry {
		var telemetry = BoilJointDofMotorTelemetry()
		try BoilError.check(boil_joint_get_dof_motor_telemetry(ptr, joint.raw, &telemetry))
		return JointDofMotorTelemetry(telemetry)
	}

	func setJointEnabled(_ joint: Handle, enabled: Bool) throws(BoilError) {
		try BoilError.check(boil_joint_set_enabled(ptr, joint.raw, enabled))
	}

	func isJointEnabled(_ joint: Handle) -> Bool {
		boil_joint_is_enabled(ptr, joint.raw)
	}

	func setJointMotor(
		_ joint: Handle, mode: JointMotorMode, target: Float, maxEffort: Float
	) throws(BoilError) {
		try BoilError.check(boil_joint_set_motor(ptr, joint.raw, mode.rawValue, target, maxEffort))
	}

	func setJointDofMotor(
		_ joint: Handle,
		dofIndex: UInt32,
		mode: JointMotorMode,
		target: Float,
		maxEffort: Float,
		kp: Float,
		kd: Float
	) throws(BoilError) {
		try BoilError.check(boil_joint_set_dof_motor(ptr, joint.raw, dofIndex, mode.rawValue, target, maxEffort, kp, kd))
	}

	func setJointLimits(
		_ joint: Handle, hasLimits: Bool, minLimit: Float, maxLimit: Float
	) throws(BoilError) {
		try BoilError.check(boil_joint_set_limits(ptr, joint.raw, hasLimits, minLimit, maxLimit))
	}

	func setJointFatigueYield(
		_ joint: Handle,
		fatigueThresholdN: Float,
		fatigueDecayRate: Float,
		yieldForceN: Float
	) throws(BoilError) {
		try BoilError.check(boil_joint_set_fatigue_yield(
			ptr, joint.raw, fatigueThresholdN, fatigueDecayRate, yieldForceN
		))
	}

	func setJointCollideConnected(_ joint: Handle, collideConnected: Bool) throws(BoilError) {
		try BoilError.check(boil_joint_set_collide_connected(ptr, joint.raw, collideConnected))
	}

	func setJointSixDofLimits(
		_ joint: Handle,
		dofLimitedMask: JointDofLockMask,
		dofMin: (Float, Float, Float, Float, Float, Float),
		dofMax: (Float, Float, Float, Float, Float, Float)
	) throws(BoilError) {
		try setJointSixDofLimits(
			joint,
			dofLimitedMask: dofLimitedMask,
			dofMin: [dofMin.0, dofMin.1, dofMin.2, dofMin.3, dofMin.4, dofMin.5],
			dofMax: [dofMax.0, dofMax.1, dofMax.2, dofMax.3, dofMax.4, dofMax.5]
		)
	}

	func setJointSixDofLimits(
		_ joint: Handle,
		dofLimitedMask: JointDofLockMask,
		dofMin: [Float],
		dofMax: [Float]
	) throws(BoilError) {
		guard dofMin.count == 6, dofMax.count == 6 else { throw .invalidArgument }
		let st = dofMin.withUnsafeBufferPointer { minBuf in
			dofMax.withUnsafeBufferPointer { maxBuf in
				boil_joint_set_six_dof_limits(
					ptr, joint.raw, dofLimitedMask.rawValue, minBuf.baseAddress, maxBuf.baseAddress
				)
			}
		}
		try BoilError.check(st)
	}

	func rebindJoint(
		_ joint: Handle,
		newA: Handle,
		newLocalPosA: Vec3f,
		newB: Handle,
		newLocalPosB: Vec3f,
		preserveWarmStart: Bool = true
	) throws(BoilError) {
		try BoilError.check(boil_joint_rebind(
			ptr, joint.raw, newA.raw, newLocalPosA.raw, newB.raw, newLocalPosB.raw, preserveWarmStart
		))
	}

	func rebindJointEx(
		_ joint: Handle,
		newA: Handle,
		newLocalPosA: Vec3f,
		newLocalAxisA: Vec3f,
		newLocalNormalA: Vec3f,
		newB: Handle,
		newLocalPosB: Vec3f,
		newLocalAxisB: Vec3f,
		newLocalNormalB: Vec3f,
		newRefRelRot: Quatf = .identity,
		preserveWarmStart: Bool = true
	) throws(BoilError) {
		try BoilError.check(boil_joint_rebind_ex(
			ptr,
			joint.raw,
			newA.raw,
			newLocalPosA.raw,
			newLocalAxisA.raw,
			newLocalNormalA.raw,
			newB.raw,
			newLocalPosB.raw,
			newLocalAxisB.raw,
			newLocalNormalB.raw,
			newRefRelRot.raw,
			preserveWarmStart
		))
	}
}
