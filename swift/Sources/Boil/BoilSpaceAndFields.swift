// Boil Physics Engine — Swift 6 Gravity, Reference Frames, Orbital Rails, Relativity, EM & Thermal Fields
// SPDX-License-Identifier: MIT

import BoilC

/// World-space kinematics of a reference frame mirroring `BoilFrameWorldState`.
public struct FrameWorldState: Sendable, Equatable {
	public let origin: WorldPos
	public let linearVelocity: Vec3d
	public let linearAcceleration: Vec3d
	public let rotation: Quatd
	public let angularVelocity: Vec3d
	public let angularAcceleration: Vec3d

	public init(
		origin: WorldPos = .origin,
		linearVelocity: Vec3d = .zero,
		linearAcceleration: Vec3d = .zero,
		rotation: Quatd = .identity,
		angularVelocity: Vec3d = .zero,
		angularAcceleration: Vec3d = .zero
	) {
		self.origin = origin
		self.linearVelocity = linearVelocity
		self.linearAcceleration = linearAcceleration
		self.rotation = rotation
		self.angularVelocity = angularVelocity
		self.angularAcceleration = angularAcceleration
	}

	init(_ c: BoilFrameWorldState) {
		self.init(
			origin: WorldPos(c.origin),
			linearVelocity: Vec3d(c.linear_velocity),
			linearAcceleration: Vec3d(c.linear_acceleration),
			rotation: Quatd(c.rotation),
			angularVelocity: Vec3d(c.angular_velocity),
			angularAcceleration: Vec3d(c.angular_acceleration)
		)
	}
}

/// Two-body Keplerian orbital elements mirroring `BoilKeplerElements`.
public struct KeplerElements: Sendable, Equatable {
	public let semiMajorAxis: Double
	public let eccentricity: Double
	public let inclinationRad: Double
	public let periapsisR: Double
	public let apoapsisR: Double
	public let periodS: Double
	public let specificEnergy: Double

	public init(
		semiMajorAxis: Double,
		eccentricity: Double,
		inclinationRad: Double,
		periapsisR: Double,
		apoapsisR: Double,
		periodS: Double,
		specificEnergy: Double
	) {
		self.semiMajorAxis = semiMajorAxis
		self.eccentricity = eccentricity
		self.inclinationRad = inclinationRad
		self.periapsisR = periapsisR
		self.apoapsisR = apoapsisR
		self.periodS = periodS
		self.specificEnergy = specificEnergy
	}

	init(_ c: BoilKeplerElements) {
		self.init(
			semiMajorAxis: c.semi_major_axis,
			eccentricity: c.eccentricity,
			inclinationRad: c.inclination_rad,
			periapsisR: c.periapsis_r,
			apoapsisR: c.apoapsis_r,
			periodS: c.period_s,
			specificEnergy: c.specific_energy
		)
	}
}

/// Two-body orbital coast snapshot mirroring `BoilFrozenCoastState`.
public struct FrozenCoastState: Sendable {
	public var primaryPos: WorldPos
	public var primaryVel: Vec3d
	public var relPos: Vec3d
	public var relVel: Vec3d
	public var rotation: Quatd
	public var angularVelocity: Vec3d

	public init(
		primaryPos: WorldPos = .origin,
		primaryVel: Vec3d = .zero,
		relPos: Vec3d = .zero,
		relVel: Vec3d = .zero,
		rotation: Quatd = .identity,
		angularVelocity: Vec3d = .zero
	) {
		self.primaryPos = primaryPos
		self.primaryVel = primaryVel
		self.relPos = relPos
		self.relVel = relVel
		self.rotation = rotation
		self.angularVelocity = angularVelocity
	}

	init(_ c: BoilFrozenCoastState) {
		self.init(
			primaryPos: WorldPos(c.primary_pos),
			primaryVel: Vec3d(c.primary_vel),
			relPos: Vec3d(c.rel_pos),
			relVel: Vec3d(c.rel_vel),
			rotation: Quatd(c.rotation),
			angularVelocity: Vec3d(c.angular_velocity)
		)
	}

	var raw: BoilFrozenCoastState {
		BoilFrozenCoastState(
			primary_pos: primaryPos.raw,
			primary_vel: primaryVel.raw,
			rel_pos: relPos.raw,
			rel_vel: relVel.raw,
			rotation: rotation.raw,
			angular_velocity: angularVelocity.raw
		)
	}
}

/// Electromagnetic material parameters for a rigid body mirroring `BoilEmBodyDesc`.
public struct EmBodyDesc: Sendable {
	public var body: Handle
	public var chargeC: Double
	public var magneticDipoleLocal: Vec3f
	public var eddyConductivity: Double

	public init(
		body: Handle,
		chargeC: Double = 0,
		magneticDipoleLocal: Vec3f = .zero,
		eddyConductivity: Double = 0
	) {
		self.body = body
		self.chargeC = chargeC
		self.magneticDipoleLocal = magneticDipoleLocal
		self.eddyConductivity = eddyConductivity
	}

	var raw: BoilEmBodyDesc {
		BoilEmBodyDesc(
			body: body.raw,
			charge_c: chargeC,
			magnetic_dipole_local: magneticDipoleLocal.raw,
			eddy_conductivity: eddyConductivity
		)
	}
}

/// Radiative/conductive thermal body descriptor mirroring `BoilThermalBodyDesc`.
public struct ThermalBodyDesc: Sendable {
	public var body: Handle
	public var heatCapacityJK: Double
	public var emissivity: Double
	public var absorptivity: Double
	public var reflectivity: Double
	public var radiativeAreaM2: Double
	public var sailAreaM2: Double
	public var sailNormalLocal: Vec3f
	public var conductivityWK: Double
	public var temperatureK: Double
	public var skidHeatingFraction: Double

	public init(
		body: Handle,
		heatCapacityJK: Double = 5000.0,
		emissivity: Double = 0.85,
		absorptivity: Double = 0.85,
		reflectivity: Double = 0.0,
		radiativeAreaM2: Double = 1.0,
		sailAreaM2: Double = 0.0,
		sailNormalLocal: Vec3f = Vec3f(x: 0, y: 1, z: 0),
		conductivityWK: Double = 0.0,
		temperatureK: Double = 293.15,
		skidHeatingFraction: Double = 0.5
	) {
		self.body = body
		self.heatCapacityJK = heatCapacityJK
		self.emissivity = emissivity
		self.absorptivity = absorptivity
		self.reflectivity = reflectivity
		self.radiativeAreaM2 = radiativeAreaM2
		self.sailAreaM2 = sailAreaM2
		self.sailNormalLocal = sailNormalLocal
		self.conductivityWK = conductivityWK
		self.temperatureK = temperatureK
		self.skidHeatingFraction = skidHeatingFraction
	}

	func toRaw() -> BoilThermalBodyDesc {
		var c = boil_thermal_body_desc_default()
		c.body = body.raw
		c.heat_capacity_j_k = heatCapacityJK
		c.emissivity = emissivity
		c.absorptivity = absorptivity
		c.reflectivity = reflectivity
		c.radiative_area_m2 = radiativeAreaM2
		c.sail_area_m2 = sailAreaM2
		c.sail_normal_local = sailNormalLocal.raw
		c.conductivity_w_k = conductivityWK
		c.temperature_k = temperatureK
		c.skid_heating_fraction = skidHeatingFraction
		return c
	}
}

public extension BoilWorld {
	// MARK: - Gravity

	func setUniformGravity(_ gravity: Vec3d) {
		boil_world_set_uniform_gravity(ptr, gravity.raw)
	}

	func addGravitySource(
		center: WorldPos,
		muGM: Double,
		surfaceRadius: Double,
		softening: Double = 0
	) throws(BoilError) -> UInt32 {
		var id: UInt32 = 0
		try BoilError.check(boil_gravity_add_source(ptr, center.raw, muGM, surfaceRadius, softening, &id))
		return id
	}

	func addGravitySourceEx(
		center: WorldPos,
		muGM: Double,
		surfaceRadius: Double,
		softening: Double = 0,
		j2: Double = 0,
		equatorialRadius: Double = 0,
		spinAxis: Vec3d = Vec3d(x: 0, y: 1, z: 0),
		ownerBody: Handle = .invalid
	) throws(BoilError) -> UInt32 {
		var id: UInt32 = 0
		try BoilError.check(boil_gravity_add_source_ex(
			ptr, center.raw, muGM, surfaceRadius, softening,
			j2, equatorialRadius, spinAxis.raw, ownerBody.raw, &id
		))
		return id
	}

	func clearGravitySources() {
		boil_gravity_clear_sources(ptr)
	}

	func setGravitySourceActive(id: UInt32, active: Bool) throws(BoilError) {
		try BoilError.check(boil_gravity_set_source_active(ptr, id, active))
	}

	func setGravitySourceCenter(id: UInt32, center: WorldPos) throws(BoilError) {
		try BoilError.check(boil_gravity_set_source_center(ptr, id, center.raw))
	}

	func sampleGravity(at position: WorldPos) -> Vec3d {
		Vec3d(boil_gravity_sample(ptr, position.raw))
	}

	// MARK: - Reference Frames

	func createFrame(
		parent: Handle = .invalid,
		localOrigin: WorldPos = .origin,
		localVelocity: Vec3d = .zero,
		localAcceleration: Vec3d = .zero,
		localRotation: Quatd = .identity,
		localOmega: Vec3d = .zero,
		localAlpha: Vec3d = .zero
	) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_frame_create(
			ptr, parent.raw, localOrigin.raw, localVelocity.raw, localAcceleration.raw,
			localRotation.raw, localOmega.raw, localAlpha.raw, &h
		))
		return Handle(h)
	}

	func destroyFrame(_ frame: Handle) throws(BoilError) {
		try BoilError.check(boil_frame_destroy(ptr, frame.raw))
	}

	func reparentFrame(_ child: Handle, newParent: Handle) throws(BoilError) {
		try BoilError.check(boil_frame_reparent(ptr, child.raw, newParent.raw))
	}

	func frameWorldState(_ frame: Handle) throws(BoilError) -> FrameWorldState {
		var state = BoilFrameWorldState()
		try BoilError.check(boil_frame_get_world_state(ptr, frame.raw, &state))
		return FrameWorldState(state)
	}

	func setFrameKinematics(
		_ frame: Handle,
		velocity: Vec3d,
		acceleration: Vec3d,
		angularVelocity: Vec3d,
		angularAcceleration: Vec3d
	) throws(BoilError) {
		try BoilError.check(boil_frame_set_kinematics(
			ptr, frame.raw, velocity.raw, acceleration.raw, angularVelocity.raw, angularAcceleration.raw
		))
	}

	// MARK: - Orbital Rails & Relativity

	func freezeToOrbitalRails(
		_ body: Handle,
		primaryPos: WorldPos,
		primaryVel: Vec3d
	) throws(BoilError) -> FrozenCoastState {
		var out = BoilFrozenCoastState()
		try BoilError.check(boil_orbital_freeze_to_rails(ptr, body.raw, primaryPos.raw, primaryVel.raw, &out))
		return FrozenCoastState(out)
	}

	func thawFromOrbitalRails(
		_ body: Handle,
		state: FrozenCoastState,
		dt: Double,
		muGM: Double,
		primaryPosEnd: WorldPos,
		primaryVelEnd: Vec3d
	) throws(BoilError) {
		var rawState = state.raw
		try BoilError.check(boil_orbital_thaw_from_rails(
			ptr, body.raw, &rawState, dt, muGM, primaryPosEnd.raw, primaryVelEnd.raw
		))
	}

	func computeOrbitalElements(
		_ body: Handle,
		primaryPosition: WorldPos,
		primaryVelocity: Vec3d,
		muGM: Double
	) throws(BoilError) -> KeplerElements {
		var out = BoilKeplerElements()
		try BoilError.check(boil_orbital_compute_elements(
			ptr, body.raw, primaryPosition.raw, primaryVelocity.raw, muGM, &out
		))
		return KeplerElements(out)
	}

	func setRelativity(enabled: Bool, speedOfLightMps: Double = 299_792_458.0) throws(BoilError) {
		try BoilError.check(boil_world_set_relativity(ptr, enabled, speedOfLightMps))
	}

	// MARK: - Electromagnetism

	func setEmBody(_ desc: EmBodyDesc) throws(BoilError) {
		var raw = desc.raw
		try BoilError.check(boil_em_set_body(ptr, &raw))
	}

	func addEmFieldRegion(
		center: WorldPos,
		radiusMeters: Double,
		electricE: Vec3d,
		magneticB: Vec3d,
		active: Bool = true
	) throws(BoilError) -> UInt32 {
		var id: UInt32 = 0
		try BoilError.check(boil_em_add_field_region(
			ptr, center.raw, radiusMeters, electricE.raw, magneticB.raw, active, &id
		))
		return id
	}

	func sampleEmField(at position: WorldPos) throws(BoilError) -> (electricE: Vec3d, magneticB: Vec3d) {
		var e = BoilVec3d()
		var b = BoilVec3d()
		try BoilError.check(boil_em_sample_field(ptr, position.raw, &e, &b))
		return (electricE: Vec3d(e), magneticB: Vec3d(b))
	}

	// MARK: - Thermal Radiation, Eclipse & Conduction

	func setThermalBody(_ desc: ThermalBodyDesc) throws(BoilError) {
		var raw = desc.toRaw()
		try BoilError.check(boil_thermal_set_body(ptr, &raw))
	}

	func addThermalStar(
		position: WorldPos,
		luminosityW: Double,
		isDirectional: Bool = false,
		directionUnit: Vec3d = Vec3d(x: 1, y: 0, z: 0),
		directionalIrradianceWM2: Double = 1361.0
	) throws(BoilError) -> UInt32 {
		var id: UInt32 = 0
		try BoilError.check(boil_thermal_add_star(
			ptr, position.raw, luminosityW, isDirectional, directionUnit.raw, directionalIrradianceWM2, &id
		))
		return id
	}

	func addThermalOccluder(
		center: WorldPos,
		radiusMeters: Double,
		owner: Handle = .invalid
	) throws(BoilError) -> UInt32 {
		var id: UInt32 = 0
		try BoilError.check(boil_thermal_add_occluder(ptr, center.raw, radiusMeters, owner.raw, &id))
		return id
	}

	func addThermalLink(bodyA: Handle, bodyB: Handle, conductanceWK: Double) throws(BoilError) {
		try BoilError.check(boil_thermal_add_link(ptr, bodyA.raw, bodyB.raw, conductanceWK))
	}

	func thermalTemperature(_ body: Handle) -> Double {
		boil_thermal_get_temperature(ptr, body.raw)
	}

	func isInEclipse(at position: WorldPos) -> Bool {
		boil_thermal_is_in_eclipse(ptr, position.raw)
	}
}
