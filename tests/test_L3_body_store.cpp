// Boil Physics Engine — Layer 3 BodyStore & MaterialTable Unit Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L3_matter/body_store.hpp"
#include "L3_matter/material_table.hpp"

#include <boil/units.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using boil::BodyHandle;
using boil::ErrorCode;
using boil::kDefaultMaterialId;
using boil::MaterialId;
using boil::math::DQuat;
using boil::math::SimdDVec3;
using boil::math::SimdVec3;
using boil::matter::BodyCreateDesc;
using boil::matter::BodyStore;
using boil::matter::CombinedMaterial;
using boil::matter::kDofAll;
using boil::matter::kDofPlane2D;
using boil::matter::kDofRx;
using boil::matter::kDofRz;
using boil::matter::kDofTx;
using boil::matter::MaterialTable;
using boil::matter::MotionType;
using boil::matter::PhysicsMaterial;
using boil::matter::SpacePos;
using boil::matter::validate_mass_properties;

[[nodiscard]] BodyCreateDesc make_dynamic_desc(
	double mass = 1.0,
	SimdVec3 inertia = SimdVec3(1.0f, 1.0f, 1.0f),
	uint8_t dof = kDofAll) noexcept {
	BodyCreateDesc desc{};
	desc.motion_type = MotionType::Dynamic;
	desc.mass = static_cast<float>(mass);
	desc.inertia_diag = inertia;
	desc.dof_mask = dof;
	desc.linear_damping = 0.0f;
	desc.angular_damping = 0.0f;
	desc.start_active = true;
	return desc;
}

} // namespace

TEST_SUITE("L3_BodyStore") {
	TEST_CASE("MaterialTableDefaultAndSymmetricCombine_CNT20") {
		MaterialTable table;
		CHECK(table.size() == 1u);
		CHECK(table.is_valid(kDefaultMaterialId));
		CHECK(table.get(kDefaultMaterialId).density == doctest::Approx(1000.0f));

		PhysicsMaterial rubber{};
		rubber.friction_static = 0.9f;
		rubber.friction_kinetic = 0.8f;
		rubber.restitution = 0.75f;
		rubber.density = 1100.0f;

		PhysicsMaterial ice{};
		ice.friction_static = 0.04f;
		ice.friction_kinetic = 0.02f;
		ice.restitution = 0.1f;
		ice.density = 917.0f;

		const auto rubber_res = table.register_material(rubber);
		const auto ice_res = table.register_material(ice);
		CHECK(rubber_res.ok());
		CHECK(ice_res.ok());
		if (!rubber_res.ok() || !ice_res.ok()) return;
		const MaterialId mat_a = rubber_res.value();
		const MaterialId mat_b = ice_res.value();
		CHECK(mat_a == 1u);
		CHECK(mat_b == 2u);

		const CombinedMaterial ab = table.combine(mat_a, mat_b);
		const CombinedMaterial ba = table.combine(mat_b, mat_a);
		CHECK(ab == ba);
		CHECK(ab.friction_static == doctest::Approx(std::sqrt(0.9f * 0.04f)));
		CHECK(ab.friction_kinetic == doctest::Approx(std::sqrt(0.8f * 0.02f)));
		CHECK(ab.restitution == doctest::Approx(0.75f));

		PhysicsMaterial invalid{};
		invalid.density = -1.0f;
		CHECK(table.register_material(invalid).error() == ErrorCode::InvalidArgument);
		invalid = PhysicsMaterial{};
		invalid.restitution = 1.5f;
		CHECK(table.register_material(invalid).error() == ErrorCode::InvalidArgument);
		invalid = PhysicsMaterial{};
		invalid.friction_static = std::numeric_limits<float>::quiet_NaN();
		CHECK(table.register_material(invalid).error() == ErrorCode::InvalidArgument);
	}

	TEST_CASE("MassPropertiesValidation_MSP10") {
		const float nan = std::numeric_limits<float>::quiet_NaN();
		const float inf = std::numeric_limits<float>::infinity();

		// Valid dynamic body (including thin plate Ix + Iy == Iz).
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofAll, 5.0f, SimdVec3(2.0f, 3.0f, 5.0f)).ok());
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofAll, 1.0f, SimdVec3(1.0f, 1.0f, 2.0f)).ok());

		// Triangle inequality violations rejected when all 3 rotational DOFs are unlocked.
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofAll, 1.0f, SimdVec3(1.0f, 1.0f, 3.0f)).error() == ErrorCode::InvalidArgument);
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofAll, 1.0f, SimdVec3(5.0f, 1.0f, 1.0f)).error() == ErrorCode::InvalidArgument);
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofAll, 1.0f, SimdVec3(1.0f, 4.0f, 2.0f)).error() == ErrorCode::InvalidArgument);

		// Negative/zero/non-finite mass and inertia rejected.
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofAll, 0.0f, SimdVec3(1.0f, 1.0f, 1.0f)).error() == ErrorCode::InvalidArgument);
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofAll, -2.0f, SimdVec3(1.0f, 1.0f, 1.0f)).error() == ErrorCode::InvalidArgument);
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofAll, nan, SimdVec3(1.0f, 1.0f, 1.0f)).error() == ErrorCode::InvalidArgument);
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofAll, inf, SimdVec3(1.0f, 1.0f, 1.0f)).error() == ErrorCode::InvalidArgument);
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofAll, 1.0f, SimdVec3(1.0f, 0.0f, 1.0f)).error() == ErrorCode::InvalidArgument);
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofAll, 1.0f, SimdVec3(1.0f, -1.0f, 1.0f)).error() == ErrorCode::InvalidArgument);
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofAll, 1.0f, SimdVec3(1.0f, nan, 1.0f)).error() == ErrorCode::InvalidArgument);

		// Locked DOFs bypass irrelevant axes cleanly (DYN-16).
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofTx, 2.0f, SimdVec3(1.0f, 1.0f, 3.0f)).ok());
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofTx, 2.0f, SimdVec3(0.0f, 0.0f, 0.0f)).ok());
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofPlane2D, 2.0f, SimdVec3(0.0f, 0.0f, 4.0f)).ok());
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofRz, 0.0f, SimdVec3(0.0f, 0.0f, 4.0f)).ok());
		CHECK(validate_mass_properties(MotionType::Dynamic, kDofRz, 1.0f, SimdVec3(0.0f, 0.0f, 0.0f)).error() == ErrorCode::InvalidArgument);

		// Static / Kinematic accept arbitrary mass/inertia.
		CHECK(validate_mass_properties(MotionType::Static, kDofAll, 0.0f, SimdVec3(0.0f, 0.0f, 0.0f)).ok());
		CHECK(validate_mass_properties(MotionType::Kinematic, kDofAll, 0.0f, SimdVec3(1.0f, 1.0f, 3.0f)).ok());

		BodyStore store;
		const auto bad = store.create(make_dynamic_desc(1.0, SimdVec3(1.0f, 1.0f, 3.0f)));
		CHECK(!bad.ok());
		CHECK(bad.error() == ErrorCode::InvalidArgument);
		CHECK(store.empty());
	}

	TEST_CASE("GenerationalHandleABAAndSwapRemove10000") {
		BodyStore store;
		constexpr std::size_t kCount = 10'000u;

		std::vector<BodyCreateDesc> descs(kCount);
		std::vector<BodyHandle> handles(kCount);
		for (std::size_t i = 0u; i < kCount; ++i) {
			BodyCreateDesc d = make_dynamic_desc(1.0 + static_cast<double>(i % 7u));
			d.user_data = static_cast<uint64_t>(i + 1u);
			d.start_active = (i % 3u) != 0u;
			d.position = SpacePos::from_dvec3(SimdDVec3(static_cast<double>(i), 0.0, 0.0));
			descs[i] = d;
		}

		const auto batch_res = store.create_batch(descs, handles);
		CHECK(batch_res.ok());
		if (!batch_res.ok()) return;
		CHECK(store.size() == kCount);

		// Verify 64-byte alignment of hot SoA columns.
		CHECK((reinterpret_cast<std::uintptr_t>(store.positions().data()) % 64u) == 0u);
		CHECK((reinterpret_cast<std::uintptr_t>(store.rotations().data()) % 64u) == 0u);
		CHECK((reinterpret_cast<std::uintptr_t>(store.linear_velocities().data()) % 64u) == 0u);
		CHECK((reinterpret_cast<std::uintptr_t>(store.active_slots().data()) % 64u) == 0u);

		// Destroy every even handle and check ABA safety + survivor stability.
		std::vector<BodyHandle> destroyed;
		destroyed.reserve(kCount / 2u);
		for (std::size_t i = 0u; i < kCount; i += 2u) {
			destroyed.push_back(handles[i]);
			CHECK(store.destroy(handles[i]));
			CHECK(!store.is_alive(handles[i]));
			CHECK(store.slot_of(handles[i]) == boil::kInvalidIndex);
			CHECK(!store.destroy(handles[i]));
		}
		CHECK(store.size() == kCount / 2u);

		for (std::size_t i = 1u; i < kCount; i += 2u) {
			CHECK(store.is_alive(handles[i]));
			const uint32_t s = store.slot_of(handles[i]);
			CHECK(s < store.size());
			if (s >= store.size()) continue;
			CHECK(store.handle_at_slot(s) == handles[i]);
			CHECK(store.user_data()[s] == static_cast<uint64_t>(i + 1u));
			CHECK(store.is_active(handles[i]) == ((i % 3u) != 0u));
		}

		// Verify active_slots invariant across every remaining active slot.
		std::size_t expected_active = 0u;
		for (std::size_t i = 1u; i < kCount; i += 2u) {
			if ((i % 3u) != 0u) ++expected_active;
		}
		CHECK(store.active_count() == expected_active);
		for (const uint32_t s : store.active_slots()) {
			CHECK(s < store.size());
			CHECK(store.active_flags()[s] == 1u);
		}

		// Re-allocate 5,000 bodies: slots are reused with incremented generation, old handles stay dead.
		std::vector<BodyHandle> reborn(kCount / 2u);
		for (std::size_t i = 0u; i < kCount / 2u; ++i) {
			const auto res = store.create(make_dynamic_desc(2.0));
			CHECK(res.ok());
			if (!res.ok()) return;
			reborn[i] = res.value();
			CHECK(store.is_alive(reborn[i]));
		}
		for (const BodyHandle old_h : destroyed) {
			CHECK(!store.is_alive(old_h));
		}
		CHECK(store.size() == kCount);

		// Batch validation is atomic.
		std::vector<BodyCreateDesc> mixed = {make_dynamic_desc(1.0), make_dynamic_desc(-5.0)};
		std::vector<BodyHandle> dummy(2u);
		CHECK(store.create_batch(mixed, dummy).error() == ErrorCode::InvalidArgument);
		CHECK(store.size() == kCount);

		// Clear bumps generations so all existing handles expire.
		store.clear();
		CHECK(store.empty());
		CHECK(store.active_count() == 0u);
		CHECK(!store.is_alive(reborn[0]));
		CHECK(!store.is_alive(handles[1]));
	}

	TEST_CASE("MassCaptureAndEjectionConservation_MSP12_MSP13") {
		BodyStore store;

		// MSP-12: 1 kg @ 2 m/s hits 1 kg @ 0 m/s -> 2 kg @ 1 m/s, 1 J kinetic energy lost.
		const auto target_res = store.create(make_dynamic_desc(1.0));
		CHECK(target_res.ok());
		if (!target_res.ok()) return;
		const BodyHandle target = target_res.value();

		const auto cap_res = store.capture_mass_packet(target, 1.0, SimdDVec3(2.0, 0.0, 0.0));
		CHECK(cap_res.ok());
		if (!cap_res.ok()) return;
		const auto cap = cap_res.value();
		const uint32_t ts = store.slot_of(target);
		CHECK(cap.new_mass == doctest::Approx(2.0));
		CHECK(store.inv_masses()[ts] == doctest::Approx(0.5f));
		CHECK(store.linear_velocities()[ts].x() == doctest::Approx(1.0));
		CHECK(store.linear_velocities()[ts].y() == doctest::Approx(0.0));
		CHECK(store.linear_velocities()[ts].z() == doctest::Approx(0.0));
		CHECK(cap.kinetic_energy_delta == doctest::Approx(-1.0));

		// Off-center capture: linear & angular momentum conserved, kinetic energy non-increasing.
		const auto off_cap_body_res = store.create(make_dynamic_desc(1.0, SimdVec3(1.0f, 1.0f, 1.0f)));
		CHECK(off_cap_body_res.ok());
		if (!off_cap_body_res.ok()) return;
		const BodyHandle off_cap_body = off_cap_body_res.value();
		const SimdDVec3 r_cap(2.0, 0.0, 0.0);
		const SimdDVec3 vp_cap(0.0, 2.0, 0.0);
		const auto off_cap = store.capture_mass_packet(off_cap_body, 1.0, vp_cap, r_cap);
		CHECK(off_cap.ok());
		if (!off_cap.ok()) return;
		const uint32_t os = store.slot_of(off_cap_body);
		const SimdDVec3 p_after_cap = store.linear_velocities()[os] * off_cap.value().new_mass;
		const SimdDVec3 p_expected_cap = vp_cap * 1.0;
		CHECK(p_after_cap.x() == doctest::Approx(p_expected_cap.x()));
		CHECK(p_after_cap.y() == doctest::Approx(p_expected_cap.y()));
		CHECK(p_after_cap.z() == doctest::Approx(p_expected_cap.z()));
		const double iz_new = 1.0 / static_cast<double>(store.inv_inertia_diags()[os].z());
		const SimdDVec3 l_total_cap(0.0, 0.0, iz_new * store.angular_velocities()[os].z());
		const SimdDVec3 l_packet_drift = SimdDVec3::cross(r_cap, store.linear_velocities()[os] * 1.0);
		CHECK((l_total_cap + l_packet_drift).z() == doctest::Approx(SimdDVec3::cross(r_cap, vp_cap * 1.0).z()).epsilon(1e-6));
		CHECK(off_cap.value().kinetic_energy_delta < 0.0);

		// MSP-13: Off-center ejection conserves linear and angular momentum exactly.
		BodyCreateDesc ship_desc = make_dynamic_desc(10.0, SimdVec3(4.0f, 5.0f, 6.0f));
		ship_desc.linear_velocity = SimdDVec3(1.0, -2.0, 0.5);
		ship_desc.angular_velocity = SimdDVec3(0.0, 0.0, 0.5);
		const auto ship_res = store.create(ship_desc);
		CHECK(ship_res.ok());
		if (!ship_res.ok()) return;
		const BodyHandle ship = ship_res.value();

		const double m0 = 10.0;
		const SimdDVec3 p0 = ship_desc.linear_velocity * m0;
		const SimdDVec3 l0(0.0, 0.0, 6.0 * ship_desc.angular_velocity.z());

		const double eject_m = 2.0;
		const SimdDVec3 eject_v(0.0, 5.0, 0.0);
		const SimdDVec3 eject_r(3.0, 0.0, 0.0);
		const auto ej_res = store.eject_mass_packet(ship, eject_m, eject_v, eject_r);
		CHECK(ej_res.ok());
		if (!ej_res.ok()) return;
		const uint32_t ss = store.slot_of(ship);
		CHECK(ej_res.value().new_mass == doctest::Approx(8.0));

		const SimdDVec3 p_after = store.linear_velocities()[ss] * 8.0 + eject_v * eject_m;
		CHECK(p_after.x() == doctest::Approx(p0.x()));
		CHECK(p_after.y() == doctest::Approx(p0.y()));
		CHECK(p_after.z() == doctest::Approx(p0.z()));

		// In the !shifted recoil fallback (m_p * r^2 = 18 > I_z = 6), angular recoil is strictly
		// Galilean-invariant in the ship's initial CoM frame: L_spin_1 + r x m_p*(v_p - v_0) == L_0.
		const SimdDVec3 l_after =
			SimdDVec3(0.0, 0.0, 6.0 * store.angular_velocities()[ss].z()) +
			SimdDVec3::cross(eject_r, (eject_v - ship_desc.linear_velocity) * eject_m);
		CHECK(l_after.z() == doctest::Approx(l0.z()).epsilon(1e-6));

		// Cannot eject >= body mass or non-positive mass.
		CHECK(store.eject_mass_packet(ship, 8.0, eject_v).error() == ErrorCode::InvalidArgument);
		CHECK(store.eject_mass_packet(ship, 0.0, eject_v).error() == ErrorCode::InvalidArgument);
	}

	TEST_CASE("DynamicsIntegrationImpulsesDofLocksAndSleep_DYN01_07_16") {
		BodyStore store;

		// DYN-01: Inertial drift (zero force, zero gravity, zero damping).
		BodyCreateDesc drift_desc = make_dynamic_desc(2.0);
		drift_desc.linear_velocity = SimdDVec3(3.0, -4.0, 5.0);
		const BodyHandle drift_h = store.create(drift_desc).value();

		// DYN-02: Constant force 6 N on 3 kg for 2 s -> dv = 4 m/s, x = 4 m.
		const BodyHandle force_h = store.create(make_dynamic_desc(3.0)).value();
		CHECK(store.apply_force(force_h, SimdDVec3(6.0, 0.0, 0.0)));

		// Step once with dt = 2 s (exact kick-drift-kick parabola!).
		store.integrate_active_free_motion(2.0, SimdDVec3::zero());

		const uint32_t ds = store.slot_of(drift_h);
		CHECK(store.positions()[ds].to_dvec3().x() == doctest::Approx(6.0));
		CHECK(store.positions()[ds].to_dvec3().y() == doctest::Approx(-8.0));
		CHECK(store.positions()[ds].to_dvec3().z() == doctest::Approx(10.0));

		const uint32_t fs = store.slot_of(force_h);
		CHECK(store.linear_velocities()[fs].x() == doctest::Approx(4.0));
		CHECK(store.positions()[fs].to_dvec3().x() == doctest::Approx(4.0));
		CHECK(store.forces()[fs].length_sq() == doctest::Approx(0.0));

		// DYN-03 & DYN-04: Centered & off-center impulse (3 N*s at x = 2, Izz = 6 -> dwz = 1 rad/s).
		const BodyHandle imp_h = store.create(make_dynamic_desc(2.0, SimdVec3(4.0f, 5.0f, 6.0f))).value();
		CHECK(store.apply_impulse(imp_h, SimdDVec3(4.0, 0.0, 0.0)));
		CHECK(store.apply_impulse_at_offset(imp_h, SimdDVec3(0.0, 3.0, 0.0), SimdDVec3(2.0, 0.0, 0.0)));
		const uint32_t is = store.slot_of(imp_h);
		CHECK(store.linear_velocities()[is].x() == doctest::Approx(2.0));
		CHECK(store.linear_velocities()[is].y() == doctest::Approx(1.5));
		CHECK(store.angular_velocities()[is].z() == doctest::Approx(1.0));

		// DYN-05: Torque-free principal spin preserves omega and unit quaternion across many steps.
		BodyCreateDesc spin_desc = make_dynamic_desc(1.0, SimdVec3(2.0f, 3.0f, 4.0f));
		spin_desc.angular_velocity = SimdDVec3(0.0, 2.0, 0.0);
		const BodyHandle spin_h = store.create(spin_desc).value();
		for (int step = 0; step < 120; ++step) {
			store.integrate_active_free_motion(1.0 / 120.0, SimdDVec3::zero());
		}
		const uint32_t sp = store.slot_of(spin_h);
		CHECK(store.angular_velocities()[sp].x() == doctest::Approx(0.0).epsilon(1e-12));
		CHECK(store.angular_velocities()[sp].y() == doctest::Approx(2.0).epsilon(1e-6));
		CHECK(store.angular_velocities()[sp].z() == doctest::Approx(0.0).epsilon(1e-12));
		CHECK(store.rotations()[sp].is_unit(1e-12));
		// After 1 second at 2 rad/s around Y, +X rotates to (cos 2, 0, -sin 2).
		const SimdDVec3 rotated_x = store.rotations()[sp].rotate(SimdDVec3::unit_x());
		CHECK(rotated_x.x() == doctest::Approx(std::cos(2.0)).epsilon(1e-6));
		CHECK(rotated_x.z() == doctest::Approx(-std::sin(2.0)).epsilon(1e-6));

		// DYN-06: Exponential damping decays velocity exactly by exp(-c * t).
		BodyCreateDesc damp_desc = make_dynamic_desc(1.0);
		damp_desc.linear_velocity = SimdDVec3(10.0, 0.0, 0.0);
		damp_desc.linear_damping = 0.5f;
		const BodyHandle damp_h = store.create(damp_desc).value();
		for (int step = 0; step < 60; ++step) {
			store.integrate_active_free_motion(1.0 / 60.0, SimdDVec3::zero());
		}
		// Total elapsed time in loop is 1 s for damp_h (spin_h already integrated earlier).
		CHECK(store.linear_velocities()[store.slot_of(damp_h)].x() == doctest::Approx(10.0 * std::exp(-0.5)).epsilon(1e-6));

		// DYN-07: Off-axis torque-free spin conserves world angular momentum |L|.
		BodyCreateDesc asym_desc = make_dynamic_desc(1.0, SimdVec3(1.0f, 2.0f, 2.5f));
		asym_desc.angular_velocity = SimdDVec3(1.2, 0.8, 0.5);
		const BodyHandle asym_h = store.create(asym_desc).value();
		const uint32_t as0 = store.slot_of(asym_h);
		const SimdDVec3 l_init(
			1.0 * store.angular_velocities()[as0].x(),
			2.0 * store.angular_velocities()[as0].y(),
			2.5 * store.angular_velocities()[as0].z());
		for (int step = 0; step < 240; ++step) {
			store.integrate_active_free_motion(1.0 / 240.0, SimdDVec3::zero());
		}
		const uint32_t as1 = store.slot_of(asym_h);
		const DQuat aq = store.rotations()[as1];
		const SimdDVec3 wb = aq.inv_rotate(store.angular_velocities()[as1]);
		const SimdDVec3 l_final = aq.rotate(SimdDVec3(1.0 * wb.x(), 2.0 * wb.y(), 2.5 * wb.z()));
		CHECK(l_final.x() == doctest::Approx(l_init.x()).epsilon(1e-5));
		CHECK(l_final.y() == doctest::Approx(l_init.y()).epsilon(1e-5));
		CHECK(l_final.z() == doctest::Approx(l_init.z()).epsilon(1e-5));

		// DYN-16: DOF lock (kDofTx only ignores Y impulse, Z impulse, and gravity along Y).
		const BodyHandle dof_h = store.create(make_dynamic_desc(2.0, SimdVec3(0.0f, 0.0f, 0.0f), kDofTx)).value();
		CHECK(store.apply_impulse(dof_h, SimdDVec3(0.0, 10.0, -4.0)));
		CHECK(store.apply_impulse_at_offset(dof_h, SimdDVec3(0.0, 10.0, 0.0), SimdDVec3(2.0, 0.0, 0.0)));
		CHECK(store.apply_force(dof_h, SimdDVec3(0.0, 100.0, 0.0)));
		store.integrate_active_free_motion(1.0, SimdDVec3(0.0, -9.81, 0.0));
		const uint32_t dofs = store.slot_of(dof_h);
		CHECK(store.linear_velocities()[dofs].x() == doctest::Approx(0.0));
		CHECK(store.linear_velocities()[dofs].y() == doctest::Approx(0.0));
		CHECK(store.linear_velocities()[dofs].z() == doctest::Approx(0.0));
		CHECK(store.angular_velocities()[dofs].length_sq() == doctest::Approx(0.0));
		CHECK(store.positions()[dofs].to_dvec3().y() == doctest::Approx(0.0));
		// X impulse IS applied.
		CHECK(store.apply_impulse(dof_h, SimdDVec3(6.0, 0.0, 0.0)));
		CHECK(store.linear_velocities()[dofs].x() == doctest::Approx(3.0));

		// Active-list skips sleeping dynamic and static bodies completely.
		BodyCreateDesc sleep_desc = make_dynamic_desc(1.0);
		sleep_desc.start_active = false;
		sleep_desc.linear_velocity = SimdDVec3(5.0, 0.0, 0.0);
		const BodyHandle sleep_h = store.create(sleep_desc).value();

		BodyCreateDesc static_desc{};
		static_desc.motion_type = MotionType::Static;
		static_desc.start_active = true;
		const BodyHandle static_h = store.create(static_desc).value();

		CHECK(!store.is_active(sleep_h));
		CHECK(!store.is_active(static_h));
		CHECK(!store.activate(static_h));
		CHECK(!store.apply_force(static_h, SimdDVec3(10.0, 0.0, 0.0)));

		const std::size_t active_before = store.active_count();
		for (const uint32_t s : store.active_slots()) {
			CHECK(s != store.slot_of(sleep_h));
			CHECK(s != store.slot_of(static_h));
		}

		store.integrate_active_free_motion(1.0, SimdDVec3(0.0, -9.81, 0.0));
		CHECK(store.active_count() == active_before);
		CHECK(store.positions()[store.slot_of(sleep_h)].to_dvec3().x() == doctest::Approx(0.0));
		CHECK(store.positions()[store.slot_of(sleep_h)].to_dvec3().y() == doctest::Approx(0.0));
		CHECK(store.linear_velocities()[store.slot_of(sleep_h)].y() == doctest::Approx(0.0));
		CHECK(store.positions()[store.slot_of(static_h)].to_dvec3().y() == doctest::Approx(0.0));

		// Deactivating an active body removes it from active_slots in O(1) and halts integration.
		CHECK(store.deactivate(drift_h));
		CHECK(!store.is_active(drift_h));
		const SimdDVec3 drift_pos_before = store.positions()[store.slot_of(drift_h)].to_dvec3();
		store.integrate_active_free_motion(1.0, SimdDVec3(0.0, -9.81, 0.0));
		const SimdDVec3 drift_pos_after = store.positions()[store.slot_of(drift_h)].to_dvec3();
		CHECK(drift_pos_after.x() == doctest::Approx(drift_pos_before.x()));
		CHECK(drift_pos_after.y() == doctest::Approx(drift_pos_before.y()));
		CHECK(drift_pos_after.z() == doctest::Approx(drift_pos_before.z()));
	}

	TEST_CASE("RotatedFrameImpulseUsesBodyInertia") {
		BodyStore store;
		BodyCreateDesc desc = make_dynamic_desc(1.0, SimdVec3(2.0f, 4.0f, 6.0f));
		// Rotate +90 deg around X: local Z maps to world -Y.
		desc.rotation = DQuat::from_axis_angle(SimdDVec3::unit_x(), boil::units::kPi * 0.5);
		const BodyHandle h = store.create(desc).value();

		// World impulse (6, 0, 0) at r = (0, 0, 1) gives angular impulse r x J = (0, 6, 0) along world Y (local -Z, Izz = 6).
		CHECK(store.apply_impulse_at_offset(h, SimdDVec3(6.0, 0.0, 0.0), SimdDVec3(0.0, 0.0, 1.0)));
		const uint32_t s = store.slot_of(h);
		CHECK(store.angular_velocities()[s].x() == doctest::Approx(0.0).epsilon(1e-6));
		CHECK(store.angular_velocities()[s].y() == doctest::Approx(1.0).epsilon(1e-6));
		CHECK(store.angular_velocities()[s].z() == doctest::Approx(0.0).epsilon(1e-6));
	}
}
