// Boil Physics Engine — Layer 5 Parallel Virtual Character Controller
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>
#include <boil/units.hpp>

#include "L0_core/slot_map.hpp"
#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/space_coord.hpp"
#include "L4_spatial/space_broadphase.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <cstdint>
#include <span>

namespace boil::matter {
class GravityField;
class ReferenceFrameTree;
} // namespace boil::matter

namespace boil::actors {

enum class GroundState : uint8_t {
	OnGround = 0,
	OnSteepGround = 1,
	InAir = 2,
};

struct CharacterPushImpulse {
	BodyHandle target = BodyHandle::invalid();
	math::SimdDVec3 impulse = math::SimdDVec3::zero();
	math::SimdDVec3 world_offset_from_com = math::SimdDVec3::zero();
	uint32_t character_index = 0u;
	bool wake = true;
};

struct CharacterFrameAttachment {
	BodyHandle ref_body{};
	math::SimdVec3 local_pos{};
	math::SimdQuat local_rot = math::SimdQuat::identity();
	math::SimdVec3 local_vel{};
	bool attached = false;
	bool seated = false;
	bool zero_g = false;
};

struct CharacterConfig {
	float half_height = 0.55f;
	float radius = 0.30f;
	float max_slope_angle_rad = units::deg_to_rad(45.0f);
	float max_step_height = 0.35f;
	float stick_to_floor_dist = 0.35f;
	float skin_width = 0.01f;
	float push_strength = 400.0f;      // Force scale (N) applied when pushing dynamic bodies
	float max_push_impulse = 50.0f;    // Safety clamp per contact impulse (N*s)
	float mass = 75.0f;                // Character mass (kg) used to scale dynamic push impulses
	uint32_t max_slide_iterations = 4u;
	bool inherit_ground_velocity_on_leave = true;
	bool apply_gravity = false;        // Integrate GravityField when unsupported (L6 defaults CharacterDesc to true)
	spatial::QueryFilter query_filter{kAllLayersMask, BodyHandle::invalid(), true, true, true, false};
	math::SimdVec3 up = math::SimdVec3::unit_y();
};

/// Single virtual capsule character using sweep-and-slide movement, automatic stair stepping,
/// and moving-platform support velocity tracking (GRD-10, GRD-11).
struct CharacterVirtual {
	CharacterConfig config{};
	matter::SpacePos position = matter::SpacePos::origin(); // Capsule center in world SpacePos
	math::SimdDVec3 velocity = math::SimdDVec3::zero();     // Character velocity relative to ground when grounded

	// Ground / support tracking state (updated by CharacterSystem::update_one)
	GroundState ground_state = GroundState::InAir;
	BodyHandle support_body = BodyHandle::invalid();
	uint32_t support_slot = kInvalidIndex;
	matter::SpacePos ground_point = matter::SpacePos::origin();
	math::SimdVec3 ground_normal = math::SimdVec3::unit_y();
	math::SimdDVec3 ground_velocity = math::SimdDVec3::zero(); // Moving-platform velocity at ground_point (GRD-10)
	MaterialId ground_material = kDefaultMaterialId;
	float hardest_impact_speed = 0.0f;
	math::SimdVec3 reaction_impulse = math::SimdVec3::zero();
	bool walked_stairs_last_step = false;

	// Spacecraft / non-inertial reference frame attachment, orientation override, zero-g, and ignore list
	static constexpr uint32_t kMaxIgnoredBodies = 64u;
	CharacterFrameAttachment frame{};
	bool up_override = false;
	bool zero_g = false;
	bool has_prev_ref_vel = false;
	math::SimdDVec3 pending_force = math::SimdDVec3::zero();
	math::SimdDVec3 pending_impulse = math::SimdDVec3::zero();
	math::SimdDVec3 prev_ref_lin_vel = math::SimdDVec3::zero();
	math::SimdDVec3 prev_ref_ang_vel = math::SimdDVec3::zero();
	math::SimdDVec3 last_frame_fict_accel = math::SimdDVec3::zero();
	math::DQuat last_ref_rot = math::DQuat::identity();
	BodyHandle ignored_bodies[kMaxIgnoredBodies]{};
	uint32_t ignored_count = 0u;

	[[nodiscard]] math::SimdDVec3 total_velocity() const noexcept {
		return (ground_state == GroundState::OnGround) ? (velocity + ground_velocity) : velocity;
	}

	[[nodiscard]] bool is_supported() const noexcept {
		return ground_state == GroundState::OnGround;
	}
};

/// Parallel batch controller for arbitrary numbers of CharacterVirtual actors.
/// Eliminates Jolt's single-threaded CharacterVirtualScene bottleneck by sweeping all characters
/// concurrently via JobScheduler::parallel_for and reducing dynamic push impulses deterministically.
class BOIL_EXPORT CharacterSystem {
public:
	static constexpr uint32_t kMaxPushesPerCharacter = 4u;
	static constexpr uint32_t kParallelThreshold = 8u;

	CharacterSystem() noexcept = default;

	void clear() noexcept;
	[[nodiscard]] ErrorCode reserve(std::size_t capacity) noexcept;

	[[nodiscard]] Result<CharacterHandle> create(
		const CharacterConfig &config,
		const matter::SpacePos &initial_position) noexcept;
	bool destroy(CharacterHandle h) noexcept;

	/// Sets the character's desired velocity (in reference-frame axes when attached and not seated).
	[[nodiscard]] Result<void> set_desired_velocity(CharacterHandle h, math::SimdDVec3 desired_vel) noexcept;
	/// Sets the velocity component orthogonal to `config.up`, preserving the current vertical component.
	[[nodiscard]] Result<void> set_horizontal_velocity(CharacterHandle h, math::SimdDVec3 desired_horiz) noexcept;
	/// Sets the vertical velocity component along `config.up` to `jump_speed` when the character is supported.
	[[nodiscard]] Result<void> jump(CharacterHandle h, double jump_speed) noexcept;

	/// Applies an instantaneous world-space impulse (N*s) to the character (EVA jetpack / RCS / recoil).
	[[nodiscard]] Result<void> apply_impulse(CharacterHandle h, math::SimdDVec3 impulse) noexcept;
	/// Accumulates a world-space force (N) integrated on the character's next update step.
	[[nodiscard]] Result<void> apply_force(CharacterHandle h, math::SimdDVec3 force) noexcept;
	/// Sets character mass (kg), must be finite and strictly positive.
	[[nodiscard]] Result<void> set_mass(CharacterHandle h, float mass_kg) noexcept;
	/// Sets character up vector; when `use_override` is true, gravity direction does not overwrite `up`.
	[[nodiscard]] Result<void> set_up(CharacterHandle h, math::SimdVec3 up_unit, bool use_override) noexcept;
	/// Enables or disables zero-g mode (skips gravity integration and stick-to-floor snap).
	[[nodiscard]] Result<void> set_zero_g(CharacterHandle h, bool zero_g) noexcept;

	/// Directly sets world-space position and velocity, updating local frame coordinates when attached.
	[[nodiscard]] Result<void> set_pose(
		CharacterHandle h,
		const matter::SpacePos &world_pos,
		math::SimdDVec3 world_vel,
		const matter::BodyStore *bodies = nullptr) noexcept;
	/// Attaches character to a moving/rotating reference body (seated locks pose strictly).
	[[nodiscard]] Result<void> set_frame_attachment(
		CharacterHandle h,
		BodyHandle ref_body,
		bool seated,
		bool preserve_world_pose,
		const matter::BodyStore &bodies) noexcept;
	/// Attaches character to a reference body with authored local pose/velocity and zero-g mode.
	[[nodiscard]] Result<void> set_frame_ex(
		CharacterHandle h,
		BodyHandle ref_body,
		math::SimdVec3 local_pos,
		math::SimdQuat local_rot,
		math::SimdVec3 local_vel,
		bool seated,
		bool zero_g,
		bool preserve_world_pose,
		const matter::BodyStore &bodies) noexcept;
	/// Returns the character's reference-frame attachment (and optionally its zero-g flag).
	[[nodiscard]] Result<CharacterFrameAttachment> get_frame(
		CharacterHandle h,
		bool *out_zero_g = nullptr) const noexcept {
		const CharacterVirtual *ch = get(h);
		if (ch == nullptr) {
			return ErrorCode::InvalidHandle;
		}
		if (out_zero_g != nullptr) {
			*out_zero_g = ch->zero_g;
		}
		return ch->frame;
	}
	/// Detaches character from its reference body, restoring world-space velocity.
	[[nodiscard]] Result<void> detach_frame(CharacterHandle h, const matter::BodyStore &bodies) noexcept;
	/// Advances non-inertial Coriolis/centrifugal/Euler acceleration or enforces seated pose lock.
	void sync_framed_characters(double dt, const matter::BodyStore &bodies) noexcept;

	/// Feet-pinned crouch/stand capsule resize; returns false if upward headroom/ceiling blocks standing.
	[[nodiscard]] bool set_shape(
		CharacterHandle h,
		float half_height,
		float radius,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		const spatial::SpaceBroadphase &broadphase) noexcept;
	/// Replaces the per-character ignored body list (up to `CharacterVirtual::kMaxIgnoredBodies`).
	[[nodiscard]] Result<void> set_ignored_bodies(
		CharacterHandle h,
		std::span<const BodyHandle> bodies) noexcept;

	/// Applies Archimedes buoyancy and stable hydrodynamic drag without coupling L5_actors to L5_domains.
	[[nodiscard]] Result<void> apply_water_submersion(
		CharacterHandle h,
		float submerged_fraction,
		float water_density,
		math::SimdVec3 water_vel,
		math::SimdVec3 gravity,
		double dt) noexcept;

	/// Solves a unilateral EVA haul cable/reel between character and anchor body with exact two-way impulse.
	[[nodiscard]] Result<void> solve_character_tether(
		CharacterHandle h,
		BodyHandle anchor_body,
		math::SimdVec3 local_anchor,
		float max_length,
		float compliance,
		double dt,
		matter::BodyStore &bodies) noexcept;

	[[nodiscard]] bool is_alive(CharacterHandle handle) const noexcept;
	[[nodiscard]] CharacterVirtual *get(CharacterHandle handle) noexcept;
	[[nodiscard]] const CharacterVirtual *get(CharacterHandle handle) const noexcept;

	[[nodiscard]] uint32_t count() const noexcept { return static_cast<uint32_t>(m_characters.size()); }
	[[nodiscard]] CharacterHandle handle_at(std::size_t idx) const noexcept { return m_characters.handle_at(idx); }
	[[nodiscard]] std::span<CharacterVirtual> characters() noexcept { return m_characters.dense_span(); }
	[[nodiscard]] std::span<const CharacterVirtual> characters() const noexcept { return m_characters.dense_span(); }

	/// Begins/ends a multi-substep world step so `pending_force` integrates across all substeps
	/// and `hardest_impact_speed` / `reaction_impulse` / `walked_stairs_last_step` accumulate cleanly.
	void begin_step() noexcept;
	void end_step() noexcept;

	/// Updates a single character read-only against BodyStore/ShapeStore/SpaceBroadphase.
	/// Dynamic body push impulses are appended to `out_pushes` (up to `max_pushes`) for thread-safe reduction.
	static uint32_t update_one(
		CharacterVirtual &character,
		uint32_t character_index,
		double dt,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		const spatial::SpaceBroadphase &broadphase,
		CharacterPushImpulse *out_pushes,
		uint32_t max_pushes,
		const matter::GravityField *gravity = nullptr,
		const matter::ReferenceFrameTree *frames = nullptr,
		bool preserve_step_state = false) noexcept;

	/// Updates all characters in parallel via `scheduler->parallel_for` (or inline when scheduler is null
	/// or count < kParallelThreshold), then deterministically applies staged push impulses in index order.
	void update_batch(
		double dt,
		matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		const spatial::SpaceBroadphase &broadphase,
		substrate::JobScheduler *scheduler = nullptr,
		const matter::GravityField *gravity = nullptr,
		const matter::ReferenceFrameTree *frames = nullptr) noexcept;

	[[nodiscard]] std::span<const CharacterPushImpulse> last_step_pushes() const noexcept {
		return m_last_pushes.span();
	}

private:
	core::SlotMap<CharacterHandle, CharacterVirtual> m_characters;
	core::AlignedBuffer<CharacterPushImpulse> m_push_staging;
	core::AlignedBuffer<uint32_t> m_push_counts;
	core::AlignedBuffer<CharacterPushImpulse> m_last_pushes;
	bool m_step_guard_active = false;
};

} // namespace boil::actors
