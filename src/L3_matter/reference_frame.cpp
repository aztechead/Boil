// Boil Physics Engine — Layer 3 Hierarchical Cosmic Reference Frame Tree
// SPDX-License-Identifier: MIT

#include "L3_matter/reference_frame.hpp"

#include "L0_core/soa_buffer.hpp"

#include <cmath>
#include <cstddef>

namespace boil::matter {

namespace {

constexpr std::size_t kStackChainCapacity = 64u;
constexpr double kMinQuatLengthSq = 1e-24;

[[nodiscard]] bool is_exact_identity(const math::DQuat &q) noexcept {
	return q.x() == 0.0 && q.y() == 0.0 && q.z() == 0.0 && (q.w() == 1.0 || q.w() == -1.0);
}

[[nodiscard]] SpacePos compose_pos(
	const SpacePos &parent_origin, const math::DQuat &parent_q, const SpacePos &child_origin) noexcept {
	if (child_origin.cx == 0 && child_origin.cy == 0 && child_origin.cz == 0 &&
		child_origin.lx == 0.0 && child_origin.ly == 0.0 && child_origin.lz == 0.0) {
		return parent_origin;
	}
	if (is_exact_identity(parent_q)) {
		return SpacePos::from_cell_and_local(
			parent_origin.cx + child_origin.cx,
			parent_origin.cy + child_origin.cy,
			parent_origin.cz + child_origin.cz,
			parent_origin.lx + child_origin.lx,
			parent_origin.ly + child_origin.ly,
			parent_origin.lz + child_origin.lz);
	}
	// Rotate coarse cell component and local residual separately before adding to parent origin.
	SpacePos out = parent_origin;
	if (child_origin.cx != 0 || child_origin.cy != 0 || child_origin.cz != 0) {
		const math::SimdDVec3 cell_part(
			static_cast<double>(child_origin.cx) * kSpaceCellSize,
			static_cast<double>(child_origin.cy) * kSpaceCellSize,
			static_cast<double>(child_origin.cz) * kSpaceCellSize);
		const SpacePos rot_cell = SpacePos::from_dvec3(parent_q.rotate(cell_part));
		out = SpacePos::from_cell_and_local(
			out.cx + rot_cell.cx,
			out.cy + rot_cell.cy,
			out.cz + rot_cell.cz,
			out.lx + rot_cell.lx,
			out.ly + rot_cell.ly,
			out.lz + rot_cell.lz);
	}
	if (child_origin.lx != 0.0 || child_origin.ly != 0.0 || child_origin.lz != 0.0) {
		const math::SimdDVec3 local_part(child_origin.lx, child_origin.ly, child_origin.lz);
		out.advance(parent_q.rotate(local_part));
	}
	return out;
}

[[nodiscard]] bool is_zero_vec(const math::SimdDVec3 &v) noexcept {
	return v.x() == 0.0 && v.y() == 0.0 && v.z() == 0.0;
}

} // namespace

bool ReferenceFrameTree::validate_kinematics(
	const SpacePos &origin,
	math::SimdDVec3 vel,
	math::SimdDVec3 accel,
	math::DQuat ori,
	math::SimdDVec3 omega,
	math::SimdDVec3 alpha) noexcept {
	if (!origin.is_finite() || !vel.is_finite() || !accel.is_finite() ||
		!ori.is_finite() || !omega.is_finite() || !alpha.is_finite()) {
		return false;
	}
	return ori.length_sq() > kMinQuatLengthSq;
}

FrameWorldState ReferenceFrameTree::compose_child(
	const FrameWorldState &parent, const FrameNode &child) noexcept {
	const math::DQuat q_p = parent.orientation;
	const math::DQuat q_c = child.local_orientation;
	const math::SimdDVec3 r_fp = child.local_origin.to_dvec3();
	const math::SimdDVec3 v_fp = child.local_velocity;
	const math::SimdDVec3 a_fp = child.local_accel;
	const math::SimdDVec3 w_p = parent.omega_local;
	const math::SimdDVec3 al_p = parent.alpha_local;
	const math::SimdDVec3 w_fp = child.local_angular_vel;
	const math::SimdDVec3 al_fp = child.local_angular_accel;

	FrameWorldState out{};
	out.origin = compose_pos(parent.origin, q_p, child.local_origin);

	if (is_exact_identity(q_p)) {
		out.orientation = q_c;
	} else if (is_exact_identity(q_c)) {
		out.orientation = q_p;
	} else {
		out.orientation = (q_p * q_c).normalized();
	}

	const math::SimdDVec3 w_p_cross_r = math::SimdDVec3::cross(w_p, r_fp);
	const math::SimdDVec3 vel_in_p = v_fp + w_p_cross_r;
	out.vel = parent.vel + (is_exact_identity(q_p) ? vel_in_p : q_p.rotate(vel_in_p));

	const math::SimdDVec3 coriolis = math::SimdDVec3::cross(w_p, v_fp) * 2.0;
	const math::SimdDVec3 euler = math::SimdDVec3::cross(al_p, r_fp);
	const math::SimdDVec3 centripetal = math::SimdDVec3::cross(w_p, w_p_cross_r);
	const math::SimdDVec3 acc_in_p = a_fp + coriolis + euler + centripetal;
	out.accel = parent.accel + (is_exact_identity(q_p) ? acc_in_p : q_p.rotate(acc_in_p));

	const math::SimdDVec3 w_p_in_c = is_exact_identity(q_c) ? w_p : q_c.inv_rotate(w_p);
	const math::SimdDVec3 al_p_in_c = is_exact_identity(q_c) ? al_p : q_c.inv_rotate(al_p);
	out.omega_local = w_p_in_c + w_fp;
	out.alpha_local = al_p_in_c + al_fp + math::SimdDVec3::cross(w_p_in_c, w_fp);
	return out;
}

ErrorCode ReferenceFrameTree::try_reserve(std::size_t capacity) noexcept {
	return m_frames.try_reserve(capacity);
}

Result<FrameHandle> ReferenceFrameTree::create_frame(const FrameDesc &desc) noexcept {
	if (!validate_kinematics(
			desc.local_origin,
			desc.local_velocity,
			desc.local_accel,
			desc.local_orientation,
			desc.local_angular_vel,
			desc.local_angular_accel)) {
		return ErrorCode::InvalidArgument;
	}

	if (desc.parent.is_valid()) {
		if (!m_frames.is_alive(desc.parent)) {
			return ErrorCode::InvalidHandle;
		}
		// Guard against any corrupted parent cycle in the existing chain.
		FrameHandle cursor = desc.parent;
		const std::size_t max_steps = m_frames.size() + 1u;
		for (std::size_t step = 0u; cursor.is_valid(); ++step) {
			if (step >= max_steps) {
				return ErrorCode::InvalidState;
			}
			const FrameNode *node = m_frames.find(cursor);
			if (node == nullptr) {
				return ErrorCode::InvalidHandle;
			}
			cursor = node->parent;
		}
	}

	FrameNode node{};
	node.parent = desc.parent;
	node.local_origin = desc.local_origin;
	node.local_origin.canonicalize();
	node.local_velocity = desc.local_velocity;
	node.local_accel = desc.local_accel;
	node.local_orientation = desc.local_orientation.normalized();
	node.local_angular_vel = desc.local_angular_vel;
	node.local_angular_accel = desc.local_angular_accel;
	return m_frames.insert(node);
}

Result<void> ReferenceFrameTree::reparent_frame(FrameHandle child, FrameHandle new_parent) noexcept {
	FrameNode *child_node = m_frames.find(child);
	if (child_node == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	if (new_parent == child) {
		return ErrorCode::InvalidArgument;
	}
	if (new_parent.is_valid()) {
		if (!m_frames.is_alive(new_parent)) {
			return ErrorCode::InvalidHandle;
		}
		FrameHandle cursor = new_parent;
		const std::size_t max_steps = m_frames.size() + 1u;
		for (std::size_t step = 0u; cursor.is_valid(); ++step) {
			if (cursor == child) {
				return ErrorCode::InvalidArgument;
			}
			if (step >= max_steps) {
				return ErrorCode::InvalidState;
			}
			const FrameNode *ancestor = m_frames.find(cursor);
			if (ancestor == nullptr) {
				return ErrorCode::InvalidHandle;
			}
			cursor = ancestor->parent;
		}
	}
	child_node->parent = new_parent;
	return Result<void>::success();
}

Result<void> ReferenceFrameTree::destroy_frame(FrameHandle handle, bool detach_children) noexcept {
	if (!m_frames.is_alive(handle)) {
		return ErrorCode::InvalidHandle;
	}

	for (FrameNode &node : m_frames.dense_span()) {
		if (node.parent == handle) {
			if (!detach_children) {
				return ErrorCode::InvalidState;
			}
			node.parent = FrameHandle::invalid();
		}
	}

	m_frames.erase(handle);
	return Result<void>::success();
}

Result<void> ReferenceFrameTree::set_local_kinematics(
	FrameHandle handle,
	const SpacePos &local_origin,
	math::SimdDVec3 local_velocity,
	math::SimdDVec3 local_accel,
	math::DQuat local_orientation,
	math::SimdDVec3 local_angular_vel,
	math::SimdDVec3 local_angular_accel) noexcept {
	FrameNode *node = m_frames.find(handle);
	if (node == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	if (!validate_kinematics(
			local_origin, local_velocity, local_accel, local_orientation, local_angular_vel, local_angular_accel)) {
		return ErrorCode::InvalidArgument;
	}
	node->local_origin = local_origin;
	node->local_origin.canonicalize();
	node->local_velocity = local_velocity;
	node->local_accel = local_accel;
	node->local_orientation = local_orientation.normalized();
	node->local_angular_vel = local_angular_vel;
	node->local_angular_accel = local_angular_accel;
	return Result<void>::success();
}

Result<void> ReferenceFrameTree::set_frame_kinematics(
	FrameHandle frame,
	const math::SimdDVec3 &vel,
	const math::SimdDVec3 &acc,
	const math::SimdDVec3 &omega,
	const math::SimdDVec3 &alpha) noexcept {
	FrameNode *node = m_frames.find(frame);
	if (node == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	if (!vel.is_finite() || !acc.is_finite() || !omega.is_finite() || !alpha.is_finite()) {
		return ErrorCode::InvalidArgument;
	}
	node->local_velocity = vel;
	node->local_accel = acc;
	node->local_angular_vel = omega;
	node->local_angular_accel = alpha;
	return Result<void>::success();
}

Result<void> ReferenceFrameTree::set_frame_local_pose(
	FrameHandle frame,
	const SpacePos &origin,
	const math::DQuat &orientation) noexcept {
	FrameNode *node = m_frames.find(frame);
	if (node == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	if (!origin.is_finite() || !orientation.is_finite() || orientation.length_sq() <= kMinQuatLengthSq) {
		return ErrorCode::InvalidArgument;
	}
	node->local_origin = origin;
	node->local_origin.canonicalize();
	node->local_orientation = orientation.normalized();
	return Result<void>::success();
}

Result<void> ReferenceFrameTree::advance_frames(double dt) noexcept {
	if (!std::isfinite(dt)) {
		return ErrorCode::InvalidArgument;
	}
	if (dt == 0.0) {
		return Result<void>::success();
	}

	const double half_dt = 0.5 * dt;
	const double half_dt_sq = 0.5 * dt * dt;

	for (FrameNode &f : m_frames.dense_span()) {
		if (!is_zero_vec(f.local_velocity) || !is_zero_vec(f.local_accel)) {
			const math::SimdDVec3 dx = f.local_velocity * dt + f.local_accel * half_dt_sq;
			f.local_origin.advance(dx);
			f.local_velocity += f.local_accel * dt;
		}
		if (!is_zero_vec(f.local_angular_vel) || !is_zero_vec(f.local_angular_accel)) {
			const math::SimdDVec3 omega_mid = f.local_angular_vel + f.local_angular_accel * half_dt;
			const math::SimdDVec3 omega_parent_mid = f.local_orientation.rotate(omega_mid);
			f.local_orientation = f.local_orientation.integrate_angular_velocity(omega_parent_mid, dt);
			f.local_angular_vel += f.local_angular_accel * dt;
		}
	}
	return Result<void>::success();
}

Result<FrameWorldState> ReferenceFrameTree::compose_chain_up_to(
	FrameHandle leaf, FrameHandle stop_exclusive) const noexcept {
	FrameWorldState state{};
	if (leaf == stop_exclusive || !leaf.is_valid()) {
		return state;
	}

	FrameHandle stack_buf[kStackChainCapacity];
	std::size_t count = 0u;
	core::AlignedBuffer<FrameHandle, BOIL_SIMD_ALIGN> heap_buf;
	bool use_heap = false;

	FrameHandle cursor = leaf;
	const std::size_t max_steps = m_frames.size() + 1u;
	for (std::size_t step = 0u; cursor != stop_exclusive; ++step) {
		if (!cursor.is_valid()) {
			return ErrorCode::InvalidState;
		}
		if (step >= max_steps) {
			return ErrorCode::InvalidState;
		}
		const FrameNode *node = m_frames.find(cursor);
		if (node == nullptr) {
			return ErrorCode::InvalidHandle;
		}
		if (!use_heap) {
			if (count < kStackChainCapacity) {
				stack_buf[count++] = cursor;
			} else {
				if (const ErrorCode err = heap_buf.try_reserve(count * 2u); err != ErrorCode::Ok) {
					return err;
				}
				for (std::size_t i = 0u; i < count; ++i) {
					(void)heap_buf.try_push_back(stack_buf[i]);
				}
				if (const ErrorCode err = heap_buf.try_push_back(cursor); err != ErrorCode::Ok) {
					return err;
				}
				use_heap = true;
			}
		} else {
			if (const ErrorCode err = heap_buf.try_push_back(cursor); err != ErrorCode::Ok) {
				return err;
			}
		}
		cursor = node->parent;
	}

	const FrameHandle *chain = use_heap ? heap_buf.data() : stack_buf;
	const std::size_t chain_len = use_heap ? heap_buf.size() : count;

	for (std::size_t i = chain_len; i > 0u; --i) {
		const FrameNode *node = m_frames.find(chain[i - 1u]);
		if (node == nullptr) {
			return ErrorCode::InvalidHandle;
		}
		state = compose_child(state, *node);
	}
	return state;
}

Result<FrameWorldState> ReferenceFrameTree::world_state(FrameHandle frame) const noexcept {
	if (!frame.is_valid()) {
		return FrameWorldState{};
	}
	return compose_chain_up_to(frame, FrameHandle::invalid());
}

SpacePos ReferenceFrameTree::to_world_point(FrameHandle frame, math::SimdDVec3 local_r) const noexcept {
	if (!frame.is_valid()) {
		return SpacePos::from_dvec3(local_r);
	}
	const Result<FrameWorldState> ws = world_state(frame);
	if (!ws.ok()) {
		return SpacePos::origin();
	}
	return ws.value().origin.translated(ws.value().orientation.rotate(local_r));
}

math::SimdDVec3 ReferenceFrameTree::to_world_direction(
	FrameHandle frame, math::SimdDVec3 local_dir) const noexcept {
	if (!frame.is_valid()) {
		return local_dir;
	}
	const Result<FrameWorldState> ws = world_state(frame);
	if (!ws.ok()) {
		return math::SimdDVec3::zero();
	}
	return ws.value().orientation.rotate(local_dir);
}

math::SimdDVec3 ReferenceFrameTree::to_world_velocity(
	FrameHandle frame, math::SimdDVec3 local_r, math::SimdDVec3 local_u) const noexcept {
	if (!frame.is_valid()) {
		return local_u;
	}
	const Result<FrameWorldState> ws = world_state(frame);
	if (!ws.ok()) {
		return math::SimdDVec3::zero();
	}
	const FrameWorldState &s = ws.value();
	return s.vel + s.orientation.rotate(local_u + math::SimdDVec3::cross(s.omega_local, local_r));
}

math::SimdDVec3 ReferenceFrameTree::fictitious_acceleration(
	FrameHandle frame, math::SimdDVec3 local_r, math::SimdDVec3 local_u) const noexcept {
	if (!frame.is_valid()) {
		return math::SimdDVec3::zero();
	}
	const Result<FrameWorldState> ws = world_state(frame);
	if (!ws.ok()) {
		return math::SimdDVec3::zero();
	}
	const FrameWorldState &s = ws.value();
	const math::SimdDVec3 linear = -s.orientation.inv_rotate(s.accel);
	const math::SimdDVec3 coriolis = math::SimdDVec3::cross(s.omega_local, local_u) * -2.0;
	const math::SimdDVec3 euler = -math::SimdDVec3::cross(s.alpha_local, local_r);
	const math::SimdDVec3 centrifugal = -math::SimdDVec3::cross(
		s.omega_local, math::SimdDVec3::cross(s.omega_local, local_r));
	return linear + coriolis + euler + centrifugal;
}

Result<RebasedState> ReferenceFrameTree::rebase_state(
	FrameHandle from, FrameHandle to, const RebasedState &in) const noexcept {
	if (!in.local_pos.is_finite() || !in.local_vel.is_finite() ||
		!in.local_rot.is_finite() || in.local_rot.length_sq() <= kMinQuatLengthSq ||
		!in.local_omega.is_finite()) {
		return ErrorCode::InvalidArgument;
	}

	if (from.is_valid() && !m_frames.is_alive(from)) {
		return ErrorCode::InvalidHandle;
	}
	if (to.is_valid() && !m_frames.is_alive(to)) {
		return ErrorCode::InvalidHandle;
	}
	if (from == to) {
		RebasedState out = in;
		out.local_rot = out.local_rot.normalized();
		return out;
	}

	auto collect_to_root = [this](FrameHandle start, core::AlignedBuffer<FrameHandle, BOIL_SIMD_ALIGN> &out) -> ErrorCode {
		FrameHandle cursor = start;
		const std::size_t max_steps = m_frames.size() + 1u;
		for (std::size_t step = 0u; cursor.is_valid(); ++step) {
			if (step >= max_steps) {
				return ErrorCode::InvalidState;
			}
			const FrameNode *node = m_frames.find(cursor);
			if (node == nullptr) {
				return ErrorCode::InvalidHandle;
			}
			if (const ErrorCode err = out.try_push_back(cursor); err != ErrorCode::Ok) {
				return err;
			}
			cursor = node->parent;
		}
		return ErrorCode::Ok;
	};

	core::AlignedBuffer<FrameHandle, BOIL_SIMD_ALIGN> from_chain;
	core::AlignedBuffer<FrameHandle, BOIL_SIMD_ALIGN> to_chain;
	if (const ErrorCode err = collect_to_root(from, from_chain); err != ErrorCode::Ok) {
		return err;
	}
	if (const ErrorCode err = collect_to_root(to, to_chain); err != ErrorCode::Ok) {
		return err;
	}

	// Find nearest common ancestor (NCA) by matching suffixes (root-to-leaf prefixes).
	std::size_t fi = from_chain.size();
	std::size_t ti = to_chain.size();
	FrameHandle nca = FrameHandle::invalid();
	while (fi > 0u && ti > 0u && from_chain[fi - 1u] == to_chain[ti - 1u]) {
		nca = from_chain[fi - 1u];
		--fi;
		--ti;
	}
	(void)nca;

	FrameWorldState ws_from{};
	for (std::size_t i = fi; i > 0u; --i) {
		const FrameNode *node = m_frames.find(from_chain[i - 1u]);
		if (node == nullptr) {
			return ErrorCode::InvalidHandle;
		}
		ws_from = compose_child(ws_from, *node);
	}

	FrameWorldState ws_to{};
	for (std::size_t i = ti; i > 0u; --i) {
		const FrameNode *node = m_frames.find(to_chain[i - 1u]);
		if (node == nullptr) {
			return ErrorCode::InvalidHandle;
		}
		ws_to = compose_child(ws_to, *node);
	}

	const math::DQuat in_rot = in.local_rot.normalized();
	const SpacePos pos_a = ws_from.origin.translated(ws_from.orientation.rotate(in.local_pos));
	const math::SimdDVec3 vel_a =
		ws_from.vel + ws_from.orientation.rotate(in.local_vel + math::SimdDVec3::cross(ws_from.omega_local, in.local_pos));
	const math::DQuat rot_a = (ws_from.orientation * in_rot).normalized();
	const math::SimdDVec3 omega_a = ws_from.orientation.rotate(ws_from.omega_local + in.local_omega);

	const math::SimdDVec3 delta_pos_a = pos_a - ws_to.origin;

	RebasedState out{};
	out.local_pos = ws_to.orientation.inv_rotate(delta_pos_a);
	out.local_vel =
		ws_to.orientation.inv_rotate(vel_a - ws_to.vel) - math::SimdDVec3::cross(ws_to.omega_local, out.local_pos);
	out.local_rot = (ws_to.orientation.conjugate() * rot_a).normalized();
	out.local_omega = ws_to.orientation.inv_rotate(omega_a) - ws_to.omega_local;
	return out;
}

Result<FrameDesc> ReferenceFrameTree::get_desc(FrameHandle frame) const noexcept {
	const FrameNode *node = m_frames.find(frame);
	if (node == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	return FrameDesc{
		node->parent,
		node->local_origin,
		node->local_velocity,
		node->local_accel,
		node->local_orientation,
		node->local_angular_vel,
		node->local_angular_accel,
	};
}

Result<FrameHandle> ReferenceFrameTree::parent_of(FrameHandle frame) const noexcept {
	if (!frame.is_valid()) {
		return FrameHandle::invalid();
	}
	const FrameNode *node = m_frames.find(frame);
	if (node == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	return node->parent;
}

bool ReferenceFrameTree::is_alive(FrameHandle frame) const noexcept {
	return m_frames.is_alive(frame);
}

} // namespace boil::matter
