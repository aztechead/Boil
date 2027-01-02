// Boil Physics Engine — Layer 6 Checkpoint v5 Optional Trailing Codecs (CHR1/JNT1/SFT1/AUX1)
// SPDX-License-Identifier: MIT

#include "L6_world/world_checkpoint_trailers.hpp"

#include <cmath>
#include <cstring>
#include <limits>

namespace boil::world {
namespace {

inline constexpr uint32_t kChr1Magic = 0x43485231u; // "CHR1"
inline constexpr uint32_t kJnt1Magic = 0x4A4E5431u; // "JNT1"
inline constexpr uint32_t kSft1Magic = 0x53465431u; // "SFT1"
inline constexpr uint32_t kAux1Magic = 0x41555831u; // "AUX1"
inline constexpr uint32_t kSfc1Magic = 0x53464331u; // "SFC1"
inline constexpr uint32_t kAux2Magic = 0x41555832u; // "AUX2"
inline constexpr uint32_t kAux3Magic = 0x41555833u; // "AUX3"

inline constexpr uint32_t kSeenChr1 = 1u << 3u;
inline constexpr uint32_t kSeenJnt1 = 1u << 4u;
inline constexpr uint32_t kSeenSft1 = 1u << 5u;
inline constexpr uint32_t kSeenAux1 = 1u << 6u;
inline constexpr uint32_t kSeenSfc1 = 1u << 7u;
inline constexpr uint32_t kSeenAux2 = 1u << 8u;
inline constexpr uint32_t kSeenAux3 = 1u << 9u;

inline constexpr uint64_t kHandleBytes = 2u * sizeof(uint32_t);
inline constexpr uint64_t kSpacePosBytes = 3u * sizeof(int64_t) + 3u * sizeof(double);
inline constexpr uint64_t kChrRecordBaseBytes =
	kHandleBytes + 3u * sizeof(float) + 4u * sizeof(float) + 3u * sizeof(float) +
	sizeof(uint8_t) + 3u * sizeof(float) + 3u * sizeof(float) + sizeof(uint32_t);
inline constexpr uint64_t kJntRecordBytes =
	2u * kHandleBytes + 6u * (3u * sizeof(float)) + 4u * sizeof(float) + 3u * sizeof(float) +
	sizeof(uint8_t) + sizeof(uint8_t) + kSpacePosBytes;
inline constexpr uint64_t kSftHeaderBytes = 3u * sizeof(uint32_t);
inline constexpr uint64_t kSftPinBytes =
	sizeof(uint32_t) + kHandleBytes + 3u * sizeof(float) + 2u * sizeof(float) + sizeof(uint8_t);
inline constexpr uint64_t kSftEdgeBytes = 2u * sizeof(float) + sizeof(uint8_t);
inline constexpr uint64_t kAuxHeaderBytes = 2u * sizeof(uint32_t) + 3u * sizeof(uint32_t);
inline constexpr uint64_t kAuxCompHeaderBytes = kHandleBytes + sizeof(uint32_t);
inline constexpr uint64_t kAuxAttachBytes = 2u * kHandleBytes + kSpacePosBytes + 4u * sizeof(double);
inline constexpr uint64_t kAuxAirBytes = kHandleBytes + 3u * sizeof(float) + sizeof(uint8_t);
inline constexpr uint64_t kAuxBuoyBytes =
	kHandleBytes + 2u * sizeof(float) + 3u * (3u * sizeof(float)) + sizeof(uint8_t);

[[nodiscard]] bool checked_add(uint64_t a, uint64_t b, uint64_t &out) noexcept {
	if (b > std::numeric_limits<uint64_t>::max() - a) return false;
	out = a + b;
	return true;
}

[[nodiscard]] bool checked_mul(uint64_t a, uint64_t b, uint64_t &out) noexcept {
	if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
	out = a * b;
	return true;
}

[[nodiscard]] bool fin_f(float v) noexcept { return std::isfinite(v); }
[[nodiscard]] bool fin_d(double v) noexcept { return std::isfinite(v); }
[[nodiscard]] bool fin_v3(const math::SimdVec3 &v) noexcept { return fin_f(v.x()) && fin_f(v.y()) && fin_f(v.z()); }
[[nodiscard]] bool valid_q4(const math::SimdQuat &q) noexcept {
	return fin_f(q.x()) && fin_f(q.y()) && fin_f(q.z()) && fin_f(q.w()) && q.length_sq() > 1.0e-12f;
}
[[nodiscard]] bool valid_dq(const math::DQuat &q) noexcept {
	return fin_d(q.x()) && fin_d(q.y()) && fin_d(q.z()) && fin_d(q.w()) && q.length_sq() > 1.0e-24;
}

[[nodiscard]] bool shape_tree_contains(
	const geom::ShapeStore &shapes, ShapeHandle root, ShapeHandle target, uint32_t depth = 0u) noexcept {
	if (!root.is_valid() || depth >= 16u) return false;
	if (root == target) return true;
	const geom::ShapeRecord *rec = shapes.find(root);
	if (rec == nullptr) return false;
	if (rec->kind == geom::ShapeKind::Scaled || rec->kind == geom::ShapeKind::Transformed ||
	    rec->kind == geom::ShapeKind::OffsetCom) {
		return shape_tree_contains(shapes, rec->decorator.child, target, depth + 1u);
	}
	if (rec->kind == geom::ShapeKind::Compound) {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr) return false;
		for (uint32_t i = 0u; i < comp->child_count(); ++i) {
			if (shape_tree_contains(shapes, comp->child(i).shape, target, depth + 1u)) return true;
		}
	}
	return false;
}

[[nodiscard]] uint32_t count_live_compounds(const geom::ShapeStore &shapes) noexcept {
	uint32_t n = 0u;
	for (const geom::ShapeRecord &rec : shapes.records()) {
		if (rec.kind == geom::ShapeKind::Compound && shapes.compound(rec.payload_index) != nullptr) ++n;
	}
	return n;
}

struct TrailerWriter {
	uint8_t *dst = nullptr;
	std::size_t cap = 0u;
	std::size_t pos = 0u;
	bool ok = true;

	void put(const void *s, std::size_t n) noexcept {
		if (!ok || n > cap - pos) { ok = false; return; }
		if (n > 0u) std::memcpy(dst + pos, s, n);
		pos += n;
	}
	void u8(uint8_t v) noexcept { put(&v, 1u); }
	void u32(uint32_t v) noexcept { put(&v, 4u); }
	void i64(int64_t v) noexcept { put(&v, 8u); }
	void f32(float v) noexcept { put(&v, 4u); }
	void f64(double v) noexcept { put(&v, 8u); }
	void v3(const math::SimdVec3 &v) noexcept { f32(v.x()); f32(v.y()); f32(v.z()); }
	void q4(const math::SimdQuat &q) noexcept { f32(q.x()); f32(q.y()); f32(q.z()); f32(q.w()); }
	void dq(const math::DQuat &q) noexcept { f64(q.x()); f64(q.y()); f64(q.z()); f64(q.w()); }
	void spos(const matter::SpacePos &p) noexcept { i64(p.cx); i64(p.cy); i64(p.cz); f64(p.lx); f64(p.ly); f64(p.lz); }
	template <typename H> void handle(H h) noexcept { u32(h.index); u32(h.generation); }
};

struct TrailerReader {
	const uint8_t *src = nullptr;
	std::size_t size = 0u;
	std::size_t pos = 0u;

	[[nodiscard]] bool get(void *d, std::size_t n) noexcept {
		if (n > size - pos) return false;
		if (n > 0u) std::memcpy(d, src + pos, n);
		pos += n;
		return true;
	}
	[[nodiscard]] bool u8(uint8_t &v) noexcept { return get(&v, 1u); }
	[[nodiscard]] bool u32(uint32_t &v) noexcept { return get(&v, 4u); }
	[[nodiscard]] bool i64(int64_t &v) noexcept { return get(&v, 8u); }
	[[nodiscard]] bool f32(float &v) noexcept { return get(&v, 4u); }
	[[nodiscard]] bool f64(double &v) noexcept { return get(&v, 8u); }
	[[nodiscard]] bool spos(matter::SpacePos &p) noexcept {
		int64_t cx = 0, cy = 0, cz = 0;
		double lx = 0.0, ly = 0.0, lz = 0.0;
		if (!i64(cx) || !i64(cy) || !i64(cz) || !f64(lx) || !f64(ly) || !f64(lz)) return false;
		p = matter::SpacePos{cx, cy, cz, lx, ly, lz};
		return true;
	}
	[[nodiscard]] bool v3(math::SimdVec3 &v) noexcept {
		float x = 0.0f, y = 0.0f, z = 0.0f;
		if (!f32(x) || !f32(y) || !f32(z)) return false;
		v = math::SimdVec3(x, y, z);
		return true;
	}
	[[nodiscard]] bool q4(math::SimdQuat &q) noexcept {
		float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
		if (!f32(x) || !f32(y) || !f32(z) || !f32(w)) return false;
		q = math::SimdQuat(x, y, z, w);
		return true;
	}
	[[nodiscard]] bool dq(math::DQuat &q) noexcept {
		double x = 0.0, y = 0.0, z = 0.0, w = 1.0;
		if (!f64(x) || !f64(y) || !f64(z) || !f64(w)) return false;
		q = math::DQuat(x, y, z, w);
		return true;
	}
	template <typename H> [[nodiscard]] bool handle(H &out) noexcept {
		uint32_t idx = 0u, gen = 0u;
		if (!u32(idx) || !u32(gen)) return false;
		out = H::make(idx, gen);
		return true;
	}
};

template <bool Apply>
[[nodiscard]] ErrorCode process_chr1(WorldCore &core, TrailerReader &r) noexcept {
	uint32_t count = 0u;
	if (!r.u32(count)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (count != core.characters.count()) return ErrorCode::InvalidState;
	}
	auto chars = core.characters.characters();
	for (uint32_t i = 0u; i < count; ++i) {
		actors::CharacterVirtual &ch = chars[i];
		BodyHandle ref_body{};
		math::SimdVec3 lpos{}, lvel{}, up{};
		math::SimdQuat lrot{};
		uint8_t flags = 0u;
		float hh = 0.0f, rad = 0.0f, mass = 0.0f;
		uint32_t ign_n = 0u;
		if (!r.handle(ref_body) || !r.v3(lpos) || !r.q4(lrot) || !r.v3(lvel) || !r.u8(flags) ||
		    !r.v3(up) || !r.f32(hh) || !r.f32(rad) || !r.f32(mass) || !r.u32(ign_n)) {
			return ErrorCode::InvalidArgument;
		}
		if (ign_n > actors::CharacterVirtual::kMaxIgnoredBodies || ign_n > (r.size - r.pos) / kHandleBytes) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			if ((flags & ~0x0Fu) != 0u || !fin_v3(lpos) || !valid_q4(lrot) || !fin_v3(lvel) ||
			    !fin_v3(up) || up.length_sq() <= 1.0e-12f ||
			    !fin_f(hh) || hh < 0.0f || !fin_f(rad) || rad <= 0.0f || !fin_f(mass) || mass <= 0.0f) {
				return ErrorCode::InvalidArgument;
			}
			if ((flags & 1u) != 0u && (!ref_body.is_valid() || !core.bodies.is_alive(ref_body))) {
				return ErrorCode::InvalidState;
			}
			for (uint32_t k = 0u; k < ign_n; ++k) {
				BodyHandle bh{};
				if (!r.handle(bh)) return ErrorCode::InvalidArgument;
				if (!bh.is_valid()) return ErrorCode::InvalidArgument;
			}
		} else {
			ch.frame.ref_body = ref_body;
			ch.frame.local_pos = lpos;
			ch.frame.local_rot = lrot.normalized();
			ch.frame.local_vel = lvel;
			ch.frame.attached = (flags & 1u) != 0u;
			ch.frame.seated = (flags & 2u) != 0u;
			ch.zero_g = (flags & 4u) != 0u;
			ch.frame.zero_g = ch.zero_g;
			ch.up_override = (flags & 8u) != 0u;
			ch.config.up = up.normalized();
			ch.config.half_height = hh;
			ch.config.radius = rad;
			ch.config.mass = mass;
			ch.ignored_count = ign_n;
			for (uint32_t k = 0u; k < ign_n; ++k) (void)r.handle(ch.ignored_bodies[k]);
			for (uint32_t k = ign_n; k < actors::CharacterVirtual::kMaxIgnoredBodies; ++k) {
				ch.ignored_bodies[k] = BodyHandle::invalid();
			}
			ch.last_frame_fict_accel = math::SimdDVec3::zero();
			if (!ch.frame.attached) ch.has_prev_ref_vel = false;
		}
	}
	return ErrorCode::Ok;
}

template <bool Apply>
[[nodiscard]] ErrorCode process_jnt1(WorldCore &core, TrailerReader &r) noexcept {
	uint32_t count = 0u;
	if (!r.u32(count)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (count != static_cast<uint32_t>(core.constraints.size())) return ErrorCode::InvalidState;
	}
	auto entries = core.constraints.dense_span();
	for (uint32_t i = 0u; i < count; ++i) {
		rigid::ConstraintEntry &e = entries[i];
		BodyHandle ha{}, hb{};
		math::SimdVec3 pa{}, pb{}, aa{}, ab{}, na{}, nb{};
		math::SimdQuat rq{};
		float ft = 0.0f, fd = 0.0f, yf = 0.0f;
		uint8_t cc = 0u, has_wa = 0u;
		matter::SpacePos wa = matter::SpacePos::origin();
		if (!r.handle(ha) || !r.handle(hb) || !r.v3(pa) || !r.v3(pb) ||
		    !r.v3(aa) || !r.v3(ab) || !r.v3(na) || !r.v3(nb) || !r.q4(rq) ||
		    !r.f32(ft) || !r.f32(fd) || !r.f32(yf) || !r.u8(cc) ||
		    !r.u8(has_wa) || !r.spos(wa)) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			if ((!ha.is_valid() && !hb.is_valid()) || (ha.is_valid() && ha == hb) || cc > 1u ||
			    has_wa > 1u || (has_wa != 0u && !wa.is_finite()) ||
			    !fin_v3(pa) || !fin_v3(pb) || !fin_v3(aa) || !fin_v3(ab) || !fin_v3(na) || !fin_v3(nb) ||
			    aa.length_sq() <= 1.0e-12f || ab.length_sq() <= 1.0e-12f || !valid_q4(rq) ||
			    !fin_f(ft) || ft < 0.0f || !fin_f(fd) || fd < 0.0f || !fin_f(yf) || yf < 0.0f) {
				return ErrorCode::InvalidArgument;
			}
			if ((ha.is_valid() && !core.bodies.is_alive(ha)) || (hb.is_valid() && !core.bodies.is_alive(hb))) {
				return ErrorCode::InvalidState;
			}
		} else {
			const uint32_t sa = ha.is_valid() ? core.bodies.slot_of(ha) : kInvalidIndex;
			const uint32_t sb = hb.is_valid() ? core.bodies.slot_of(hb) : kInvalidIndex;
			e.desc.body_a = sa;
			e.desc.body_b = sb;
			e.desc.local_pos_a = pa;
			e.desc.local_pos_b = pb;
			e.desc.local_axis_a = aa;
			e.desc.local_axis_b = ab;
			e.desc.local_normal_a = na;
			e.desc.local_normal_b = nb;
			e.desc.ref_rel_rot = rq.normalized();
			e.desc.fatigue_threshold_n = ft;
			e.desc.fatigue_decay_rate = fd;
			e.desc.yield_force_n = yf;
			e.desc.collide_connected = (cc != 0u);
			for (JointMeta &jm : core.joint_meta.span()) {
				if (jm.handle != e.handle) continue;
				jm.body_a = ha;
				jm.body_b = hb;
				jm.has_world_anchor = (has_wa != 0u);
				jm.world_anchor = wa;
				break;
			}
		}
	}
	return ErrorCode::Ok;
}

template <bool Apply>
[[nodiscard]] ErrorCode process_sft1(WorldCore &core, TrailerReader &r) noexcept {
	uint32_t count = 0u;
	if (!r.u32(count)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (count != static_cast<uint32_t>(core.soft_bodies.size())) return ErrorCode::InvalidState;
	}
	auto sbs = core.soft_bodies.dense_span();
	core::AlignedBuffer<soft::PinConstraint, 16> pins;
	core::AlignedBuffer<BodyHandle, 16> ignored;
	core::AlignedBuffer<float, 16> rest_lens, compliances;
	core::AlignedBuffer<uint8_t, 16> tension_flags;
	for (uint32_t i = 0u; i < count; ++i) {
		soft::SoftBodySim &sb = sbs[i];
		uint32_t pin_n = 0u, ign_n = 0u, edge_n = 0u;
		if (!r.u32(pin_n) || pin_n > (r.size - r.pos) / kSftPinBytes) return ErrorCode::InvalidArgument;
		if constexpr (Apply) {
			pins.clear();
			if (pin_n > 0u && pins.try_reserve(pin_n) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
		}
		for (uint32_t p = 0u; p < pin_n; ++p) {
			uint32_t vtx = 0u;
			BodyHandle bh{};
			math::SimdVec3 anchor{};
			float comp = 0.0f, rest_len = 0.0f;
			uint8_t tension_only = 0u;
			if (!r.u32(vtx) || !r.handle(bh) || !r.v3(anchor) ||
			    !r.f32(comp) || !r.f32(rest_len) || !r.u8(tension_only)) {
				return ErrorCode::InvalidArgument;
			}
			if constexpr (!Apply) {
				if (vtx >= sb.vertex_count() || !bh.is_valid() || !anchor.is_finite() ||
				    !fin_f(comp) || comp < 0.0f || !fin_f(rest_len) || rest_len < 0.0f || tension_only > 1u) {
					return ErrorCode::InvalidArgument;
				}
				if (!core.bodies.is_alive(bh)) return ErrorCode::InvalidState;
			} else {
				const uint32_t slot = core.bodies.slot_of(bh);
				(void)pins.try_push_back(soft::PinConstraint{
					vtx, slot, anchor, comp, bh, rest_len, tension_only != 0u});
			}
		}
		if (!r.u32(ign_n) || ign_n > (r.size - r.pos) / kHandleBytes) return ErrorCode::InvalidArgument;
		if constexpr (Apply) {
			ignored.clear();
			if (ign_n > 0u && ignored.try_reserve(ign_n) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
		}
		for (uint32_t k = 0u; k < ign_n; ++k) {
			BodyHandle bh{};
			if (!r.handle(bh)) return ErrorCode::InvalidArgument;
			if constexpr (!Apply) {
				if (!bh.is_valid()) return ErrorCode::InvalidArgument;
			} else {
				(void)ignored.try_push_back(bh);
			}
		}
		if (!r.u32(edge_n) || edge_n > (r.size - r.pos) / kSftEdgeBytes) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (edge_n != sb.edge_count()) return ErrorCode::InvalidState;
		} else {
			rest_lens.clear(); compliances.clear(); tension_flags.clear();
			if (edge_n > 0u && (rest_lens.try_reserve(edge_n) != ErrorCode::Ok ||
			    compliances.try_reserve(edge_n) != ErrorCode::Ok ||
			    tension_flags.try_reserve(edge_n) != ErrorCode::Ok)) {
				return ErrorCode::OutOfMemory;
			}
		}
		for (uint32_t e = 0u; e < edge_n; ++e) {
			float rl = 0.0f, comp = 0.0f;
			uint8_t t_only = 0u;
			if (!r.f32(rl) || !r.f32(comp) || !r.u8(t_only)) return ErrorCode::InvalidArgument;
			if constexpr (!Apply) {
				if (!fin_f(rl) || rl < 0.0f || !fin_f(comp) || comp < 0.0f || t_only > 1u) {
					return ErrorCode::InvalidArgument;
				}
			} else {
				(void)rest_lens.try_push_back(rl);
				(void)compliances.try_push_back(comp);
				(void)tension_flags.try_push_back(t_only);
			}
		}
		if constexpr (Apply) {
			const Result<void> res = sb.restore_pins_and_ignored(pins.span(), ignored.span());
			if (!res.ok()) return res.error();
			const Result<void> eres = sb.restore_edge_params(
				rest_lens.span(), compliances.span(), tension_flags.span());
			if (!eres.ok()) return eres.error();
		}
	}
	return ErrorCode::Ok;
}

template <bool Apply>
[[nodiscard]] ErrorCode process_aux1(WorldCore &core, TrailerReader &r) noexcept {
	uint32_t comp_n = 0u;
	if (!r.u32(comp_n)) return ErrorCode::InvalidArgument;
	core::AlignedBuffer<ShapeHandle, 16> seen_comps;
	core::AlignedBuffer<ShapeHandle, 16> dirty_comps;
	if constexpr (!Apply) {
		if (comp_n != count_live_compounds(core.shapes)) return ErrorCode::InvalidState;
		if (comp_n > 0u && seen_comps.try_reserve(comp_n) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	}
	for (uint32_t i = 0u; i < comp_n; ++i) {
		ShapeHandle sh{};
		uint32_t cc = 0u;
		if (!r.handle(sh) || !r.u32(cc)) return ErrorCode::InvalidArgument;
		const uint64_t byte_n64 = (static_cast<uint64_t>(cc) + 7u) >> 3u;
		if (byte_n64 > r.size - r.pos) return ErrorCode::InvalidArgument;
		const std::size_t byte_n = static_cast<std::size_t>(byte_n64);
		if constexpr (!Apply) {
			const geom::ShapeRecord *rec = core.shapes.find(sh);
			if (rec == nullptr || rec->kind != geom::ShapeKind::Compound) return ErrorCode::InvalidState;
			const geom::CompoundLayout *comp = core.shapes.compound(rec->payload_index);
			if (comp == nullptr || cc != comp->child_count()) return ErrorCode::InvalidState;
			if ((cc & 7u) != 0u && byte_n > 0u && (r.src[r.pos + byte_n - 1u] >> (cc & 7u)) != 0u) {
				return ErrorCode::InvalidArgument;
			}
			for (const ShapeHandle prev : seen_comps.span()) {
				if (prev == sh) return ErrorCode::InvalidArgument;
			}
			(void)seen_comps.try_push_back(sh);
		} else {
			geom::ShapeRecord *rec = core.shapes.find_mut(sh);
			geom::CompoundLayout *comp = core.shapes.compound_mut(rec->payload_index);
			bool changed = false;
			for (uint32_t c = 0u; c < cc; ++c) {
				const bool en = ((r.src[r.pos + (c >> 3u)] >> (c & 7u)) & 1u) != 0u;
				if (comp->is_child_enabled(c) != en) {
					(void)comp->set_child_enabled(c, en);
					changed = true;
				}
			}
			if (changed) {
				rec->local_bounds = comp->bounds();
				(void)dirty_comps.try_push_back(sh);
			}
		}
		r.pos += byte_n;
	}
	if constexpr (Apply) {
		if (!dirty_comps.empty()) {
			const auto body_shapes = core.bodies.shapes();
			for (uint32_t s = 0u, bn = static_cast<uint32_t>(core.bodies.size()); s < bn; ++s) {
				bool hit = false;
				for (const ShapeHandle dh : dirty_comps.span()) {
					if (shape_tree_contains(core.shapes, body_shapes[s], dh)) { hit = true; break; }
				}
				if (!hit) continue;
				core.shapes.refresh_bounds(body_shapes[s]);
				core.manifold_cache.invalidate_slot(s);
				sync_single_body_bounds(core, s);
			}
		}
	}

	uint32_t att_n = 0u;
	if (!r.u32(att_n) || att_n > (r.size - r.pos) / kAuxAttachBytes) return ErrorCode::InvalidArgument;
	core::AlignedBuffer<FrameBodyAttach> tmp_att;
	if constexpr (Apply) {
		if (att_n > 0u && tmp_att.try_reserve(att_n) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	}
	for (uint32_t i = 0u; i < att_n; ++i) {
		FrameBodyAttach fa{};
		if (!r.handle(fa.body) || !r.handle(fa.frame) || !r.spos(fa.local_pos) || !r.dq(fa.local_rot)) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			if (!fa.body.is_valid() || !core.bodies.is_alive(fa.body) ||
			    !fa.frame.is_valid() || !core.frames.is_alive(fa.frame)) return ErrorCode::InvalidState;
			if (!fa.local_pos.is_finite() || !valid_dq(fa.local_rot)) return ErrorCode::InvalidArgument;
		} else {
			(void)tmp_att.try_push_back(fa);
		}
	}
	if constexpr (Apply) core.frame_attachments = std::move(tmp_att);

	uint32_t air_n = 0u;
	if (!r.u32(air_n) || air_n > (r.size - r.pos) / kAuxAirBytes) return ErrorCode::InvalidArgument;
	core::AlignedBuffer<fluid::AirSolver::AirBodyEntry, 16> tmp_air;
	if constexpr (Apply) {
		if (air_n > 0u && tmp_air.try_reserve(air_n) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	}
	for (uint32_t i = 0u; i < air_n; ++i) {
		BodyHandle bh{};
		float drag = 0.0f, mag = 0.0f, buoy = 0.0f;
		uint8_t comp_drag = 0u;
		if (!r.handle(bh) || !r.f32(drag) || !r.f32(mag) || !r.f32(buoy) || !r.u8(comp_drag)) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			if (!bh.is_valid() || !core.bodies.is_alive(bh)) return ErrorCode::InvalidState;
			if (!fin_f(drag) || drag < 0.0f || !fin_f(mag) || mag < 0.0f ||
			    !fin_f(buoy) || buoy < 0.0f || comp_drag > 1u) return ErrorCode::InvalidArgument;
		} else {
			(void)tmp_air.try_push_back(fluid::AirSolver::AirBodyEntry{
				bh, fluid::AirBodyParams{drag, mag, buoy, comp_drag != 0u}});
		}
	}
	if constexpr (Apply) {
		core.air.clear_body_air_params();
		for (const auto &ae : tmp_air.span()) {
			const Result<void> res = core.air.set_body_air_params(ae.body, ae.params);
			if (!res.ok()) return res.error();
		}
	}

	uint32_t water_n = 0u;
	if (!r.u32(water_n)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (water_n != core.waters.size()) return ErrorCode::InvalidState;
	}
	auto waters = core.waters.dense_span();
	core::AlignedBuffer<fluid::WaterSolver::BuoyancyBodyEntry, 16> tmp_buoy;
	for (uint32_t wi = 0u; wi < water_n; ++wi) {
		uint32_t entry_n = 0u;
		if (!r.u32(entry_n) || entry_n > (r.size - r.pos) / kAuxBuoyBytes) return ErrorCode::InvalidArgument;
		if constexpr (Apply) {
			tmp_buoy.clear();
			if (entry_n > 0u && tmp_buoy.try_reserve(entry_n) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
		}
		for (uint32_t ei = 0u; ei < entry_n; ++ei) {
			BodyHandle bh{};
			fluid::BuoyancyBodyParams bp{};
			if (!r.handle(bh) || !r.f32(bp.displaced_volume_m3) || !r.f32(bp.ballast_mass_kg) ||
			    !r.v3(bp.cob_offset_local) || !r.v3(bp.added_mass_diag) || !r.v3(bp.added_inertia_diag) ||
			    !r.u8(bp.auto_added_mass_mode)) {
				return ErrorCode::InvalidArgument;
			}
			if constexpr (!Apply) {
				if (!bh.is_valid() || !core.bodies.is_alive(bh)) return ErrorCode::InvalidState;
				if (!fin_f(bp.displaced_volume_m3) || bp.displaced_volume_m3 < 0.0f ||
				    !fin_f(bp.ballast_mass_kg) || bp.ballast_mass_kg < 0.0f ||
				    !fin_v3(bp.cob_offset_local) ||
				    !fin_v3(bp.added_mass_diag) || bp.added_mass_diag.x() < 0.0f ||
				    bp.added_mass_diag.y() < 0.0f || bp.added_mass_diag.z() < 0.0f ||
				    !fin_v3(bp.added_inertia_diag) || bp.added_inertia_diag.x() < 0.0f ||
				    bp.added_inertia_diag.y() < 0.0f || bp.added_inertia_diag.z() < 0.0f ||
				    bp.auto_added_mass_mode > 2u) {
					return ErrorCode::InvalidArgument;
				}
			} else {
				(void)tmp_buoy.try_push_back(fluid::WaterSolver::BuoyancyBodyEntry{bh, bp});
			}
		}
		if constexpr (Apply) {
			waters[wi].clear_buoyancy_params();
			for (const auto &be : tmp_buoy.span()) {
				const Result<void> res = waters[wi].set_body_buoyancy_params(be.body, be.params);
				if (!res.ok()) return res.error();
			}
		}
	}
	return ErrorCode::Ok;
}

} // namespace

ErrorCode add_checkpoint_trailer_bytes(const WorldCore &core, uint64_t &io_total) noexcept {
	uint64_t prod = 0u;
	if (core.characters.count() > 0u) {
		if (!checked_add(io_total, 2u * sizeof(uint32_t), io_total)) return ErrorCode::OutOfCapacity;
		for (const actors::CharacterVirtual &ch : core.characters.characters()) {
			if (!checked_add(io_total, kChrRecordBaseBytes, io_total) ||
			    !checked_mul(ch.ignored_count, kHandleBytes, prod) ||
			    !checked_add(io_total, prod, io_total)) {
				return ErrorCode::OutOfCapacity;
			}
		}
	}
	if (!core.constraints.empty()) {
		if (!checked_add(io_total, 2u * sizeof(uint32_t), io_total) ||
		    !checked_mul(core.constraints.size(), kJntRecordBytes, prod) ||
		    !checked_add(io_total, prod, io_total)) {
			return ErrorCode::OutOfCapacity;
		}
	}
	if (!core.soft_bodies.empty()) {
		if (!checked_add(io_total, 2u * sizeof(uint32_t), io_total)) return ErrorCode::OutOfCapacity;
		for (const soft::SoftBodySim &sb : core.soft_bodies.dense_span()) {
			if (!checked_add(io_total, kSftHeaderBytes, io_total) ||
			    !checked_mul(sb.pin_count(), kSftPinBytes, prod) ||
			    !checked_add(io_total, prod, io_total) ||
			    !checked_mul(sb.ignored_bodies().size(), kHandleBytes, prod) ||
			    !checked_add(io_total, prod, io_total) ||
			    !checked_mul(sb.edge_count(), kSftEdgeBytes, prod) ||
			    !checked_add(io_total, prod, io_total)) {
				return ErrorCode::OutOfCapacity;
			}
		}
	}
	if (!checked_add(io_total, kAuxHeaderBytes, io_total)) return ErrorCode::OutOfCapacity;
	for (const geom::ShapeRecord &rec : core.shapes.records()) {
		if (rec.kind != geom::ShapeKind::Compound) continue;
		const geom::CompoundLayout *comp = core.shapes.compound(rec.payload_index);
		if (comp == nullptr) continue;
		const uint64_t bit_bytes = (static_cast<uint64_t>(comp->child_count()) + 7u) >> 3u;
		if (!checked_add(io_total, kAuxCompHeaderBytes, io_total) ||
		    !checked_add(io_total, bit_bytes, io_total)) {
			return ErrorCode::OutOfCapacity;
		}
	}
	if (!checked_mul(core.frame_attachments.size(), kAuxAttachBytes, prod) ||
	    !checked_add(io_total, prod, io_total) ||
	    !checked_mul(core.air.body_air_params_entries().size(), kAuxAirBytes, prod) ||
	    !checked_add(io_total, prod, io_total)) {
		return ErrorCode::OutOfCapacity;
	}
	for (const fluid::WaterSolver &ws : core.waters.dense_span()) {
		if (!checked_add(io_total, sizeof(uint32_t), io_total) ||
		    !checked_mul(ws.buoyancy_params_entries().size(), kAuxBuoyBytes, prod) ||
		    !checked_add(io_total, prod, io_total)) {
			return ErrorCode::OutOfCapacity;
		}
	}
	if (const ErrorCode err = add_soft_config_trailer_bytes(core, io_total); err != ErrorCode::Ok) return err;
	if (const ErrorCode err = add_aux2_trailer_bytes(core, io_total); err != ErrorCode::Ok) return err;
	return add_aux3_trailer_bytes(core, io_total);
}

bool write_checkpoint_trailers(
	const WorldCore &core, uint8_t *dst, std::size_t cap, std::size_t &io_pos) noexcept {
	TrailerWriter w{dst, cap, io_pos, true};
	if (core.characters.count() > 0u) {
		w.u32(kChr1Magic);
		w.u32(core.characters.count());
		for (const actors::CharacterVirtual &ch : core.characters.characters()) {
			const uint8_t flags =
				(ch.frame.attached ? 1u : 0u) |
				(ch.frame.seated ? 2u : 0u) |
				(ch.zero_g ? 4u : 0u) |
				(ch.up_override ? 8u : 0u);
			w.handle(ch.frame.ref_body);
			w.v3(ch.frame.local_pos);
			w.q4(ch.frame.local_rot);
			w.v3(ch.frame.local_vel);
			w.u8(flags);
			w.v3(ch.config.up);
			w.f32(ch.config.half_height);
			w.f32(ch.config.radius);
			w.f32(ch.config.mass);
			w.u32(ch.ignored_count);
			for (uint32_t k = 0u; k < ch.ignored_count; ++k) w.handle(ch.ignored_bodies[k]);
		}
	}
	if (!core.constraints.empty()) {
		w.u32(kJnt1Magic);
		w.u32(static_cast<uint32_t>(core.constraints.size()));
		const std::size_t bc = core.bodies.size();
		for (const rigid::ConstraintEntry &e : core.constraints.dense_span()) {
			const BodyHandle ha = (e.desc.body_a < bc) ? core.bodies.handle_at_slot(e.desc.body_a) : BodyHandle::invalid();
			const BodyHandle hb = (e.desc.body_b < bc) ? core.bodies.handle_at_slot(e.desc.body_b) : BodyHandle::invalid();
			w.handle(ha);
			w.handle(hb);
			w.v3(e.desc.local_pos_a);
			w.v3(e.desc.local_pos_b);
			w.v3(e.desc.local_axis_a);
			w.v3(e.desc.local_axis_b);
			w.v3(e.desc.local_normal_a);
			w.v3(e.desc.local_normal_b);
			w.q4(e.desc.ref_rel_rot);
			w.f32(e.desc.fatigue_threshold_n);
			w.f32(e.desc.fatigue_decay_rate);
			w.f32(e.desc.yield_force_n);
			w.u8(e.desc.collide_connected ? 1u : 0u);
			uint8_t has_wa = 0u;
			matter::SpacePos wa = matter::SpacePos::origin();
			for (const JointMeta &jm : core.joint_meta.span()) {
				if (jm.handle == e.handle) {
					has_wa = jm.has_world_anchor ? 1u : 0u;
					wa = jm.world_anchor;
					break;
				}
			}
			w.u8(has_wa);
			w.spos(wa);
		}
	}
	if (!core.soft_bodies.empty()) {
		w.u32(kSft1Magic);
		w.u32(static_cast<uint32_t>(core.soft_bodies.size()));
		for (const soft::SoftBodySim &sb : core.soft_bodies.dense_span()) {
			const auto pins = sb.pins();
			w.u32(static_cast<uint32_t>(pins.size()));
			for (const soft::PinConstraint &pin : pins) {
				w.u32(pin.vertex);
				w.handle(pin.body_handle);
				w.v3(pin.local_anchor);
				w.f32(pin.compliance);
				w.f32(pin.rest_length);
				w.u8(pin.tension_only ? 1u : 0u);
			}
			const auto ignored = sb.ignored_bodies();
			w.u32(static_cast<uint32_t>(ignored.size()));
			for (const BodyHandle bh : ignored) w.handle(bh);
			const auto edges = sb.edges_raw();
			w.u32(static_cast<uint32_t>(edges.size()));
			for (const soft::EdgeConstraint &ed : edges) {
				w.f32(ed.rest_len);
				w.f32(ed.compliance);
				w.u8(ed.tension_only ? 1u : 0u);
			}
		}
	}
	w.u32(kAux1Magic);
	w.u32(count_live_compounds(core.shapes));
	const auto recs = core.shapes.records();
	for (std::size_t idx = 0u; idx < recs.size(); ++idx) {
		if (recs[idx].kind != geom::ShapeKind::Compound) continue;
		const geom::CompoundLayout *comp = core.shapes.compound(recs[idx].payload_index);
		if (comp == nullptr) continue;
		const uint32_t cc = comp->child_count();
		const std::size_t byte_n = static_cast<std::size_t>((static_cast<uint64_t>(cc) + 7u) >> 3u);
		w.handle(core.shapes.handle_at(idx));
		w.u32(cc);
		if (!w.ok || byte_n > w.cap - w.pos) { w.ok = false; break; }
		if (byte_n > 0u) {
			std::memset(w.dst + w.pos, 0, byte_n);
			for (uint32_t c = 0u; c < cc; ++c) {
				if (comp->is_child_enabled(c)) w.dst[w.pos + (c >> 3u)] |= static_cast<uint8_t>(1u << (c & 7u));
			}
			w.pos += byte_n;
		}
	}
	w.u32(static_cast<uint32_t>(core.frame_attachments.size()));
	for (const FrameBodyAttach &fa : core.frame_attachments.span()) {
		w.handle(fa.body);
		w.handle(fa.frame);
		w.spos(fa.local_pos);
		w.dq(fa.local_rot);
	}
	const auto air_entries = core.air.body_air_params_entries();
	w.u32(static_cast<uint32_t>(air_entries.size()));
	for (const auto &ae : air_entries) {
		w.handle(ae.body);
		w.f32(ae.params.fuselage_bluff_drag_scale);
		w.f32(ae.params.magnus_coeff);
		w.f32(ae.params.buoyancy_volume_m3);
		w.u8(ae.params.use_compressible_drag ? 1u : 0u);
	}
	const auto waters = core.waters.dense_span();
	w.u32(static_cast<uint32_t>(waters.size()));
	for (const fluid::WaterSolver &ws : waters) {
		const auto buoy_entries = ws.buoyancy_params_entries();
		w.u32(static_cast<uint32_t>(buoy_entries.size()));
		for (const auto &be : buoy_entries) {
			w.handle(be.body);
			w.f32(be.params.displaced_volume_m3);
			w.f32(be.params.ballast_mass_kg);
			w.v3(be.params.cob_offset_local);
			w.v3(be.params.added_mass_diag);
			w.v3(be.params.added_inertia_diag);
			w.u8(be.params.auto_added_mass_mode);
		}
	}
	io_pos = w.pos;
	return w.ok && write_soft_config_trailer(core, dst, cap, io_pos) &&
	       write_aux2_trailer(core, dst, cap, io_pos) && write_aux3_trailer(core, dst, cap, io_pos);
}

ErrorCode process_checkpoint_trailer_tag(
	WorldCore &core, uint32_t tag, const uint8_t *src, std::size_t size,
	std::size_t &io_pos, uint32_t &io_seen, bool apply) noexcept {
	TrailerReader r{src, size, io_pos};
	ErrorCode err = ErrorCode::InvalidArgument;
	if (tag == kChr1Magic) {
		if ((io_seen & kSeenChr1) != 0u) return ErrorCode::InvalidArgument;
		io_seen |= kSeenChr1;
		err = apply ? process_chr1<true>(core, r) : process_chr1<false>(core, r);
	} else if (tag == kJnt1Magic) {
		if ((io_seen & kSeenJnt1) != 0u) return ErrorCode::InvalidArgument;
		io_seen |= kSeenJnt1;
		err = apply ? process_jnt1<true>(core, r) : process_jnt1<false>(core, r);
	} else if (tag == kSft1Magic) {
		if ((io_seen & kSeenSft1) != 0u) return ErrorCode::InvalidArgument;
		io_seen |= kSeenSft1;
		err = apply ? process_sft1<true>(core, r) : process_sft1<false>(core, r);
	} else if (tag == kAux1Magic) {
		if ((io_seen & kSeenAux1) != 0u) return ErrorCode::InvalidArgument;
		io_seen |= kSeenAux1;
		err = apply ? process_aux1<true>(core, r) : process_aux1<false>(core, r);
	} else if (tag == kSfc1Magic) {
		if ((io_seen & kSeenSfc1) != 0u) return ErrorCode::InvalidArgument;
		io_seen |= kSeenSfc1;
		return process_soft_config_trailer(core, src, size, io_pos, apply);
	} else if (tag == kAux2Magic) {
		if ((io_seen & kSeenAux2) != 0u) return ErrorCode::InvalidArgument;
		io_seen |= kSeenAux2;
		return process_aux2_trailer(core, src, size, io_pos, apply);
	} else if (tag == kAux3Magic) {
		if ((io_seen & kSeenAux3) != 0u) return ErrorCode::InvalidArgument;
		io_seen |= kSeenAux3;
		return process_aux3_trailer(core, src, size, io_pos, apply);
	}
	io_pos = r.pos;
	return err;
}

} // namespace boil::world
