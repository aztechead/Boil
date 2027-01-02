// Boil Physics Engine — Layer 6 Checkpoint v4/v5 Extended Domain Serializer
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L2_geometry/sdf_checkpoint.hpp"
#include "L6_world/world_impl.hpp"

#include <cstddef>
#include <cstdint>

namespace boil::world {

struct SdfCheckpointExtEntry {
	std::size_t terrain_index = 0u;
	std::size_t blob_offset = 0u;
	std::size_t blob_bytes = 0u;
	geom::SdfCheckpointPlan plan{};
};

struct Water3dCheckpointExtEntry {
	std::size_t water_index = 0u;
	std::size_t blob_offset = 0u;
	std::size_t blob_bytes = 0u;
};

struct CheckpointExtPlans {
	core::AlignedBuffer<SdfCheckpointExtEntry> sdf_plans;
	core::AlignedBuffer<Water3dCheckpointExtEntry> water_plans;
	std::size_t meta_offset = 0u;
	bool has_meta = false;
	std::size_t end_pos = 0u;
};

[[nodiscard]] Result<uint64_t> compute_checkpoint_ext_bytes(const WorldCore &core) noexcept;

[[nodiscard]] bool write_checkpoint_ext(
	const WorldCore &core, uint8_t *dst, std::size_t cap, std::size_t &io_pos) noexcept;

[[nodiscard]] ErrorCode validate_checkpoint_ext(
	const WorldCore &core, const uint8_t *src, std::size_t size, std::size_t &io_pos,
	uint32_t version, CheckpointExtPlans *out_plans = nullptr) noexcept;

[[nodiscard]] ErrorCode reserve_checkpoint_ext(
	WorldCore &core, const CheckpointExtPlans &plans) noexcept;

[[nodiscard]] ErrorCode apply_checkpoint_ext(
	WorldCore &core, const uint8_t *src, std::size_t size, std::size_t &io_pos,
	uint32_t version, const CheckpointExtPlans *plans = nullptr) noexcept;

} // namespace boil::world
