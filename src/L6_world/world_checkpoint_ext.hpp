// Boil Physics Engine — Layer 6 Checkpoint v4 Extended Domain Serializer
// SPDX-License-Identifier: MIT

#pragma once

#include "L6_world/world_impl.hpp"

#include <cstddef>
#include <cstdint>

namespace boil::world {

[[nodiscard]] Result<uint64_t> compute_checkpoint_ext_bytes(const WorldCore &core) noexcept;

[[nodiscard]] bool write_checkpoint_ext(
	const WorldCore &core, uint8_t *dst, std::size_t cap, std::size_t &io_pos) noexcept;

[[nodiscard]] ErrorCode validate_checkpoint_ext(
	const WorldCore &core, const uint8_t *src, std::size_t size, std::size_t &io_pos) noexcept;

[[nodiscard]] ErrorCode apply_checkpoint_ext(
	WorldCore &core, const uint8_t *src, std::size_t size, std::size_t &io_pos) noexcept;

} // namespace boil::world
