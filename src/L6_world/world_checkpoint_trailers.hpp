// Boil Physics Engine — Layer 6 Checkpoint v5 Optional Trailing Codecs (CHR1/JNT1/SFT1/AUX1/SFC1/AUX2/AUX3)
// SPDX-License-Identifier: MIT

#pragma once

#include "L6_world/world_impl.hpp"

#include <boil/result.hpp>

#include <cstddef>
#include <cstdint>

namespace boil::world {

[[nodiscard]] ErrorCode add_checkpoint_trailer_bytes(
	const WorldCore &core, uint64_t &io_total) noexcept;

[[nodiscard]] bool write_checkpoint_trailers(
	const WorldCore &core, uint8_t *dst, std::size_t cap, std::size_t &io_pos) noexcept;

[[nodiscard]] ErrorCode process_checkpoint_trailer_tag(
	WorldCore &core, uint32_t tag, const uint8_t *src, std::size_t size,
	std::size_t &io_pos, uint32_t &io_seen, bool apply) noexcept;

[[nodiscard]] ErrorCode add_soft_config_trailer_bytes(
	const WorldCore &core, uint64_t &io_total) noexcept;

[[nodiscard]] bool write_soft_config_trailer(
	const WorldCore &core, uint8_t *dst, std::size_t cap, std::size_t &io_pos) noexcept;

[[nodiscard]] ErrorCode process_soft_config_trailer(
	WorldCore &core, const uint8_t *src, std::size_t size, std::size_t &io_pos, bool apply) noexcept;

[[nodiscard]] ErrorCode add_aux2_trailer_bytes(
	const WorldCore &core, uint64_t &io_total) noexcept;

[[nodiscard]] bool write_aux2_trailer(
	const WorldCore &core, uint8_t *dst, std::size_t cap, std::size_t &io_pos) noexcept;

[[nodiscard]] ErrorCode process_aux2_trailer(
	WorldCore &core, const uint8_t *src, std::size_t size, std::size_t &io_pos, bool apply) noexcept;

[[nodiscard]] ErrorCode add_aux3_trailer_bytes(
	const WorldCore &core, uint64_t &io_total) noexcept;

[[nodiscard]] bool write_aux3_trailer(
	const WorldCore &core, uint8_t *dst, std::size_t cap, std::size_t &io_pos) noexcept;

[[nodiscard]] ErrorCode process_aux3_trailer(
	WorldCore &core, const uint8_t *src, std::size_t size, std::size_t &io_pos, bool apply) noexcept;

} // namespace boil::world
