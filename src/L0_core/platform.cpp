// Boil Physics Engine — Layer 0 Platform Probe
// SPDX-License-Identifier: MIT

#include <boil/platform.hpp>

namespace boil::core {

uint32_t abi_version_packed() noexcept {
	const auto v = get_version();
	return (v.major << 16u) | (v.minor << 8u) | v.patch;
}

} // namespace boil::core
