// Boil Physics Engine — Test Runner Entry
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include <boil/platform.hpp>

namespace boil::core {
uint32_t abi_version_packed() noexcept;
}

TEST_SUITE("L0_Platform") {
	TEST_CASE("AppleSiliconPlatformAndVersion") {
		const auto v = boil::get_version();
		CHECK(v.major == 0);
		CHECK(v.minor == 1);
		CHECK(v.patch == 0);
		CHECK(boil::core::abi_version_packed() == ((0u << 16u) | (1u << 8u) | 0u));
		CHECK(BOIL_CACHE_LINE_SIZE == 128);
		CHECK(BOIL_SIMD_ALIGN == 16);
	}
}
