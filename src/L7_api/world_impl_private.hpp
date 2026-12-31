// Boil Physics Engine — Layer 7 Private World Pimpl Definition
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/world.hpp>

#include "L6_world/world_impl.hpp"

namespace boil {

struct World::Impl {
	world::WorldCore *core = nullptr;
};

} // namespace boil
