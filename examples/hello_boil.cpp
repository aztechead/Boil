// Boil Physics Engine — Hello World (C++20 Public Facade)
// SPDX-License-Identifier: MIT

#include <boil/boil.hpp>

#include <cstdio>

int main(int argc, char **argv) {
	boil::WorldDesc desc{};
	desc.enable_metal_gpu = (argc > 1);
	desc.metallib_path = (argc > 1) ? argv[1] : nullptr;

	const auto world_res = boil::World::create(desc);
	if (!world_res.ok()) {
		std::printf("Failed to create Boil world (error=%u)\n", static_cast<unsigned>(world_res.error()));
		return 1;
	}
	boil::World *world = world_res.value();

	// Static floor plane at y = 0
	const auto floor_shape = world->create_plane_shape(boil::Vec3f{0.0f, 1.0f, 0.0f}, 0.0f);
	if (!floor_shape.ok()) {
		boil::World::destroy(world);
		return 1;
	}
	boil::BodyDesc floor_desc{};
	floor_desc.shape = floor_shape.value();
	floor_desc.motion_type = boil::MotionType::Static;
	const auto floor_body = world->create_body(floor_desc);

	// Falling sphere starting at y = 10 m
	const auto sphere_shape = world->create_sphere_shape(0.5f);
	if (!floor_body.ok() || !sphere_shape.ok()) {
		boil::World::destroy(world);
		return 1;
	}
	boil::BodyDesc sphere_desc{};
	sphere_desc.shape = sphere_shape.value();
	sphere_desc.position = boil::WorldPos::from_meters(0.0, 10.0, 0.0);
	sphere_desc.motion_type = boil::MotionType::Dynamic;
	sphere_desc.mass = 5.0f;
	const auto sphere_body = world->create_body(sphere_desc);
	if (!sphere_body.ok()) {
		boil::World::destroy(world);
		return 1;
	}

	// Planetary atmosphere (Earth parameters)
	boil::AtmosphereDesc atmo{};
	atmo.spherical = true;
	atmo.planet_center = boil::WorldPos::from_meters(0.0, -boil::units::kEarthRadiusMeters, 0.0);
	atmo.planet_radius = boil::units::kEarthRadiusMeters;
	atmo.sea_level_density = boil::units::kSeaLevelAirDensity;
	atmo.scale_height = boil::units::kEarthScaleHeight;
	atmo.vacuum_cutoff_altitude = 120'000.0;
	(void)world->set_atmosphere(atmo);

	const boil::AirSampleReport air = world->sample_air(boil::WorldPos::from_meters(0.0, 0.0, 0.0));
	std::printf("Air density at sea level: %.4f kg/m^3\n", air.density);

	// Raycast downward from y = 20 m toward the falling sphere
	const boil::RayHitReport hit = world->ray_cast(
		boil::WorldPos::from_meters(0.0, 20.0, 0.0),
		boil::Vec3d{0.0, -1.0, 0.0},
		100.0);
	std::printf("Initial raycast hit=%d distance=%.3f m\n", hit.hit ? 1 : 0, hit.distance);

	// Step 60 frames at 60 Hz
	for (int i = 0; i < 60; ++i) {
		const auto step_res = world->step(1.0 / 60.0, 1u);
		if (!step_res.ok()) {
			std::printf("Step %d failed (error=%u)\n", i, static_cast<unsigned>(step_res.error()));
			boil::World::destroy(world);
			return 1;
		}
	}

	const auto pose = world->get_body_pose(sphere_body.value());
	if (pose.ok()) {
		const auto &p = pose.value().position;
		std::printf("Sphere pose after 60 steps: cell=(%lld,%lld,%lld) local=(%.3f, %.3f, %.3f)\n",
			static_cast<long long>(p.cell_x), static_cast<long long>(p.cell_y), static_cast<long long>(p.cell_z),
			p.local_x, p.local_y, p.local_z);
	}

	const boil::TelemetrySnapshot t = world->telemetry();
	std::printf("Telemetry: step=%.2f us active_bodies=%u contacts=%u\n",
		t.step_time_us, t.active_bodies, t.contacts);

	boil::World::destroy(world);
	return 0;
}
