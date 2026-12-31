/* Boil Physics Engine — Hello World (Pure C11 ABI)
 * SPDX-License-Identifier: MIT
 */

#include <boil/boil_c.h>

#include <stdio.h>

int main(int argc, char **argv) {
	BoilWorldDesc desc = boil_world_desc_default();
	desc.enable_metal_gpu = (argc > 1);
	desc.metallib_path = (argc > 1) ? argv[1] : NULL;

	BoilWorld *world = NULL;
	BoilStatus st = boil_world_create(&desc, &world);
	if (st != BOIL_OK || world == NULL) {
		printf("boil_world_create failed (status=%d)\n", (int)st);
		return 1;
	}

	printf("Boil C ABI version: %u\n", boil_c_abi_version());

	/* Static floor plane at y = 0 */
	BoilHandle floor_shape = {0u, 0u};
	BoilVec3f floor_normal = {0.0f, 1.0f, 0.0f};
	if (boil_shape_create_plane(world, floor_normal, 0.0f, &floor_shape) != BOIL_OK) {
		boil_world_destroy(world);
		return 1;
	}
	BoilBodyDesc floor_desc = boil_body_desc_default();
	floor_desc.shape = floor_shape;
	floor_desc.motion_type = BOIL_MOTION_STATIC;
	BoilHandle floor_body = {0u, 0u};
	if (boil_body_create(world, &floor_desc, &floor_body) != BOIL_OK) {
		boil_world_destroy(world);
		return 1;
	}

	/* Dynamic sphere falling from y = 10 m */
	BoilHandle sphere_shape = {0u, 0u};
	if (boil_shape_create_sphere(world, 0.5f, &sphere_shape) != BOIL_OK) {
		boil_world_destroy(world);
		return 1;
	}
	BoilBodyDesc sphere_desc = boil_body_desc_default();
	sphere_desc.shape = sphere_shape;
	sphere_desc.position.local_y = 10.0;
	sphere_desc.motion_type = BOIL_MOTION_DYNAMIC;
	sphere_desc.mass = 5.0f;
	BoilHandle sphere_body = {0u, 0u};
	if (boil_body_create(world, &sphere_desc, &sphere_body) != BOIL_OK) {
		boil_world_destroy(world);
		return 1;
	}

	/* Planetary atmosphere (Earth parameters) */
	const double earth_radius = 6371000.0;
	BoilWorldPos center = {0, 0, 0, 0.0, -earth_radius, 0.0};
	(void)boil_atmosphere_set_planetary(world, center, earth_radius, 1.225, 8500.0, 120000.0);

	BoilWorldPos sea_level = {0, 0, 0, 0.0, 0.0, 0.0};
	BoilAirSample air = {0};
	if (boil_air_sample(world, sea_level, &air) == BOIL_OK) {
		printf("Air density at sea level: %.4f kg/m^3\n", air.density);
	}

	/* Initial raycast downward toward the sphere */
	BoilWorldPos ray_origin = {0, 0, 0, 0.0, 20.0, 0.0};
	BoilVec3d ray_dir = {0.0, -1.0, 0.0};
	BoilRayHit hit = {0};
	if (boil_query_ray(world, ray_origin, ray_dir, 100.0, &hit) == BOIL_OK) {
		printf("Initial raycast hit=%d distance=%.3f m\n", hit.hit ? 1 : 0, hit.distance);
	}

	/* Step 60 frames at 60 Hz */
	for (int i = 0; i < 60; ++i) {
		st = boil_world_step(world, 1.0 / 60.0, 1u);
		if (st != BOIL_OK) {
			printf("boil_world_step failed at frame %d (status=%d)\n", i, (int)st);
			boil_world_destroy(world);
			return 1;
		}
	}

	BoilWorldPose pose = {0};
	if (boil_body_get_pose(world, sphere_body, &pose) == BOIL_OK) {
		printf("Sphere pose after 60 steps: cell=(%lld,%lld,%lld) local=(%.3f, %.3f, %.3f)\n",
			(long long)pose.position.cell_x, (long long)pose.position.cell_y, (long long)pose.position.cell_z,
			pose.position.local_x, pose.position.local_y, pose.position.local_z);
	}

	BoilTelemetry t = {0};
	if (boil_world_telemetry(world, &t) == BOIL_OK) {
		printf("Telemetry: step=%.2f us active_bodies=%u contacts=%u\n",
			t.step_time_us, t.active_bodies, t.contacts);
	}

	boil_world_destroy(world);
	return 0;
}
