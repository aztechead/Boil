cmake_minimum_required(VERSION 3.25)

project(Boil VERSION 0.1.0 LANGUAGES C CXX OBJC OBJCXX)

if(NOT APPLE)
	message(FATAL_ERROR "Boil builds exclusively for Apple Silicon (macOS / iOS).")
endif()

if(NOT (CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64" OR CMAKE_OSX_ARCHITECTURES MATCHES "arm64"))
	message(FATAL_ERROR "Boil requires Apple Silicon ARM64 (detected: '${CMAKE_SYSTEM_PROCESSOR}', OSX archs: '${CMAKE_OSX_ARCHITECTURES}').")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

option(BOIL_BUILD_TESTS "Build Boil unit and integration tests" ON)
option(BOIL_BUILD_BENCHMARKS "Build Boil performance and scale benchmarks" ON)
option(BOIL_ENABLE_LTO "Enable ThinLTO in Release builds" ON)
option(BOIL_DETERMINISTIC_FP "Disable FP contraction (-ffp-contract=off) for cross-chip ARM64 replay parity" ON)
set(BOIL_TARGET_CPU "apple-m1" CACHE STRING "Target Apple Silicon CPU baseline (apple-m1, apple-m4, or apple-m5)")

# Apple Silicon compiler flags (ARMv8.7-A+ / NEON / FP16 / DotProd / LSE2 / FMA)
set(BOIL_COMPILE_OPTIONS
	-mcpu=${BOIL_TARGET_CPU}
	-Wall
	-Wextra
	-Wpedantic
	-Werror
	-Wno-gnu-anonymous-struct
	-Wno-nested-anon-types
	-fno-exceptions
	-fno-rtti
)

set(BOIL_RELEASE_OPTIONS
	-O3
	-fomit-frame-pointer
)

if(BOIL_ENABLE_LTO)
	list(APPEND BOIL_RELEASE_OPTIONS -flto=thin)
endif()

# Native Metal shader compilation pipeline (xcrun metal -> xcrun metallib)
find_program(XCRUN_EXECUTABLE xcrun REQUIRED)
set(BOIL_METAL_SHADERS "" CACHE INTERNAL "List of Boil .metal shader files")

function(boil_compile_metallib TARGET_NAME OUT_METALLIB)
	set(SHADER_FILES ${ARGN})
	if(NOT SHADER_FILES)
		return()
	endif()
	set(BOIL_METAL_SDK "macosx")
	string(TOLOWER "${CMAKE_OSX_SYSROOT}" _boil_sysroot_lower)
	if(_boil_sysroot_lower MATCHES "iphonesimulator")
		set(BOIL_METAL_SDK "iphonesimulator")
	elseif(_boil_sysroot_lower MATCHES "iphoneos")
		set(BOIL_METAL_SDK "iphoneos")
	endif()
	set(_boil_metal_deploy "${CMAKE_OSX_DEPLOYMENT_TARGET}")
	if(BOIL_METAL_SDK STREQUAL "macosx")
		if(NOT _boil_metal_deploy)
			set(_boil_metal_deploy "15.0")
		endif()
		set(_boil_metal_min_flag "-mmacosx-version-min=${_boil_metal_deploy}")
	elseif(BOIL_METAL_SDK STREQUAL "iphoneos")
		if(NOT _boil_metal_deploy)
			set(_boil_metal_deploy "18.0")
		endif()
		set(_boil_metal_min_flag "-mios-version-min=${_boil_metal_deploy}")
	elseif(BOIL_METAL_SDK STREQUAL "iphonesimulator")
		if(NOT _boil_metal_deploy)
			set(_boil_metal_deploy "18.0")
		endif()
		set(_boil_metal_min_flag "-miphonesimulator-version-min=${_boil_metal_deploy}")
	endif()
	set(AIR_FILES "")
	foreach(SHADER ${SHADER_FILES})
		get_filename_component(SHADER_NAME ${SHADER} NAME_WE)
		set(AIR_OUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/${SHADER_NAME}.air")
		add_custom_command(
			OUTPUT "${AIR_OUT}"
			COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
			COMMAND ${XCRUN_EXECUTABLE} -sdk ${BOIL_METAL_SDK} metal -std=metal3.2 ${_boil_metal_min_flag} -O2 -I "${CMAKE_CURRENT_SOURCE_DIR}/include" -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders" -c "${SHADER}" -o "${AIR_OUT}"
			DEPENDS "${SHADER}"
			COMMENT "Compiling Metal shader ${SHADER_NAME}.metal"
			VERBATIM
		)
		list(APPEND AIR_FILES "${AIR_OUT}")
	endforeach()

	add_custom_command(
		OUTPUT "${OUT_METALLIB}"
		COMMAND ${XCRUN_EXECUTABLE} -sdk ${BOIL_METAL_SDK} metallib ${AIR_FILES} -o "${OUT_METALLIB}"
		DEPENDS ${AIR_FILES}
		COMMENT "Linking Boil Metal library ${OUT_METALLIB}"
		VERBATIM
	)
	add_custom_target(${TARGET_NAME} ALL DEPENDS "${OUT_METALLIB}")
endfunction()

# Boil library sources (explicit lists per architectural layer — no globbing)
set(BOIL_L0_SOURCES
	src/L0_core/platform.cpp
	src/L0_core/arena.cpp
	src/L0_core/telemetry.cpp
)
set(BOIL_L1_SOURCES
	src/L1_substrate/sme2_kernels.cpp
	src/L1_substrate/thermal_governor.mm
	src/L1_substrate/job_scheduler.cpp
	src/L1_substrate/metal_runtime.mm
	src/L1_substrate/metal_runtime_interop.mm
)
set(BOIL_L2_SOURCES
	src/L2_geometry/primitives.cpp
	src/L2_geometry/box_box_sat_neon.cpp
	src/L2_geometry/gjk_epa.cpp
	src/L2_geometry/bvh4.cpp
	src/L2_geometry/bvh4_incremental.cpp
	src/L2_geometry/bvh4_parallel.cpp
	src/L2_geometry/convex_hull.cpp
	src/L2_geometry/triangle_mesh.cpp
	src/L2_geometry/heightfield_tile.cpp
	src/L2_geometry/spherical_terrain.cpp
	src/L2_geometry/sdf_volume.cpp
	src/L2_geometry/sdf_checkpoint.cpp
	src/L2_geometry/submerged_volume.cpp
)
set(BOIL_L3_SOURCES
	src/L3_matter/reference_frame.cpp
	src/L3_matter/gravity_field.cpp
	src/L3_matter/body_store.cpp
	src/L3_matter/body_store_ext.cpp
	src/L3_matter/orbital_rails.cpp
)
set(BOIL_L4_SOURCES
	src/L4_spatial/space_broadphase.cpp
	src/L4_spatial/space_broadphase_grid.cpp
	src/L4_spatial/space_broadphase_merge.cpp
	src/L4_spatial/space_broadphase_pending.cpp
	src/L4_spatial/space_broadphase_query.cpp
	src/L4_spatial/manifold_cache.cpp
	src/L4_spatial/manifold_cache_swiss.cpp
	src/L4_spatial/narrowphase.cpp
	src/L4_spatial/narrowphase_batch.cpp
	src/L4_spatial/narrowphase_mesh.cpp
	src/L4_spatial/swept_ccd.cpp
	src/L4_spatial/swept_ccd_analytic.cpp
	src/L4_spatial/swept_ccd_analytic_obb.cpp
	src/L4_spatial/query_engine.cpp
	src/L4_spatial/query_shape_ops.cpp
)
set(BOIL_L5_DOMAINS_SOURCES
	src/L5_domains/rigid/large_island_splitter.cpp
	src/L5_domains/rigid/contact_sort_color.cpp
	src/L5_domains/rigid/contact_solver.cpp
	src/L5_domains/rigid/contact_solver_simd.cpp
	src/L5_domains/rigid/contact_solver_simd_pack.cpp
	src/L5_domains/rigid/contact_solver_pos.cpp
	src/L5_domains/rigid/contact_shock_prop.cpp
	src/L5_domains/rigid/relativistic_contact.cpp
	src/L5_domains/rigid/rigid_metal4.cpp
	src/L5_domains/rigid/constraint_solver.cpp
	src/L5_domains/rigid/constraint_joints_ext.cpp
	src/L5_domains/rigid/constraint_telemetry.cpp
	src/L5_domains/soft/soft_body.cpp
	src/L5_domains/soft/soft_body_ext.cpp
	src/L5_domains/soft/soft_body_mesh.cpp
	src/L5_domains/soft/soft_body_gpu.cpp
	src/L5_domains/soft/soft_collision.cpp
	src/L5_domains/soft/soft_triangle_mesh.cpp
	src/L5_domains/soft/soft_triangle_mesh_ccd.cpp
	src/L5_domains/soft/fem_solid.cpp
	src/L5_domains/soft/hair_sim.cpp
	src/L5_domains/terrain/crater_batch.cpp
	src/L5_domains/terrain/deformable_terrain.cpp
	src/L5_domains/terrain/terrain_ablation.cpp
	src/L5_domains/terrain/terrain_metal4.cpp
	src/L5_domains/terrain/soil_and_scour.cpp
	src/L5_domains/fluid/fluid_surface.cpp
	src/L5_domains/fluid/fluid_added_mass.cpp
	src/L5_domains/fluid/thermal_heating.cpp
	src/L5_domains/fluid/compressible_aero.cpp
	src/L5_domains/fluid/water_solver.cpp
	src/L5_domains/fluid/water_checkpoint.cpp
	src/L5_domains/fluid/air_wake_grid.cpp
	src/L5_domains/fluid/air_solver.cpp
	src/L5_domains/fields/em_solver.cpp
	src/L5_domains/fields/thermal_radiation.cpp
)
set(BOIL_L5_ACTORS_SOURCES
	src/L5_actors/character/character_controller.cpp
	src/L5_actors/character/character_controller_ext.cpp
	src/L5_actors/character/character_frame_ops.cpp
	src/L5_actors/vehicle/vehicle_controller.cpp
	src/L5_actors/ragdoll/ragdoll_rig.cpp
)
set(BOIL_L6_SOURCES
	src/L6_world/persistent_islands.cpp
	src/L6_world/island_fast_paths.cpp
	src/L6_world/relative_frame_projector.cpp
	src/L6_world/world_impl.cpp
	src/L6_world/world_ext_ops.cpp
	src/L6_world/world_ext_queries.cpp
	src/L6_world/world_parity_ops.cpp
	src/L6_world/world_query_and_telemetry.cpp
	src/L6_world/world_universal_ops.cpp
	src/L6_world/world_checkpoint.cpp
	src/L6_world/world_checkpoint_ext.cpp
	src/L6_world/world_checkpoint_trailers.cpp
	src/L6_world/world_checkpoint_soft.cpp
	src/L6_world/world_checkpoint_aux2.cpp
	src/L6_world/world_checkpoint_aux3.cpp
	src/L6_world/actor_world_ops.cpp
	src/L6_world/frame_integration_stage.cpp
	src/L6_world/domain_stage.cpp
	src/L6_world/fem_rigid_coupling.cpp
	src/L6_world/ccd_stage.cpp
	src/L6_world/ccd_grid.cpp
	src/L6_world/ccd_wave_resolver.cpp
	src/L6_world/contact_event_lazy.cpp
	src/L6_world/crater_stage.cpp
	src/L6_world/ejecta_pool.cpp
	src/L6_world/step_pipeline.cpp
)
set(BOIL_L7_SOURCES
	src/L7_api/world_facade.cpp
	src/L7_api/world_facade_ext.cpp
	src/L7_api/world_facade_v2.cpp
	src/L7_api/boil_c_api.cpp
	src/L7_api/boil_c_api_ext.cpp
	src/L7_api/boil_c_api_v2.cpp
	src/L7_api/boil_c_api_v3.cpp
	src/L7_api/boil_c_api_v4.cpp
	src/L7_api/boil_c_api_v5.cpp
)

set_source_files_properties(
	src/L1_substrate/thermal_governor.mm
	src/L1_substrate/metal_runtime.mm
	src/L1_substrate/metal_runtime_interop.mm
	PROPERTIES COMPILE_OPTIONS "-fobjc-arc"
)

boil_compile_metallib(boil_shaders
	"${CMAKE_CURRENT_BINARY_DIR}/boil.metallib"
	"${CMAKE_CURRENT_SOURCE_DIR}/shaders/boil_smoke.metal"
	"${CMAKE_CURRENT_SOURCE_DIR}/shaders/boil_rigid_batch.metal"
	"${CMAKE_CURRENT_SOURCE_DIR}/shaders/boil_xpbd_hair.metal"
	"${CMAKE_CURRENT_SOURCE_DIR}/shaders/boil_terrain_metal4.metal"
	"${CMAKE_CURRENT_SOURCE_DIR}/shaders/boil_water_metal4.metal"
	"${CMAKE_CURRENT_SOURCE_DIR}/shaders/boil_air_metal4.metal"
)

add_library(boil STATIC
	${BOIL_L0_SOURCES}
	${BOIL_L1_SOURCES}
	${BOIL_L2_SOURCES}
	${BOIL_L3_SOURCES}
	${BOIL_L4_SOURCES}
	${BOIL_L5_DOMAINS_SOURCES}
	${BOIL_L5_ACTORS_SOURCES}
	${BOIL_L6_SOURCES}
	${BOIL_L7_SOURCES}
)

target_include_directories(boil
	PUBLIC
		$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
		$<INSTALL_INTERFACE:include>
	PRIVATE
		${CMAKE_CURRENT_SOURCE_DIR}/src
		${CMAKE_CURRENT_SOURCE_DIR}/shaders
)

target_compile_options(boil PRIVATE
	${BOIL_COMPILE_OPTIONS}
	$<$<CONFIG:Release>:${BOIL_RELEASE_OPTIONS}>
	$<$<CONFIG:RelWithDebInfo>:${BOIL_RELEASE_OPTIONS}>
)

if(BOIL_DETERMINISTIC_FP)
	target_compile_options(boil PRIVATE -ffp-contract=off)
endif()

find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_library(METAL_FRAMEWORK Metal REQUIRED)
target_link_libraries(boil PUBLIC ${FOUNDATION_FRAMEWORK} ${METAL_FRAMEWORK})

install(TARGETS boil ARCHIVE DESTINATION lib)
install(DIRECTORY include/boil DESTINATION include)

# Architecture linter custom target
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_custom_target(boil_check_arch
	COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_architecture.py"
	WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
	COMMENT "Checking Boil architectural invariants (<=1000 LOC, DAG, hermetic API, Apple Silicon only)"
)

if(BOIL_BUILD_TESTS)
	enable_testing()
	add_executable(boil_tests
		tests/test_main.cpp
		tests/test_L0_core.cpp
		tests/test_L1_math.cpp
		tests/test_L1_scheduler.cpp
		tests/test_L1_metal.cpp
		tests/test_L2_primitives_gjk.cpp
		tests/test_L2_mesh_hull.cpp
		tests/test_L2_terrain_sdf.cpp
		tests/test_L3_space_frames.cpp
		tests/test_L3_body_store.cpp
		tests/test_L4_broadphase.cpp
		tests/test_L4_manifold_cache.cpp
		tests/test_L4_narrowphase.cpp
		tests/test_L4_ccd_queries.cpp
		tests/test_L5_rigid_solver.cpp
		tests/test_L5_constraints.cpp
		tests/test_L5_soft_hair.cpp
		tests/test_L5_actors.cpp
		tests/test_L6_islands_frames.cpp
		tests/test_L5_terrain_crater.cpp
		tests/test_L5_terrain_metal4.cpp
		tests/test_L5_water.cpp
		tests/test_L5_air.cpp
		tests/test_L6_world_e2e.cpp
		tests/test_L7_c_api.cpp
		tests/test_L7_c_api_ext.cpp
		tests/test_collision_matrix_proofs.cpp
		tests/test_first_principles_e2e.cpp
		tests/test_audit_regressions.cpp
		tests/test_generational_primitives.cpp
		tests/test_emergent_physics_litmus.cpp
		tests/test_driftfall_parity_proofs.cpp
		tests/test_driftfall_2x_representative.cpp
		tests/test_universal_physics_proofs.cpp
		tests/test_unified_audit_waves.cpp
		tests/test_tail_latency_burst.cpp
		tests/test_checkpoint_sdf_water.cpp
		tests/test_soft_triangle_mesh.cpp
		tests/test_fem_rigid_coupling.cpp
	)
	add_dependencies(boil_tests boil_shaders)
	target_compile_definitions(boil_tests PRIVATE
		BOIL_TEST_METALLIB_PATH="${CMAKE_CURRENT_BINARY_DIR}/boil.metallib"
		BOIL_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
	)
	target_link_libraries(boil_tests PRIVATE boil)
	target_include_directories(boil_tests PRIVATE
		${CMAKE_CURRENT_SOURCE_DIR}/src
		${CMAKE_CURRENT_SOURCE_DIR}/shaders
		${CMAKE_CURRENT_SOURCE_DIR}/tests/third_party
	)
	target_compile_options(boil_tests PRIVATE
		-mcpu=${BOIL_TARGET_CPU}
		-Wall -Wextra -Wno-gnu-anonymous-struct -Wno-nested-anon-types
		-fexceptions
	)
	add_test(NAME boil_unit_tests COMMAND boil_tests)
	add_test(NAME boil_arch_lint COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_architecture.py" --strict-no-legacy)
endif()

if(BOIL_BUILD_BENCHMARKS)
	add_executable(boil_bench
		benchmarks/boil_bench.cpp
	)
	add_dependencies(boil_bench boil_shaders)
	target_link_libraries(boil_bench PRIVATE boil)
	target_include_directories(boil_bench PRIVATE
		${CMAKE_CURRENT_SOURCE_DIR}/src
		${CMAKE_CURRENT_SOURCE_DIR}/shaders
	)
	target_compile_definitions(boil_bench PRIVATE
		BOIL_BENCH_METALLIB_PATH="${CMAKE_CURRENT_BINARY_DIR}/boil.metallib"
	)
	target_compile_options(boil_bench PRIVATE
		${BOIL_COMPILE_OPTIONS}
		$<$<CONFIG:Release>:${BOIL_RELEASE_OPTIONS}>
	)

	add_executable(boil_cruel_stress
		benchmarks/boil_cruel_stress.cpp
	)
	add_dependencies(boil_cruel_stress boil_shaders)
	target_link_libraries(boil_cruel_stress PRIVATE boil)
	target_include_directories(boil_cruel_stress PRIVATE
		${CMAKE_CURRENT_SOURCE_DIR}/src
		${CMAKE_CURRENT_SOURCE_DIR}/shaders
	)
	target_compile_definitions(boil_cruel_stress PRIVATE
		BOIL_BENCH_METALLIB_PATH="${CMAKE_CURRENT_BINARY_DIR}/boil.metallib"
	)
	target_compile_options(boil_cruel_stress PRIVATE
		${BOIL_COMPILE_OPTIONS}
		$<$<CONFIG:Release>:${BOIL_RELEASE_OPTIONS}>
	)

	add_executable(boil_driftfall_2x
		benchmarks/boil_driftfall_2x.cpp
	)
	add_dependencies(boil_driftfall_2x boil_shaders)
	target_link_libraries(boil_driftfall_2x PRIVATE boil)
	target_include_directories(boil_driftfall_2x PRIVATE
		${CMAKE_CURRENT_SOURCE_DIR}/src
		${CMAKE_CURRENT_SOURCE_DIR}/shaders
	)
	target_compile_definitions(boil_driftfall_2x PRIVATE
		BOIL_BENCH_METALLIB_PATH="${CMAKE_CURRENT_BINARY_DIR}/boil.metallib"
	)
	target_compile_options(boil_driftfall_2x PRIVATE
		${BOIL_COMPILE_OPTIONS}
		$<$<CONFIG:Release>:${BOIL_RELEASE_OPTIONS}>
	)

	add_executable(hello_boil examples/hello_boil.cpp)
	add_dependencies(hello_boil boil_shaders)
	target_link_libraries(hello_boil PRIVATE boil)
	target_compile_options(hello_boil PRIVATE ${BOIL_COMPILE_OPTIONS} $<$<CONFIG:Release>:${BOIL_RELEASE_OPTIONS}>)

	add_executable(hello_boil_c examples/hello_boil_c.c)
	add_dependencies(hello_boil_c boil_shaders)
	target_link_libraries(hello_boil_c PRIVATE boil)
	set_target_properties(hello_boil_c PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON LINKER_LANGUAGE CXX)
	target_compile_options(hello_boil_c PRIVATE -mcpu=${BOIL_TARGET_CPU} -Wall -Wextra -Wpedantic -Werror)
endif()
