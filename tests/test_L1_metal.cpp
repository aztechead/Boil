// Boil Physics Engine — Layer 1 Live Apple Silicon Metal GPU Smoke Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L1_substrate/metal_runtime.hpp"
#include "boil_common.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using boil::ErrorCode;
using boil::gpu::BufferBinding;
using boil::gpu::BufferHandle;
using boil::gpu::DeviceInfo;
using boil::gpu::DispatchDesc;
using boil::gpu::MetalRuntime;
using boil::gpu::PipelineHandle;

std::string resolve_repo_path(const char *rel_path) {
	const std::string rel(rel_path);
	if (std::ifstream(rel).is_open()) { return rel; }
	const std::string parent = "../" + rel;
	if (std::ifstream(parent).is_open()) { return parent; }
#ifdef BOIL_SOURCE_DIR
	const std::string from_def = std::string(BOIL_SOURCE_DIR) + "/" + rel;
	if (std::ifstream(from_def).is_open()) { return from_def; }
#endif
	const std::string this_file = __FILE__;
	const std::size_t slash = this_file.find_last_of('/');
	if (slash != std::string::npos) {
		const std::string candidate = this_file.substr(0, slash) + "/../" + rel;
		if (std::ifstream(candidate).is_open()) { return candidate; }
	}
	return rel;
}

std::string read_text_file(const std::string &path) {
	std::ifstream file(path);
	REQUIRE_MESSAGE(file.is_open(), "Failed to open shader file: " << path);
	std::ostringstream ss;
	ss << file.rdbuf();
	return ss.str();
}

std::string build_inline_smoke_source() {
	const std::string common = read_text_file(resolve_repo_path("shaders/boil_common.h"));
	std::string smoke = read_text_file(resolve_repo_path("shaders/boil_smoke.metal"));
	const std::string include_line = "#include \"boil_common.h\"";
	const std::size_t pos = smoke.find(include_line);
	REQUIRE(pos != std::string::npos);
	smoke.replace(pos, include_line.size(), common);
	return smoke;
}

bool compile_smoke_metallib(const std::string &air_path, const std::string &lib_path) {
	const std::string smoke_path = resolve_repo_path("shaders/boil_smoke.metal");
	const std::size_t slash = smoke_path.find_last_of('/');
	const std::string shader_dir = (slash != std::string::npos) ? smoke_path.substr(0, slash) : "shaders";
	const std::string compile_cmd =
		"xcrun -sdk macosx metal -std=metal3.2 -O2 -I \"" + shader_dir + "\" "
		"-c \"" + smoke_path + "\" -o \"" + air_path + "\"";
	if (std::system(compile_cmd.c_str()) != 0) {
		return false;
	}
	const std::string link_cmd =
		"xcrun -sdk macosx metallib \"" + air_path + "\" -o \"" + lib_path + "\"";
	return std::system(link_cmd.c_str()) == 0;
}

void run_and_verify_batch(MetalRuntime &rt, const char *label) {
	constexpr uint32_t kCount = 262'144u;
	constexpr float kDt = 1.0f / 120.0f;
	constexpr float kGravity = -9.80665f;

	auto pso_fma = rt.create_pipeline("boil_smoke_fma_f32");
	REQUIRE_MESSAGE(pso_fma.ok(), rt.last_error());
	auto pso_fp16 = rt.create_pipeline("boil_smoke_integrate_fp16");
	REQUIRE_MESSAGE(pso_fp16.ok(), rt.last_error());

	const uint64_t f32_bytes = static_cast<uint64_t>(kCount) * sizeof(float);
	const uint64_t f16_bytes = static_cast<uint64_t>(kCount) * sizeof(_Float16);

	auto buf_a = rt.create_shared_buffer(f32_bytes);
	auto buf_b = rt.create_shared_buffer(f32_bytes);
	auto buf_out = rt.create_shared_buffer(f32_bytes);
	auto buf_chain = rt.create_shared_buffer(f32_bytes);
	auto buf_pos_in = rt.create_shared_buffer(f16_bytes);
	auto buf_vel_in = rt.create_shared_buffer(f16_bytes);
	auto buf_pos_out = rt.create_shared_buffer(f16_bytes);
	auto buf_vel_out = rt.create_shared_buffer(f16_bytes);
	REQUIRE(buf_a.ok());
	REQUIRE(buf_b.ok());
	REQUIRE(buf_out.ok());
	REQUIRE(buf_chain.ok());
	REQUIRE(buf_pos_in.ok());
	REQUIRE(buf_vel_in.ok());
	REQUIRE(buf_pos_out.ok());
	REQUIRE(buf_vel_out.ok());

	auto *a = static_cast<float *>(rt.buffer_contents(buf_a.value()));
	auto *b = static_cast<float *>(rt.buffer_contents(buf_b.value()));
	auto *out = static_cast<float *>(rt.buffer_contents(buf_out.value()));
	auto *chain = static_cast<float *>(rt.buffer_contents(buf_chain.value()));
	auto *pos_in = static_cast<_Float16 *>(rt.buffer_contents(buf_pos_in.value()));
	auto *vel_in = static_cast<_Float16 *>(rt.buffer_contents(buf_vel_in.value()));
	auto *pos_out = static_cast<_Float16 *>(rt.buffer_contents(buf_pos_out.value()));
	auto *vel_out = static_cast<_Float16 *>(rt.buffer_contents(buf_vel_out.value()));
	REQUIRE(a != nullptr);
	REQUIRE(pos_in != nullptr);

	for (uint32_t i = 0u; i < kCount; ++i) {
		const float t = static_cast<float>(i & 1023u) * 0.01f;
		a[i] = t - 5.0f;
		b[i] = static_cast<float>((i * 17u) & 255u) * 0.25f;
		out[i] = -123.0f;
		chain[i] = -456.0f;
		pos_in[i] = static_cast<_Float16>(static_cast<float>(i & 127u) * 0.0625f);
		vel_in[i] = static_cast<_Float16>((static_cast<float>(i & 31u) - 16.0f) * 0.125f);
		pos_out[i] = static_cast<_Float16>(0.0f);
		vel_out[i] = static_cast<_Float16>(0.0f);
	}

	const BoilSmokeParams params{kCount, kDt, kGravity, 0u};

	const BufferBinding fma_bindings[3] = {
		{0u, buf_a.value(), 0u},
		{1u, buf_b.value(), 0u},
		{2u, buf_out.value(), 0u},
	};
	const BufferBinding chain_bindings[3] = {
		{0u, buf_out.value(), 0u},
		{1u, buf_b.value(), 0u},
		{2u, buf_chain.value(), 0u},
	};
	const BufferBinding fp16_bindings[4] = {
		{0u, buf_pos_in.value(), 0u},
		{1u, buf_vel_in.value(), 0u},
		{2u, buf_pos_out.value(), 0u},
		{3u, buf_vel_out.value(), 0u},
	};

	const DispatchDesc batch[3] = {
		{
			pso_fma.value(),
			kCount, 1u, 1u,
			BOIL_SMOKE_GROUP_SIZE, 1u, 1u,
			fma_bindings, 3u,
			&params, sizeof(params), 3u,
		},
		{
			pso_fma.value(),
			kCount, 1u, 1u,
			BOIL_SMOKE_GROUP_SIZE, 1u, 1u,
			chain_bindings, 3u,
			&params, sizeof(params), 3u,
		},
		{
			pso_fp16.value(),
			kCount, 1u, 1u,
			BOIL_SMOKE_GROUP_SIZE, 1u, 1u,
			fp16_bindings, 4u,
			&params, sizeof(params), 4u,
		},
	};

	// Warm-up pass before measuring steady-state GPU execution time.
	double warmup_ms = 0.0;
	REQUIRE_MESSAGE(rt.dispatch_batch_sync(batch, 3u, &warmup_ms).ok(), rt.last_error());

	double gpu_ms = 0.0;
	REQUIRE_MESSAGE(rt.dispatch_batch_sync(batch, 3u, &gpu_ms).ok(), rt.last_error());
	std::printf(
		"[Boil L1_Metal] %s | backend=%s | N=%u | batched(3 passes) GPU=%.4f ms (warmup=%.4f ms)\n",
		label,
		rt.using_metal4_path() ? "Metal4" : "Metal3.2",
		kCount,
		gpu_ms,
		warmup_ms);

	float max_fma_err = 0.0f;
	float max_chain_err = 0.0f;
	float max_pos_err = 0.0f;
	float max_vel_err = 0.0f;

	for (uint32_t i = 0u; i < kCount; ++i) {
		const float ref_out = std::fma(a[i], kDt, b[i]);
		const float ref_chain = std::fma(ref_out, kDt, b[i]);
		max_fma_err = std::fmax(max_fma_err, std::fabs(out[i] - ref_out));
		max_chain_err = std::fmax(max_chain_err, std::fabs(chain[i] - ref_chain));

		const uint32_t left = (i > 0u) ? (i - 1u) : 0u;
		const uint32_t right = (i + 1u < kCount) ? (i + 1u) : (kCount - 1u);
		const _Float16 h_dt = static_cast<_Float16>(kDt);
		const _Float16 h_g = static_cast<_Float16>(kGravity);
		const _Float16 center = pos_in[i];
		const _Float16 avg = (pos_in[left] + pos_in[right]) * static_cast<_Float16>(0.5f);
		const _Float16 lap = avg - center;
		const _Float16 ref_v = static_cast<_Float16>(
			std::fma(static_cast<float>(h_g), static_cast<float>(h_dt), static_cast<float>(vel_in[i])))
			+ lap * static_cast<_Float16>(0.125f);
		const _Float16 ref_p = static_cast<_Float16>(
			std::fma(static_cast<float>(ref_v), static_cast<float>(h_dt), static_cast<float>(center)));

		max_vel_err = std::fmax(max_vel_err, std::fabs(static_cast<float>(vel_out[i]) - static_cast<float>(ref_v)));
		max_pos_err = std::fmax(max_pos_err, std::fabs(static_cast<float>(pos_out[i]) - static_cast<float>(ref_p)));
	}

	CHECK(max_fma_err <= 1e-6f);
	CHECK(max_chain_err <= 1e-6f);
	CHECK(max_vel_err <= 1e-2f);
	CHECK(max_pos_err <= 1e-2f);

	rt.destroy_buffer(buf_vel_out.value());
	rt.destroy_buffer(buf_pos_out.value());
	rt.destroy_buffer(buf_vel_in.value());
	rt.destroy_buffer(buf_pos_in.value());
	rt.destroy_buffer(buf_chain.value());
	rt.destroy_buffer(buf_out.value());
	rt.destroy_buffer(buf_b.value());
	rt.destroy_buffer(buf_a.value());

	// Destroyed handle must become invalid immediately.
	CHECK(rt.buffer_contents(buf_a.value()) == nullptr);
	CHECK(rt.buffer_size(buf_a.value()) == 0u);
}

} // namespace

TEST_SUITE("L1_Metal") {
	TEST_CASE("DeviceCapabilitiesAndValidation") {
		auto created = MetalRuntime::create();
		REQUIRE(created.ok());
		MetalRuntime *rt = created.value();
		REQUIRE(rt != nullptr);

		const DeviceInfo info = rt->device_info();
		CHECK(info.name[0] != '\0');
		CHECK(info.unified_memory == true);
		CHECK(info.recommended_max_working_set_bytes > 0u);
		CHECK(info.max_threads_per_threadgroup >= BOIL_SMOKE_GROUP_SIZE);

		std::printf(
			"[Boil L1_Metal] GPU='%s' | working_set=%.2f GiB | max_tg=%u | UMA=%d | apple9=%d | metal4=%d | active=%s\n",
			info.name,
			static_cast<double>(info.recommended_max_working_set_bytes) / (1024.0 * 1024.0 * 1024.0),
			info.max_threads_per_threadgroup,
			info.unified_memory ? 1 : 0,
			info.supports_apple9 ? 1 : 0,
			info.supports_metal4 ? 1 : 0,
			rt->using_metal4_path() ? "Metal4" : "Metal3.2");

		// Basic defensive error checks.
		CHECK(rt->create_shared_buffer(0u).error() == ErrorCode::InvalidArgument);
		CHECK(rt->buffer_contents(BufferHandle{}) == nullptr);
		CHECK(rt->load_library_from_file("/tmp/boil_nonexistent_library.metallib").error() == ErrorCode::NotFound);
		CHECK(rt->create_pipeline("boil_smoke_fma_f32").error() == ErrorCode::InvalidState);
		CHECK(rt->dispatch_batch_sync(nullptr, 0u).ok());
		CHECK(rt->dispatch_batch_sync(nullptr, 1u).error() == ErrorCode::InvalidArgument);

		MetalRuntime::destroy(rt);
	}

	TEST_CASE("CompileMetallibAndSourceAndRunBatchedSmoke") {
		auto created = MetalRuntime::create();
		REQUIRE(created.ok());
		MetalRuntime *rt = created.value();
		REQUIRE(rt != nullptr);

		const std::string pid = std::to_string(static_cast<long>(::getpid()));
		const std::string air_path = "/tmp/boil_smoke_test_" + pid + ".air";
		const std::string lib_path = "/tmp/boil_smoke_test_" + pid + ".metallib";

		const bool compiled = compile_smoke_metallib(air_path, lib_path);
		REQUIRE(compiled);

		const auto load_lib = rt->load_library_from_file(lib_path.c_str());
		REQUIRE_MESSAGE(load_lib.ok(), rt->last_error());
		CHECK(rt->create_pipeline("boil_does_not_exist").error() == ErrorCode::NotFound);
		run_and_verify_batch(*rt, "metallib");

		std::remove(air_path.c_str());
		std::remove(lib_path.c_str());

		const std::string inline_src = build_inline_smoke_source();
		const auto load_src = rt->load_library_from_source(inline_src.c_str());
		REQUIRE_MESSAGE(load_src.ok(), rt->last_error());
		run_and_verify_batch(*rt, "runtime_source");

		MetalRuntime::destroy(rt);
	}
}
