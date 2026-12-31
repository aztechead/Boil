// Boil Physics Engine — Layer 0 High-Resolution Monotonic Telemetry
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>
#include <boil/types.hpp>

#include <array>
#include <cstddef>
#include <cstdint>

namespace boil::core {

/// Returns monotonic continuous wall-clock time in nanoseconds (macOS / iOS mach_continuous_time).
[[nodiscard]] uint64_t now_ns() noexcept;

/// Converts nanoseconds to microseconds as double.
[[nodiscard]] constexpr double ns_to_us(uint64_t ns) noexcept {
	return static_cast<double>(ns) * 1e-3;
}

enum class StepPhase : uint8_t {
	Broadphase = 0,
	Narrowphase = 1,
	Solver = 2,
	Soft = 3,
	Fluid = 4,
	Terrain = 5,
	Count = 6,
};

/// Records per-step timings and counters, emitting a `boil::TelemetrySnapshot`.
class StepTelemetryRecorder {
public:
	constexpr StepTelemetryRecorder() noexcept = default;

	void begin_step() noexcept;
	void end_step() noexcept;

	void add_phase_ns(StepPhase phase, uint64_t elapsed_ns) noexcept;
	[[nodiscard]] uint64_t phase_ns(StepPhase phase) const noexcept;
	[[nodiscard]] uint64_t step_elapsed_ns() const noexcept { return m_step_elapsed_ns; }

	void set_active_bodies(uint32_t count) noexcept { m_active_bodies = count; }
	void set_active_islands(uint32_t count) noexcept { m_active_islands = count; }
	void set_contacts(uint32_t count) noexcept { m_contacts = count; }
	void set_gpu_dispatches(uint32_t count) noexcept { m_gpu_dispatches = count; }
	void add_gpu_dispatch(uint32_t count = 1u) noexcept { m_gpu_dispatches += count; }
	void set_thermal_state(ThermalState state) noexcept { m_thermal_state = state; }
	void set_low_power_mode(bool enabled) noexcept { m_low_power_mode = enabled; }
	void set_heap_allocs(uint64_t count) noexcept { m_heap_allocs_in_step = count; }
	void add_heap_alloc(uint64_t count = 1u) noexcept { m_heap_allocs_in_step += count; }

	[[nodiscard]] TelemetrySnapshot snapshot() const noexcept;

private:
	static constexpr std::size_t kPhaseCount = static_cast<std::size_t>(StepPhase::Count);

	uint64_t m_step_start_ns = 0u;
	uint64_t m_step_elapsed_ns = 0u;
	std::array<uint64_t, kPhaseCount> m_phase_ns{};
	uint32_t m_active_bodies = 0u;
	uint32_t m_active_islands = 0u;
	uint32_t m_contacts = 0u;
	uint32_t m_gpu_dispatches = 0u;
	ThermalState m_thermal_state = ThermalState::Nominal;
	bool m_low_power_mode = false;
	uint64_t m_heap_allocs_in_step = 0u;
};

/// RAII scope timer that adds elapsed nanoseconds into either a raw accumulator or a step phase.
class ScopedTimer {
public:
	explicit ScopedTimer(uint64_t &accumulator_ns) noexcept
		: m_target_ns(&accumulator_ns), m_start_ns(now_ns()) {}

	ScopedTimer(StepTelemetryRecorder &recorder, StepPhase phase) noexcept
		: m_recorder(&recorder), m_phase(phase), m_start_ns(now_ns()) {}

	~ScopedTimer() noexcept {
		const uint64_t end_ns = now_ns();
		const uint64_t delta_ns = end_ns >= m_start_ns ? (end_ns - m_start_ns) : 0u;
		if (m_target_ns != nullptr) {
			*m_target_ns += delta_ns;
		} else if (m_recorder != nullptr) {
			m_recorder->add_phase_ns(m_phase, delta_ns);
		}
	}

	ScopedTimer(const ScopedTimer &) = delete;
	ScopedTimer &operator=(const ScopedTimer &) = delete;
	ScopedTimer(ScopedTimer &&) = delete;
	ScopedTimer &operator=(ScopedTimer &&) = delete;

private:
	uint64_t *m_target_ns = nullptr;
	StepTelemetryRecorder *m_recorder = nullptr;
	StepPhase m_phase = StepPhase::Broadphase;
	uint64_t m_start_ns = 0u;
};

} // namespace boil::core
