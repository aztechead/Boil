// Boil Physics Engine — Layer 0 High-Resolution Monotonic Telemetry Implementation
// SPDX-License-Identifier: MIT

#include "L0_core/telemetry.hpp"

#include <atomic>
#include <mach/mach_time.h>

namespace boil::core {

namespace {

std::atomic<uint32_t> g_timebase_numer{0u};
std::atomic<uint32_t> g_timebase_denom{0u};

void ensure_timebase(uint32_t &numer, uint32_t &denom) noexcept {
	numer = g_timebase_numer.load(std::memory_order_acquire);
	denom = g_timebase_denom.load(std::memory_order_acquire);
	if (BOIL_LIKELY(numer != 0u && denom != 0u)) {
		return;
	}
	mach_timebase_info_data_t info{};
	mach_timebase_info(&info);
	numer = info.numer != 0u ? info.numer : 1u;
	denom = info.denom != 0u ? info.denom : 1u;
	g_timebase_denom.store(denom, std::memory_order_release);
	g_timebase_numer.store(numer, std::memory_order_release);
}

} // namespace

uint64_t now_ns() noexcept {
	uint32_t numer = 0u;
	uint32_t denom = 0u;
	ensure_timebase(numer, denom);

	const uint64_t ticks = mach_continuous_time();
	if (numer == denom) {
		return ticks;
	}
	const uint64_t whole = ticks / denom;
	const uint64_t rem = ticks % denom;
	return whole * numer + (rem * numer) / denom;
}

void StepTelemetryRecorder::begin_step() noexcept {
	m_step_elapsed_ns = 0u;
	m_phase_ns.fill(0u);
	m_active_bodies = 0u;
	m_active_islands = 0u;
	m_contacts = 0u;
	m_gpu_dispatches = 0u;
	m_heap_allocs_in_step = 0u;
	m_step_start_ns = now_ns();
}

void StepTelemetryRecorder::end_step() noexcept {
	const uint64_t end_ns = now_ns();
	m_step_elapsed_ns = end_ns >= m_step_start_ns ? (end_ns - m_step_start_ns) : 0u;
}

void StepTelemetryRecorder::add_phase_ns(StepPhase phase, uint64_t elapsed_ns) noexcept {
	const std::size_t idx = static_cast<std::size_t>(phase);
	if (idx < kPhaseCount) {
		m_phase_ns[idx] += elapsed_ns;
	}
}

uint64_t StepTelemetryRecorder::phase_ns(StepPhase phase) const noexcept {
	const std::size_t idx = static_cast<std::size_t>(phase);
	return idx < kPhaseCount ? m_phase_ns[idx] : 0u;
}

TelemetrySnapshot StepTelemetryRecorder::snapshot() const noexcept {
	return TelemetrySnapshot{
		.step_time_us = ns_to_us(m_step_elapsed_ns),
		.broadphase_us = ns_to_us(phase_ns(StepPhase::Broadphase)),
		.narrowphase_us = ns_to_us(phase_ns(StepPhase::Narrowphase)),
		.solver_us = ns_to_us(phase_ns(StepPhase::Solver)),
		.soft_us = ns_to_us(phase_ns(StepPhase::Soft)),
		.fluid_us = ns_to_us(phase_ns(StepPhase::Fluid)),
		.terrain_us = ns_to_us(phase_ns(StepPhase::Terrain)),
		.active_bodies = m_active_bodies,
		.active_islands = m_active_islands,
		.contacts = m_contacts,
		.gpu_dispatches = m_gpu_dispatches,
		.thermal_state = m_thermal_state,
		.low_power_mode = m_low_power_mode,
		.heap_allocs_in_step = m_heap_allocs_in_step,
	};
}

} // namespace boil::core
