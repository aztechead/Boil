// Boil Physics Engine — ProMotion Fixed-Timestep Simulation Clock
// SPDX-License-Identifier: MIT

import QuartzCore

/// Output of a single display-link tick from `FixedTimestepClock`.
public struct FixedTimestepTick: Sendable, Equatable {
	public var stepsToRun: Int
	public var interpolationAlpha: Float
	public var clampedDeltaSeconds: Double
	public var droppedSeconds: Double
	public var accumulatorSeconds: Double

	public init(
		stepsToRun: Int,
		interpolationAlpha: Float,
		clampedDeltaSeconds: Double,
		droppedSeconds: Double,
		accumulatorSeconds: Double
	) {
		self.stepsToRun = stepsToRun
		self.interpolationAlpha = interpolationAlpha
		self.clampedDeltaSeconds = clampedDeltaSeconds
		self.droppedSeconds = droppedSeconds
		self.accumulatorSeconds = accumulatorSeconds
	}
}

/// Fixed-timestep accumulator tailored for 60–120 Hz ProMotion displays without spiral-of-death.
///
/// Intentionally non-`Sendable` (single-owner on the simulation/render loop thread, matching `BoilWorld`).
public final class FixedTimestepClock {
	public let fixedDt: Double
	public let maxFrameDelta: Double
	public let maxSubstepsPerFrame: Int

	public private(set) var accumulator: Double = 0.0
	public private(set) var totalDroppedSeconds: Double = 0.0
	public private(set) var totalStepsDispatched: UInt64 = 0

	private var lastTimestamp: Double?

	public init(
		fixedDt: Double = 1.0 / 120.0,
		maxFrameDelta: Double = 0.1,
		maxSubstepsPerFrame: Int = 4
	) {
		precondition(fixedDt.isFinite && fixedDt > 0.0, "fixedDt must be finite and positive")
		self.fixedDt = fixedDt
		self.maxFrameDelta = max(maxFrameDelta.isFinite ? maxFrameDelta : 0.1, fixedDt)
		self.maxSubstepsPerFrame = max(maxSubstepsPerFrame, 1)
	}

	/// Advances the accumulator using a monotonic timestamp in seconds.
	///
	/// The first call after initialization or `reset()` establishes the baseline timestamp
	/// and returns `stepsToRun == 0` with `interpolationAlpha == 1.0`.
	public func advance(nowSeconds: Double = CACurrentMediaTime()) -> FixedTimestepTick {
		guard nowSeconds.isFinite else {
			let alpha = Float(min(max(accumulator / fixedDt, 0.0), 1.0))
			return FixedTimestepTick(
				stepsToRun: 0,
				interpolationAlpha: alpha,
				clampedDeltaSeconds: 0.0,
				droppedSeconds: 0.0,
				accumulatorSeconds: accumulator
			)
		}
		guard let prev = lastTimestamp else {
			lastTimestamp = nowSeconds
			return FixedTimestepTick(
				stepsToRun: 0,
				interpolationAlpha: 1.0,
				clampedDeltaSeconds: 0.0,
				droppedSeconds: 0.0,
				accumulatorSeconds: accumulator
			)
		}

		let rawDelta = nowSeconds - prev
		lastTimestamp = nowSeconds
		let clampedDelta = min(max(rawDelta, 0.0), maxFrameDelta)
		var dropped = max(rawDelta - clampedDelta, 0.0)

		accumulator += clampedDelta
		let stepEpsilon = fixedDt * 1.0e-9
		var steps = 0
		while steps < maxSubstepsPerFrame && accumulator + stepEpsilon >= fixedDt {
			accumulator = max(accumulator - fixedDt, 0.0)
			steps += 1
		}
		if accumulator >= fixedDt {
			dropped += accumulator
			accumulator = 0.0
		}

		totalDroppedSeconds += dropped
		totalStepsDispatched &+= UInt64(steps)
		let alpha = Float(min(max(accumulator / fixedDt, 0.0), 1.0))
		return FixedTimestepTick(
			stepsToRun: steps,
			interpolationAlpha: alpha,
			clampedDeltaSeconds: clampedDelta,
			droppedSeconds: dropped,
			accumulatorSeconds: accumulator
		)
	}

	/// Clears the baseline timestamp and leftover accumulator (call on pause/resume, scene switch, checkpoint restore, or manual step).
	public func reset() {
		lastTimestamp = nil
		accumulator = 0.0
	}
}
