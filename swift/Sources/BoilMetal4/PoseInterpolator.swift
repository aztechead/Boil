// Boil Physics Engine — Zero-Allocation Floating-Origin Pose Interpolator
// SPDX-License-Identifier: MIT

import Boil
import BoilC
import Foundation
import simd

/// Interpolates rigid body render instances between consecutive simulation steps in floating-origin coordinates.
///
/// Tracks bodies by generational `(index, generation)` handles to survive `BodyStore` swap-remove,
/// snaps on shape changes (and optionally on distance jumps when `teleportSnapDistance` is explicitly lowered),
/// and reuses backing storage with zero steady-state allocations.
/// Intentionally non-`Sendable` (single-owner, matching `BoilWorld` and `Metal4SceneRenderer`).
public final class PoseInterpolator {
	/// Position jump threshold (meters) above which a body snaps instead of interpolating.
	///
	/// Defaults to `.greatestFiniteMagnitude` (distance-based auto-snapping disabled) because
	/// aerospace/orbital/reentry craft in Driftfall travel up to `7,500 m/s` (`62.5 m/tick` at 120 Hz).
	/// Opt into distance-based snapping explicitly via `PoseInterpolator(teleportSnapDistance: 8.0)`,
	/// and call `snap()` or `captureInitial(...)` explicitly on teleports, Kepler warps, checkpoint restores,
	/// and scene resets.
	public var teleportSnapDistance: Float

	private var prevInstances: [BoilBodyRenderInstance] = []
	private var currInstances: [BoilBodyRenderInstance] = []
	private var prevCount: Int = 0
	private var currCount: Int = 0
	private var prevCameraOrigin: WorldPos = .origin
	private var currCameraOrigin: WorldPos = .origin
	private var prevHandleToIndex: [UInt64: Int] = [:]
	private var hasSnapshot: Bool = false

	/// Whether at least one snapshot has been captured.
	public var hasValidSnapshot: Bool { hasSnapshot }

	/// Number of bodies in the latest captured snapshot.
	public var instanceCount: Int { currCount }

	public init(initialCapacity: Int = 256, teleportSnapDistance: Float = .greatestFiniteMagnitude) {
		self.teleportSnapDistance = teleportSnapDistance
		let cap = max(initialCapacity, 0)
		if cap > 0 {
			prevInstances = [BoilBodyRenderInstance](repeating: BoilBodyRenderInstance(), count: cap)
			currInstances = [BoilBodyRenderInstance](repeating: BoilBodyRenderInstance(), count: cap)
			prevHandleToIndex.reserveCapacity(cap)
		}
	}

	/// Captures both previous and current pose snapshots identically (call on init, reset, checkpoint restore, or camera jump).
	public func captureInitial(
		world: BoilWorld,
		cameraOrigin: WorldPos,
		activeOnly: Bool = false
	) throws(BoilError) {
		let written = try snapshotInto(&currInstances, world: world, cameraOrigin: cameraOrigin, activeOnly: activeOnly)
		currCount = written
		currCameraOrigin = cameraOrigin
		copyCurrToPrev()
		hasSnapshot = true
	}

	/// Rotates the current snapshot to previous and captures the post-step state relative to `cameraOrigin`.
	public func captureAfterStep(
		world: BoilWorld,
		cameraOrigin: WorldPos,
		activeOnly: Bool = false
	) throws(BoilError) {
		guard hasSnapshot else {
			try captureInitial(world: world, cameraOrigin: cameraOrigin, activeOnly: activeOnly)
			return
		}
		let written: Int
		do {
			written = try snapshotInto(&prevInstances, world: world, cameraOrigin: cameraOrigin, activeOnly: activeOnly)
		} catch {
			// Keep `currInstances` intact and snap previous state safely instead of referencing partial writes.
			copyCurrToPrev()
			throw error
		}
		swap(&prevInstances, &currInstances)
		prevCount = currCount
		currCount = written
		prevCameraOrigin = currCameraOrigin
		currCameraOrigin = cameraOrigin
		rebuildPrevHandleMap()
	}

	/// Snaps previous poses to match the latest captured poses (call after checkpoint restore, teleport, or scene swap).
	public func snap() {
		guard hasSnapshot else { return }
		copyCurrToPrev()
	}

	/// Discards all captured snapshots while keeping allocated capacity for reuse.
	public func invalidate() {
		prevCount = 0
		currCount = 0
		prevCameraOrigin = .origin
		currCameraOrigin = .origin
		prevHandleToIndex.removeAll(keepingCapacity: true)
		hasSnapshot = false
	}

	/// Writes interpolated render instances relative to `cameraOrigin` directly into `destination`.
	///
	/// Pass `destination` backed by `MTLBuffer.contents()` to eliminate intermediate heap allocations.
	@discardableResult
	public func writeInterpolated(
		into destination: UnsafeMutableBufferPointer<BoilBodyRenderInstance>,
		cameraOrigin: WorldPos,
		alpha: Float
	) -> Int {
		guard hasSnapshot, currCount > 0, destination.count > 0 else { return 0 }
		let outCount = min(currCount, destination.count)
		let t = min(max(alpha.isFinite ? alpha : 1.0, 0.0), 1.0)
		let prevShift: SIMD3<Float> = prevCameraOrigin.relativeOffset(from: cameraOrigin)
		let currShift: SIMD3<Float> = currCameraOrigin.relativeOffset(from: cameraOrigin)

		if t >= 1.0 - 1.0e-6 || prevCount == 0 {
			for i in 0..<outCount {
				var out = currInstances[i]
				let p1 = SIMD3<Float>(out.position_rel) + currShift
				out.position_rel = BoilVec3f(x: p1.x, y: p1.y, z: p1.z)
				destination[i] = out
			}
			return outCount
		}

		let checkTeleport = teleportSnapDistance.isFinite && teleportSnapDistance < 1.0e18
		let snapDist = checkTeleport ? max(teleportSnapDistance, 0.0) : 0.0
		let snapDistSq = checkTeleport ? (snapDist * snapDist) : Float.infinity
		let tVec = SIMD3<Float>(repeating: t)

		for i in 0..<outCount {
			var out = currInstances[i]
			let p1 = SIMD3<Float>(out.position_rel) + currShift
			let key = Self.handleKey(out.body)
			if let prevIdx = prevHandleToIndex[key], prevIdx < prevCount {
				let prevInst = prevInstances[prevIdx]
				let p0 = SIMD3<Float>(prevInst.position_rel) + prevShift
				if out.shape_kind == prevInst.shape_kind && simd_distance_squared(p0, p1) <= snapDistSq {
					let p = simd_mix(p0, p1, tVec)
					out.position_rel = BoilVec3f(x: p.x, y: p.y, z: p.z)
					let q0 = Self.normalizedOrIdentity(simd_quatf(prevInst.rotation))
					var q1 = Self.normalizedOrIdentity(simd_quatf(out.rotation))
					if simd_dot(q0.vector, q1.vector) < 0.0 {
						q1 = simd_quatf(vector: -q1.vector)
					}
					let q = simd_slerp(q0, q1, t)
					out.rotation = BoilQuatf(x: q.imag.x, y: q.imag.y, z: q.imag.z, w: q.real)
				} else {
					out.position_rel = BoilVec3f(x: p1.x, y: p1.y, z: p1.z)
				}
			} else {
				out.position_rel = BoilVec3f(x: p1.x, y: p1.y, z: p1.z)
			}
			destination[i] = out
		}
		return outCount
	}

	// MARK: - Private Helpers

	private func snapshotInto(
		_ storage: inout [BoilBodyRenderInstance],
		world: BoilWorld,
		cameraOrigin: WorldPos,
		activeOnly: Bool
	) throws(BoilError) -> Int {
		let needed = Int(try world.snapshotRenderInstanceCount(activeOnly: activeOnly))
		if needed == 0 { return 0 }
		ensureCapacity(&storage, needed: needed)
		return try storage.withUnsafeMutableBufferPointer { buf throws(BoilError) in
			try world.snapshotRenderInstances(cameraOrigin: cameraOrigin, activeOnly: activeOnly, into: buf)
		}
	}

	private func copyCurrToPrev() {
		if currCount > 0 {
			ensureCapacity(&prevInstances, needed: currCount)
			prevInstances.withUnsafeMutableBufferPointer { dst in
				currInstances.withUnsafeBufferPointer { src in
					guard let dBase = dst.baseAddress, let sBase = src.baseAddress else { return }
					dBase.update(from: sBase, count: currCount)
				}
			}
		}
		prevCount = currCount
		prevCameraOrigin = currCameraOrigin
		rebuildPrevHandleMap()
	}

	private func rebuildPrevHandleMap() {
		prevHandleToIndex.removeAll(keepingCapacity: true)
		if prevHandleToIndex.capacity < prevCount {
			prevHandleToIndex.reserveCapacity(prevCount)
		}
		for i in 0..<prevCount {
			prevHandleToIndex[Self.handleKey(prevInstances[i].body)] = i
		}
	}

	private func ensureCapacity(_ storage: inout [BoilBodyRenderInstance], needed: Int) {
		guard needed > storage.count else { return }
		var nextCap = max(storage.count, 256)
		while nextCap < needed { nextCap *= 2 }
		storage.append(contentsOf: repeatElement(BoilBodyRenderInstance(), count: nextCap - storage.count))
	}

	private static func handleKey(_ handle: BoilHandle) -> UInt64 {
		(UInt64(handle.generation) << 32) | UInt64(handle.index)
	}

	private static func normalizedOrIdentity(_ q: simd_quatf) -> simd_quatf {
		let lenSq = simd_length_squared(q.vector)
		if lenSq.isFinite && lenSq > 1.0e-12 {
			return simd_normalize(q)
		}
		return simd_quatf(ix: 0.0, iy: 0.0, iz: 0.0, r: 1.0)
	}
}
