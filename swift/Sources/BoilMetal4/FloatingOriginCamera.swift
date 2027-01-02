// Boil Physics Engine — Floating-Origin Interstellar Camera for Metal 4+
// SPDX-License-Identifier: MIT

import Boil
import Foundation
import simd

/// Cell-anchored orbit/free camera that evaluates view transforms strictly relative to `origin`.
///
/// Keeping all FP32 shader positions centered on `origin` eliminates jitter even at `10^15 m` scales.
public struct FloatingOriginCamera: Sendable, Equatable {
	public var origin: WorldPos
	public var yaw: Float
	public var pitch: Float
	public var distance: Float
	public var fovYRadians: Float
	public var nearZ: Float
	public var farZ: Float

	public init(
		origin: WorldPos = .origin,
		yaw: Float = 0.65,
		pitch: Float = 0.42,
		distance: Float = 20.0,
		fovYRadians: Float = Float.pi / 3.0,
		nearZ: Float = 0.1,
		farZ: Float = 2_000.0
	) {
		self.origin = origin
		self.yaw = yaw
		self.pitch = pitch
		self.distance = max(distance, 0.0)
		self.fovYRadians = fovYRadians
		self.nearZ = nearZ
		self.farZ = farZ
	}

	/// Eye offset in meters relative to `origin` (zero when `distance == 0` for free-camera mode).
	public func eyePositionRelativeToOrigin() -> SIMD3<Float> {
		let d = max(distance, 0.0)
		let cp = cos(pitch)
		return SIMD3<Float>(cp * sin(yaw), sin(pitch), cp * cos(yaw)) * d
	}

	/// Normalized look direction pointing from the eye toward `origin`.
	public func forwardVector() -> SIMD3<Float> {
		let cp = cos(pitch)
		return simd_normalize(SIMD3<Float>(-cp * sin(yaw), -sin(pitch), -cp * cos(yaw)))
	}

	/// Exact interstellar eye coordinate normalized onto Boil's 4096 m cell lattice.
	public func eyeWorldPos() -> WorldPos {
		let rel = eyePositionRelativeToOrigin()
		return origin.translated(by: SIMD3<Double>(Double(rel.x), Double(rel.y), Double(rel.z)))
	}

	/// Right-handed camera view matrix in origin-relative FP32 coordinates.
	public func viewMatrix() -> simd_float4x4 {
		let eye = eyePositionRelativeToOrigin()
		let forward = forwardVector()
		let worldUp = abs(forward.y) > 0.995 ? SIMD3<Float>(0, 0, -1) : SIMD3<Float>(0, 1, 0)
		let right = simd_normalize(simd_cross(forward, worldUp))
		let up = simd_cross(right, forward)

		return simd_float4x4(columns: (
			SIMD4<Float>(right.x, up.x, -forward.x, 0),
			SIMD4<Float>(right.y, up.y, -forward.y, 0),
			SIMD4<Float>(right.z, up.z, -forward.z, 0),
			SIMD4<Float>(-simd_dot(right, eye), -simd_dot(up, eye), simd_dot(forward, eye), 1)
		))
	}

	/// Right-handed perspective projection targeting Metal's `[0, 1]` NDC depth range.
	public func projectionMatrix(aspect: Float) -> simd_float4x4 {
		let safeAspect = max(aspect, 1.0e-4)
		let safeNear = max(nearZ, 1.0e-4)
		let safeFar = max(farZ, safeNear + 1.0e-2)
		let yScale = 1.0 / tan(fovYRadians * 0.5)
		let xScale = yScale / safeAspect
		let zRange = safeNear - safeFar

		return simd_float4x4(columns: (
			SIMD4<Float>(xScale, 0, 0, 0),
			SIMD4<Float>(0, yScale, 0, 0),
			SIMD4<Float>(0, 0, safeFar / zRange, -1),
			SIMD4<Float>(0, 0, (safeNear * safeFar) / zRange, 0)
		))
	}

	/// Combined origin-relative view-projection matrix.
	public func viewProjectionMatrix(aspect: Float) -> simd_float4x4 {
		projectionMatrix(aspect: aspect) * viewMatrix()
	}

	/// Orbits the camera around `origin`, clamping pitch away from the poles.
	public mutating func orbit(deltaYaw: Float, deltaPitch: Float) {
		yaw += deltaYaw
		pitch = min(max(pitch + deltaPitch, -1.52), 1.52)
	}

	/// Multiplies orbit distance by `factor`, clamping to a safe viewing range.
	public mutating func zoom(factor: Float) {
		let safeFactor = max(factor, 1.0e-3)
		let base = distance > 0 ? distance : 1.0
		distance = min(max(base * safeFactor, 0.25), 50_000.0)
	}

	/// Translates `origin` in meters and re-normalizes onto the 4096 m cell grid.
	public mutating func panOrigin(deltaLocal: SIMD3<Float>) {
		origin = origin.translated(by: SIMD3<Double>(Double(deltaLocal.x), Double(deltaLocal.y), Double(deltaLocal.z)))
	}
}
