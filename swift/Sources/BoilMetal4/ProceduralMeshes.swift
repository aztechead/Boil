// Boil Physics Engine — Procedural Unit Meshes for Metal 4+ Instanced Rendering
// SPDX-License-Identifier: MIT

import Foundation
import Metal
import simd

/// 32-byte position + normal vertex matching MSL `struct Metal4Vertex` identically.
public struct Metal4Vertex: Sendable {
	public var position: SIMD3<Float>
	public var normal: SIMD3<Float>

	public init(position: SIMD3<Float>, normal: SIMD3<Float>) {
		self.position = position
		self.normal = normal
	}
}

/// GPU-resident indexed unit mesh stored in unified memory and tracked by `MTLResidencySet`.
@available(macOS 26.0, iOS 26.0, *)
public final class MeshBufferSet {
	public let vertexBuffer: any MTLBuffer
	public let indexBuffer: any MTLBuffer
	public let vertexCount: Int
	public let indexCount: Int

	init(
		context: Metal4DeviceContext,
		vertices: [Metal4Vertex],
		indices: [UInt32],
		label: String
	) throws(Metal4Error) {
		precondition(MemoryLayout<Metal4Vertex>.stride == 32, "Metal4Vertex must remain 32 bytes")
		let vBytes = vertices.count * MemoryLayout<Metal4Vertex>.stride
		let iBytes = indices.count * MemoryLayout<UInt32>.stride
		let vb = try context.makeSharedBuffer(length: vBytes, label: "\(label).Vertices")
		let ib = try context.makeSharedBuffer(length: iBytes, label: "\(label).Indices")
		vertices.withUnsafeBytes { src in
			if let base = src.baseAddress, vBytes > 0 {
				memcpy(vb.contents(), base, vBytes)
			}
		}
		indices.withUnsafeBytes { src in
			if let base = src.baseAddress, iBytes > 0 {
				memcpy(ib.contents(), base, iBytes)
			}
		}
		self.vertexBuffer = vb
		self.indexBuffer = ib
		self.vertexCount = vertices.count
		self.indexCount = indices.count
	}
}

/// Factory for unit-scale primitive meshes scaled dynamically per instance in Metal 4 shaders.
@available(macOS 26.0, iOS 26.0, *)
public enum ProceduralMeshes {
	/// UV unit sphere (radius `1.0`).
	public static func makeUnitSphere(
		context: Metal4DeviceContext,
		latSegments: Int = 16,
		lonSegments: Int = 24
	) throws(Metal4Error) -> MeshBufferSet {
		let stacks = max(latSegments, 4)
		let slices = max(lonSegments, 6)
		var vertices: [Metal4Vertex] = []
		var indices: [UInt32] = []
		vertices.reserveCapacity((stacks + 1) * (slices + 1))
		indices.reserveCapacity(stacks * slices * 6)

		for iy in 0...stacks {
			let v = Float(iy) / Float(stacks)
			let phi = v * Float.pi
			let sinPhi = sin(phi)
			let cosPhi = cos(phi)
			for ix in 0...slices {
				let u = Float(ix) / Float(slices)
				let theta = u * 2.0 * Float.pi
				let n = SIMD3<Float>(sinPhi * cos(theta), cosPhi, sinPhi * sin(theta))
				vertices.append(Metal4Vertex(position: n, normal: n))
			}
		}

		let stride = UInt32(slices + 1)
		for iy in 0..<UInt32(stacks) {
			for ix in 0..<UInt32(slices) {
				let a = iy * stride + ix
				let b = a + stride
				let c = b + 1
				let d = a + 1
				indices.append(contentsOf: [a, d, b, d, c, b])
			}
		}
		return try MeshBufferSet(context: context, vertices: vertices, indices: indices, label: "UnitSphere")
	}

	/// 24-vertex unit box (half-extents `1.0`) with crisp per-face normals.
	public static func makeUnitBox(context: Metal4DeviceContext) throws(Metal4Error) -> MeshBufferSet {
		let faces: [(normal: SIMD3<Float>, corners: [SIMD3<Float>])] = [
			(SIMD3(0, 0, 1), [SIMD3(-1, -1, 1), SIMD3(1, -1, 1), SIMD3(1, 1, 1), SIMD3(-1, 1, 1)]),
			(SIMD3(0, 0, -1), [SIMD3(1, -1, -1), SIMD3(-1, -1, -1), SIMD3(-1, 1, -1), SIMD3(1, 1, -1)]),
			(SIMD3(1, 0, 0), [SIMD3(1, -1, 1), SIMD3(1, -1, -1), SIMD3(1, 1, -1), SIMD3(1, 1, 1)]),
			(SIMD3(-1, 0, 0), [SIMD3(-1, -1, -1), SIMD3(-1, -1, 1), SIMD3(-1, 1, 1), SIMD3(-1, 1, -1)]),
			(SIMD3(0, 1, 0), [SIMD3(-1, 1, 1), SIMD3(1, 1, 1), SIMD3(1, 1, -1), SIMD3(-1, 1, -1)]),
			(SIMD3(0, -1, 0), [SIMD3(-1, -1, -1), SIMD3(1, -1, -1), SIMD3(1, -1, 1), SIMD3(-1, -1, 1)]),
		]
		var vertices: [Metal4Vertex] = []
		var indices: [UInt32] = []
		vertices.reserveCapacity(24)
		indices.reserveCapacity(36)

		for (faceIdx, face) in faces.enumerated() {
			let base = UInt32(faceIdx * 4)
			for c in face.corners {
				vertices.append(Metal4Vertex(position: c, normal: face.normal))
			}
			indices.append(contentsOf: [base, base + 1, base + 2, base, base + 2, base + 3])
		}
		return try MeshBufferSet(context: context, vertices: vertices, indices: indices, label: "UnitBox")
	}

	/// Split-hemisphere unit capsule encoded so the vertex shader scales `(radius, halfHeight)` cleanly.
	///
	/// Upper cap vertices live in `y in [+1, +2]` and lower cap vertices in `y in [-2, -1]`,
	/// allowing exact shaft separation even at `halfHeight == 0` without normal pinching.
	public static func makeUnitCapsule(
		context: Metal4DeviceContext,
		ringsPerCap: Int = 8,
		lonSegments: Int = 24
	) throws(Metal4Error) -> MeshBufferSet {
		let rings = max(ringsPerCap, 3)
		let slices = max(lonSegments, 8)
		var vertices: [Metal4Vertex] = []
		var indices: [UInt32] = []

		// Upper hemisphere from pole (phi=0) down to equator (phi=pi/2), shifted by +1.0.
		for iy in 0...rings {
			let phi = (Float(iy) / Float(rings)) * (Float.pi * 0.5)
			let r = sin(phi)
			let y = cos(phi)
			for ix in 0...slices {
				let theta = (Float(ix) / Float(slices)) * 2.0 * Float.pi
				let nx = r * cos(theta)
				let nz = r * sin(theta)
				vertices.append(Metal4Vertex(position: SIMD3<Float>(nx, y + 1.0, nz), normal: SIMD3<Float>(nx, y, nz)))
			}
		}

		// Lower hemisphere from equator (phi=pi/2) down to pole (phi=pi), shifted by -1.0.
		for iy in 0...rings {
			let phi = (Float.pi * 0.5) + (Float(iy) / Float(rings)) * (Float.pi * 0.5)
			let r = sin(phi)
			let y = cos(phi)
			for ix in 0...slices {
				let theta = (Float(ix) / Float(slices)) * 2.0 * Float.pi
				let nx = r * cos(theta)
				let nz = r * sin(theta)
				vertices.append(Metal4Vertex(position: SIMD3<Float>(nx, y - 1.0, nz), normal: SIMD3<Float>(nx, y, nz)))
			}
		}

		let totalRings = 2 * rings + 1
		let stride = UInt32(slices + 1)
		for iy in 0..<UInt32(totalRings) {
			for ix in 0..<UInt32(slices) {
				let a = iy * stride + ix
				let b = a + stride
				let c = b + 1
				let d = a + 1
				indices.append(contentsOf: [a, d, b, d, c, b])
			}
		}
		return try MeshBufferSet(context: context, vertices: vertices, indices: indices, label: "UnitCapsule")
	}

	/// Unit cylinder (radius `1.0`, half-height `1.0`) with crisp side and flat cap normals.
	public static func makeUnitCylinder(
		context: Metal4DeviceContext,
		segments: Int = 24
	) throws(Metal4Error) -> MeshBufferSet {
		let slices = max(segments, 8)
		var vertices: [Metal4Vertex] = []
		var indices: [UInt32] = []

		// Side wall (top ring + bottom ring).
		for ix in 0...slices {
			let theta = (Float(ix) / Float(slices)) * 2.0 * Float.pi
			let cx = cos(theta)
			let cz = sin(theta)
			let n = SIMD3<Float>(cx, 0, cz)
			vertices.append(Metal4Vertex(position: SIMD3<Float>(cx, 1.0, cz), normal: n))
			vertices.append(Metal4Vertex(position: SIMD3<Float>(cx, -1.0, cz), normal: n))
		}
		for ix in 0..<UInt32(slices) {
			let top0 = ix * 2
			let bot0 = top0 + 1
			let top1 = top0 + 2
			let bot1 = top0 + 3
			indices.append(contentsOf: [top0, top1, bot0, top1, bot1, bot0])
		}

		// Top cap (+Y).
		let topCenter = UInt32(vertices.count)
		vertices.append(Metal4Vertex(position: SIMD3<Float>(0, 1.0, 0), normal: SIMD3<Float>(0, 1, 0)))
		let topRingStart = UInt32(vertices.count)
		for ix in 0...slices {
			let theta = (Float(ix) / Float(slices)) * 2.0 * Float.pi
			vertices.append(Metal4Vertex(position: SIMD3<Float>(cos(theta), 1.0, sin(theta)), normal: SIMD3<Float>(0, 1, 0)))
		}
		for ix in 0..<UInt32(slices) {
			indices.append(contentsOf: [topCenter, topRingStart + ix + 1, topRingStart + ix])
		}

		// Bottom cap (-Y).
		let botCenter = UInt32(vertices.count)
		vertices.append(Metal4Vertex(position: SIMD3<Float>(0, -1.0, 0), normal: SIMD3<Float>(0, -1, 0)))
		let botRingStart = UInt32(vertices.count)
		for ix in 0...slices {
			let theta = (Float(ix) / Float(slices)) * 2.0 * Float.pi
			vertices.append(Metal4Vertex(position: SIMD3<Float>(cos(theta), -1.0, sin(theta)), normal: SIMD3<Float>(0, -1, 0)))
		}
		for ix in 0..<UInt32(slices) {
			indices.append(contentsOf: [botCenter, botRingStart + ix, botRingStart + ix + 1])
		}

		return try MeshBufferSet(context: context, vertices: vertices, indices: indices, label: "UnitCylinder")
	}

	/// Large horizontal quad at `y = 0` with `+Y` normal for infinite physics planes.
	public static func makeGroundPlane(
		context: Metal4DeviceContext,
		halfSize: Float = 250.0
	) throws(Metal4Error) -> MeshBufferSet {
		let s = max(halfSize, 1.0)
		let up = SIMD3<Float>(0, 1, 0)
		let vertices = [
			Metal4Vertex(position: SIMD3<Float>(-s, 0, -s), normal: up),
			Metal4Vertex(position: SIMD3<Float>(-s, 0, s), normal: up),
			Metal4Vertex(position: SIMD3<Float>(s, 0, s), normal: up),
			Metal4Vertex(position: SIMD3<Float>(s, 0, -s), normal: up),
		]
		let indices: [UInt32] = [0, 1, 2, 0, 2, 3]
		return try MeshBufferSet(context: context, vertices: vertices, indices: indices, label: "GroundPlane")
	}
}
