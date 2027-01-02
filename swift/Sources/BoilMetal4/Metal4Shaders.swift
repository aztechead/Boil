// Boil Physics Engine — Embedded Metal Shading Language 4.0 Kernels & Render Pipelines
// SPDX-License-Identifier: MIT

import Foundation
import simd

/// 48-byte colored mesh vertex matching MSL `struct ColoredVertex` (terrain, water, cloth, FEM).
public struct Metal4ColoredVertex: Sendable {
	public var position: SIMD4<Float>
	public var normal: SIMD4<Float>
	public var color: SIMD4<Float>

	public init(position: SIMD3<Float>, normal: SIMD3<Float>, color: SIMD4<Float>) {
		self.position = SIMD4<Float>(position, 1.0)
		self.normal = SIMD4<Float>(normal, 0.0)
		self.color = color
	}
}

/// 32-byte line primitive vertex matching MSL `struct LineVertex`.
public struct Metal4LineVertex: Sendable {
	public var position: SIMD4<Float>
	public var color: SIMD4<Float>

	public init(position: SIMD3<Float>, color: SIMD4<Float>) {
		self.position = SIMD4<Float>(position, 1.0)
		self.color = color
	}
}

/// Parameters uploaded for `boil_m4_build_heightfield_mesh` compute generation.
public struct Metal4HeightfieldParams: Sendable {
	public var dimX: UInt32
	public var dimZ: UInt32
	public var isWater: UInt32
	public var pad0: UInt32 = 0
	public var cellScale: SIMD4<Float>
	public var originRel: SIMD4<Float>
	public var tintColor: SIMD4<Float>
	/// `xyz`: active 3D FP16 water velocity grid dimensions; `w`: `1` when `water3DVel` is bound and valid.
	public var water3DDims: SIMD4<UInt32>

	public init(
		dimX: UInt32,
		dimZ: UInt32,
		cellScale: SIMD3<Float>,
		originRel: SIMD3<Float>,
		tintColor: SIMD4<Float>,
		isWater: Bool,
		water3DDims: SIMD4<UInt32> = .zero
	) {
		self.dimX = dimX
		self.dimZ = dimZ
		self.isWater = isWater ? 1 : 0
		self.cellScale = SIMD4<Float>(cellScale, 0)
		self.originRel = SIMD4<Float>(originRel, 0)
		self.tintColor = tintColor
		self.water3DDims = water3DDims
	}
}

/// Per-frame uniforms bound at `buffer(2)` for rigid bodies and `buffer(1)` for meshes/lines.
public struct Metal4FrameUniforms: Sendable {
	public var viewProj: simd_float4x4
	public var eyePos: SIMD4<Float>
	public var lightDir: SIMD4<Float>
	public var lightColor: SIMD4<Float>
	public var skyColor: SIMD4<Float>
	public var groundColor: SIMD4<Float>
	/// `x`: elapsed time, `y`: water shading mode (`1` = water), `z`: ground plane grid spacing.
	public var params: SIMD4<Float>

	public init(
		viewProj: simd_float4x4,
		eyePos: SIMD3<Float>,
		lightDir: SIMD3<Float> = simd_normalize(SIMD3<Float>(0.55, 0.82, 0.38)),
		lightColor: SIMD4<Float> = SIMD4<Float>(1.05, 0.99, 0.92, 1.0),
		skyColor: SIMD4<Float> = SIMD4<Float>(0.34, 0.49, 0.72, 1.0),
		groundColor: SIMD4<Float> = SIMD4<Float>(0.14, 0.13, 0.12, 1.0),
		params: SIMD4<Float> = SIMD4<Float>(0, 0, 2.0, 0)
	) {
		self.viewProj = viewProj
		self.eyePos = SIMD4<Float>(eyePos, 1.0)
		self.lightDir = SIMD4<Float>(lightDir, 0.0)
		self.lightColor = lightColor
		self.skyColor = skyColor
		self.groundColor = groundColor
		self.params = params
	}
}

/// Embedded MSL 4.0 shader source compiled via `MTL4Compiler`.
public enum Metal4ShaderSource {
	public static let source: String = #"""
#include <metal_stdlib>
using namespace metal;

struct Metal4Vertex {
	float3 position;
	float3 normal;
};

// Exact 80-byte binary parity with C11 BoilBodyRenderInstance.
struct BoilRenderInstanceGPU {
	float4 pos_param0;      // xyz = position_rel, w = param0
	float4 rotation;        // xyzw quaternion
	float4 extents_param1;  // xyz = half_extents, w = param1
	uint2 body_handle;      // index, generation
	uint shape_kind;
	uint material_id;
	ulong user_data;
	uchar motion_type;
	uchar active;
	ushort flags;
	uint reserved;
};

struct ColoredVertex {
	float4 position;
	float4 normal;
	float4 color;
};

struct LineVertex {
	float4 position;
	float4 color;
};

struct HeightfieldParams {
	uint dimX;
	uint dimZ;
	uint isWater;
	uint pad0;
	float4 cellScale;
	float4 originRel;
	float4 tintColor;
	uint4 water3DDims;
};

struct FrameUniforms {
	float4x4 viewProj;
	float4 eyePos;
	float4 lightDir;
	float4 lightColor;
	float4 skyColor;
	float4 groundColor;
	float4 params;
};

static inline float3 quat_rotate(float4 q, float3 v) {
	float3 t = 2.0f * cross(q.xyz, v);
	return v + q.w * t + cross(q.xyz, t);
}

static inline float3 quat_rotate_normal(float4 q, float3 n) {
	return normalize(quat_rotate(q, n));
}

static inline float3x3 basis_from_up(float3 up) {
	float3 n = normalize(up);
	float3 ref = (fabs(n.y) < 0.99f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
	float3 t = normalize(cross(ref, n));
	float3 b = cross(n, t);
	return float3x3(t, n, b);
}

static inline float3 linear_from_srgb(float3 c) {
	return pow(max(c, float3(0.0f)), float3(2.2f));
}

static inline float3 tonemap_and_encode(float3 hdr) {
	float3 mapped = (hdr * (2.51f * hdr + 0.03f)) / (hdr * (2.43f * hdr + 0.59f) + 0.14f);
	return pow(clamp(mapped, 0.0f, 1.0f), float3(1.0f / 2.2f));
}

static inline float3 hash_material_color(uint material_id) {
	const float3 palette[8] = {
		float3(0.76f, 0.50f, 0.30f),
		float3(0.32f, 0.62f, 0.84f),
		float3(0.84f, 0.36f, 0.32f),
		float3(0.36f, 0.74f, 0.48f),
		float3(0.78f, 0.66f, 0.28f),
		float3(0.62f, 0.44f, 0.82f),
		float3(0.28f, 0.72f, 0.74f),
		float3(0.82f, 0.52f, 0.66f)
	};
	return linear_from_srgb(palette[material_id & 7u]);
}

static inline float3 instance_base_color(const thread BoilRenderInstanceGPU &inst) {
	uint tint = uint(inst.user_data & 0xFFFFFFul);
	if (tint != 0u) {
		float r = float((tint >> 16) & 0xFFu) * (1.0f / 255.0f);
		float g = float((tint >> 8) & 0xFFu) * (1.0f / 255.0f);
		float b = float(tint & 0xFFu) * (1.0f / 255.0f);
		return linear_from_srgb(float3(r, g, b));
	}
	if ((inst.flags & 1u) != 0u) {
		return linear_from_srgb(float3(0.20f, 0.82f, 0.90f));
	}
	if (inst.shape_kind == 8u) {
		return linear_from_srgb(float3(0.24f, 0.27f, 0.31f));
	}
	if (inst.motion_type == 0u) {
		return linear_from_srgb(float3(0.38f, 0.42f, 0.47f));
	}
	if (inst.motion_type == 1u) {
		return linear_from_srgb(float3(0.90f, 0.64f, 0.22f));
	}
	float3 c = hash_material_color(inst.material_id);
	if (inst.active == 0u) {
		float lum = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
		c = mix(float3(lum * 0.85f), c, 0.38f);
	}
	return c;
}

static inline float3 shade_pbr(
	float3 worldPos,
	float3 normal,
	float3 albedo,
	float roughness,
	float metallic,
	constant FrameUniforms &frame
) {
	float3 N = normalize(normal);
	float3 V = normalize(frame.eyePos.xyz - worldPos);
	float3 L = normalize(frame.lightDir.xyz);
	float3 H = normalize(L + V);

	float ndotl = max(dot(N, L), 0.0f);
	float ndotv = max(dot(N, V), 1.0e-4f);
	float ndoth = max(dot(N, H), 0.0f);
	float vdoth = max(dot(V, H), 0.0f);

	float alpha = max(roughness * roughness, 0.04f);
	float a2 = alpha * alpha;
	float denom = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
	float D = a2 / max(M_PI_F * denom * denom, 1.0e-5f);
	float k = (roughness + 1.0f);
	k = (k * k) * 0.125f;
	float G = (ndotv / (ndotv * (1.0f - k) + k)) * (ndotl / (ndotl * (1.0f - k) + k));
	float3 F0 = mix(float3(0.04f), albedo, metallic);
	float3 F = F0 + (1.0f - F0) * pow(1.0f - vdoth, 5.0f);
	float3 spec = (D * G * F) / max(4.0f * ndotv * ndotl, 1.0e-4f);
	float3 kd = (1.0f - F) * (1.0f - metallic);

	float hemi = N.y * 0.5f + 0.5f;
	float3 ambient = mix(frame.groundColor.rgb, frame.skyColor.rgb, hemi) * albedo;
	float rim = pow(1.0f - ndotv, 3.0f) * 0.18f;
	float3 direct = (kd * albedo * (1.0f / M_PI_F) + spec) * frame.lightColor.rgb * ndotl;
	return ambient + direct + frame.skyColor.rgb * rim;
}

// Compute pass converting raw terrain heightfield or shallow-water eta arrays into smooth mesh vertices.
kernel void boil_m4_build_heightfield_mesh(
	device const float *heights [[buffer(0)]],
	device ColoredVertex *outVertices [[buffer(1)]],
	constant HeightfieldParams &params [[buffer(2)]],
	device const half4 *water3DVel [[buffer(3)]],
	uint2 gid [[thread_position_in_grid]]
) {
	if (gid.x >= params.dimX || gid.y >= params.dimZ) {
		return;
	}
	const uint idx = gid.y * params.dimX + gid.x;
	const float hCenter = heights[idx];
	const bool valid = isfinite(hCenter);
	const float safeH = valid ? hCenter : 0.0f;

	const uint xm = (gid.x > 0u) ? (gid.x - 1u) : 0u;
	const uint xp = (gid.x + 1u < params.dimX) ? (gid.x + 1u) : (params.dimX - 1u);
	const uint zm = (gid.y > 0u) ? (gid.y - 1u) : 0u;
	const uint zp = (gid.y + 1u < params.dimZ) ? (gid.y + 1u) : (params.dimZ - 1u);

	float hL = heights[gid.y * params.dimX + xm];
	float hR = heights[gid.y * params.dimX + xp];
	float hD = heights[zm * params.dimX + gid.x];
	float hU = heights[zp * params.dimX + gid.x];
	if (!isfinite(hL)) hL = safeH;
	if (!isfinite(hR)) hR = safeH;
	if (!isfinite(hD)) hD = safeH;
	if (!isfinite(hU)) hU = safeH;

	const float dx = max(float(xp - xm) * params.cellScale.x, 1.0e-4f);
	const float dz = max(float(zp - zm) * params.cellScale.z, 1.0e-4f);
	const float dhdx = (hR - hL) * params.cellScale.y / dx;
	const float dhdz = (hU - hD) * params.cellScale.y / dz;
	const float3 normal = normalize(float3(-dhdx, 1.0f, -dhdz));

	const float3 worldPos = params.originRel.xyz + float3(
		float(gid.x) * params.cellScale.x,
		safeH * params.cellScale.y,
		float(gid.y) * params.cellScale.z
	);

	float4 color;
	if (params.isWater != 0u) {
		float slope = 1.0f - clamp(normal.y, 0.0f, 1.0f);
		float crest = clamp(safeH * 1.4f + slope * 2.2f, 0.0f, 1.0f);
		float3 deepWater = float3(0.03f, 0.16f, 0.28f);
		float3 foam = float3(0.76f, 0.90f, 0.96f);
		float3 base = mix(deepWater, params.tintColor.rgb, 0.45f);
		if (params.water3DDims.w != 0u && params.water3DDims.x > 0u && params.water3DDims.y > 0u && params.water3DDims.z > 0u) {
			const uint activeX = params.water3DDims.x;
			const uint activeY = params.water3DDims.y;
			const uint activeZ = params.water3DDims.z;
			const uint vx = min((gid.x * activeX) / max(params.dimX, 1u), activeX - 1u);
			const uint vz = min((gid.y * activeZ) / max(params.dimZ, 1u), activeZ - 1u);
			const uint vy = activeY / 2u;
			// Matches Boil's canonical 3D fluid voxel layout: (z * dim_y + y) * dim_x + x.
			const uint vIdx = (vz * activeY + vy) * activeX + vx;
			const float3 vel = float3(water3DVel[vIdx].xyz);
			const float speed = (isfinite(vel.x) && isfinite(vel.y) && isfinite(vel.z)) ? length(vel) : 0.0f;
			const float flow = clamp(speed * 0.45f, 0.0f, 1.0f);
			const float3 currentSheen = float3(0.10f, 0.72f, 0.88f);
			base = mix(base, currentSheen, flow * 0.48f);
			crest = clamp(crest + flow * 0.42f, 0.0f, 1.0f);
		}
		color = float4(mix(base, foam, crest * 0.65f), valid ? params.tintColor.a : 0.0f);
	} else {
		float h = safeH * params.cellScale.y;
		float slope = clamp((1.0f - normal.y) * 3.2f, 0.0f, 1.0f);
		float avgNeighbor = 0.25f * (hL + hR + hD + hU) * params.cellScale.y;
		float concavity = clamp((avgNeighbor - h) * 2.2f, -0.35f, 0.55f);
		float3 tintLin = linear_from_srgb(params.tintColor.rgb);
		float3 rock = tintLin * 0.62f + linear_from_srgb(float3(0.14f, 0.12f, 0.11f));
		float3 highTone = mix(tintLin, linear_from_srgb(float3(0.76f, 0.68f, 0.56f)), 0.35f);
		float3 lowTone = tintLin * 0.58f;
		float3 strata = mix(lowTone, highTone, smoothstep(0.4f, 4.5f, h));
		strata = mix(strata, rock, slope * 0.75f);
		strata *= (1.0f - concavity * 0.48f);
		color = float4(strata, valid ? params.tintColor.a : 0.0f);
	}

	outVertices[idx] = ColoredVertex{float4(worldPos, 1.0f), float4(normal, 0.0f), color};
}

// MARK: - Rigid Body Instanced Pipeline

struct RigidVSOut {
	float4 clipPos [[position]];
	float3 worldPos;
	float3 worldNormal;
	float3 baseColor;
	uint shapeKind [[flat]];
	ushort flags [[flat]];
	uchar active [[flat]];
};

vertex RigidVSOut rigid_vertex(
	uint vid [[vertex_id]],
	uint iid [[instance_id]],
	device const Metal4Vertex *verts [[buffer(0)]],
	device const BoilRenderInstanceGPU *instances [[buffer(1)]],
	constant FrameUniforms &frame [[buffer(2)]]
) {
	const Metal4Vertex v = verts[vid];
	const BoilRenderInstanceGPU inst = instances[iid];
	const float3 posRel = inst.pos_param0.xyz;
	const float param0 = inst.pos_param0.w;
	const float4 q = inst.rotation;
	const float3 ext = inst.extents_param1.xyz;
	const float param1 = inst.extents_param1.w;

	float3 localPos = v.position;
	float3 localNormal = v.normal;

	switch (inst.shape_kind) {
	case 1u: { // Sphere / non-uniformly scaled ellipsoid
		float rFallback = max(param0, 1.0e-3f);
		float3 extScale = (max(max(ext.x, ext.y), ext.z) > 0.0f) ? max(ext, float3(1.0e-3f)) : float3(rFallback);
		localPos = v.position * extScale;
		localNormal = normalize(v.normal / extScale);
		break;
	}
	case 17u: { // SphericalTerrain
		float r = max(max(ext.x, ext.y), max(ext.z, 1.0e-3f));
		localPos = v.position * r;
		localNormal = v.normal;
		break;
	}
	case 2u: { // Box
		float3 he = max(ext, float3(1.0e-3f));
		localPos = v.position * he;
		localNormal = normalize(v.normal / he);
		break;
	}
	case 3u: { // Capsule (split-hemisphere encoded at y in [-2,-1] and [+1,+2])
		float r = max(param0, 1.0e-3f);
		float hh = max(param1, 0.0f);
		float signY = (v.position.y >= 0.0f) ? 1.0f : -1.0f;
		float capY = v.position.y - signY;
		localPos = float3(v.position.x * r, capY * r + signY * hh, v.position.z * r);
		localNormal = v.normal;
		break;
	}
	case 4u: { // TaperedCapsule (param0 = topR, param1 = botR)
		float topR = max(param0, 1.0e-3f);
		float botR = max(param1, 1.0e-3f);
		float maxR = max(topR, botR);
		float hh = max(ext.y - maxR, 0.0f);
		float signY = (v.position.y >= 0.0f) ? 1.0f : -1.0f;
		float capY = v.position.y - signY;
		float r = (signY > 0.0f) ? topR : botR;
		localPos = float3(v.position.x * r, capY * r + signY * hh, v.position.z * r);
		localNormal = v.normal;
		break;
	}
	case 5u: { // Cylinder
		float r = max(param0, 1.0e-3f);
		float hh = max(param1, 1.0e-3f);
		localPos = float3(v.position.x * r, v.position.y * hh, v.position.z * r);
		localNormal = normalize(float3(v.normal.x / r, v.normal.y / hh, v.normal.z / r));
		break;
	}
	case 6u: { // TaperedCylinder
		float topR = max(param0, 1.0e-3f);
		float botR = max(param1, 1.0e-3f);
		float hh = max(ext.y, 1.0e-3f);
		float r = (v.position.y >= 0.0f) ? topR : botR;
		localPos = float3(v.position.x * r, v.position.y * hh, v.position.z * r);
		localNormal = normalize(float3(v.normal.x / r, v.normal.y / hh, v.normal.z / r));
		break;
	}
	case 8u: { // Plane (dot(n, p) + constant = 0 => anchor = -n * constant)
		float3 n = normalize(length(ext) > 1.0e-4f ? ext : float3(0.0f, 1.0f, 0.0f));
		float3x3 basis = basis_from_up(n);
		localPos = -n * param0 + basis * v.position;
		localNormal = n;
		break;
	}
	default: { // Bounds fallback box
		float3 he = max(ext, float3(0.15f));
		localPos = v.position * he;
		localNormal = normalize(v.normal / he);
		break;
	}
	}

	float3 worldPos = posRel + quat_rotate(q, localPos);
	float3 worldNormal = quat_rotate_normal(q, localNormal);

	RigidVSOut out;
	out.clipPos = frame.viewProj * float4(worldPos, 1.0f);
	out.worldPos = worldPos;
	out.worldNormal = worldNormal;
	out.baseColor = instance_base_color(inst);
	out.shapeKind = inst.shape_kind;
	out.flags = inst.flags;
	out.active = inst.active;
	return out;
}

fragment float4 rigid_fragment(
	RigidVSOut in [[stage_in]],
	constant FrameUniforms &frame [[buffer(2)]]
) {
	float3 albedo = in.baseColor;
	float roughness = 0.42f;
	float metallic = ((in.flags & 1u) != 0u) ? 0.15f : 0.08f;

	if (in.shapeKind == 8u) {
		float scale = max(frame.params.z, 0.25f);
		float2 g = abs(fract(in.worldPos.xz / scale - 0.5f) - 0.5f) / max(fwidth(in.worldPos.xz / scale), float2(1.0e-4f));
		float minorLine = 1.0f - clamp(min(g.x, g.y), 0.0f, 1.0f);
		float2 gMaj = abs(fract(in.worldPos.xz / (scale * 5.0f) - 0.5f) - 0.5f) / max(fwidth(in.worldPos.xz / (scale * 5.0f)), float2(1.0e-4f));
		float majorLine = 1.0f - clamp(min(gMaj.x, gMaj.y), 0.0f, 1.0f);
		albedo = mix(albedo, float3(0.18f, 0.22f, 0.28f), minorLine * 0.45f);
		albedo = mix(albedo, float3(0.32f, 0.40f, 0.52f), majorLine * 0.65f);
		roughness = 0.78f;
	}

	float3 lit = shade_pbr(in.worldPos, in.worldNormal, albedo, roughness, metallic, frame);
	return float4(tonemap_and_encode(lit), 1.0f);
}

// MARK: - Colored Mesh Pipeline (Terrain, Water, Cloth, FEM)

struct MeshVSOut {
	float4 clipPos [[position]];
	float3 worldPos;
	float3 worldNormal;
	float4 color;
};

vertex MeshVSOut mesh_vertex(
	uint vid [[vertex_id]],
	device const ColoredVertex *verts [[buffer(0)]],
	constant FrameUniforms &frame [[buffer(1)]]
) {
	const ColoredVertex v = verts[vid];
	MeshVSOut out;
	out.clipPos = frame.viewProj * float4(v.position.xyz, 1.0f);
	out.worldPos = v.position.xyz;
	out.worldNormal = normalize(v.normal.xyz);
	out.color = v.color;
	return out;
}

fragment float4 mesh_fragment(
	MeshVSOut in [[stage_in]],
	bool isFrontFace [[front_facing]],
	constant FrameUniforms &frame [[buffer(1)]]
) {
	if (in.color.a < 0.01f) {
		discard_fragment();
	}
	float3 N = isFrontFace ? normalize(in.worldNormal) : -normalize(in.worldNormal);
	bool isWater = frame.params.y > 0.5f;
	if (isWater) {
		float3 V = normalize(frame.eyePos.xyz - in.worldPos);
		float3 L = normalize(frame.lightDir.xyz);
		float3 H = normalize(L + V);
		float fresnel = 0.04f + 0.96f * pow(1.0f - max(dot(N, V), 0.0f), 4.0f);
		float spec = pow(max(dot(N, H), 0.0f), 96.0f) * 1.4f;
		float3 lit = mix(in.color.rgb * (0.45f + 0.55f * max(dot(N, L), 0.0f)), frame.skyColor.rgb * 1.25f, fresnel);
		lit += frame.lightColor.rgb * spec;
		float alpha = clamp(in.color.a * (0.68f + 0.30f * fresnel), 0.25f, 0.92f);
		return float4(tonemap_and_encode(lit), alpha);
	}

	float3 lit = shade_pbr(in.worldPos, N, in.color.rgb, 0.72f, 0.02f, frame);
	return float4(tonemap_and_encode(lit), in.color.a);
}

// MARK: - Antialiased 3D Line Pipeline (Hair, Cables, Rays, Vectors, Orbits)

struct LineVSOut {
	float4 clipPos [[position]];
	float4 color;
};

vertex LineVSOut line_vertex(
	uint vid [[vertex_id]],
	device const LineVertex *verts [[buffer(0)]],
	constant FrameUniforms &frame [[buffer(1)]]
) {
	const LineVertex v = verts[vid];
	LineVSOut out;
	out.clipPos = frame.viewProj * float4(v.position.xyz, 1.0f);
	out.color = v.color;
	return out;
}

fragment float4 line_fragment(LineVSOut in [[stage_in]]) {
	if (in.color.a < 0.01f) {
		discard_fragment();
	}
	return float4(clamp(in.color.rgb, 0.0f, 1.0f), in.color.a);
}
"""#
}
