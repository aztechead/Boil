/* Boil Physics Engine — Stable C11 ABI Zero-Copy GPU Interop Surface
 * SPDX-License-Identifier: MIT
 */

#ifndef BOIL_C_GPU_H
#define BOIL_C_GPU_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum BoilGpuDomainKind {
	BOIL_GPU_DOMAIN_WATER_3D_VEL = 0,
	BOIL_GPU_DOMAIN_WATER_3D_PRESSURE = 1,
	BOIL_GPU_DOMAIN_AIR_3D_WAKE_VEL = 2,
	BOIL_GPU_DOMAIN_HAIR_POS_SOA = 3
} BoilGpuDomainKind;

typedef enum BoilGpuElementFormat {
	BOIL_GPU_FMT_F32 = 0,
	BOIL_GPU_FMT_F16X4 = 1,
	BOIL_GPU_FMT_F16 = 2
} BoilGpuElementFormat;

typedef struct BoilDomainGpuBufferInfo {
	void *mtl_buffer_retained;
	uint64_t gpu_address;
	uint64_t byte_length;
	uint64_t allocation_id;
	uint32_t active_dim_x;
	uint32_t active_dim_y;
	uint32_t active_dim_z;
	uint32_t alloc_dim_x;
	uint32_t alloc_dim_y;
	uint32_t alloc_dim_z;
	uint32_t element_format;
	uint32_t channel;
	bool gpu_ready;
} BoilDomainGpuBufferInfo;

BOIL_C_API void *boil_world_get_metal_device(const BoilWorld *world);
BOIL_C_API BoilStatus boil_world_set_async_gpu_step(BoilWorld *world, bool enabled);
BOIL_C_API bool boil_world_get_async_gpu_step(const BoilWorld *world);
BOIL_C_API BoilStatus boil_world_wait_gpu_idle(BoilWorld *world);
BOIL_C_API BoilStatus boil_world_get_gpu_sync_event(const BoilWorld *world, void **out_mtl_shared_event_unretained, uint64_t *out_last_value);
BOIL_C_API BoilStatus boil_world_set_gpu_read_fence(BoilWorld *world, void *mtl_shared_event_unretained, uint64_t value);
BOIL_C_API BoilStatus boil_world_get_domain_gpu_buffer(const BoilWorld *world, uint32_t domain_kind, BoilHandle domain_handle, uint32_t channel, BoilDomainGpuBufferInfo *out_info);
BOIL_C_API void boil_gpu_release_native_object(void *cf_obj);

#ifdef __cplusplus
}
#endif

#endif /* BOIL_C_GPU_H */
