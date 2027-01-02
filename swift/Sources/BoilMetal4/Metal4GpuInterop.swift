// Boil Physics Engine — Pure Metal 4+ Bidirectional GPU-to-GPU Interop
// SPDX-License-Identifier: MIT

import Boil
import Foundation
import Metal

@available(macOS 26.0, iOS 26.0, *)
public extension Metal4DeviceContext {
	/// Creates a Metal 4 device context sharing `world`'s exact `MTLDevice` when Metal is active.
	convenience init(world: BoilWorld, label: String = "BoilMetal4") throws(Metal4Error) {
		if let raw = world.metalDeviceRawPointer(),
			let mtlDevice = Unmanaged<AnyObject>.fromOpaque(raw).takeUnretainedValue() as? any MTLDevice
		{
			try self.init(device: mtlDevice, label: label)
		} else {
			try self.init(label: label)
		}
	}

	/// Returns `true` when `world` executes on the exact same `MTLDevice` instance as this context.
	func matchesWorldDevice(_ world: BoilWorld) -> Bool {
		guard let raw = world.metalDeviceRawPointer() else { return false }
		guard let worldDevice = Unmanaged<AnyObject>.fromOpaque(raw).takeUnretainedValue() as? any MTLDevice else {
			return false
		}
		return ObjectIdentifier(worldDevice) == ObjectIdentifier(device)
			&& worldDevice.registryID == device.registryID
	}
}

/// Swift ARC-owned zero-copy Metal 4 buffer exported directly from a Boil physics domain.
public struct Metal4DomainGpuBuffer {
	public let buffer: any MTLBuffer
	public let gpuAddress: UInt64
	public let byteLength: UInt64
	public let allocationID: UInt64
	public let activeDimX: UInt32
	public let activeDimY: UInt32
	public let activeDimZ: UInt32
	public let allocDimX: UInt32
	public let allocDimY: UInt32
	public let allocDimZ: UInt32
	public let elementFormat: GpuElementFormat
	public let channel: UInt32
	public let gpuReady: Bool

	public init(
		buffer: any MTLBuffer,
		gpuAddress: UInt64,
		byteLength: UInt64,
		allocationID: UInt64,
		activeDimX: UInt32,
		activeDimY: UInt32,
		activeDimZ: UInt32,
		allocDimX: UInt32,
		allocDimY: UInt32,
		allocDimZ: UInt32,
		elementFormat: GpuElementFormat,
		channel: UInt32,
		gpuReady: Bool
	) {
		self.buffer = buffer
		self.gpuAddress = gpuAddress
		self.byteLength = byteLength
		self.allocationID = allocationID
		self.activeDimX = activeDimX
		self.activeDimY = activeDimY
		self.activeDimZ = activeDimZ
		self.allocDimX = allocDimX
		self.allocDimY = allocDimY
		self.allocDimZ = allocDimZ
		self.elementFormat = elementFormat
		self.channel = channel
		self.gpuReady = gpuReady
	}

	/// Acquires a `+1` retained native `MTLBuffer` from `world` and transfers ownership into Swift ARC.
	public static func acquire(
		from world: BoilWorld,
		kind: GpuDomainKind,
		handle: Handle = .invalid,
		channel: UInt32 = 0
	) throws(Metal4Error) -> Metal4DomainGpuBuffer {
		let lease: RawDomainGpuBufferLease
		do {
			lease = try world.acquireDomainGpuBuffer(kind: kind, handle: handle, channel: channel)
		} catch {
			throw .bufferAllocationFailed
		}
		guard let raw = lease.takeRetainedBufferRaw() else {
			throw .bufferAllocationFailed
		}
		let obj = Unmanaged<AnyObject>.fromOpaque(raw).takeRetainedValue()
		guard let mtlBuffer = obj as? any MTLBuffer else {
			throw .bufferAllocationFailed
		}
		return Metal4DomainGpuBuffer(
			buffer: mtlBuffer,
			gpuAddress: lease.gpuAddress,
			byteLength: lease.byteLength,
			allocationID: lease.allocationID,
			activeDimX: lease.activeDimX,
			activeDimY: lease.activeDimY,
			activeDimZ: lease.activeDimZ,
			allocDimX: lease.allocDimX,
			allocDimY: lease.allocDimY,
			allocDimZ: lease.allocDimZ,
			elementFormat: lease.elementFormat,
			channel: lease.channel,
			gpuReady: lease.gpuReady
		)
	}
}

/// Tracks imported external Boil `MTLBuffer`s by `allocationID` per logical key with safe deferred residency retirement.
///
/// External buffers are not allocated through `Metal4DeviceContext.makeSharedBuffer`, so this cache
/// owns their `residencySet` membership directly until `context.frameEvent` passes each retired fence value.
@available(macOS 26.0, iOS 26.0, *)
public final class Metal4ExternalBufferCache {
	/// Collision-free logical key identifying an imported external Boil domain buffer.
	public struct CacheKey: Hashable, Sendable {
		public var domainKind: UInt32
		public var handleIndex: UInt32
		public var handleGeneration: UInt32
		public var channel: UInt32

		public init(domainKind: UInt32, handleIndex: UInt32, handleGeneration: UInt32, channel: UInt32 = 0) {
			self.domainKind = domainKind
			self.handleIndex = handleIndex
			self.handleGeneration = handleGeneration
			self.channel = channel
		}
	}

	/// Maximum resident external buffers kept per logical key (covers double-buffered ping-pong without churn).
	public static let maxEntriesPerKey = 2

	private struct CachedEntry {
		let allocationID: UInt64
		let buffer: any MTLBuffer
	}

	private struct RetiredEntry {
		let buffer: any MTLBuffer
		let afterEventValue: UInt64
	}

	private var entries: [CacheKey: [CachedEntry]] = [:]
	private var retired: [RetiredEntry] = []

	public init() {}

	/// Number of active logical buffer keys currently registered.
	public var count: Int { entries.count }

	/// Total number of resident cached buffer entries across all logical keys.
	public var residentEntryCount: Int {
		entries.values.reduce(0) { $0 + $1.count }
	}

	/// Number of replaced or cleared external buffers awaiting GPU completion before residency removal.
	public var retiredCount: Int { retired.count }

	/// Registers or returns a resident external `MTLBuffer` associated with `key`.
	///
	/// Retains up to `maxEntriesPerKey` (2) resident buffers per logical key so double-buffered ping-pong
	/// domains hit the cache with zero residency-set mutations. On a miss, the new buffer is added to
	/// `context.residencySet` and `context.markResidencyDirty()` is called (batched into the next
	/// `context.commitResidencyIfNeeded()` before `queue.commit(...)`); if the key already holds
	/// `maxEntriesPerKey` entries, the least recently used buffer is retired until `context.frameEvent`
	/// reaches `context.frameIndex`.
	@discardableResult
	public func register(
		_ gpuBuffer: Metal4DomainGpuBuffer,
		forKey key: CacheKey,
		context: Metal4DeviceContext
	) -> any MTLBuffer {
		reclaim(context: context)
		if var bucket = entries[key],
			let hitIndex = bucket.firstIndex(where: { $0.allocationID == gpuBuffer.allocationID })
		{
			let hit = bucket[hitIndex]
			if hitIndex != bucket.count - 1 {
				bucket.remove(at: hitIndex)
				bucket.append(hit)
				entries[key] = bucket
			}
			return hit.buffer
		}
		var bucket = entries[key] ?? []
		if bucket.count >= Self.maxEntriesPerKey {
			let oldest = bucket.removeFirst()
			entries[key] = bucket
			retired.append(RetiredEntry(buffer: oldest.buffer, afterEventValue: context.frameIndex))
		}
		let newID = ObjectIdentifier(gpuBuffer.buffer)
		let alreadyResident = entries.values.contains { list in
			list.contains { ObjectIdentifier($0.buffer) == newID }
		} || retired.contains { ObjectIdentifier($0.buffer) == newID }
		bucket.append(CachedEntry(allocationID: gpuBuffer.allocationID, buffer: gpuBuffer.buffer))
		entries[key] = bucket
		if !alreadyResident {
			context.residencySet.addAllocation(gpuBuffer.buffer)
			context.markResidencyDirty()
		}
		return gpuBuffer.buffer
	}

	/// Convenience overload accepting a packed 64-bit key (low 32 bits = index, high 32 bits = generation).
	@discardableResult
	public func register(
		_ gpuBuffer: Metal4DomainGpuBuffer,
		forKey key: UInt64,
		context: Metal4DeviceContext
	) -> any MTLBuffer {
		register(
			gpuBuffer,
			forKey: CacheKey(
				domainKind: 0,
				handleIndex: UInt32(truncatingIfNeeded: key),
				handleGeneration: UInt32(truncatingIfNeeded: key >> 32),
				channel: 0
			),
			context: context
		)
	}

	/// Removes retired external buffers whose fence values have completed on `context.frameEvent`,
	/// calling `context.markResidencyDirty()` (batched into the next `context.commitResidencyIfNeeded()`
	/// before `queue.commit(...)`) when any allocation is removed.
	public func reclaim(context: Metal4DeviceContext) {
		guard !retired.isEmpty else { return }
		let signaled = context.frameEvent.signaledValue
		var keep: [RetiredEntry] = []
		keep.reserveCapacity(retired.count)
		var candidates: [any MTLBuffer] = []
		for item in retired {
			if item.afterEventValue <= signaled {
				candidates.append(item.buffer)
			} else {
				keep.append(item)
			}
		}
		guard !candidates.isEmpty else { return }
		retired = keep

		var stillReferenced = Set<ObjectIdentifier>()
		for bucket in entries.values {
			for entry in bucket {
				stillReferenced.insert(ObjectIdentifier(entry.buffer))
			}
		}
		for item in retired {
			stillReferenced.insert(ObjectIdentifier(item.buffer))
		}

		var removedIDs = Set<ObjectIdentifier>()
		var removedAny = false
		for buffer in candidates {
			let oid = ObjectIdentifier(buffer)
			if !stillReferenced.contains(oid) && removedIDs.insert(oid).inserted {
				context.residencySet.removeAllocation(buffer)
				removedAny = true
			}
		}
		if removedAny {
			context.markResidencyDirty()
		}
	}

	/// Safely retires all cached external buffers until `context.frameEvent` passes `context.frameIndex`.
	public func clear(context: Metal4DeviceContext) {
		let retireAfter = context.frameIndex
		for bucket in entries.values {
			for entry in bucket {
				retired.append(RetiredEntry(buffer: entry.buffer, afterEventValue: retireAfter))
			}
		}
		entries.removeAll()
		reclaim(context: context)
	}
}

/// Bridges Boil's producer `MTLSharedEvent` timeline and the renderer's reverse read fence.
public enum Metal4GpuSyncBridge {
	/// Returns Boil's unretained `MTLSharedEvent` and last signaled timeline value when `signaledValue > 0`.
	public static func boilSyncEvent(for world: BoilWorld) -> (event: any MTLSharedEvent, value: UInt64)? {
		guard let snapshot = try? world.gpuSyncEvent(),
			snapshot.signaledValue > 0,
			let raw = snapshot.sharedEventRaw
		else {
			return nil
		}
		guard let event = Unmanaged<AnyObject>.fromOpaque(raw).takeUnretainedValue() as? any MTLSharedEvent else {
			return nil
		}
		return (event, snapshot.signaledValue)
	}

	/// Registers the renderer's `MTLSharedEvent` read fence so Boil waits before overwriting exported GPU buffers.
	public static func recordRenderReadFence(on world: BoilWorld, event: any MTLSharedEvent, value: UInt64) {
		guard value > 0 else { return }
		let raw = Unmanaged.passUnretained(event).toOpaque()
		try? world.setGpuReadFence(sharedEventRaw: raw, value: value)
	}
}
