// Boil Physics Engine — Pure Metal 4+ Bidirectional GPU-to-GPU Interop
// SPDX-License-Identifier: MIT

import Boil
import Foundation
import Metal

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
public final class Metal4ExternalBufferCache {
	private struct CachedEntry {
		let allocationID: UInt64
		let buffer: any MTLBuffer
	}

	private struct RetiredEntry {
		let buffer: any MTLBuffer
		let afterEventValue: UInt64
	}

	private var entries: [UInt64: CachedEntry] = [:]
	private var retired: [RetiredEntry] = []

	public init() {}

	/// Number of active logical buffer keys currently registered.
	public var count: Int { entries.count }

	/// Number of replaced or cleared external buffers awaiting GPU completion before residency removal.
	public var retiredCount: Int { retired.count }

	/// Registers or returns the resident external `MTLBuffer` associated with `key`.
	///
	/// When `gpuBuffer.allocationID` changes for `key`, the new buffer is added to `context.residencySet`
	/// and committed immediately, while the previous buffer is retired until `context.frameEvent` reaches
	/// the current `context.frameIndex`.
	@discardableResult
	public func register(
		_ gpuBuffer: Metal4DomainGpuBuffer,
		forKey key: UInt64,
		context: Metal4DeviceContext
	) -> any MTLBuffer {
		reclaim(context: context)
		if let existing = entries[key], existing.allocationID == gpuBuffer.allocationID {
			return existing.buffer
		}
		if let old = entries.removeValue(forKey: key) {
			retired.append(RetiredEntry(buffer: old.buffer, afterEventValue: context.frameIndex))
		}
		let newID = ObjectIdentifier(gpuBuffer.buffer)
		let alreadyResident = entries.values.contains { ObjectIdentifier($0.buffer) == newID }
			|| retired.contains { ObjectIdentifier($0.buffer) == newID }
		entries[key] = CachedEntry(allocationID: gpuBuffer.allocationID, buffer: gpuBuffer.buffer)
		if !alreadyResident {
			context.residencySet.addAllocation(gpuBuffer.buffer)
			context.markResidencyDirty()
		}
		return gpuBuffer.buffer
	}

	/// Removes retired external buffers whose fence values have completed on `context.frameEvent`.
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
		for entry in entries.values {
			stillReferenced.insert(ObjectIdentifier(entry.buffer))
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
		for entry in entries.values {
			retired.append(RetiredEntry(buffer: entry.buffer, afterEventValue: retireAfter))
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
