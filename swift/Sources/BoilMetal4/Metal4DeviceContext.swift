// Boil Physics Engine — Pure Metal 4+ Device Context, Power Coordinator & Metallib Locator
// SPDX-License-Identifier: MIT

import Boil
import Foundation
import Metal
import QuartzCore

/// Errors produced by the pure Metal 4+ rendering and compute interop harness.
public enum Metal4Error: Error, Sendable, Equatable {
	case noMetalDevice
	case metal4Unsupported
	case queueCreationFailed
	case allocatorCreationFailed
	case commandBufferCreationFailed
	case argumentTableCreationFailed
	case compilerCreationFailed
	case residencySetCreationFailed
	case shaderCompilationFailed(String)
	case pipelineCreationFailed(String)
	case bufferAllocationFailed
	case textureAllocationFailed
	case encoderCreationFailed
	case gpuExecutionFailed(String)
}

/// Locates Boil's precompiled `boil.metallib` across standard bundle, env, and build paths.
public enum BoilMetallibLocator {
	private static let relativeCandidates: [String] = {
		#if os(iOS)
		#if targetEnvironment(simulator)
		return [
			"dist/Boil.xcframework/ios-arm64-simulator/boil.metallib",
			"dist/Boil.xcframework/ios-arm64/boil.metallib",
			"dist/boil.metallib",
			".build/release/boil.metallib",
		]
		#else
		return [
			"dist/Boil.xcframework/ios-arm64/boil.metallib",
			"dist/boil.metallib",
			".build/release/boil.metallib",
		]
		#endif
		#else
		return [
			"dist/boil.metallib",
			".build/release/boil.metallib",
			"dist/Boil.xcframework/macos-arm64/boil.metallib",
		]
		#endif
	}()

	public static func locate(explicitPath: String? = nil) -> String? {
		let fm = FileManager.default
		if let explicitPath, !explicitPath.isEmpty, fm.isReadableFile(atPath: explicitPath) {
			return explicitPath
		}
		if let envPath = ProcessInfo.processInfo.environment["BOIL_METALLIB_PATH"],
			!envPath.isEmpty, fm.isReadableFile(atPath: envPath)
		{
			return envPath
		}
		if let bundled = Bundle.main.url(forResource: "boil", withExtension: "metallib")?.path,
			fm.isReadableFile(atPath: bundled)
		{
			return bundled
		}

		var roots: [URL] = [URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)]
		roots.append(Bundle.main.bundleURL)
		if let arg0 = ProcessInfo.processInfo.arguments.first, !arg0.isEmpty {
			let execURL = URL(fileURLWithPath: arg0).standardizedFileURL
			roots.append(execURL.deletingLastPathComponent())
		}

		for root in roots {
			var cursor = root.standardizedFileURL
			for _ in 0..<7 {
				for rel in relativeCandidates {
					let candidate = cursor.appendingPathComponent(rel).path
					if fm.isReadableFile(atPath: candidate) {
						return candidate
					}
				}
				let parent = cursor.deletingLastPathComponent()
				if parent.path == cursor.path { break }
				cursor = parent
			}
		}
		return nil
	}
}

/// Synchronizes macOS thermal pressure and Low Power Mode state with a `BoilWorld`.
public enum Metal4PowerCoordinator {
	public static func recommendedProfile(
		thermalState: ProcessInfo.ThermalState = ProcessInfo.processInfo.thermalState,
		lowPowerMode: Bool = ProcessInfo.processInfo.isLowPowerModeEnabled,
		preferred: PowerProfile = .balanced
	) -> PowerProfile {
		if preferred == .cpuOnly { return .cpuOnly }
		if lowPowerMode { return .batterySaver }
		switch thermalState {
		case .critical:
			return .cpuOnly
		case .serious:
			return .batterySaver
		case .fair:
			return (preferred == .performance) ? .balanced : preferred
		case .nominal:
			return preferred
		@unknown default:
			return .balanced
		}
	}

	@discardableResult
	public static func apply(
		to world: BoilWorld,
		gpuRenderActive: Bool,
		preferredProfile: PowerProfile = .balanced
	) -> PowerProfile {
		let profile = recommendedProfile(preferred: preferredProfile)
		world.setGpuRenderActive(gpuRenderActive)
		world.setPowerProfile(profile)
		return profile
	}

	public static func allows3DGpuWater(
		for profile: PowerProfile,
		lowPowerMode: Bool = ProcessInfo.processInfo.isLowPowerModeEnabled
	) -> Bool {
		guard !lowPowerMode else { return false }
		switch profile {
		case .performance, .balanced:
			return true
		case .batterySaver, .cpuOnly:
			return false
		}
	}
}

/// Thread-safe box receiving `MTL4CommitFeedback` completions from Metal's feedback queue.
final class Metal4CommitFeedbackBox: @unchecked Sendable {
	private let lock = NSLock()
	private var _errorMessage: String?
	private var _gpuDurationMs: Double = 0

	func record(error: (any Error)?, start: CFTimeInterval, end: CFTimeInterval) {
		lock.lock()
		if let error {
			_errorMessage = error.localizedDescription
		}
		if end >= start && start > 0 {
			_gpuDurationMs = (end - start) * 1000.0
		}
		lock.unlock()
	}

	func snapshot() -> (errorMessage: String?, gpuDurationMs: Double) {
		lock.lock()
		let err = _errorMessage
		let ms = _gpuDurationMs
		lock.unlock()
		return (err, ms)
	}

	func takeError() -> String? {
		lock.lock()
		let err = _errorMessage
		_errorMessage = nil
		lock.unlock()
		return err
	}
}

/// Single-owner pure Metal 4+ device, queue, compiler, allocator ring, and residency manager.
///
/// Intentionally non-`Sendable` to match Metal 4's explicit ownership model and `BoilWorld`.
public final class Metal4DeviceContext {
	public static let maxFramesInFlight = 3
	public static let maxTotalResidencySets = 32

	public let device: any MTLDevice
	public let queue: any MTL4CommandQueue
	public let compiler: any MTL4Compiler
	public let allocators: [any MTL4CommandAllocator]
	public let commandBuffer: any MTL4CommandBuffer
	public let residencySet: any MTLResidencySet
	public let frameEvent: any MTLSharedEvent
	public internal(set) var frameIndex: UInt64 = 0

	private struct RetiredBuffer {
		let buffer: any MTLBuffer
		let afterEventValue: UInt64
	}

	private struct RetiredTexture {
		let texture: any MTLTexture
		let afterEventValue: UInt64
	}

	private var sharedBuffers: [ObjectIdentifier: any MTLBuffer] = [:]
	private var trackedTextures: [ObjectIdentifier: any MTLTexture] = [:]
	private var retiredBuffers: [RetiredBuffer] = []
	private var retiredTextures: [RetiredTexture] = []
	private var attachedLayerSets: [ObjectIdentifier: any MTLResidencySet] = [:]
	private var slotSignalValues: [UInt64] = Array(repeating: 0, count: maxFramesInFlight)
	private var residencyDirty = false

	public convenience init(label: String = "BoilMetal4") throws(Metal4Error) {
		guard let device = MTLCreateSystemDefaultDevice() else {
			throw .noMetalDevice
		}
		try self.init(device: device, label: label)
	}

	public init(device: any MTLDevice, label: String = "BoilMetal4") throws(Metal4Error) {
		guard device.supportsFamily(.metal4) else {
			throw .metal4Unsupported
		}
		self.device = device

		let queueDesc = MTL4CommandQueueDescriptor()
		queueDesc.label = "\(label).Queue"
		let queue: any MTL4CommandQueue
		do {
			queue = try device.makeMTL4CommandQueue(descriptor: queueDesc)
		} catch {
			throw .queueCreationFailed
		}
		self.queue = queue

		let compilerDesc = MTL4CompilerDescriptor()
		compilerDesc.label = "\(label).Compiler"
		let compiler: any MTL4Compiler
		do {
			compiler = try device.makeCompiler(descriptor: compilerDesc)
		} catch {
			throw .compilerCreationFailed
		}
		self.compiler = compiler

		var allocators: [any MTL4CommandAllocator] = []
		allocators.reserveCapacity(Self.maxFramesInFlight)
		for slot in 0..<Self.maxFramesInFlight {
			let allocDesc = MTL4CommandAllocatorDescriptor()
			allocDesc.label = "\(label).Allocator.\(slot)"
			do {
				allocators.append(try device.makeCommandAllocator(descriptor: allocDesc))
			} catch {
				throw .allocatorCreationFailed
			}
		}
		self.allocators = allocators

		guard let cb = device.makeCommandBuffer() else {
			throw .commandBufferCreationFailed
		}
		cb.label = "\(label).CommandBuffer"
		self.commandBuffer = cb

		let resDesc = MTLResidencySetDescriptor()
		resDesc.label = "\(label).ResidencySet"
		resDesc.initialCapacity = 64
		let residencySet: any MTLResidencySet
		do {
			residencySet = try device.makeResidencySet(descriptor: resDesc)
		} catch {
			throw .residencySetCreationFailed
		}
		self.residencySet = residencySet

		guard let event = device.makeSharedEvent() else {
			throw .gpuExecutionFailed("Failed to create MTLSharedEvent")
		}
		event.label = "\(label).FrameEvent"
		self.frameEvent = event

		self.queue.addResidencySet(self.residencySet)
		self.residencySet.commit()
	}

	deinit {
		waitIdleBestEffort()
		var removedAny = false
		for item in retiredBuffers {
			residencySet.removeAllocation(item.buffer)
			removedAny = true
		}
		retiredBuffers.removeAll()
		for item in retiredTextures {
			residencySet.removeAllocation(item.texture)
			removedAny = true
		}
		retiredTextures.removeAll()
		if removedAny {
			residencyDirty = true
			commitResidencyIfNeeded()
		}
		for (_, layerSet) in attachedLayerSets {
			queue.removeResidencySet(layerSet)
		}
		queue.removeResidencySet(residencySet)
	}

	/// Allocates a unified-memory shared buffer, adds it to `residencySet`, and commits residency.
	public func makeSharedBuffer(length: Int, label: String) throws(Metal4Error) -> any MTLBuffer {
		let alignedLength = max(length, 256)
		guard let buffer = device.makeBuffer(length: alignedLength, options: [.storageModeShared]) else {
			throw .bufferAllocationFailed
		}
		buffer.label = label
		sharedBuffers[ObjectIdentifier(buffer)] = buffer
		residencySet.addAllocation(buffer)
		residencyDirty = true
		return buffer
	}

	/// Removes a previously allocated shared buffer from `residencySet`.
	public func releaseBuffer(_ buffer: any MTLBuffer) {
		let key = ObjectIdentifier(buffer)
		guard sharedBuffers.removeValue(forKey: key) != nil else { return }
		residencySet.removeAllocation(buffer)
		residencyDirty = true
	}

	/// Defers releasing a shared buffer until `frameEvent.signaledValue >= value`.
	public func retireBuffer(_ buffer: any MTLBuffer, afterEventValue value: UInt64) {
		let key = ObjectIdentifier(buffer)
		guard sharedBuffers.removeValue(forKey: key) != nil else { return }
		retiredBuffers.append(RetiredBuffer(buffer: buffer, afterEventValue: value))
	}

	/// Allocates a texture, adds it to `residencySet`, and commits residency.
	public func makeTexture(descriptor: MTLTextureDescriptor, label: String) throws(Metal4Error) -> any MTLTexture {
		guard let texture = device.makeTexture(descriptor: descriptor) else {
			throw .textureAllocationFailed
		}
		texture.label = label
		trackedTextures[ObjectIdentifier(texture)] = texture
		residencySet.addAllocation(texture)
		residencyDirty = true
		return texture
	}

	/// Removes a previously allocated texture from `residencySet`.
	public func releaseTexture(_ texture: any MTLTexture) {
		let key = ObjectIdentifier(texture)
		guard trackedTextures.removeValue(forKey: key) != nil else { return }
		residencySet.removeAllocation(texture)
		residencyDirty = true
	}

	/// Defers releasing a texture until `frameEvent.signaledValue >= value`.
	public func retireTexture(_ texture: any MTLTexture, afterEventValue value: UInt64) {
		let key = ObjectIdentifier(texture)
		guard trackedTextures.removeValue(forKey: key) != nil else { return }
		retiredTextures.append(RetiredTexture(texture: texture, afterEventValue: value))
	}

	/// Reclaims retired buffers and textures whose fence event values have completed on the GPU.
	public func reclaimRetiredResources() {
		let signaled = frameEvent.signaledValue
		var removedAny = false
		if !retiredBuffers.isEmpty {
			var keep: [RetiredBuffer] = []
			keep.reserveCapacity(retiredBuffers.count)
			for item in retiredBuffers {
				if item.afterEventValue <= signaled {
					residencySet.removeAllocation(item.buffer)
					removedAny = true
				} else {
					keep.append(item)
				}
			}
			retiredBuffers = keep
		}
		if !retiredTextures.isEmpty {
			var keep: [RetiredTexture] = []
			keep.reserveCapacity(retiredTextures.count)
			for item in retiredTextures {
				if item.afterEventValue <= signaled {
					residencySet.removeAllocation(item.texture)
					removedAny = true
				} else {
					keep.append(item)
				}
			}
			retiredTextures = keep
		}
		if removedAny {
			residencyDirty = true
		}
	}

	/// Marks `residencySet` dirty so pending additions/removals batch into the next `commitResidencyIfNeeded()`.
	public func markResidencyDirty() {
		residencyDirty = true
	}

	/// Commits pending residency additions or removals to the Metal 4 residency set.
	public func commitResidencyIfNeeded() {
		guard residencyDirty else { return }
		residencySet.commit()
		residencyDirty = false
	}

	/// Creates an `MTL4ArgumentTable` sized for the given bind counts.
	public func makeArgumentTable(
		maxBuffers: Int = 8,
		maxTextures: Int = 2,
		maxSamplers: Int = 1,
		label: String = "BoilMetal4.ArgTable"
	) throws(Metal4Error) -> any MTL4ArgumentTable {
		let desc = MTL4ArgumentTableDescriptor()
		desc.maxBufferBindCount = maxBuffers
		desc.maxTextureBindCount = maxTextures
		desc.maxSamplerStateBindCount = maxSamplers
		desc.label = label
		do {
			return try device.makeArgumentTable(descriptor: desc)
		} catch {
			throw .argumentTableCreationFailed
		}
	}

	/// Attaches a `CAMetalLayer`'s residency set to the Metal 4 command queue (respecting the 32-set cap).
	public func attachLayerResidencySet(_ layer: CAMetalLayer) throws(Metal4Error) {
		let layerSet = layer.residencySet
		let key = ObjectIdentifier(layerSet)
		if attachedLayerSets[key] != nil { return }
		guard 1 + attachedLayerSets.count < Self.maxTotalResidencySets else {
			throw .residencySetCreationFailed
		}
		attachedLayerSets[key] = layerSet
		queue.addResidencySet(layerSet)
	}

	/// Detaches a previously attached `CAMetalLayer`'s residency set.
	public func detachLayerResidencySet(_ layer: CAMetalLayer) {
		let layerSet = layer.residencySet
		let key = ObjectIdentifier(layerSet)
		guard attachedLayerSets.removeValue(forKey: key) != nil else { return }
		queue.removeResidencySet(layerSet)
	}

	/// Waits until the GPU has finished reusing the given triple-buffered allocator slot.
	public func waitForSlot(_ slotIndex: Int, timeoutMS: UInt64 = 5_000) throws(Metal4Error) {
		let slot = slotIndex % Self.maxFramesInFlight
		let required = slotSignalValues[slot]
		if required > 0 && frameEvent.signaledValue < required {
			let signaled = frameEvent.wait(untilSignaledValue: required, timeoutMS: timeoutMS)
			if !signaled {
				throw .gpuExecutionFailed("Timed out waiting for GPU slot \(slot) to reach event value \(required)")
			}
		}
	}

	/// Advances `frameIndex`, records the fence value for `slot`, and signals `frameEvent` on `queue`.
	@discardableResult
	public func recordSlotSignal(slot slotIndex: Int) -> UInt64 {
		let slot = slotIndex % Self.maxFramesInFlight
		frameIndex &+= 1
		let value = frameIndex
		slotSignalValues[slot] = value
		queue.signalEvent(frameEvent, value: value)
		return value
	}

	/// Blocks until all submitted frames on `frameEvent` have completed on the GPU.
	public func waitIdle(timeoutMS: UInt64 = 5_000) throws(Metal4Error) {
		if frameIndex > 0 && frameEvent.signaledValue < frameIndex {
			let signaled = frameEvent.wait(untilSignaledValue: frameIndex, timeoutMS: timeoutMS)
			if !signaled {
				throw .gpuExecutionFailed("Timed out waiting for GPU idle at event value \(frameIndex)")
			}
		}
	}

	private func waitIdleBestEffort(timeoutMS: UInt64 = 5_000) {
		if frameIndex > 0 && frameEvent.signaledValue < frameIndex {
			_ = frameEvent.wait(untilSignaledValue: frameIndex, timeoutMS: timeoutMS)
		}
	}
}
