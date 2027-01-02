// Boil Physics Engine — Skill Example: SwiftUI macOS 26 / iOS 26 Pure Metal 4+ Viewport
// SPDX-License-Identifier: MIT

import Boil
import BoilMetal4
import Observation
import QuartzCore
import SwiftUI

#if os(macOS)
import AppKit
#elseif os(iOS)
import UIKit
#endif

/// Main-actor owner pairing a non-`Sendable` `BoilWorld` with the canonical 10/10 Metal 4+ loop:
/// same-device `Metal4DeviceContext(world:)`, `FixedTimestepClock`, and floating-origin `PoseInterpolator`.
@available(macOS 26.0, iOS 26.0, *)
@MainActor
@Observable
public final class BoilViewportController {
	public let context: Metal4DeviceContext
	public let renderer: Metal4SceneRenderer
	public private(set) var world: BoilWorld
	public var camera = FloatingOriginCamera(origin: WorldPos.meters(0.0, 1.0, 0.0), distance: 12.0)

	private var clock = FixedTimestepClock(fixedDt: 1.0 / 60.0)
	private let poseInterpolator = PoseInterpolator()

	public init(world: BoilWorld) throws {
		// Share the world's exact MTLDevice so MTLSharedEvent handoff works whenever 3D GPU interop is active.
		self.context = try Metal4DeviceContext(world: world, label: "BoilViewport")
		self.renderer = try Metal4SceneRenderer(context: context)
		self.world = world
		try? self.poseInterpolator.captureInitial(world: world, cameraOrigin: camera.origin)
	}

	/// Replace the active world, flush handle-keyed GPU caches, reset the clock, and capture initial poses.
	public func replaceWorld(_ next: BoilWorld) {
		renderer.clearCaches()
		world = next
		clock.reset()
		try? poseInterpolator.captureInitial(world: next, cameraOrigin: camera.origin)
	}

	/// Restore a deterministic checkpoint and snap interpolation so bodies do not smear across time.
	public func restoreCheckpoint(_ data: Data) throws {
		try world.importCheckpoint(data)
		clock.reset()
		try poseInterpolator.captureInitial(world: world, cameraOrigin: camera.origin)
	}

	/// Advance one manual physics step without interpolating across the paused jump.
	public func stepOnce() throws {
		clock.reset()
		try world.step(dt: clock.fixedDt, substeps: 1)
		try poseInterpolator.captureAfterStep(world: world, cameraOrigin: camera.origin)
		poseInterpolator.snap()
	}

	/// Accumulates clamped monotonic time, steps physics deterministically, and presents an interpolated Metal 4 frame.
	public func tick(layer: CAMetalLayer, nowSeconds: Double = CACurrentMediaTime()) {
		let stepTick = clock.advance(nowSeconds: nowSeconds)
		if stepTick.stepsToRun > 0 {
			for i in 0..<stepTick.stepsToRun {
				try? world.step(dt: clock.fixedDt, substeps: 1)
				if i >= stepTick.stepsToRun - 2 {
					try? poseInterpolator.captureAfterStep(world: world, cameraOrigin: camera.origin)
				}
			}
		}

		guard layer.drawableSize.width >= 1.0, layer.drawableSize.height >= 1.0 else { return }
		var frame = Metal4FrameDescriptor(camera: camera)
		frame.interpolationAlpha = stepTick.interpolationAlpha
		_ = try? renderer.renderToLayer(
			layer,
			world: world,
			frame: frame,
			poseInterpolator: poseInterpolator
		)
	}
}

@MainActor
private final class ViewportDisplayLinkProxy: NSObject {
	private let onTick: @MainActor () -> Void
	init(onTick: @escaping @MainActor () -> Void) { self.onTick = onTick }
	@objc func step(_ sender: CADisplayLink) { onTick() }
}

#if os(macOS)
/// Pure Metal 4+ `CAMetalLayer` SwiftUI viewport paced by `CADisplayLink` on macOS 26+.
@available(macOS 26.0, iOS 26.0, *)
public struct BoilMetal4Viewport: NSViewRepresentable {
	public let controller: BoilViewportController
	public init(controller: BoilViewportController) { self.controller = controller }
	public func makeNSView(context: Context) -> BoilMacMetal4View { BoilMacMetal4View(controller: controller) }
	public func updateNSView(_ view: BoilMacMetal4View, context: Context) { view.syncDrawableSize() }
	public static func dismantleNSView(_ view: BoilMacMetal4View, coordinator: ()) { view.stop() }
}

@available(macOS 26.0, iOS 26.0, *)
@MainActor
public final class BoilMacMetal4View: NSView {
	private weak var controller: BoilViewportController?
	private var displayLink: CADisplayLink?
	private var metalLayer: CAMetalLayer? { layer as? CAMetalLayer }

	public init(controller: BoilViewportController) {
		self.controller = controller
		super.init(frame: .zero)
		wantsLayer = true
		if let ml = metalLayer {
			ml.device = controller.context.device
			ml.pixelFormat = .bgra8Unorm
			ml.framebufferOnly = true
			ml.isOpaque = true
			ml.maximumDrawableCount = 3
		}
	}

	@available(*, unavailable) required init?(coder: NSCoder) { fatalError() }
	public override func makeBackingLayer() -> CALayer { CAMetalLayer() }
	public override func viewDidMoveToWindow() { super.viewDidMoveToWindow(); window == nil ? stop() : start() }
	public override func layout() { super.layout(); syncDrawableSize() }

	public func syncDrawableSize() {
		guard let ml = metalLayer else { return }
		let scale = window?.backingScaleFactor ?? 2.0
		ml.contentsScale = scale
		ml.drawableSize = CGSize(width: max(Int((bounds.width * scale).rounded()), 1), height: max(Int((bounds.height * scale).rounded()), 1))
	}

	private func start() {
		guard displayLink == nil else { return }
		if let ml = metalLayer { try? controller?.context.attachLayerResidencySet(ml) }
		let proxy = ViewportDisplayLinkProxy { [weak self] in
			guard let self, let ml = self.metalLayer else { return }
			self.syncDrawableSize()
			self.controller?.tick(layer: ml, nowSeconds: CACurrentMediaTime())
		}
		let link = displayLink(target: proxy, selector: #selector(ViewportDisplayLinkProxy.step(_:)))
		link.preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: 120, preferred: 120)
		link.add(to: .main, forMode: .common)
		displayLink = link
	}

	public func stop() {
		displayLink?.invalidate()
		displayLink = nil
		if let ml = metalLayer { controller?.context.detachLayerResidencySet(ml) }
	}
}
#elseif os(iOS)
/// Pure Metal 4+ `CAMetalLayer` SwiftUI viewport paced by `CADisplayLink` on iOS 26+.
@available(macOS 26.0, iOS 26.0, *)
public struct BoilMetal4Viewport: UIViewRepresentable {
	public let controller: BoilViewportController
	public init(controller: BoilViewportController) { self.controller = controller }
	public func makeUIView(context: Context) -> BoilIOSMetal4View { BoilIOSMetal4View(controller: controller) }
	public func updateUIView(_ view: BoilIOSMetal4View, context: Context) { view.syncDrawableSize() }
	public static func dismantleUIView(_ view: BoilIOSMetal4View, coordinator: ()) { view.stop() }
}

@available(macOS 26.0, iOS 26.0, *)
@MainActor
public final class BoilIOSMetal4View: UIView {
	public override class var layerClass: AnyClass { CAMetalLayer.self }
	private weak var controller: BoilViewportController?
	private var displayLink: CADisplayLink?
	private var metalLayer: CAMetalLayer { layer as! CAMetalLayer }

	public init(controller: BoilViewportController) {
		self.controller = controller
		super.init(frame: .zero)
		metalLayer.device = controller.context.device
		metalLayer.pixelFormat = .bgra8Unorm
		metalLayer.framebufferOnly = true
		metalLayer.isOpaque = true
		metalLayer.maximumDrawableCount = 3
	}

	@available(*, unavailable) required init?(coder: NSCoder) { fatalError() }
	public override func didMoveToWindow() { super.didMoveToWindow(); window == nil ? stop() : start() }
	public override func layoutSubviews() { super.layoutSubviews(); syncDrawableSize() }

	public func syncDrawableSize() {
		let scale = max(window?.windowScene?.screen.scale ?? traitCollection.displayScale, 1.0)
		metalLayer.contentsScale = scale
		metalLayer.drawableSize = CGSize(width: max(Int((bounds.width * scale).rounded()), 1), height: max(Int((bounds.height * scale).rounded()), 1))
	}

	private func start() {
		guard displayLink == nil else { return }
		try? controller?.context.attachLayerResidencySet(metalLayer)
		let proxy = ViewportDisplayLinkProxy { [weak self] in
			guard let self else { return }
			self.syncDrawableSize()
			self.controller?.tick(layer: self.metalLayer, nowSeconds: CACurrentMediaTime())
		}
		let link = CADisplayLink(target: proxy, selector: #selector(ViewportDisplayLinkProxy.step(_:)))
		link.preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: 120, preferred: 120)
		link.add(to: .main, forMode: .common)
		displayLink = link
	}

	public func stop() {
		displayLink?.invalidate()
		displayLink = nil
		controller?.context.detachLayerResidencySet(metalLayer)
	}
}
#endif
