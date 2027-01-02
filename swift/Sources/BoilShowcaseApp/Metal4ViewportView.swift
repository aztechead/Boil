// Boil Physics Engine — Cross-Platform Pure Metal 4+ CAMetalLayer Viewport
// SPDX-License-Identifier: MIT

import BoilMetal4
import QuartzCore
import SwiftUI

#if os(macOS)
import AppKit
#elseif os(iOS)
import UIKit
#endif

/// Weak-forwarding target preventing `CADisplayLink` from retaining the host view.
@MainActor
private final class DisplayLinkProxy: NSObject {
	private let onTick: @MainActor () -> Void

	init(onTick: @escaping @MainActor () -> Void) {
		self.onTick = onTick
		super.init()
	}

	@objc func handleDisplayLink(_ sender: CADisplayLink) {
		onTick()
	}
}

#if os(macOS)
/// Pure `CAMetalLayer` SwiftUI viewport driven by `CADisplayLink` on macOS 26+.
@available(macOS 26.0, iOS 26.0, *)
public struct Metal4ViewportView: NSViewRepresentable {
	public let viewModel: ShowcaseViewModel

	public init(viewModel: ShowcaseViewModel) {
		self.viewModel = viewModel
	}

	public func makeNSView(context: Context) -> Metal4MacHostView {
		let view = Metal4MacHostView(frame: .zero)
		view.attach(viewModel: viewModel)
		return view
	}

	public func updateNSView(_ nsView: Metal4MacHostView, context: Context) {
		nsView.attach(viewModel: viewModel)
		nsView.updateDrawableSizeIfNeeded()
	}

	public static func dismantleNSView(_ nsView: Metal4MacHostView, coordinator: ()) {
		nsView.stopDisplayLinkAndDetach()
	}
}

/// AppKit host view backed directly by a triple-buffered Metal 4 `CAMetalLayer`.
@available(macOS 26.0, iOS 26.0, *)
@MainActor
public final class Metal4MacHostView: NSView {
	private weak var viewModel: ShowcaseViewModel?
	private var displayLink: CADisplayLink?
	private var lastDragPoint: NSPoint?

	public override init(frame frameRect: NSRect) {
		super.init(frame: frameRect)
		wantsLayer = true
		layerContentsRedrawPolicy = .duringViewResize
	}

	@available(*, unavailable)
	required init?(coder: NSCoder) {
		fatalError("init(coder:) has not been implemented")
	}

	public override var acceptsFirstResponder: Bool { true }

	public override func makeBackingLayer() -> CALayer {
		let metalLayer = CAMetalLayer()
		metalLayer.pixelFormat = .bgra8Unorm
		metalLayer.framebufferOnly = true
		metalLayer.maximumDrawableCount = 3
		metalLayer.isOpaque = true
		return metalLayer
	}

	private var metalLayer: CAMetalLayer? {
		layer as? CAMetalLayer
	}

	public func attach(viewModel: ShowcaseViewModel) {
		let changed = (self.viewModel !== viewModel)
		self.viewModel = viewModel
		if let metalLayer {
			metalLayer.device = viewModel.metalContext.device
			metalLayer.pixelFormat = .bgra8Unorm
			metalLayer.framebufferOnly = true
			metalLayer.maximumDrawableCount = 3
		}
		if changed || window != nil {
			updateDrawableSizeIfNeeded()
			ensureDisplayLinkIfVisible()
		}
	}

	public override func viewDidMoveToWindow() {
		super.viewDidMoveToWindow()
		if window == nil {
			stopDisplayLinkAndDetach()
		} else {
			updateDrawableSizeIfNeeded()
			ensureDisplayLinkIfVisible()
		}
	}

	public override func viewDidChangeBackingProperties() {
		super.viewDidChangeBackingProperties()
		updateDrawableSizeIfNeeded()
	}

	public override func layout() {
		super.layout()
		updateDrawableSizeIfNeeded()
	}

	public override func mouseDown(with event: NSEvent) {
		window?.makeFirstResponder(self)
		lastDragPoint = convert(event.locationInWindow, from: nil)
	}

	public override func mouseDragged(with event: NSEvent) {
		let current = convert(event.locationInWindow, from: nil)
		defer { lastDragPoint = current }
		guard let previous = lastDragPoint else { return }
		let dx = Float(current.x - previous.x)
		let dy = Float(current.y - previous.y)
		viewModel?.orbitCamera(deltaYaw: -dx * 0.008, deltaPitch: -dy * 0.008)
	}

	public override func mouseUp(with event: NSEvent) {
		lastDragPoint = nil
	}

	public override func scrollWheel(with event: NSEvent) {
		let delta = Float(event.scrollingDeltaY)
		guard abs(delta) > 1.0e-5 else { return }
		let sensitivity: Float = event.hasPreciseScrollingDeltas ? 0.008 : 0.06
		let factor = max(0.5, min(exp(-delta * sensitivity), 2.0))
		viewModel?.zoomCamera(factor: factor)
	}

	public func updateDrawableSizeIfNeeded() {
		guard let metalLayer else { return }
		let scale = window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2.0
		metalLayer.contentsScale = scale
		let width = max(Int((bounds.width * scale).rounded()), 1)
		let height = max(Int((bounds.height * scale).rounded()), 1)
		let targetSize = CGSize(width: width, height: height)
		if metalLayer.drawableSize != targetSize {
			metalLayer.drawableSize = targetSize
		}
	}

	private func ensureDisplayLinkIfVisible() {
		guard window != nil, displayLink == nil else { return }
		let proxy = DisplayLinkProxy { [weak self] in
			guard let self else { return }
			self.updateDrawableSizeIfNeeded()
			self.viewModel?.tickFrame(layer: self.metalLayer, nowSeconds: CACurrentMediaTime())
		}
		let link = self.displayLink(target: proxy, selector: #selector(DisplayLinkProxy.handleDisplayLink(_:)))
		link.preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: 120, preferred: 120)
		link.add(to: .main, forMode: .common)
		displayLink = link
	}

	public func stopDisplayLinkAndDetach() {
		displayLink?.invalidate()
		displayLink = nil
		if let metalLayer {
			viewModel?.metalContext.detachLayerResidencySet(metalLayer)
		}
	}
}
#elseif os(iOS)
/// Pure `CAMetalLayer` SwiftUI viewport driven by `CADisplayLink` on iOS 26+.
@available(macOS 26.0, iOS 26.0, *)
public struct Metal4ViewportView: UIViewRepresentable {
	public let viewModel: ShowcaseViewModel

	public init(viewModel: ShowcaseViewModel) {
		self.viewModel = viewModel
	}

	public func makeUIView(context: Context) -> Metal4TouchHostView {
		let view = Metal4TouchHostView(frame: .zero)
		view.attach(viewModel: viewModel)
		return view
	}

	public func updateUIView(_ uiView: Metal4TouchHostView, context: Context) {
		uiView.attach(viewModel: viewModel)
		uiView.updateDrawableSizeIfNeeded()
	}

	public static func dismantleUIView(_ uiView: Metal4TouchHostView, coordinator: ()) {
		uiView.stopDisplayLinkAndDetach()
	}
}

/// UIKit host view backed directly by a triple-buffered Metal 4 `CAMetalLayer`.
@available(macOS 26.0, iOS 26.0, *)
@MainActor
public final class Metal4TouchHostView: UIView {
	public override class var layerClass: AnyClass {
		CAMetalLayer.self
	}

	private weak var viewModel: ShowcaseViewModel?
	private var displayLink: CADisplayLink?

	private var metalLayer: CAMetalLayer {
		layer as! CAMetalLayer
	}

	public override init(frame: CGRect) {
		super.init(frame: frame)
		metalLayer.pixelFormat = .bgra8Unorm
		metalLayer.framebufferOnly = true
		metalLayer.maximumDrawableCount = 3
		metalLayer.isOpaque = true

		let pan = UIPanGestureRecognizer(target: self, action: #selector(handlePan(_:)))
		pan.maximumNumberOfTouches = 1
		addGestureRecognizer(pan)

		let pinch = UIPinchGestureRecognizer(target: self, action: #selector(handlePinch(_:)))
		addGestureRecognizer(pinch)
	}

	@available(*, unavailable)
	required init?(coder: NSCoder) {
		fatalError("init(coder:) has not been implemented")
	}

	public func attach(viewModel: ShowcaseViewModel) {
		let changed = (self.viewModel !== viewModel)
		self.viewModel = viewModel
		metalLayer.device = viewModel.metalContext.device
		metalLayer.pixelFormat = .bgra8Unorm
		metalLayer.framebufferOnly = true
		metalLayer.maximumDrawableCount = 3
		if changed || window != nil {
			updateDrawableSizeIfNeeded()
			ensureDisplayLinkIfVisible()
		}
	}

	public override func didMoveToWindow() {
		super.didMoveToWindow()
		if window == nil {
			stopDisplayLinkAndDetach()
		} else {
			updateDrawableSizeIfNeeded()
			ensureDisplayLinkIfVisible()
		}
	}

	public override func layoutSubviews() {
		super.layoutSubviews()
		updateDrawableSizeIfNeeded()
	}

	public func updateDrawableSizeIfNeeded() {
		let scale = window?.windowScene?.screen.scale ?? traitCollection.displayScale
		let safeScale = scale > 0 ? scale : 2.0
		metalLayer.contentsScale = safeScale
		let width = max(Int((bounds.width * safeScale).rounded()), 1)
		let height = max(Int((bounds.height * safeScale).rounded()), 1)
		let targetSize = CGSize(width: width, height: height)
		if metalLayer.drawableSize != targetSize {
			metalLayer.drawableSize = targetSize
		}
	}

	@objc private func handlePan(_ gesture: UIPanGestureRecognizer) {
		let translation = gesture.translation(in: self)
		gesture.setTranslation(.zero, in: self)
		viewModel?.orbitCamera(
			deltaYaw: -Float(translation.x) * 0.008,
			deltaPitch: Float(translation.y) * 0.008
		)
	}

	@objc private func handlePinch(_ gesture: UIPinchGestureRecognizer) {
		let scale = max(Float(gesture.scale), 0.01)
		gesture.scale = 1.0
		viewModel?.zoomCamera(factor: max(0.5, min(1.0 / scale, 2.0)))
	}

	private func ensureDisplayLinkIfVisible() {
		guard window != nil, displayLink == nil else { return }
		let proxy = DisplayLinkProxy { [weak self] in
			guard let self else { return }
			self.updateDrawableSizeIfNeeded()
			self.viewModel?.tickFrame(layer: self.metalLayer, nowSeconds: CACurrentMediaTime())
		}
		let link = CADisplayLink(target: proxy, selector: #selector(DisplayLinkProxy.handleDisplayLink(_:)))
		link.preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: 120, preferred: 120)
		link.add(to: .main, forMode: .common)
		displayLink = link
	}

	public func stopDisplayLinkAndDetach() {
		displayLink?.invalidate()
		displayLink = nil
		viewModel?.metalContext.detachLayerResidencySet(metalLayer)
	}
}
#endif
