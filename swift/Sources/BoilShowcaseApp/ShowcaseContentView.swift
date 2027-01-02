// Boil Physics Engine — Interactive SwiftUI Showcase View (macOS 26+ / iOS 26+)
// SPDX-License-Identifier: MIT

import Boil
import BoilExemplars
import BoilMetal4
import SwiftUI

/// Primary `NavigationSplitView` pairing the 8-exemplar catalog with a full-bleed Metal 4 HUD.
@available(macOS 26.0, iOS 26.0, *)
public struct ShowcaseContentView: View {
	public let viewModel: ShowcaseViewModel

	public init(viewModel: ShowcaseViewModel) {
		self.viewModel = viewModel
	}

	public var body: some View {
		NavigationSplitView {
			ExemplarSidebar(viewModel: viewModel)
				.navigationSplitViewColumnWidth(min: 260, ideal: 295, max: 350)
		} detail: {
			ShowcaseDetailView(viewModel: viewModel)
				.navigationTitle(viewModel.exemplar.title)
		}
	}
}

@available(macOS 26.0, iOS 26.0, *)
private struct ExemplarSidebar: View {
	let viewModel: ShowcaseViewModel

	private var selectionBinding: Binding<BoilExemplarID?> {
		Binding(
			get: { viewModel.selectedID },
			set: { next in
				if let next {
					viewModel.selectExemplar(next)
				}
			}
		)
	}

	var body: some View {
		List(BoilExemplarRegistry.catalog, selection: selectionBinding) { item in
			VStack(alignment: .leading, spacing: 6) {
				Text(item.title)
					.font(.headline)
					.lineLimit(2)

				Text(item.summary)
					.font(.caption)
					.foregroundStyle(.secondary)
					.fixedSize(horizontal: false, vertical: true)

				TagWrapLayout(spacing: 4) {
					ForEach(item.primitives, id: \.self) { tag in
						Text(tag)
							.font(.system(size: 10, weight: .medium))
							.padding(.horizontal, 6)
							.padding(.vertical, 2)
							.background(
								viewModel.selectedID == item.id
									? Color.accentColor.opacity(0.22)
									: Color.secondary.opacity(0.14),
								in: Capsule()
							)
					}
				}
			}
			.padding(.vertical, 4)
			.tag(item.id)
		}
		.navigationTitle("Boil Exemplars")
		.safeAreaInset(edge: .bottom) {
			if let info = viewModel.gpuDeviceInfo {
				HStack(spacing: 6) {
					Circle()
						.fill(info.supportsMetal4 ? Color.green : Color.orange)
						.frame(width: 7, height: 7)
					Text(info.deviceName)
						.font(.caption2.weight(.semibold))
						.lineLimit(1)
					Spacer()
					Text(info.usingMetal4Path ? "Metal 4" : "GPU")
						.font(.caption2.weight(.bold))
						.padding(.horizontal, 6)
						.padding(.vertical, 2)
						.background(Color.green.opacity(0.18), in: Capsule())
				}
				.padding(.horizontal, 12)
				.padding(.vertical, 8)
				.background(.ultraThinMaterial)
			}
		}
	}
}

@available(macOS 26.0, iOS 26.0, *)
private struct ShowcaseDetailView: View {
	let viewModel: ShowcaseViewModel

	var body: some View {
		ZStack {
			Metal4ViewportView(viewModel: viewModel)
				.ignoresSafeArea()

			VStack(spacing: 10) {
				ShowcaseTopBar(viewModel: viewModel)

				if let banner = viewModel.statusBanner {
					StatusBannerView(text: banner) {
						viewModel.statusBanner = nil
					}
				}

				Spacer(minLength: 0)

				HStack(alignment: .bottom, spacing: 12) {
					TelemetryHUDPanel(viewModel: viewModel)
					Spacer(minLength: 12)
					MetricsAndVerificationPanel(viewModel: viewModel)
				}
			}
			.padding(14)
		}
		.environment(\.colorScheme, .dark)
	}
}

@available(macOS 26.0, iOS 26.0, *)
private struct ShowcaseTopBar: View {
	let viewModel: ShowcaseViewModel

	private var profileBinding: Binding<PowerProfile> {
		Binding(
			get: { viewModel.powerProfile },
			set: { viewModel.applyPowerProfile($0) }
		)
	}

	var body: some View {
		ScrollView(.horizontal, showsIndicators: false) {
			HStack(spacing: 8) {
				Button {
					viewModel.isPlaying.toggle()
				} label: {
					Label(
						viewModel.isPlaying ? "Pause" : "Play",
						systemImage: viewModel.isPlaying ? "pause.fill" : "play.fill"
					)
				}
				.buttonStyle(.borderedProminent)
				.tint(viewModel.isPlaying ? .orange : .green)

				Button {
					viewModel.stepOnce()
				} label: {
					Label("Step", systemImage: "forward.frame.fill")
				}
				.buttonStyle(.bordered)
				.disabled(viewModel.isPlaying)

				Divider()
					.frame(height: 18)

				Button {
					viewModel.triggerAction()
				} label: {
					Label(viewModel.exemplar.actionLabel, systemImage: "sparkles")
				}
				.buttonStyle(.borderedProminent)

				Button {
					viewModel.saveCheckpoint()
				} label: {
					Label("Save", systemImage: "square.and.arrow.down")
				}
				.buttonStyle(.bordered)

				Button {
					viewModel.restoreCheckpoint()
				} label: {
					Label("Restore", systemImage: "arrow.counterclockwise")
				}
				.buttonStyle(.bordered)
				.disabled(!viewModel.hasSavedCheckpoint)

				Button {
					viewModel.resetCurrent()
				} label: {
					Label("Reset", systemImage: "arrow.triangle.2.circlepath")
				}
				.buttonStyle(.bordered)

				Divider()
					.frame(height: 18)

				Picker("Power", selection: profileBinding) {
					ForEach(PowerProfile.showcaseOrder, id: \.rawValue) { profile in
						Text(profile.showcaseLabel).tag(profile)
					}
				}
				.pickerStyle(.segmented)
				.labelsHidden()
				.frame(minWidth: 270)

				Button {
					viewModel.runVerification()
				} label: {
					Label("Verify", systemImage: "checkmark.shield.fill")
				}
				.buttonStyle(.bordered)
				.tint(.cyan)
			}
			.controlSize(.small)
			.padding(.horizontal, 12)
			.padding(.vertical, 8)
		}
		.hudCardStyle()
	}
}

private struct StatusBannerView: View {
	let text: String
	let onDismiss: () -> Void

	var body: some View {
		HStack(spacing: 8) {
			Text(text)
				.font(.system(size: 11, weight: .medium, design: .monospaced))
				.foregroundStyle(.white.opacity(0.92))
				.lineLimit(2)
			Spacer(minLength: 4)
			Button {
				onDismiss()
			} label: {
				Image(systemName: "xmark.circle.fill")
					.foregroundStyle(.white.opacity(0.6))
			}
			.buttonStyle(.plain)
		}
		.padding(.horizontal, 12)
		.padding(.vertical, 6)
		.hudCardStyle()
		.transition(.opacity.combined(with: .move(edge: .top)))
	}
}

@available(macOS 26.0, iOS 26.0, *)
private struct TelemetryHUDPanel: View {
	let viewModel: ShowcaseViewModel

	private func ms(_ us: Double) -> String {
		String(format: "%.3f ms", us / 1_000.0)
	}

	private func thermalColor(_ state: ThermalState) -> Color {
		switch state {
		case .nominal: return .green
		case .fair: return .yellow
		case .serious: return .orange
		case .critical: return .red
		}
	}

	var body: some View {
		VStack(alignment: .leading, spacing: 6) {
			HStack(spacing: 8) {
				Text("APPLE SILICON TELEMETRY")
					.font(.system(size: 10, weight: .bold))
					.foregroundStyle(.white.opacity(0.72))
				Spacer(minLength: 8)
				Text("Metal 4")
					.font(.system(size: 9, weight: .bold))
					.foregroundStyle(.green)
					.padding(.horizontal, 6)
					.padding(.vertical, 2)
					.background(Color.green.opacity(0.18), in: Capsule())
			}

			if let info = viewModel.gpuDeviceInfo {
				Text(info.deviceName)
					.font(.system(size: 11, weight: .semibold))
					.foregroundStyle(.white.opacity(0.95))
					.lineLimit(1)
			}

			TagWrapLayout(spacing: 4) {
				Text("\(viewModel.physicsHz) Hz Fixed")
					.font(.system(size: 9, weight: .bold, design: .monospaced))
					.foregroundStyle(.cyan)
					.padding(.horizontal, 6)
					.padding(.vertical, 2)
					.background(Color.cyan.opacity(0.16), in: Capsule())

				Text("α=\(String(format: "%.2f", viewModel.lastInterpolationAlpha))")
					.font(.system(size: 9, weight: .bold, design: .monospaced).monospacedDigit())
					.foregroundStyle(.white.opacity(0.88))
					.padding(.horizontal, 6)
					.padding(.vertical, 2)
					.background(Color.white.opacity(0.14), in: Capsule())

				if viewModel.latestRenderStats?.usedDirectGpuBuffer == true {
					Text("GPU Direct")
						.font(.system(size: 9, weight: .bold))
						.foregroundStyle(.mint)
						.padding(.horizontal, 6)
						.padding(.vertical, 2)
						.background(Color.mint.opacity(0.18), in: Capsule())
				}
			}

			if let t = viewModel.latestTelemetry {
				Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 2) {
					TelemetryRow(label: "Step Total", value: ms(t.stepTimeUs))
					TelemetryRow(label: "Broadphase", value: ms(t.broadphaseUs))
					TelemetryRow(label: "Narrowphase", value: ms(t.narrowphaseUs))
					TelemetryRow(label: "Solver", value: ms(t.solverUs))
					TelemetryRow(label: "Soft / Fluid", value: "\(ms(t.softUs)) / \(ms(t.fluidUs))")
					TelemetryRow(label: "Terrain", value: ms(t.terrainUs))
					TelemetryRow(label: "Active / Contacts", value: "\(t.activeBodies) / \(t.contacts)")
					TelemetryRow(label: "GPU Dispatches", value: "\(t.gpuDispatches)")
				}
				.font(.system(size: 11, design: .monospaced).monospacedDigit())

				HStack(spacing: 6) {
					Text("Thermal: \(t.thermalState.showcaseLabel)")
						.font(.system(size: 10, weight: .semibold))
						.foregroundStyle(thermalColor(t.thermalState))
						.padding(.horizontal, 6)
						.padding(.vertical, 2)
						.background(thermalColor(t.thermalState).opacity(0.18), in: Capsule())

					Text("Low Power: \(t.lowPowerMode ? "ON" : "OFF")")
						.font(.system(size: 10, weight: .semibold))
						.foregroundStyle(t.lowPowerMode ? .orange : .white.opacity(0.78))
						.padding(.horizontal, 6)
						.padding(.vertical, 2)
						.background(
							(t.lowPowerMode ? Color.orange : Color.white).opacity(0.14),
							in: Capsule()
						)
				}
			}

			if let r = viewModel.latestRenderStats {
				Divider()
					.overlay(.white.opacity(0.18))
				Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 2) {
					TelemetryRow(label: "M4 GPU Time", value: String(format: "%.3f ms", r.gpuTimeMs))
					TelemetryRow(label: "Instances", value: "\(r.instanceCount)")
				}
				.font(.system(size: 11, design: .monospaced).monospacedDigit())
			}
		}
		.padding(12)
		.frame(minWidth: 265, maxWidth: 320, alignment: .leading)
		.hudCardStyle()
	}
}

private struct TelemetryRow: View {
	let label: String
	let value: String

	var body: some View {
		GridRow {
			Text(label)
				.foregroundStyle(.white.opacity(0.68))
			Text(value)
				.foregroundStyle(.white.opacity(0.96))
				.frame(maxWidth: .infinity, alignment: .trailing)
		}
	}
}

@available(macOS 26.0, iOS 26.0, *)
private struct MetricsAndVerificationPanel: View {
	let viewModel: ShowcaseViewModel

	var body: some View {
		VStack(alignment: .trailing, spacing: 8) {
			if let result = viewModel.latestVerification {
				VStack(alignment: .leading, spacing: 5) {
					HStack(spacing: 6) {
						Image(systemName: result.passed ? "checkmark.seal.fill" : "xmark.octagon.fill")
							.foregroundStyle(result.passed ? .green : .red)
						Text(result.passed ? "INVARIANTS PASSED" : "INVARIANTS FAILED")
							.font(.system(size: 10, weight: .bold))
							.foregroundStyle(result.passed ? .green : .red)
					}

					Text(result.summary)
						.font(.system(size: 10))
						.foregroundStyle(.white.opacity(0.86))
						.fixedSize(horizontal: false, vertical: true)

					if !result.metrics.isEmpty {
						TagWrapLayout(spacing: 4) {
							ForEach(Array(result.metrics.enumerated()), id: \.offset) { _, metric in
								Text("\(metric.name): \(metric.value)")
									.font(.system(size: 9, weight: .medium, design: .monospaced))
									.padding(.horizontal, 6)
									.padding(.vertical, 2)
									.background(Color.white.opacity(0.12), in: Capsule())
							}
						}
					}
				}
				.padding(10)
				.frame(maxWidth: 320, alignment: .leading)
				.hudCardStyle(borderTint: result.passed ? .green.opacity(0.55) : .red.opacity(0.65))
			}

			VStack(alignment: .leading, spacing: 4) {
				HStack {
					Text("EXEMPLAR METRICS")
						.font(.system(size: 10, weight: .bold))
						.foregroundStyle(.white.opacity(0.72))
					Spacer(minLength: 10)
					Text(String(format: "t=%.2fs (#%llu)", viewModel.exemplar.simTime, viewModel.exemplar.stepCount))
						.font(.system(size: 10, design: .monospaced).monospacedDigit())
						.foregroundStyle(.white.opacity(0.62))
				}

				if viewModel.liveMetrics.isEmpty {
					Text("Waiting for first step…")
						.font(.system(size: 11))
						.foregroundStyle(.white.opacity(0.6))
				} else {
					Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 2) {
						ForEach(Array(viewModel.liveMetrics.enumerated()), id: \.offset) { _, metric in
							TelemetryRow(label: metric.name, value: metric.value)
						}
					}
					.font(.system(size: 11, design: .monospaced).monospacedDigit())
				}
			}
			.padding(12)
			.frame(minWidth: 255, maxWidth: 320, alignment: .leading)
			.hudCardStyle()
		}
	}
}

/// Minimal flowing tag layout for primitive badges in the sidebar and verification card.
private struct TagWrapLayout: Layout {
	var spacing: CGFloat = 4

	func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
		let maxWidth = proposal.width ?? .infinity
		var rowWidth: CGFloat = 0
		var rowHeight: CGFloat = 0
		var totalWidth: CGFloat = 0
		var totalHeight: CGFloat = 0

		for subview in subviews {
			let size = subview.sizeThatFits(.unspecified)
			if rowWidth > 0 && rowWidth + spacing + size.width > maxWidth {
				totalWidth = max(totalWidth, rowWidth)
				totalHeight += rowHeight + spacing
				rowWidth = size.width
				rowHeight = size.height
			} else {
				if rowWidth > 0 { rowWidth += spacing }
				rowWidth += size.width
				rowHeight = max(rowHeight, size.height)
			}
		}
		totalWidth = max(totalWidth, rowWidth)
		totalHeight += rowHeight
		return CGSize(width: totalWidth, height: totalHeight)
	}

	func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
		var x = bounds.minX
		var y = bounds.minY
		var rowHeight: CGFloat = 0

		for subview in subviews {
			let size = subview.sizeThatFits(.unspecified)
			if x > bounds.minX && x + size.width > bounds.maxX {
				x = bounds.minX
				y += rowHeight + spacing
				rowHeight = 0
			}
			subview.place(
				at: CGPoint(x: x, y: y),
				anchor: .topLeading,
				proposal: ProposedViewSize(size)
			)
			x += size.width + spacing
			rowHeight = max(rowHeight, size.height)
		}
	}
}

private extension View {
	func hudCardStyle(borderTint: Color = .white.opacity(0.16)) -> some View {
		self
			.background(Color.black.opacity(0.64), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
			.overlay(
				RoundedRectangle(cornerRadius: 12, style: .continuous)
					.strokeBorder(borderTint, lineWidth: 1)
			)
	}
}
