import SwiftUI
import UIKit

final class CancelBox {
    private let lock = NSLock()
    private var val = false
    func set(_ v: Bool) { lock.lock(); val = v; lock.unlock() }
    func get() -> Bool { lock.lock(); defer { lock.unlock() }; return val }
}

@MainActor
final class GenVM: ObservableObject {
    @Published var prompt = "a cute anime girl with silver hair in a sunlit flower garden, masterpiece"
    @Published var negative = ""
    @Published var width: Double = 512
    @Published var height: Double = 512
    @Published var steps: Double = 8
    @Published var cfg: Double = 1.0
    @Published var shift: Double = 3.0
    @Published var seedText = "42"
    @Published var status = "Ready"
    @Published var report = ""
    @Published var running = false
    @Published var image: UIImage?
    @Published var pngURL: URL?
    @Published var assetCount = 0
    @Published var ramMB = availMB()

    private let pipeline = AnimaPipeline()
    private let cancelBox = CancelBox()

    func checkAssets() {
        assetCount = AnimaAssets.scan().count
        ramMB = availMB()
    }

    func thermalText() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "Cool"
        case .fair: return "Warm"
        case .serious: return "Hot"
        case .critical: return "Critical"
        @unknown default: return "?"
        }
    }

    func cancel() {
        cancelBox.set(true)
        status = "Cancelling..."
    }

    func generate() {
        guard !running else { return }
        running = true
        cancelBox.set(false)
        report = ""
        status = "Starting..."
        UIApplication.shared.isIdleTimerDisabled = true
        let seed = UInt64(seedText.trimmingCharacters(in: .whitespaces)) ?? 42
        let req = GenRequest(prompt: prompt, negative: negative, width: 512, height: 512, steps: Int(steps), cfg: Float(cfg), shift: Float(shift), seed: seed)
        Task.detached(priority: .userInitiated) {
            do {
                let res = try self.pipeline.generate(req, isCancelled: { self.cancelBox.get() }) { msg in
                    Task { @MainActor in self.status = msg; self.ramMB = availMB() }
                }
                await MainActor.run {
                    self.image = res.image
                    self.pngURL = res.pngURL
                    self.report = res.report
                    self.status = "Done"
                    self.running = false
                    self.ramMB = availMB()
                    UIApplication.shared.isIdleTimerDisabled = false
                }
            } catch {
                await MainActor.run {
                    self.status = "ERR: \(error.localizedDescription)"
                    self.running = false
                    self.ramMB = availMB()
                    UIApplication.shared.isIdleTimerDisabled = false
                }
            }
        }
    }
}

struct GenerateView: View {
    @StateObject private var vm = GenVM()

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    HStack {
                        Text(String(format: "RAM %.0f MB | %@", vm.ramMB, vm.thermalText())).font(.caption).foregroundStyle(.secondary)
                        Spacer()
                        Text("Anima512: \(vm.assetCount) files").font(.caption).foregroundStyle(vm.assetCount >= 15 ? .green : .orange)
                    }
                    if let img = vm.image {
                        Image(uiImage: img).resizable().scaledToFit().clipShape(RoundedRectangle(cornerRadius: 12))
                        HStack {
                            if let u = vm.pngURL { ShareLink(item: u) { Label("Save / Share", systemImage: "square.and.arrow.up") } }
                            Spacer()
                            Text(vm.report).font(.caption2).foregroundStyle(.secondary)
                        }
                    } else if !vm.status.isEmpty {
                        Text(vm.status).font(.caption).foregroundStyle(vm.status.hasPrefix("ERR") ? .red : .secondary)
                    }
                }
                Section("Prompt") {
                    TextField("Prompt", text: $vm.prompt, axis: .vertical).lineLimit(2...5)
                    if vm.cfg > 1.001 { TextField("Negative prompt", text: $vm.negative, axis: .vertical).lineLimit(1...3) }
                }
                Section("Resolution & Sampler") {
                    HStack { Text("Width: \(Int(vm.width))"); Slider(value: $vm.width, in: 512...1024, step: 128) }
                    HStack { Text("Height: \(Int(vm.height))"); Slider(value: $vm.height, in: 512...1024, step: 128) }
                    if Int(vm.width) != 512 || Int(vm.height) != 512 {
                        Text("Using installed 512x512 bucket until extra buckets are added.").font(.caption2).foregroundStyle(.orange)
                    }
                    HStack { Text("Steps: \(Int(vm.steps))"); Slider(value: $vm.steps, in: 1...20, step: 1) }
                    HStack { Text(String(format: "CFG: %.1f", vm.cfg)); Slider(value: $vm.cfg, in: 1.0...8.0, step: 0.5) }
                    HStack { Text(String(format: "Shift: %.1f", vm.shift)); Slider(value: $vm.shift, in: 1.0...6.0, step: 0.5) }
                    HStack {
                        Text("Seed")
                        TextField("Seed", text: $vm.seedText).keyboardType(.numberPad).multilineTextAlignment(.trailing)
                        Button { vm.seedText = String(UInt32.random(in: 1...999_999)) } label: { Image(systemName: "dice") }
                    }
                }
                Section {
                    HStack {
                        Button(vm.running ? vm.status : "Generate") { vm.generate() }.buttonStyle(.borderedProminent).disabled(vm.running)
                        if vm.running { Button("Cancel", role: .destructive) { vm.cancel() }.buttonStyle(.bordered) }
                    }
                }
            }
            .navigationTitle("NaKli")
            .onAppear { vm.checkAssets() }
            .refreshable { vm.checkAssets() }
        }
    }
}
