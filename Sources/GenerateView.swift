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
    @Published var bucketSize: Int = 512
    @Published var steps: Double = 8
    @Published var cfg: Double = 1.0
    @Published var shift: Double = 3.0
    @Published var seedText = "42"
    @Published var status = "Ready"
    @Published var report = ""
    @Published var running = false
    @Published var image: UIImage?
    @Published var pngURL: URL?
    @Published var status512: BucketStatus?
    @Published var status1024: BucketStatus?
    @Published var ramMB = availMB()

    private let pipeline = AnimaPipeline()
    private let cancelBox = CancelBox()

    var selectedStatus: BucketStatus? { bucketSize == 1024 ? status1024 : status512 }
    var selectedReady: Bool { selectedStatus?.ready ?? false }

    func checkAssets() {
        AnimaAssets.ensureDirs()
        status512 = AnimaAssets.status(bucket: "Anima512")
        status1024 = AnimaAssets.status(bucket: "Anima1024")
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
        let req = GenRequest(prompt: prompt, negative: negative, width: bucketSize, height: bucketSize, steps: Int(steps), cfg: Float(cfg), shift: Float(shift), seed: seed)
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
                        Button { vm.checkAssets() } label: { Image(systemName: "arrow.clockwise").font(.caption) }
                            .buttonStyle(.borderless)
                    }
                    HStack(spacing: 12) {
                        if let s5 = vm.status512 {
                            Text(s5.summary).font(.caption2).foregroundStyle(s5.ready ? .green : .orange)
                        }
                        Spacer()
                        if let s10 = vm.status1024 {
                            Text(s10.summary).font(.caption2).foregroundStyle(s10.ready ? .green : .orange)
                        }
                    }
                    if let img = vm.image {
                        Image(uiImage: img).resizable().scaledToFit().clipShape(RoundedRectangle(cornerRadius: 12))
                        HStack {
                            if let u = vm.pngURL { ShareLink(item: u) { Label("Save / Share", systemImage: "square.and.arrow.up") } }
                            Spacer()
                            Text(vm.report).font(.caption2).foregroundStyle(.secondary)
                        }
                        if vm.status.hasPrefix("ERR") {
                            Text(vm.status).font(.caption).foregroundStyle(.red)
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
                    Picker("Resolution", selection: $vm.bucketSize) {
                        Text("512×512").tag(512)
                        Text("1024×1024").tag(1024)
                    }
                    .pickerStyle(.segmented)
                    if let st = vm.selectedStatus, !st.ready {
                        Text("Unzip \(st.bucket) p1 & p2 into Files → On My iPhone → NaKli → \(st.bucket)/ (shared text/VAE auto-linked from Anima512).")
                            .font(.caption2).foregroundStyle(.orange)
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
                        Button(vm.running ? vm.status : "Generate") { vm.generate() }
                            .buttonStyle(.borderedProminent)
                            .disabled(vm.running || !vm.selectedReady)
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
