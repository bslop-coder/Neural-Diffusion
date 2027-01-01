import SwiftUI
import UIKit

final class CancelBox {
    private let lock = NSLock()
    private var val = false
    func set(_ v: Bool) { lock.lock(); val = v; lock.unlock() }
    func get() -> Bool { lock.lock(); defer { lock.unlock() }; return val }
}

enum ModelFamily: String, CaseIterable, Identifiable {
    case anima = "Anima"
    case krea2 = "Krea 2"
    var id: String { rawValue }
}

@MainActor
final class GenVM: ObservableObject {
    @Published var modelFamily: ModelFamily = .anima
    @Published var statusKrea2: BucketStatus?
    @Published var prompt = "a cute anime girl with silver hair in a sunlit flower garden, masterpiece"
    @Published var negative = ""
    @Published var res = ResSpec(w: 512, h: 512)
    @Published var steps: Double = 8
    @Published var cfg: Double = 1.0
    @Published var shift: Double = 3.0
    @Published var sampler: FlowSampler = .euler
    @Published var seedText = "42"
    @Published var status = "Ready"
    @Published var report = ""
    @Published var running = false
    @Published var image: UIImage?
    @Published var pngURL: URL?
    @Published var statusMF: BucketStatus?
    @Published var mfBuckets: [Int] = []
    @Published var status512: BucketStatus?
    @Published var status1024: BucketStatus?
    @Published var ramMB = availMB()
    @Published var fpMB = footprintMB()
    @Published var loraRank = 0
    @Published var loraFiles: [String] = []
    @Published var loraSlots: [LoRASlotConfig] = (0..<4).map { _ in LoRASlotConfig() }

    private let animaBackend: AnimaPipeline
    private let krea2Backend: Krea2Pipeline
    private let engine: GenerationEngine

    init() {
        let a = AnimaPipeline()
        self.animaBackend = a
        self.krea2Backend = Krea2Pipeline()
        self.engine = GenerationEngine(backend: a)
    }
    private let cancelBox = CancelBox()

    var compatibleRes: [ResSpec] {
        if modelFamily == .krea2 {
            return statusKrea2?.ready == true ? AnimaRes.compatible(mfBuckets: [4096], has512: false, has1024: false) : []
        }
        return AnimaRes.compatible(
            mfBuckets: statusMF?.ready == true ? mfBuckets : [],
            has512: status512?.ready == true,
            has1024: status1024?.ready == true
        )
    }

    func selectModel(_ next: ModelFamily) {
        guard next != modelFamily || engine.activeID != (next == .krea2 ? "krea2" : "anima") else { return }
        modelFamily = next
        if next == .krea2 { engine.switchBackend(krea2Backend); cfg = 1.0; shift = 2.5; steps = 8 }
        else { engine.switchBackend(animaBackend); shift = 3.0 }
        let comp = compatibleRes
        if !comp.isEmpty && !comp.contains(res) { res = comp[0] }
    }
    var selectedReady: Bool { compatibleRes.contains(res) }
    var availWidths: [Int] { Array(Set(compatibleRes.map(\.w))).sorted() }
    var availHeights: [Int] { Array(Set(compatibleRes.map(\.h))).sorted() }

    func pickWidth(_ tw: Int) {
        let list = compatibleRes
        guard let best = list.min(by: { abs($0.w - tw) * 10 + abs($0.h - res.h) < abs($1.w - tw) * 10 + abs($1.h - res.h) }) else { return }
        res = best
    }

    func pickHeight(_ th: Int) {
        let list = compatibleRes
        guard let best = list.min(by: { abs($0.h - th) * 10 + abs($0.w - res.w) < abs($1.h - th) * 10 + abs($1.w - res.w) }) else { return }
        res = best
    }

    func stepRes(_ delta: Int) {
        let list = compatibleRes
        guard !list.isEmpty else { return }
        let idx = list.firstIndex(of: res) ?? 0
        res = list[(idx + delta + list.count) % list.count]
    }

    func swapRes() {
        let sw = ResSpec(w: res.h, h: res.w)
        if compatibleRes.contains(sw) { res = sw }
    }

    func checkAssets() {
        AnimaAssets.ensureDirs()
        statusMF = AnimaAssets.status(bucket: "AnimaMF")
        let mm = AnimaAssets.mfMeta(in: AnimaAssets.scan(bucket: "AnimaMF"))
        mfBuckets = mm.buckets; loraRank = mm.loraRank; loraFiles = LoRAInfo.listFiles()
        for i in 0..<loraSlots.count where !loraSlots[i].file.isEmpty && !loraFiles.contains(loraSlots[i].file) { loraSlots[i].file = "" }
        status512 = AnimaAssets.status(bucket: "Anima512")
        status1024 = AnimaAssets.status(bucket: "Anima1024")
        Krea2Assets.ensureDir()
        statusKrea2 = Krea2Assets.status()
        let comp = compatibleRes
        if !comp.isEmpty && !comp.contains(res) { res = comp[0] }
        ramMB = availMB()
        fpMB = footprintMB()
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

    func cancel() { cancelBox.set(true); status = "Cancelling..." }

    func generate() {
        guard !running else { return }
        running = true; cancelBox.set(false); report = ""; status = "Starting..."
        UIApplication.shared.isIdleTimerDisabled = true
        let seed = UInt64(seedText.trimmingCharacters(in: .whitespaces)) ?? 42
        let isK2 = modelFamily == .krea2
        if isK2 { engine.switchBackend(krea2Backend) } else { engine.switchBackend(animaBackend) }
        let req = GenRequest(prompt: prompt, negative: isK2 ? "" : negative, width: res.w, height: res.h, steps: Int(steps), cfg: isK2 ? 1.0 : Float(cfg), shift: Float(shift), seed: seed, sampler: sampler, loras: isK2 ? [] : loraSlots)
        Task.detached(priority: .userInitiated) {
            do {
                let r = try self.engine.generate(req, isCancelled: { self.cancelBox.get() }) { msg in
                    Task { @MainActor in self.status = msg; self.ramMB = availMB(); self.fpMB = footprintMB() }
                }
                await MainActor.run {
                    self.image = r.image; self.pngURL = r.pngURL; self.report = r.report
                    self.status = "Done"; self.running = false; self.ramMB = availMB(); self.fpMB = footprintMB()
                    UIApplication.shared.isIdleTimerDisabled = false
                }
            } catch {
                await MainActor.run {
                    self.status = "ERR: \(error.localizedDescription)"; self.running = false
                    self.ramMB = availMB(); self.fpMB = footprintMB(); UIApplication.shared.isIdleTimerDisabled = false
                }
            }
        }
    }
}

struct GenerateView: View {
    @StateObject private var vm = GenVM()
    @FocusState private var kbFocused: Bool

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    HStack(spacing: 10) {
                        Text(String(format: "Free %.0f | FP %.0f MB | %@", vm.ramMB, vm.fpMB, vm.thermalText())).font(.caption).foregroundStyle(.secondary)
                        Spacer()
                        Button("Log") { UIPasteboard.general.string = NaKliLog.tail(80); vm.status = "Log copied" }.font(.caption2).buttonStyle(.borderless)
                        Button { vm.checkAssets() } label: { Image(systemName: "arrow.clockwise").font(.caption) }.buttonStyle(.borderless)
                    }
                    Picker("Model", selection: Binding(get: { vm.modelFamily }, set: { vm.selectModel($0) })) {
                        ForEach(ModelFamily.allCases) { m in Text(m.rawValue).tag(m) }
                    }.pickerStyle(.segmented).disabled(vm.running)
                    if vm.modelFamily == .krea2 {
                        if let sk = vm.statusKrea2 { Text(sk.summary).font(.caption2).foregroundStyle(sk.ready ? .green : .orange) }
                    } else if let sm = vm.statusMF, sm.ready {
                        Text("AnimaMF: ready (\(sm.chunkCount) chunks · \(vm.mfBuckets == [4096] ? "s4096" : "\(vm.mfBuckets.count) buckets")\(vm.loraRank > 0 ? " · LoRA R\(vm.loraRank)" : ""))").font(.caption2).foregroundStyle(.green)
                    } else {
                        HStack(spacing: 10) {
                            if let s5 = vm.status512 { Text(s5.summary).font(.caption2).foregroundStyle(s5.ready ? .green : .orange) }
                            Spacer()
                            if let s10 = vm.status1024 { Text(s10.summary).font(.caption2).foregroundStyle(s10.ready ? .green : .orange) }
                        }
                        if let sm = vm.statusMF, !sm.summary.hasSuffix("empty") {
                            Text(sm.summary).font(.caption2).foregroundStyle(.orange)
                        }
                    }
                    if let img = vm.image {
                        Image(uiImage: img).resizable().scaledToFit().clipShape(RoundedRectangle(cornerRadius: 12))
                        HStack {
                            if let u = vm.pngURL { ShareLink(item: u) { Label("Save / Share", systemImage: "square.and.arrow.up") } }
                            Spacer()
                            Text(vm.report).font(.caption2).foregroundStyle(.secondary)
                        }
                        if vm.status.hasPrefix("ERR") { Text(vm.status).font(.caption).foregroundStyle(.red) }
                    } else if !vm.status.isEmpty {
                        Text(vm.status).font(.caption).foregroundStyle(vm.status.hasPrefix("ERR") ? .red : .secondary)
                    }
                }
                Section("Prompt") {
                    TextField("Prompt", text: $vm.prompt, axis: .vertical).lineLimit(2...8).focused($kbFocused)
                    if vm.modelFamily == .anima && vm.cfg > 1.001 { TextField("Negative prompt", text: $vm.negative, axis: .vertical).lineLimit(1...3).focused($kbFocused) }
                }
                Section("Resolution & Sampler") {
                    HStack {
                        Text("\(vm.res.label) (\(vm.res.ratio) · s\(vm.res.s))").font(.subheadline.monospacedDigit())
                        Spacer()
                        Button { vm.stepRes(-1) } label: { Image(systemName: "chevron.left") }.buttonStyle(.bordered).controlSize(.mini).disabled(vm.compatibleRes.count < 2)
                        Button { vm.swapRes() } label: { Image(systemName: "arrow.left.arrow.right") }.buttonStyle(.bordered).controlSize(.mini).disabled(!vm.compatibleRes.contains(ResSpec(w: vm.res.h, h: vm.res.w)))
                        Button { vm.stepRes(1) } label: { Image(systemName: "chevron.right") }.buttonStyle(.bordered).controlSize(.mini).disabled(vm.compatibleRes.count < 2)
                    }
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            ForEach(AnimaRes.presets) { pr in
                                let ok = vm.compatibleRes.contains(pr)
                                if vm.res == pr {
                                    Button(pr.label) { vm.res = pr }.buttonStyle(.borderedProminent).controlSize(.mini).disabled(!ok)
                                } else {
                                    Button(pr.label) { vm.res = pr }.buttonStyle(.bordered).controlSize(.mini).disabled(!ok)
                                }
                            }
                        }
                    }
                    let ws = vm.availWidths, hs = vm.availHeights
                    if ws.count > 1 {
                        let wb = Binding<Double>(get: { Double(ws.firstIndex(of: vm.res.w) ?? 0) }, set: { vm.pickWidth(ws[max(0, min(ws.count - 1, Int($0.rounded())))]) })
                        HStack { Text("W: \(vm.res.w)").font(.caption.monospacedDigit()).frame(width: 58, alignment: .leading); Slider(value: wb, in: 0...Double(ws.count - 1), step: 1) }
                    }
                    if hs.count > 1 {
                        let hb = Binding<Double>(get: { Double(hs.firstIndex(of: vm.res.h) ?? 0) }, set: { vm.pickHeight(hs[max(0, min(hs.count - 1, Int($0.rounded())))]) })
                        HStack { Text("H: \(vm.res.h)").font(.caption.monospacedDigit()).frame(width: 58, alignment: .leading); Slider(value: hb, in: 0...Double(hs.count - 1), step: 1) }
                    }
                    if vm.compatibleRes.isEmpty {
                        Text(vm.modelFamily == .krea2 ? "Unzip Krea2 aux, fusion-640, te-c0..5, b00..27 into Files → On My iPhone → NaKli → Krea2/ (shares vae_dec_512)." : "Unzip anima-mf p1 & p2 into Files → On My iPhone → NaKli → AnimaMF/ (shared text/VAE auto-linked from Anima512).").font(.caption2).foregroundStyle(.orange)
                    }
                    Picker("Sampler", selection: $vm.sampler) { ForEach(FlowSampler.allCases) { s in Text(s.rawValue).tag(s) } }
                    HStack { Text("Steps: \(Int(vm.steps))"); Slider(value: $vm.steps, in: 1...20, step: 1) }
                    if vm.modelFamily == .krea2 { Text("CFG: 1.0 (distilled)").font(.caption).foregroundStyle(.secondary) }
                    else { HStack { Text(String(format: "CFG: %.1f", vm.cfg)); Slider(value: $vm.cfg, in: 1.0...8.0, step: 0.5) } }
                    HStack { Text(String(format: "Shift: %.1f", vm.shift)); Slider(value: $vm.shift, in: 1.0...6.0, step: 0.1) }
                    HStack {
                        Text("Seed")
                        TextField("Seed", text: $vm.seedText).keyboardType(.numberPad).multilineTextAlignment(.trailing).focused($kbFocused)
                        Button { vm.seedText = String(UInt32.random(in: 1...999_999)) } label: { Image(systemName: "dice") }
                    }
                }
                if vm.modelFamily == .anima && vm.loraRank > 0 {
                    Section("LoRAs (R\(vm.loraRank), up to 4)") {
                        if vm.loraFiles.isEmpty {
                            Text("Drop .safetensors LoRAs into Files → On My iPhone → NaKli → LoRAs/ then tap refresh.").font(.caption2).foregroundStyle(.secondary)
                        } else {
                            ForEach(0..<4, id: \.self) { i in
                                VStack(alignment: .leading, spacing: 4) {
                                    Picker("LoRA \(i + 1)", selection: $vm.loraSlots[i].file) {
                                        Text("None").tag("")
                                        ForEach(vm.loraFiles, id: \.self) { fn in Text(fn).tag(fn) }
                                    }
                                    if !vm.loraSlots[i].file.isEmpty {
                                        HStack {
                                            Text(String(format: "%.2f", vm.loraSlots[i].strength)).font(.caption.monospacedDigit()).frame(width: 44, alignment: .leading)
                                            Slider(value: $vm.loraSlots[i].strength, in: Float(-1.5)...Float(1.5), step: Float(0.05))
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Section {
                    HStack {
                        Button(vm.running ? vm.status : "Generate") { kbFocused = false; vm.generate() }.buttonStyle(.borderedProminent).disabled(vm.running || !vm.selectedReady)
                        if vm.running { Button("Cancel", role: .destructive) { vm.cancel() }.buttonStyle(.bordered) }
                    }
                }
            }
            .navigationTitle("NaKli")
            .scrollDismissesKeyboard(.interactively)
            .toolbar { ToolbarItemGroup(placement: .keyboard) { Spacer(); Button("Done") { kbFocused = false } } }
            .onAppear { vm.checkAssets() }
            .refreshable { vm.checkAssets() }
        }
    }
}
