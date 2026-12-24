import CoreML
import SwiftUI
import UIKit

@MainActor
final class BenchVM: ObservableObject {
    @Published var log = ""
    @Published var running = false
    @Published var memMB = availMB()

    func add(_ s: String) {
        log += (log.isEmpty ? "" : "\n") + s
        memMB = availMB()
    }

    func start() {
        guard !running else { return }
        running = true
        UIApplication.shared.isIdleTimerDisabled = true
        log = ""
        let physGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
        add(String(format: "iOS %@ | RAM %.2f GB | Avail %.0f MB", ProcessInfo.processInfo.operatingSystemVersionString, physGB, availMB()))
        Task.detached(priority: .userInitiated) { await self.runBench() }
    }

    nonisolated private func runBench() async {
        defer {
            Task { @MainActor in
                self.running = false
                UIApplication.shared.isIdleTimerDisabled = false
            }
        }
        let specs: [(String, Int, Int)] = [
            ("p1024_noattn", 1, 4096), ("p1024_row_full", 1, 4096),
            ("p1024_caxis_t512", 1, 4096), ("p1024_caxis_t128", 1, 4096)
        ]
        for (name, nb, s) in specs {
            await MainActor.run { self.add("\n[\(name)]") }
            guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc", subdirectory: "Models") else {
                await MainActor.run { self.add("ERR: missing \(name).mlmodelc") }
                continue
            }
            do {
                let planStr = try await auditComputePlan(url: url, computeUnits: .cpuAndNeuralEngine)
                await MainActor.run { self.add(planStr) }
                if planStr.contains("Plan 0/") { await MainActor.run { self.add("SKIP (0% ANE)") }; continue }
                let res = try autoreleasepool { try runAnimaBlk(url: url, nb: nb, s: s) }
                let postMB = availMB()
                await MainActor.run { self.add("\(res) | postUnload=\(Int(postMB))MB") }
            } catch {
                await MainActor.run { self.add("ERR: \(error.localizedDescription)") }
            }
        }
        await MainActor.run { self.add("\nDONE") }
    }

    func startMF(_ name: String = "mf_b00") {
        guard !running else { return }
        running = true
        UIApplication.shared.isIdleTimerDisabled = true
        log = ""
        let physGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
        add(String(format: "\(name) Bench | iOS %@ | RAM %.2f GB | Avail %.0f MB", ProcessInfo.processInfo.operatingSystemVersionString, physGB, availMB()))
        Task.detached(priority: .userInitiated) { await self.runMF(name) }
    }

    nonisolated private func dirMB(_ u: URL) -> Double {
        guard let en = FileManager.default.enumerator(at: u, includingPropertiesForKeys: [.fileSizeKey]) else { return 0 }
        var sum: Int64 = 0
        for case let f as URL in en { sum += Int64((try? f.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) }
        return Double(sum) / 1_048_576.0
    }

    nonisolated private func runMF(_ name: String) async {
        defer { Task { @MainActor in self.running = false; UIApplication.shared.isIdleTimerDisabled = false } }
        let fm = FileManager.default
        let pkg = fm.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("NaKliBench/\(name).mlpackage", isDirectory: true)
        guard fm.fileExists(atPath: pkg.path) else {
            await MainActor.run { self.add("ERR: put \(name).mlpackage in Files/NaKli/NaKliBench/") }
            return
        }
        let pkgMB = dirMB(pkg)
        let cacheDir = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("NaKliCompiled/Bench", isDirectory: true)
        let dst = cacheDir.appendingPathComponent("\(name).mlmodelc", isDirectory: true)
        let srcT = (try? pkg.appendingPathComponent("Data/com.apple.CoreML/model.mlmodel").resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantFuture
        let dstT = (try? dst.appendingPathComponent("model.mil").resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
        do {
            var compMs = 0.0
            if !fm.fileExists(atPath: dst.path) || srcT > dstT {
                await MainActor.run { self.add(String(format: "Compiling \(name).mlpackage (%.1f MB)...", pkgMB)) }
                try fm.createDirectory(at: cacheDir, withIntermediateDirectories: true)
                let t0 = CFAbsoluteTimeGetCurrent()
                let tmp = try await MLModel.compileModel(at: pkg)
                compMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                if fm.fileExists(atPath: dst.path) { try fm.removeItem(at: dst) }
                try fm.moveItem(at: tmp, to: dst)
            }
            let cMB = dirMB(dst)
            await MainActor.run { self.add(String(format: "pkg=%.1fMB cache=%.1fMB compile=%.0fms", pkgMB, cMB, compMs)) }
            for (fn, seq) in [("s1024", 1024), ("s4096", 4096)] {
                await MainActor.run { self.add("\n[\(name):\(fn)]") }
                let planStr = try await auditComputePlan(url: dst, computeUnits: .cpuAndNeuralEngine, functionName: fn)
                await MainActor.run { self.add(planStr) }
                if planStr.contains("Plan 0/") { await MainActor.run { self.add("SKIP (0% ANE)") }; continue }
                let res = try autoreleasepool { name.hasPrefix("lora_") ? try runLoRABlk(url: dst, fn: fn, s: seq) : try runMFBlk(url: dst, fn: fn, s: seq) }
                let postMB = availMB()
                await MainActor.run { self.add("\(res) | post=\(Int(postMB))MB") }
            }
        } catch {
            await MainActor.run { self.add("ERR: \(error.localizedDescription)") }
        }
        await MainActor.run { self.add("\nDONE") }
    }
}

struct ContentView: View {
    @StateObject private var vm = BenchVM()

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("NaKli Fast-Path Test").font(.headline)
                Spacer()
                Text(String(format: "Avail %.0f MB", vm.memMB)).font(.caption).foregroundStyle(.secondary)
            }
            HStack(spacing: 10) {
                Button(vm.running ? "..." : "Bench") { vm.start() }.buttonStyle(.borderedProminent).disabled(vm.running)
                Button("MF") { vm.startMF("mf_b00") }.buttonStyle(.bordered).disabled(vm.running)
                Button("LoRA") { vm.startMF("lora_b00") }.buttonStyle(.bordered).disabled(vm.running)
                Button("Copy") { UIPasteboard.general.string = vm.log }.buttonStyle(.bordered).disabled(vm.log.isEmpty)
                Button("Clear") { vm.log = "" }.buttonStyle(.bordered).disabled(vm.running || vm.log.isEmpty)
            }
            ScrollView {
                Text(vm.log.isEmpty ? "Tap Run Bench to test all 6 ANE fast paths." : vm.log)
                    .font(.system(size: 11, design: .monospaced))
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
                    .padding(10)
            }
            .background(Color(.secondarySystemBackground))
            .clipShape(RoundedRectangle(cornerRadius: 10))
        }.padding()
    }
}

@main
struct NaKliApp: App {
    @UIApplicationDelegateAdaptor(NaKliAppDelegate.self) private var appDelegate
    var body: some Scene {
        WindowGroup {
            TabView {
                GenerateView().tabItem { Label("Generate", systemImage: "sparkles") }
                ModelsView().tabItem { Label("Models", systemImage: "arrow.down.circle") }
                ContentView().tabItem { Label("Bench", systemImage: "speedometer") }
            }
        }
    }
}
