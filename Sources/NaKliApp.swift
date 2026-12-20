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
        let specs: [(String, Int)] = [
            ("ns1_2in_scalar", 0), ("ns1_const_scalar", 1), ("ns1_const_perch", 1),
            ("chain8_mm_scalar", 2), ("chain8_mm_perch", 2), ("chain8_conv_w8a8", 3)
        ]
        for (name, kind) in specs {
            await MainActor.run { self.add("\n[\(name)]") }
            guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc", subdirectory: "Models") else {
                await MainActor.run { self.add("ERR: missing \(name).mlmodelc") }
                continue
            }
            do {
                let planStr = try await auditComputePlan(url: url, computeUnits: .all)
                await MainActor.run { self.add(planStr) }
                let res = try autoreleasepool { try runSyncFastPath(url: url, kind: kind) }
                let postMB = availMB()
                await MainActor.run { self.add("\(res) | postUnload=\(Int(postMB))MB") }
            } catch {
                await MainActor.run { self.add("ERR: \(error.localizedDescription)") }
            }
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
                Button(vm.running ? "Running..." : "Run Bench") { vm.start() }.buttonStyle(.borderedProminent).disabled(vm.running)
                Button("Copy Log") { UIPasteboard.general.string = vm.log }.buttonStyle(.bordered).disabled(vm.log.isEmpty)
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
                ModelsView().tabItem { Label("Models", systemImage: "arrow.down.circle") }
                ContentView().tabItem { Label("Bench", systemImage: "speedometer") }
            }
        }
    }
}
