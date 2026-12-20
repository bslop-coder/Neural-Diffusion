import SwiftUI

struct ModelsView: View {
    @ObservedObject private var dl = BGDownloader.shared
    @Environment(\.scenePhase) private var scenePhase
    @State private var diskText = ""
    @State private var ramText = ""

    private func refreshStats() {
        ramText = String(format: "RAM %.0f MB", availMB())
        if let rv = try? dl.modelsDir.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let bytes = rv.volumeAvailableCapacityForImportantUsage {
            diskText = "Disk " + ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
        }
    }

    private func fmt(_ b: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: max(b, 0), countStyle: .file)
    }

    private func status(_ p: ItemProgress) -> String {
        if p.verifying { return "Verifying SHA-256..." }
        if p.done { return "Ready" }
        if p.active { return p.note ?? "Downloading..." }
        if let e = p.error { return e }
        if p.paused { return p.note ?? "Paused" }
        return "Not downloaded"
    }

    var body: some View {
        NavigationStack {
            List {
                Section {
                    HStack {
                        Text(ramText).font(.caption).foregroundStyle(.secondary)
                        Spacer()
                        Text(diskText).font(.caption).foregroundStyle(.secondary)
                    }
                    HStack(spacing: 10) {
                        Button("Download All") { dl.startAll() }.buttonStyle(.borderedProminent)
                        Button("Pause") { dl.pauseAll() }.buttonStyle(.bordered)
                        Button("Verify") { dl.verifyAll() }.buttonStyle(.bordered)
                    }
                }
                Section("Files") {
                    ForEach(DownloadCatalog.items) { item in
                        let p = dl.states[item.id] ?? ItemProgress()
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text(item.title).font(.subheadline.weight(.medium))
                                Spacer()
                                Text(status(p)).font(.caption2).foregroundStyle(p.done ? .green : (p.error != nil ? .red : .secondary))
                            }
                            if p.total > 0 && !p.done {
                                ProgressView(value: min(Double(p.written), Double(p.total)), total: Double(p.total))
                                Text("\(fmt(p.written)) / \(fmt(p.total))").font(.caption2).foregroundStyle(.secondary)
                            } else if p.done && p.total > 0 {
                                Text(fmt(p.total)).font(.caption2).foregroundStyle(.secondary)
                            }
                            HStack(spacing: 10) {
                                if p.active {
                                    Button("Pause") { dl.pause(item) }.font(.caption).buttonStyle(.bordered)
                                    Button("Reconnect") { dl.forceRestart(item) }.font(.caption).buttonStyle(.bordered)
                                } else if !p.done && !p.verifying {
                                    Button(p.paused ? "Resume" : "Get") { dl.start(item) }.font(.caption).buttonStyle(.bordered)
                                }
                                if p.done || p.paused || p.written > 0 || p.error != nil {
                                    Button("Delete", role: .destructive) { dl.delete(item) }.font(.caption).buttonStyle(.bordered)
                                }
                            }
                        }
                        .padding(.vertical, 2)
                    }
                }
            }
            .navigationTitle("Models")
            .onAppear { refreshStats(); dl.onAppActive() }
            .refreshable { refreshStats(); dl.onAppActive() }
            .onChange(of: scenePhase) { _, phase in
                if phase == .active { refreshStats(); dl.onAppActive() }
            }
        }
    }
}
