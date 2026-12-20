import Foundation

extension BGDownloader {
    func startMonitor() {
        dlQueue.async {
            if self.monitorTimer != nil { return }
            let t = DispatchSource.makeTimerSource(queue: self.dlQueue)
            t.schedule(deadline: .now() + 1, repeating: 1)
            t.setEventHandler { [weak self] in self?.tickMonitorLocked() }
            t.resume()
            self.monitorTimer = t
        }
    }

    func onAppActive() {
        refreshStatesAndReconnect()
        dlQueue.async { self.tickMonitorLocked() }
    }

    private func stateLabel(_ s: URLSessionTask.State) -> String {
        switch s {
        case .running: return "running"
        case .suspended: return "suspended"
        case .canceling: return "canceling"
        case .completed: return "completed"
        @unknown default: return "other"
        }
    }

    private func fmtSpeed(_ bps: Int64) -> String {
        if bps >= 1_048_576 { return String(format: "%.1f MB/s", Double(bps) / 1_048_576.0) }
        return String(format: "%.0f KB/s", Double(max(bps, 0)) / 1024.0)
    }

    func tickMonitorLocked() {
        let now = Date()
        for (id, due) in pendingRetry where now >= due && activeTasks[id] == nil {
            pendingRetry.removeValue(forKey: id)
            if UserDefaults.standard.bool(forKey: "dl_wanted_\(id)"), let item = spec(for: id) {
                startLocked(item)
            }
        }
        for (id, task) in activeTasks {
            let base = baseOffset[id] ?? 0
            let bytes = base + task.countOfBytesReceived
            let exp = metaMap[id]?.expectedBytes ?? -1
            let total = exp > 0 ? exp : (task.countOfBytesExpectedToReceive > 0 ? base + task.countOfBytesExpectedToReceive : 0)
            let prev = lastBytes[id] ?? bytes
            let dt = max(now.timeIntervalSince(lastSampleAt[id] ?? now), 0.2)
            let spd = max(Int64(Double(bytes - prev) / dt), 0)
            lastBytes[id] = bytes
            lastSampleAt[id] = now
            if bytes > prev {
                lastAdvanceAt[id] = now
                stallCount[id] = 0
            } else if lastAdvanceAt[id] == nil {
                lastAdvanceAt[id] = now
            }
            let idle = Int(now.timeIntervalSince(lastAdvanceAt[id] ?? now))
            let note = bytes > prev ? fmtSpeed(spd) : "Stalled \(idle)s (\(stateLabel(task.state)))"
            setUI(id) { p in
                p.written = bytes; p.total = total; p.active = true; p.paused = false; p.speedBPS = spd; p.note = note
            }
            if idle >= 45 && task.state == .running && (total <= 0 || bytes < total) {
                let n = (stallCount[id] ?? 0) + 1
                stallCount[id] = n
                lastAdvanceAt[id] = now
                recoverStalledLocked(id: id, task: task, note: "Reconnecting (#\(n))...")
            }
        }
    }

    func recoverStalledLocked(id: String, task: URLSessionDownloadTask, note: String) {
        guard let item = spec(for: id) else { return }
        setUI(id) { p in p.note = note }
        task.cancel { [weak self] data in
            guard let self else { return }
            self.dlQueue.async {
                if let data, !data.isEmpty { try? data.write(to: self.resumeURL(for: id), options: .atomic) }
                self.activeTasks.removeValue(forKey: id)
                if UserDefaults.standard.bool(forKey: "dl_wanted_\(id)") { self.startLocked(item) }
            }
        }
    }

    func pause(_ item: DownloadSpec) {
        dlQueue.async {
            let id = item.id
            UserDefaults.standard.set(false, forKey: "dl_wanted_\(id)")
            self.pendingRetry.removeValue(forKey: id)
            guard let task = self.activeTasks[id] else { return }
            task.cancel { [weak self] data in
                guard let self else { return }
                self.dlQueue.async {
                    if let data, !data.isEmpty { try? data.write(to: self.resumeURL(for: id), options: .atomic) }
                    self.activeTasks.removeValue(forKey: id)
                    let hasRes = (data != nil && !data!.isEmpty) || DownloadVerify.fileSize(self.partURL(for: id)) > 0
                    self.setUI(id) { p in p.active = false; p.paused = hasRes; p.speedBPS = 0; p.note = "Paused" }
                }
            }
        }
    }

    func forceRestart(_ item: DownloadSpec) {
        dlQueue.async {
            let id = item.id
            UserDefaults.standard.set(true, forKey: "dl_wanted_\(id)")
            if let task = self.activeTasks[id] {
                self.recoverStalledLocked(id: id, task: task, note: "Restarting...")
            } else {
                self.startLocked(item)
            }
        }
    }

    func urlSession(_ session: URLSession, taskIsWaitingForConnectivity task: URLSessionTask) {
        guard let id = task.taskDescription else { return }
        setUI(id) { p in p.note = "Waiting for network..." }
    }
}
