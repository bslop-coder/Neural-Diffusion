import Foundation
import UIKit

enum DownloadCatalog {
    static let items: [DownloadSpec] = [
        DownloadSpec(id: "anima_dit", title: "Anima 2B 1.1 DiT", url: URL(string: "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-turbo-v1.1.safetensors")!, filename: "anima-turbo-v1.1.safetensors", kind: .safetensors, hfRepo: "circlestone-labs/Anima", hfPath: "split_files/diffusion_models/anima-turbo-v1.1.safetensors"),
        DownloadSpec(id: "wan_vae", title: "Wan 2.1 VAE", url: URL(string: "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors")!, filename: "qwen_image_vae.safetensors", kind: .safetensors, hfRepo: "circlestone-labs/Anima", hfPath: "split_files/vae/qwen_image_vae.safetensors"),
        DownloadSpec(id: "qwen_gguf", title: "Qwen3 0.6B Q8_0", url: URL(string: "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf")!, filename: "Qwen3-0.6B-Q8_0.gguf", kind: .gguf, hfRepo: "Qwen/Qwen3-0.6B-GGUF", hfPath: "Qwen3-0.6B-Q8_0.gguf"),
        DownloadSpec(id: "t5_tok", title: "T5 Tokenizer", url: URL(string: "https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/text_encoders/t5_tokenizer/tokenizer.json")!, filename: "t5_tokenizer/tokenizer.json", kind: .json),
        DownloadSpec(id: "t5_cfg", title: "T5 Tokenizer Cfg", url: URL(string: "https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/text_encoders/t5_tokenizer/tokenizer_config.json")!, filename: "t5_tokenizer/tokenizer_config.json", kind: .json),
    ]
}

struct ItemProgress {
    var written: Int64 = 0
    var total: Int64 = 0
    var active: Bool = false
    var paused: Bool = false
    var verifying: Bool = false
    var done: Bool = false
    var error: String? = nil
    var speedBPS: Int64 = 0
    var note: String? = nil
}

final class BGDownloader: NSObject, ObservableObject {
    static let shared = BGDownloader()
    @Published var states: [String: ItemProgress] = [:]
    var bgCompletionHandler: (() -> Void)?

    let fm = FileManager.default
    let dlQueue = DispatchQueue(label: "com.bslop.nakli.dl")
    var session: URLSession!
    var activeTasks: [String: URLSessionDownloadTask] = [:]
    var metaMap: [String: DownloadMeta] = [:]
    var retries: [String: Int] = [:]
    var baseOffset: [String: Int64] = [:]
    var skipResume: Set<String> = []
    var lastBytes: [String: Int64] = [:]
    var lastSampleAt: [String: Date] = [:]
    var lastAdvanceAt: [String: Date] = [:]
    var stallCount: [String: Int] = [:]
    var monitorTimer: DispatchSourceTimer?
    var pendingRetry: [String: Date] = [:]

    var modelsDir: URL { fm.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("NaKliModels", isDirectory: true) }
    var rawDir: URL { modelsDir.appendingPathComponent("raw", isDirectory: true) }
    var compiledDir: URL { modelsDir.appendingPathComponent("compiled", isDirectory: true) }
    var stagingDir: URL { modelsDir.appendingPathComponent(".staging", isDirectory: true) }
    var stateURL: URL { stagingDir.appendingPathComponent("state.json") }

    override init() {
        super.init()
        try? fm.createDirectory(at: rawDir.appendingPathComponent("t5_tokenizer"), withIntermediateDirectories: true)
        try? fm.createDirectory(at: stagingDir, withIntermediateDirectories: true)
        DownloadVerify.excludeBackup(modelsDir)
        if let files = try? fm.contentsOfDirectory(at: stagingDir, includingPropertiesForKeys: nil) {
            for f in files where f.pathExtension == "chunk" { try? fm.removeItem(at: f) }
        }
        loadState()
        let cfg = URLSessionConfiguration.background(withIdentifier: "com.bslop.nakli.bgdl")
        cfg.isDiscretionary = false
        cfg.sessionSendsLaunchEvents = true
        cfg.waitsForConnectivity = true
        cfg.shouldUseExtendedBackgroundIdleMode = true
        cfg.timeoutIntervalForRequest = 60
        cfg.timeoutIntervalForResource = 1800
        session = URLSession(configuration: cfg, delegate: self, delegateQueue: nil)
        refreshStatesAndReconnect()
        startMonitor()
    }

    func destURL(for spec: DownloadSpec) -> URL { rawDir.appendingPathComponent(spec.filename) }
    func partURL(for id: String) -> URL { stagingDir.appendingPathComponent("\(id).part") }
    func chunkURL(for id: String) -> URL { stagingDir.appendingPathComponent("\(id).chunk") }
    func resumeURL(for id: String) -> URL { stagingDir.appendingPathComponent("\(id).resume") }
    func spec(for id: String) -> DownloadSpec? { DownloadCatalog.items.first { $0.id == id } }

    func loadState() {
        guard let d = try? Data(contentsOf: stateURL),
              let m = try? JSONDecoder().decode([String: DownloadMeta].self, from: d) else { return }
        metaMap = m
    }

    func saveState() {
        guard let d = try? JSONEncoder().encode(metaMap) else { return }
        try? d.write(to: stateURL, options: .atomic)
    }

    func setUI(_ id: String, _ change: @escaping (inout ItemProgress) -> Void) {
        DispatchQueue.main.async {
            var p = self.states[id] ?? ItemProgress()
            change(&p)
            self.states[id] = p
        }
    }

    func isReady(_ spec: DownloadSpec) -> Bool {
        let dst = destURL(for: spec)
        if fm.fileExists(atPath: dst.path) {
            let exp = metaMap[spec.id]?.expectedBytes ?? -1
            if exp <= 0 || DownloadVerify.fileSize(dst) == exp { return true }
        }
        if spec.id == "anima_dit" && fm.fileExists(atPath: compiledDir.appendingPathComponent("anima_b6.mlmodelc").path) { return true }
        if spec.id == "wan_vae" && fm.fileExists(atPath: compiledDir.appendingPathComponent("wan_vae_512.mlmodelc").path) { return true }
        return false
    }

    var allDownloaded: Bool { DownloadCatalog.items.allSatisfy { isReady($0) } }
}

extension BGDownloader {
    func refreshStatesAndReconnect() {
        session.getAllTasks { [weak self] tasks in
            guard let self else { return }
            self.dlQueue.async {
                var running: [String: URLSessionDownloadTask] = [:]
                for case let dt as URLSessionDownloadTask in tasks {
                    if let id = dt.taskDescription { running[id] = dt }
                }
                self.activeTasks = running
                for item in DownloadCatalog.items {
                    let ready = self.isReady(item)
                    let t = running[item.id]
                    let partSz = DownloadVerify.fileSize(self.partURL(for: item.id))
                    let hasRes = self.fm.fileExists(atPath: self.resumeURL(for: item.id).path) || partSz > 0
                    let base = self.baseOffset[item.id] ?? 0
                    let exp = self.metaMap[item.id]?.expectedBytes ?? -1
                    let rx = t?.countOfBytesReceived ?? 0
                    let tx = t?.countOfBytesExpectedToReceive ?? 0
                    self.setUI(item.id) { p in
                        p.done = ready; p.active = (t != nil); p.paused = !ready && t == nil && hasRes
                        if t != nil { p.written = base + rx; p.total = exp > 0 ? exp : (base + tx) }
                        else if partSz > 0 { p.written = partSz; p.total = max(exp, 0) }
                    }
                }
                self.autoResumeInterruptedLocked()
            }
        }
    }

    func autoResumeInterruptedLocked() {
        for item in DownloadCatalog.items where !isReady(item) && activeTasks[item.id] == nil {
            if UserDefaults.standard.bool(forKey: "dl_wanted_\(item.id)") { startLocked(item) }
        }
    }

    func startAll() { dlQueue.async { for item in DownloadCatalog.items where !self.isReady(item) && self.activeTasks[item.id] == nil { self.pendingRetry.removeValue(forKey: item.id); self.startLocked(item) } } }
    func start(_ item: DownloadSpec) { dlQueue.async { self.startLocked(item) } }

    func startLocked(_ item: DownloadSpec) {
        guard !isReady(item), activeTasks[item.id] == nil else { return }
        UserDefaults.standard.set(true, forKey: "dl_wanted_\(item.id)")
        setUI(item.id) { p in p.active = true; p.paused = false; p.error = nil }
        let m = metaMap[item.id]
        if let repo = item.hfRepo, let path = item.hfPath, (m?.sha256 == nil || (m?.expectedBytes ?? -1) <= 0) {
            fetchHFMeta(item, repo: repo, path: path)
        } else {
            launchLocked(item)
        }
    }

    func fetchHFMeta(_ item: DownloadSpec, repo: String, path: String) {
        let parts = path.split(separator: "/")
        let dir = parts.count > 1 ? "/" + parts.dropLast().joined(separator: "/") : ""
        guard let apiURL = URL(string: "https://huggingface.co/api/models/\(repo)/tree/main\(dir)") else {
            launchLocked(item); return
        }
        var req = URLRequest(url: apiURL, timeoutInterval: 15)
        req.cachePolicy = .reloadIgnoringLocalCacheData
        URLSession.shared.dataTask(with: req) { [weak self] data, _, _ in
            guard let self else { return }
            self.dlQueue.async {
                if let data, let arr = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]],
                   let hit = arr.first(where: { ($0["path"] as? String) == path }) {
                    var m = self.metaMap[item.id] ?? DownloadMeta()
                    if let sz = (hit["size"] as? NSNumber)?.int64Value { m.expectedBytes = sz }
                    if let lfs = hit["lfs"] as? [String: Any], let oid = lfs["oid"] as? String { m.sha256 = oid.lowercased() }
                    self.metaMap[item.id] = m; self.saveState()
                }
                if self.activeTasks[item.id] == nil && UserDefaults.standard.bool(forKey: "dl_wanted_\(item.id)") {
                    self.launchLocked(item)
                }
            }
        }.resume()
    }

    func launchLocked(_ item: DownloadSpec) {
        let id = item.id
        let m = metaMap[id] ?? DownloadMeta()
        let partSz = DownloadVerify.fileSize(partURL(for: id))
        let rem = m.expectedBytes > 0 ? max(m.expectedBytes - partSz, 0) : 0
        if !DownloadVerify.hasDiskSpace(at: modelsDir, needed: rem) {
            UserDefaults.standard.set(false, forKey: "dl_wanted_\(id)")
            setUI(id) { p in p.active = false; p.error = "Low disk space" }; return
        }
        let rURL = resumeURL(for: id)
        let task: URLSessionDownloadTask
        if !skipResume.contains(id), let rData = try? Data(contentsOf: rURL), !rData.isEmpty {
            baseOffset[id] = 0; task = session.downloadTask(withResumeData: rData)
        } else if partSz > 0 {
            var req = URLRequest(url: item.url)
            req.setValue("bytes=\(partSz)-", forHTTPHeaderField: "Range")
            if let etag = m.etag { req.setValue(etag, forHTTPHeaderField: "If-Range") }
            baseOffset[id] = partSz; task = session.downloadTask(with: req)
        } else {
            baseOffset[id] = 0; task = session.downloadTask(with: item.url)
        }
        skipResume.remove(id); pendingRetry.removeValue(forKey: id); lastAdvanceAt[id] = Date(); lastSampleAt[id] = Date(); lastBytes[id] = partSz; task.taskDescription = id; activeTasks[id] = task; task.resume()
    }

    func pauseAll() {
        dlQueue.async {
            for (id, task) in self.activeTasks {
                UserDefaults.standard.set(false, forKey: "dl_wanted_\(id)")
                task.cancel { [weak self] data in
                    guard let self else { return }
                    self.dlQueue.async {
                        if let data, !data.isEmpty { try? data.write(to: self.resumeURL(for: id), options: .atomic) }
                        self.activeTasks.removeValue(forKey: id)
                        let hasRes = (data != nil && !data!.isEmpty) || DownloadVerify.fileSize(self.partURL(for: id)) > 0
                        self.setUI(id) { p in p.active = false; p.paused = hasRes }
                    }
                }
            }
        }
    }
}

extension BGDownloader {
    func verifyBody(url: URL, kind: FileIntegrityKind, expectedLen: Int64, expectedSHA: String?) -> String? {
        let sz = DownloadVerify.fileSize(url)
        if expectedLen > 0 && sz != expectedLen { return "Size \(sz) != \(expectedLen)" }
        switch kind {
        case .safetensors:
            do { _ = try SafeTensorsFile(url: url) } catch { return "ST: \(error.localizedDescription)" }
        case .gguf:
            guard sz > 100_000_000, let fh = try? FileHandle(forReadingFrom: url) else { return "GGUF open/size" }
            defer { try? fh.close() }
            guard (try? fh.read(upToCount: 4)) == Data([0x47, 0x47, 0x55, 0x46]) else { return "GGUF magic" }
        case .json:
            guard (try? Data(contentsOf: url)).flatMap({ try? JSONSerialization.jsonObject(with: $0) }) != nil else { return "Bad JSON" }
        case .text:
            guard sz > 10 else { return "Short text" }
        }
        if let expectedSHA, !expectedSHA.isEmpty {
            let got = DownloadVerify.sha256Hex(url: url) ?? "nil"
            if got != expectedSHA.lowercased() { return "SHA \(got.prefix(8)) != \(expectedSHA.prefix(8))" }
        }
        return nil
    }

    func commit(src: URL, to dst: URL) throws {
        try fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
        if fm.fileExists(atPath: dst.path) { _ = try fm.replaceItemAt(dst, withItemAt: src) } else { try fm.moveItem(at: src, to: dst) }
    }

    func failLocked(_ id: String, msg: String, wipePart: Bool) {
        if wipePart { try? fm.removeItem(at: partURL(for: id)); metaMap[id]?.partBytes = 0; saveState() }
        try? fm.removeItem(at: resumeURL(for: id)); UserDefaults.standard.set(false, forKey: "dl_wanted_\(id)")
        setUI(id) { p in p.active = false; p.verifying = false; p.paused = !wipePart; p.error = msg }
    }

    func retryLocked(_ item: DownloadSpec, code: Int, wipePart: Bool, dropResume: Bool) {
        let id = item.id
        if dropResume { skipResume.insert(id); try? fm.removeItem(at: resumeURL(for: id)) }
        if wipePart { try? fm.removeItem(at: partURL(for: id)); metaMap[id]?.partBytes = 0; saveState() }
        let n = (retries[id] ?? 0) + 1
        guard n <= 5, UserDefaults.standard.bool(forKey: "dl_wanted_\(id)") else {
            failLocked(id, msg: "Failed (HTTP \(code))", wipePart: false); return
        }
        retries[id] = n
        let delay = n == 1 ? 1.0 : min(30.0, pow(2.0, Double(n))) + Double.random(in: 0...1.0)
        pendingRetry[id] = Date().addingTimeInterval(delay)
        setUI(id) { p in p.active = false; p.verifying = false; p.paused = true; p.error = "Retry \(n)/5..." }
        dlQueue.asyncAfter(deadline: .now() + delay) { [weak self] in
            guard let self, self.activeTasks[id] == nil, UserDefaults.standard.bool(forKey: "dl_wanted_\(id)") else { return }
            self.startLocked(item)
        }
    }

    func verifyAll() {
        dlQueue.async {
            for item in DownloadCatalog.items {
                let dst = self.destURL(for: item)
                guard self.fm.fileExists(atPath: dst.path) else { continue }
                self.setUI(item.id) { p in p.verifying = true; p.error = nil }
                let m = self.metaMap[item.id] ?? DownloadMeta()
                let err = self.verifyBody(url: dst, kind: item.kind, expectedLen: m.expectedBytes, expectedSHA: m.sha256)
                self.setUI(item.id) { p in p.verifying = false; p.done = (err == nil); p.error = err }
            }
        }
    }

    func delete(_ item: DownloadSpec) {
        dlQueue.async {
            let id = item.id
            UserDefaults.standard.set(false, forKey: "dl_wanted_\(id)")
            self.activeTasks.removeValue(forKey: id)?.cancel()
            for u in [self.destURL(for: item), self.partURL(for: id), self.chunkURL(for: id), self.resumeURL(for: id)] { try? self.fm.removeItem(at: u) }
            self.metaMap.removeValue(forKey: id); self.saveState(); self.retries.removeValue(forKey: id)
            self.setUI(id) { p in p = ItemProgress() }
        }
    }
}

extension BGDownloader: URLSessionDownloadDelegate {
    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64, totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
        guard let id = downloadTask.taskDescription else { return }
        dlQueue.async {
            let base = self.baseOffset[id] ?? 0
            let exp = self.metaMap[id]?.expectedBytes ?? -1
            let total = exp > 0 ? exp : (totalBytesExpectedToWrite > 0 ? base + totalBytesExpectedToWrite : 0)
            self.setUI(id) { p in p.written = base + totalBytesWritten; p.total = total; p.active = true; p.paused = false }
        }
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        guard let id = downloadTask.taskDescription, let item = spec(for: id) else { return }
        let chunk = chunkURL(for: id)
        try? fm.removeItem(at: chunk)
        do { try fm.moveItem(at: location, to: chunk) } catch { let msg = error.localizedDescription; dlQueue.async { self.activeTasks.removeValue(forKey: id); self.failLocked(id, msg: "Move failed: \(msg)", wipePart: false) }; return }
        let http = downloadTask.response as? HTTPURLResponse
        let code = http?.statusCode ?? 0
        let cr = DownloadVerify.parseContentRange(http?.value(forHTTPHeaderField: "Content-Range"))
        let etag = http?.value(forHTTPHeaderField: "ETag")
        let respLen = http?.expectedContentLength ?? -1
        dlQueue.async {
            self.activeTasks.removeValue(forKey: id)
            guard code == 200 || code == 206 else {
                try? self.fm.removeItem(at: chunk)
                self.retryLocked(item, code: code, wipePart: code == 416, dropResume: code == 403 || code == 410 || code == 416); return
            }
            let part = self.partURL(for: id)
            var m = self.metaMap[id] ?? DownloadMeta()
            if code == 206 {
                let pSz = DownloadVerify.fileSize(part)
                guard let cr, cr.start == pSz, (m.expectedBytes <= 0 || cr.total == m.expectedBytes), DownloadVerify.append(src: chunk, to: part) else {
                    try? self.fm.removeItem(at: chunk); self.retryLocked(item, code: code, wipePart: true, dropResume: true); return
                }
                try? self.fm.removeItem(at: chunk)
            } else {
                do { try self.commit(src: chunk, to: part) } catch { try? self.fm.removeItem(at: chunk); self.retryLocked(item, code: code, wipePart: false, dropResume: true); return }
                if m.expectedBytes <= 0 && respLen > 0 { m.expectedBytes = respLen }
            }
            if let etag { m.etag = etag }
            m.partBytes = DownloadVerify.fileSize(part); self.metaMap[id] = m; self.saveState()
            let expTotal = cr?.total ?? (m.expectedBytes > 0 ? m.expectedBytes : (code == 200 ? respLen : -1))
            self.setUI(id) { p in p.verifying = true; p.active = false; p.error = nil }
            if let err = self.verifyBody(url: part, kind: item.kind, expectedLen: expTotal, expectedSHA: m.sha256) {
                self.failLocked(id, msg: err, wipePart: true); return
            }
            do { try self.commit(src: part, to: self.destURL(for: item)) } catch { self.failLocked(id, msg: "Commit failed", wipePart: false); return }
            try? self.fm.removeItem(at: self.resumeURL(for: id))
            m.partBytes = 0; m.expectedBytes = DownloadVerify.fileSize(self.destURL(for: item)); self.metaMap[id] = m; self.saveState()
            self.retries[id] = 0; UserDefaults.standard.set(false, forKey: "dl_wanted_\(id)")
            let doneSz = m.expectedBytes
            self.setUI(id) { p in p = ItemProgress(written: doneSz, total: doneSz, active: false, paused: false, verifying: false, done: true, error: nil) }
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let id = task.taskDescription, let error, let item = spec(for: id) else { return }
        let ns = error as NSError
        let code = (task.response as? HTTPURLResponse)?.statusCode ?? 0
        dlQueue.async {
            self.activeTasks.removeValue(forKey: id)
            guard ns.code != NSURLErrorCancelled else { return }
            if code == 403 || code == 410 || code == 416 {
                self.retryLocked(item, code: code, wipePart: code == 416, dropResume: true); return
            }
            if let rData = ns.userInfo[NSURLSessionDownloadTaskResumeData] as? Data, !rData.isEmpty {
                try? rData.write(to: self.resumeURL(for: id), options: .atomic)
                self.retryLocked(item, code: code, wipePart: false, dropResume: false)
            } else {
                self.retryLocked(item, code: code, wipePart: false, dropResume: true)
            }
        }
    }

    func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        DispatchQueue.main.async { self.bgCompletionHandler?(); self.bgCompletionHandler = nil }
    }
}

final class NaKliAppDelegate: NSObject, UIApplicationDelegate {
    func application(_ application: UIApplication, handleEventsForBackgroundURLSession identifier: String, completionHandler: @escaping () -> Void) {
        if identifier == "com.bslop.nakli.bgdl" { BGDownloader.shared.bgCompletionHandler = completionHandler }
    }
}
