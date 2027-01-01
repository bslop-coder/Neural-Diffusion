import CoreML
import Foundation
import UIKit

enum ANECacheMode: String { case resident, partial, onDemand }

enum ANEStage: String {
    case textEncoder = "TE"
    case dit = "DiT"
    case vae = "VAE"
}

final class ANEResidencyPool {
    private let lock = NSLock()
    private let prefetchQ = DispatchQueue(label: "nakli.ane.prefetch", qos: .userInitiated)
    private let evictQ = DispatchQueue(label: "nakli.ane.evict", qos: .utility)
    private let pressure = MemPressure()
    private let physTotalMB = Double(ProcessInfo.processInfo.physicalMemory) / 1_048_576.0

    private var desc: ModelDescriptor?
    private var watermark = 0
    private var mode: ANECacheMode = .resident
    private var slots: [Int: MLModel] = [:]
    private var inFlight: [Int: DispatchSemaphore] = [:]
    private var errors: [Int: Error] = [:]
    private var passLoadSec = 0.0
    private var passWaitSec = 0.0
    private var passStreamed = 0
    private var unwiredSlots = Set<Int>()
    private var measuring = false
    private var measureEndIdx = -1
    private var measureCount = 0
    private var measureBaseWire = 0.0

    var currentID: String { lock.lock(); defer { lock.unlock() }; return desc?.id ?? "" }
    var currentWatermark: Int { lock.lock(); defer { lock.unlock() }; return watermark }
    var currentMode: String { lock.lock(); defer { lock.unlock() }; return mode.rawValue }
    var pressureLevel: String { pressure.current }

    private static let osTag: String = {
        ProcessInfo.processInfo.operatingSystemVersionString.replacingOccurrences(of: " ", with: "_")
    }()

    private static func fnv64(_ s: String) -> String {
        var h: UInt64 = 14695981039346656037
        for b in s.utf8 { h ^= UInt64(b); h = h &* 1099511628211 }
        return String(h, radix: 16)
    }

    private func warmKey(_ d: ModelDescriptor, _ bi: Int) -> String {
        let dir = d.assets["dit_stem"]?.deletingLastPathComponent().path ?? d.bucket
        return "nakli.c.\(Self.osTag).\(Self.fnv64(dir)).\(d.id).\(d.blockNames[bi])"
    }

    private func execKey(_ d: ModelDescriptor) -> String { "nakli.dexec.\(Self.osTag).\(d.id)" }

    private func effectiveExecMB(_ d: ModelDescriptor) -> Double {
        if let v = UserDefaults.standard.object(forKey: execKey(d)) as? Double, v >= 30.0 && v <= 900.0 { return v }
        return d.execReserveMB
    }

    private func osFloorMB() -> Double { max(1200.0, physTotalMB * 0.16) }

    private func maxPinnedCount(_ d: ModelDescriptor, execMB: Double, total: Int) -> Int {
        guard !d.blockBytes.isEmpty else { return total }
        let avgBMB = (Double(d.totalBytes) / Double(d.blockBytes.count)) / 1_048_576.0
        let perChunk = execMB + avgBMB
        if perChunk <= 0 { return total }
        let safeTotal = Int((physTotalMB * 0.66 - 1050.0) / perChunk)
        return safeTotal >= total ? total : max(1, safeTotal - 2)
    }

    private func hasBudget(unwiredCount: Int, nextMB: Double, execMB: Double, isTail: Bool, isLast: Bool) -> Bool {
        if pressure.isElevated { return false }
        let m = sysMem()
        if m.dtAvailMB < 0 { return true }
        let projExec = (Double(unwiredCount) + 1.0) * execMB
        let rotMB = isLast ? 0.0 : (isTail ? (nextMB + execMB) : (nextMB + execMB) * 2.0)
        let need = projExec + rotMB
        let wireOK = (m.wireMB + need) < (physTotalMB * 0.70)
        let dtOK = m.dtAvailMB > (need + osFloorMB())
        return wireOK && dtOK
    }

    func acquireStage(_ stage: ANEStage, reserveMB: Double) {
        lock.lock()
        let cur = sysMem()
        let headroom = cur.dtAvailMB >= 0 ? cur.dtAvailMB : physTotalMB
        if (!pressure.isElevated && headroom >= reserveMB) || slots.isEmpty {
            lock.unlock(); return
        }
        var drop: [MLModel] = []
        let sorted = slots.keys.sorted(by: >)
        var freedMB = 0.0
        for bi in sorted {
            if !pressure.isElevated && (headroom + freedMB >= reserveMB) { break }
            if let m = slots.removeValue(forKey: bi) {
                drop.append(m); unwiredSlots.remove(bi)
                freedMB += Double(desc?.blockBytes[bi] ?? 80_000_000) / 1_048_576.0
                if bi < watermark { watermark = bi }
            }
        }
        let wm = watermark
        lock.unlock()
        if !drop.isEmpty {
            var tmp = drop; drop.removeAll()
            evictQ.sync { tmp.removeAll() }
            NaKliLog.write(String(format: "STAGE %@ evicted %.0fMB wm=%d %@", stage.rawValue, freedMB, wm, sysMem().text))
        }
    }

    private func loadOne(_ d: ModelDescriptor, _ bi: Int, onStatus: (String) -> Void) throws -> MLModel {
        let u = try AnimaAssets.compiledModel(stem: d.blockNames[bi], assets: d.assets, cacheBucket: d.cacheBucket, onStatus: onStatus)
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        if let fn = d.functionName { cfg.functionName = fn }
        if d.family == "krea2" {
            let tl0 = CFAbsoluteTimeGetCurrent()
            NaKliLog.write("LOAD1 start \(d.blockNames[bi]) fp=\(Int(footprintMB())) \(sysMem().text)")
            let lm = try MLModel(contentsOf: u, configuration: cfg)
            NaKliLog.write(String(format: "LOAD1 done %@ %.0fms fp=%d %@", d.blockNames[bi], (CFAbsoluteTimeGetCurrent() - tl0) * 1000.0, Int(footprintMB()), sysMem().text))
            return lm
        }
        return try MLModel(contentsOf: u, configuration: cfg)
    }

    private func warmMissing(_ d: ModelDescriptor, isCancelled: () -> Bool, onStatus: (String) -> Void) throws {
        let ud = UserDefaults.standard
        let dir = d.assets["dit_stem"]?.deletingLastPathComponent().path ?? d.bucket
        NaKliLog.write("PATH \(d.id) os=\(Self.osTag) dir=\(dir)")
        var missing = (0..<d.blockNames.count).filter { !ud.bool(forKey: warmKey(d, $0)) }
        if d.family == "krea2" {
            let prio = [2, 8, 6, 27, 1]
            missing.sort { (prio.firstIndex(of: $0) ?? 999) * 100 + $0 < (prio.firstIndex(of: $1) ?? 999) * 100 + $1 }
        }
        if missing.isEmpty { return }
        let t0 = CFAbsoluteTimeGetCurrent()
        for bi in missing {
            if isCancelled() { throw NSError(domain: "NaKli.Gen", code: -1, userInfo: [NSLocalizedDescriptionKey: "Cancelled"]) }
            onStatus("Specializing ANE \(bi + 1)/\(d.blockNames.count) (\(d.blockNames[bi]))...")
            let tb0 = CFAbsoluteTimeGetCurrent()
            try autoreleasepool {
                let m = try loadOne(d, bi, onStatus: onStatus)
                _ = m
            }
            let ms = (CFAbsoluteTimeGetCurrent() - tb0) * 1000.0
            ud.set(true, forKey: warmKey(d, bi))
            NaKliLog.write(String(format: "WARM %@ b%02d/%d %.0fms %@", d.id, bi + 1, d.blockNames.count, ms, sysMem().text))
        }
        NaKliLog.write(String(format: "WARM DONE %@ %.1fs (%d blk)", d.id, CFAbsoluteTimeGetCurrent() - t0, missing.count))
        let ts0 = CFAbsoluteTimeGetCurrent(), d0 = sysMem().dtAvailMB; var prev = d0, stable = 0
        for step in 0..<30 {
            if isCancelled() { throw NSError(domain: "NaKli.Gen", code: -1, userInfo: [NSLocalizedDescriptionKey: "Cancelled"]) }
            onStatus("Settling ANE memory...")
            Thread.sleep(forTimeInterval: 0.5)
            let cur = sysMem().dtAvailMB
            if cur < 0 { prev = cur; break }
            stable = abs(cur - prev) <= 48.0 ? stable + 1 : 0
            prev = cur
            if step >= 8 && (cur >= physTotalMB * 0.65 || stable >= 4) { break }
        }
        NaKliLog.write(String(format: "SETTLE dtA=%.0f->%.0fMB %.1fs", d0, prev, CFAbsoluteTimeGetCurrent() - ts0))
    }

    func prepare(_ d: ModelDescriptor, isCancelled: () -> Bool, onStatus: (String) -> Void) throws -> (hit: Bool, loadSec: Double, wm: Int, total: Int) {
        let n = d.blockNames.count
        lock.lock()
        let same = desc?.id == d.id && desc?.blockNames == d.blockNames
        if same && watermark == n && (0..<n).allSatisfy({ slots[$0] != nil }) { lock.unlock(); return (true, 0.0, watermark, n) }
        var oldDrop: [MLModel] = []
        if !same { oldDrop = Array(slots.values); slots.removeAll(); unwiredSlots.removeAll(); errors.removeAll(); watermark = 0; measuring = false; desc = d }
        let startWm = watermark
        let missingPinned = same && startWm > 0 ? (0..<startWm).filter { slots[$0] == nil }.count : 0
        lock.unlock()
        if !oldDrop.isEmpty { evictQ.sync { oldDrop.removeAll() } }
        try warmMissing(d, isCancelled: isCancelled, onStatus: onStatus)
        let execMB = effectiveExecMB(d), cap = maxPinnedCount(d, execMB: execMB, total: n), t0 = CFAbsoluteTimeGetCurrent()
        var wm = 0, loadedAny = false, stopped = false
        for bi in 0..<n {
            if isCancelled() { throw NSError(domain: "NaKli.Gen", code: -1, userInfo: [NSLocalizedDescriptionKey: "Cancelled"]) }
            lock.lock(); let exists = slots[bi] != nil; lock.unlock()
            if exists && bi < startWm { wm = bi + 1; continue }
            let bMB = Double(d.blockBytes[bi]) / 1_048_576.0
            lock.lock(); let unw = (0..<wm).filter { unwiredSlots.contains($0) }.count; lock.unlock()
            if bi >= cap || !hasBudget(unwiredCount: unw, nextMB: bMB, execMB: execMB, isTail: bi >= n - 2, isLast: bi >= n - 1) {
                let md: ANECacheMode = wm > 0 ? .partial : .onDemand
                lock.lock(); mode = md; watermark = wm; lock.unlock()
                if loadedAny || startWm == 0 || !same || missingPinned > 0 {
                    NaKliLog.write(String(format: "BUDGET mode=%@ wm=%d/%d cap=%d exec=%.0f unw=%d %@ p=%@", md.rawValue, wm, n, cap, execMB, unw, sysMem().text, pressure.current))
                }
                stopped = true; break
            }
            if !exists {
                onStatus("Loading \(bi + 1)/\(n) (\(d.blockNames[bi]))...")
                let m = try loadOne(d, bi, onStatus: onStatus)
                lock.lock(); slots[bi] = m; unwiredSlots.insert(bi); lock.unlock(); loadedAny = true
            }
            wm = bi + 1; lock.lock(); watermark = wm; lock.unlock()
        }
        if !stopped {
            let finalMode: ANECacheMode = wm >= n ? .resident : (wm > 0 ? .partial : .onDemand)
            lock.lock(); mode = finalMode; lock.unlock()
            if wm >= n { NaKliLog.write(String(format: "BUDGET mode=resident wm=%d/%d exec=%.0f %@", wm, n, execMB, sysMem().text)) }
        }
        let hit = same && startWm > 0 && missingPinned == 0 && !loadedAny
        return (hit, hit ? 0.0 : (CFAbsoluteTimeGetCurrent() - t0), wm, n)
    }

    private func kickPrefetch(_ bi: Int) {
        lock.lock()
        guard let d = desc, bi >= 0 && bi < d.blockNames.count, slots[bi] == nil, inFlight[bi] == nil else {
            lock.unlock(); return
        }
        let sem = DispatchSemaphore(value: 0)
        inFlight[bi] = sem
        let myID = d.id
        lock.unlock()
        prefetchQ.async {
            let t0 = CFAbsoluteTimeGetCurrent()
            var loaded: MLModel?
            var err: Error?
            do { loaded = try self.loadOne(d, bi, onStatus: { _ in }) }
            catch { err = error }
            let dt = CFAbsoluteTimeGetCurrent() - t0
            self.lock.lock()
            let same = self.desc?.id == myID
            if same {
                if let m = loaded { self.slots[bi] = m; self.unwiredSlots.insert(bi); self.passLoadSec += dt; self.passStreamed += 1 }
                if let e = err { self.errors[bi] = e }
            }
            self.inFlight.removeValue(forKey: bi)
            self.lock.unlock()
            sem.signal()
            if !same, let m = loaded { self.evictQ.async { _ = m } }
        }
    }

    private func evictAbove(except keepA: Int, _ keepB: Int) {
        lock.lock()
        let wm = watermark
        var drop: [MLModel] = []
        for k in Array(slots.keys) where k >= wm && k != keepA && k != keepB {
            if let m = slots.removeValue(forKey: k) { drop.append(m); unwiredSlots.remove(k) }
        }
        lock.unlock()
        if !drop.isEmpty {
            var tmp = drop; drop.removeAll()
            evictQ.async { tmp.removeAll() }
        }
    }

    func beginPass() {
        lock.lock(); passLoadSec = 0; passWaitSec = 0; passStreamed = 0
        let wmNow = watermark, total = desc?.blockNames.count ?? 0
        let canM = desc != nil && wmNow >= 2 && (0..<wmNow).allSatisfy { unwiredSlots.contains($0) }
        let endI = wmNow >= total ? total - 1 : wmNow - 3
        measuring = canM && endI >= 1; measureEndIdx = endI; measureCount = endI + 1; lock.unlock()
        if canM && endI >= 1 { let w0 = sysMem().wireMB; lock.lock(); measureBaseWire = w0; lock.unlock() }
    }

    func passStats() -> (loadSec: Double, waitSec: Double, streamed: Int) {
        lock.lock(); defer { lock.unlock() }; return (passLoadSec, passWaitSec, passStreamed)
    }

    func withBlock(_ bi: Int, _ body: (MLModel) throws -> Void) throws {
        lock.lock()
        let wm = watermark, total = desc?.blockNames.count ?? 0
        var m = slots[bi]
        var sem = inFlight[bi]
        lock.unlock()
        if m == nil {
            if sem == nil { kickPrefetch(bi); lock.lock(); sem = inFlight[bi]; lock.unlock() }
            let tw = CFAbsoluteTimeGetCurrent()
            sem?.wait()
            let wdt = CFAbsoluteTimeGetCurrent() - tw
            lock.lock()
            passWaitSec += wdt
            m = slots[bi]
            let err = errors.removeValue(forKey: bi)
            lock.unlock()
            if let e = err { throw e }
        }
        guard let model = m else {
            throw NSError(domain: "NaKli.Pool", code: -1, userInfo: [NSLocalizedDescriptionKey: "Block \(bi) load failed"])
        }
        if wm < total {
            let lead = max(0, wm - 2)
            if sysMem().wireMB > physTotalMB * 0.76 { lock.lock(); let w0 = watermark; var dr: [MLModel] = []; for k in Array(slots.keys) where k >= w0 && k != bi { if let x = slots.removeValue(forKey: k) { dr.append(x); unwiredSlots.remove(k) } }; lock.unlock(); if !dr.isEmpty { evictQ.sync { dr.removeAll() } } }
            if bi == lead && wm > 0 { kickPrefetch(wm) }
            else if bi >= lead && bi + 1 < total {
                let nextIdx = max(wm, bi + 1)
                evictAbove(except: bi, nextIdx)
                kickPrefetch(nextIdx)
            }
        }
        try body(model)
        lock.lock(); unwiredSlots.remove(bi)
        let doLog = measuring && bi == measureEndIdx; let bWire = measureBaseWire, mCnt = measureCount, dOpt = desc
        if doLog { measuring = false }; lock.unlock()
        if doLog, let d = dOpt, mCnt > 0 {
            let dw = sysMem().wireMB - bWire; let per = dw / Double(mCnt)
            if per >= 30.0 && per <= 900.0 {
                UserDefaults.standard.set(per, forKey: execKey(d))
                NaKliLog.write(String(format: "DEXEC %@ %.0fMB/ch (cnt=%d dw=%.0f est=%.0f)", d.id, per, mCnt, dw, d.execReserveMB))
            }
        }
        if bi == total - 1 && wm < total { evictAbove(except: -1, -1) }
    }

    func handleMemoryWarning() {
        lock.lock()
        let had = !slots.isEmpty
        let mid = desc?.id ?? ""
        var drop: [MLModel] = []
        if watermark > 0 {
            let step = max(1, (4 + (desc?.chunkSize ?? 1) - 1) / (desc?.chunkSize ?? 1))
            watermark = max(0, watermark - step)
            let nw = watermark
            for k in Array(slots.keys) where k >= nw {
                if let m = slots.removeValue(forKey: k) { drop.append(m); unwiredSlots.remove(k) }
            }
        }
        let nw = watermark
        lock.unlock()
        if !drop.isEmpty {
            var tmp = drop; drop.removeAll()
            evictQ.async { tmp.removeAll() }
        }
        if had { NaKliLog.write("POOL memWarning id=\(mid) wm=\(nw) \(sysMem().text)") }
    }

    func clear(_ reason: String) {
        lock.lock()
        let had = !slots.isEmpty
        var drop = Array(slots.values)
        slots.removeAll(); unwiredSlots.removeAll(); errors.removeAll(); desc = nil; watermark = 0; measuring = false
        lock.unlock()
        if !drop.isEmpty {
            evictQ.sync { drop.removeAll() }
        }
        if had { NaKliLog.write("POOL clear (\(reason)) \(sysMem().text)") }
    }
}
