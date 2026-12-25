import CoreML
import Foundation
import UIKit

final class BlockStreamer {
    private let lock = NSLock()
    private let prefetchQ = DispatchQueue(label: "nakli.prefetch", qos: .userInitiated)
    private let evictQ = DispatchQueue(label: "nakli.evict", qos: .utility)

    private var key = ""
    private var names: [String] = []
    private var assets: [String: URL] = [:]
    private var cacheBucket = ""
    private var functionName: String?
    private var maxResident = 28
    private var pinned = 28
    private var slots: [Int: MLModel] = [:]
    private var inFlight: [Int: DispatchSemaphore] = [:]
    private var errors: [Int: Error] = [:]

    private var passLoadSec = 0.0
    private var passWaitSec = 0.0
    private var passStreamed = 0

    func currentKey() -> String { lock.lock(); defer { lock.unlock() }; return key }
    func currentMax() -> Int { lock.lock(); defer { lock.unlock() }; return maxResident }
    func currentPinned() -> Int { lock.lock(); defer { lock.unlock() }; return pinned }

    private static func prefKey(_ k: String) -> String { "nakli.stream.\(k)" }

    func savedMax(for k: String, fallback: Int) -> Int {
        let v = UserDefaults.standard.integer(forKey: Self.prefKey(k))
        return v >= 4 ? min(v, fallback) : fallback
    }

    func prepare(key newKey: String, names newNames: [String], assets newAssets: [String: URL],
                 cacheBucket bucket: String, functionName fn: String?, defaultMax: Int,
                 isCancelled: () -> Bool, onStatus: (String) -> Void) throws -> (hit: Bool, loadSec: Double, maxRes: Int, pinned: Int) {
        let effMax = min(newNames.count, savedMax(for: newKey, fallback: defaultMax))
        let effPin = effMax >= newNames.count ? newNames.count : max(0, effMax - 2)
        lock.lock()
        let isHit = key == newKey && names == newNames && pinned == effPin && (0..<effPin).allSatisfy { slots[$0] != nil }
        if isHit {
            let m = maxResident, p = pinned
            lock.unlock()
            return (true, 0.0, m, p)
        }
        let drop = Array(slots.values)
        slots.removeAll(); errors.removeAll()
        key = newKey; names = newNames; assets = newAssets; cacheBucket = bucket; functionName = fn
        maxResident = effMax; pinned = effPin
        lock.unlock()
        if !drop.isEmpty { evictQ.sync { _ = drop.count } }
        let t0 = CFAbsoluteTimeGetCurrent()
        for bi in 0..<effPin {
            if isCancelled() { throw NSError(domain: "NaKli.Gen", code: -1, userInfo: [NSLocalizedDescriptionKey: "Cancelled"]) }
            onStatus("Loading \(bi + 1)/\(effPin) (\(newNames[bi]))...")
            let m = try loadOne(index: bi, assets: newAssets, bucket: bucket, fn: fn, names: newNames, onStatus: onStatus)
            lock.lock(); slots[bi] = m; lock.unlock()
        }
        return (false, CFAbsoluteTimeGetCurrent() - t0, effMax, effPin)
    }

    private func loadOne(index bi: Int, assets a: [String: URL], bucket: String, fn: String?, names n: [String], onStatus: (String) -> Void) throws -> MLModel {
        let u = try AnimaAssets.compiledModel(stem: n[bi], assets: a, cacheBucket: bucket, onStatus: onStatus)
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        if let f = fn { cfg.functionName = f }
        return try MLModel(contentsOf: u, configuration: cfg)
    }

    private func kickPrefetch(_ bi: Int) {
        lock.lock()
        guard bi >= 0 && bi < names.count, slots[bi] == nil, inFlight[bi] == nil else { lock.unlock(); return }
        let sem = DispatchSemaphore(value: 0)
        inFlight[bi] = sem
        let a = assets, b = cacheBucket, f = functionName, n = names, myKey = key
        lock.unlock()
        prefetchQ.async {
            let t0 = CFAbsoluteTimeGetCurrent()
            var loaded: MLModel?
            var err: Error?
            do { loaded = try self.loadOne(index: bi, assets: a, bucket: b, fn: f, names: n, onStatus: { _ in }) }
            catch { err = error }
            let dt = CFAbsoluteTimeGetCurrent() - t0
            self.lock.lock()
            let same = self.key == myKey
            if same {
                if let m = loaded { self.slots[bi] = m; self.passLoadSec += dt; self.passStreamed += 1 }
                if let e = err { self.errors[bi] = e }
            }
            self.inFlight.removeValue(forKey: bi)
            self.lock.unlock()
            sem.signal()
            if !same, let m = loaded { self.evictQ.async { _ = m } }
        }
    }

    private func evictUnpinned(except keepA: Int, _ keepB: Int) {
        lock.lock()
        let pin = pinned
        var drop: [MLModel] = []
        for k in Array(slots.keys) where k >= pin && k != keepA && k != keepB {
            if let m = slots.removeValue(forKey: k) { drop.append(m) }
        }
        lock.unlock()
        if !drop.isEmpty { evictQ.async { _ = drop.count } }
    }

    func beginPass() {
        lock.lock(); passLoadSec = 0; passWaitSec = 0; passStreamed = 0; lock.unlock()
    }

    func passStats() -> (loadSec: Double, waitSec: Double, streamed: Int) {
        lock.lock(); defer { lock.unlock() }; return (passLoadSec, passWaitSec, passStreamed)
    }

    func withBlock(_ bi: Int, _ body: (MLModel) throws -> Void) throws {
        lock.lock()
        let pin = pinned, total = names.count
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
            throw NSError(domain: "NaKli.Stream", code: -1, userInfo: [NSLocalizedDescriptionKey: "Failed to load block \(bi)"])
        }
        if pin < total {
            let lead = max(0, pin - 2)
            if bi == lead { kickPrefetch(pin) }
            else if bi >= lead && bi + 1 < total {
                let nextIdx = max(pin, bi + 1)
                evictUnpinned(except: bi, nextIdx)
                kickPrefetch(nextIdx)
            }
        }
        try body(model)
        if bi == total - 1 && pin < total { evictUnpinned(except: -1, -1) }
    }

    func handleMemoryWarning(persist: Bool = true) {
        lock.lock()
        let curKey = key
        let had = !slots.isEmpty
        var drop: [MLModel] = []
        if persist && !curKey.isEmpty && maxResident > 4 {
            let nextMax = max(4, maxResident - 4)
            let nextPin = max(0, nextMax - 2)
            maxResident = nextMax; pinned = nextPin
            UserDefaults.standard.set(nextMax, forKey: Self.prefKey(curKey))
            for k in Array(slots.keys) where k >= nextPin {
                if let m = slots.removeValue(forKey: k) { drop.append(m) }
            }
        } else {
            drop = Array(slots.values); slots.removeAll(); key = ""; errors.removeAll()
        }
        let nm = maxResident, np = pinned
        lock.unlock()
        if !drop.isEmpty { evictQ.async { _ = drop.count } }
        if had { NaKliLog.write("STREAM memWarning key=\(curKey) max=\(nm) pin=\(np) free=\(Int(availMB())) fp=\(Int(footprintMB()))") }
    }

    func clear(_ reason: String) {
        lock.lock()
        let had = !slots.isEmpty
        let drop = Array(slots.values)
        slots.removeAll(); errors.removeAll(); key = ""
        lock.unlock()
        if !drop.isEmpty { evictQ.sync { _ = drop.count } }
        if had { NaKliLog.write("CACHE clear (\(reason)) free=\(Int(availMB())) fp=\(Int(footprintMB()))") }
    }
}
