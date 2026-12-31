import Foundation
import UIKit

enum FlowSampler: String, CaseIterable, Identifiable {
    case euler = "Euler"
    case eulerA = "Euler a"
    case dpm2m = "DPM++ 2M"
    case heun = "Heun"
    var id: String { rawValue }
    var shortName: String {
        switch self {
        case .euler: return "euler"
        case .eulerA: return "euler_a"
        case .dpm2m: return "dpm2m"
        case .heun: return "heun"
        }
    }

    static func run(
        sampler: FlowSampler,
        lat: inout [Float],
        sigmas: [Float],
        seed: UInt64,
        isCancelled: () -> Bool,
        onStepStart: (Int, Int) -> Void,
        eval: (Int, Float, [Float], Bool) throws -> ([Float], Double),
        onStepEnd: (Int, Int, Double, Double) -> Void
    ) throws -> Double {
        let steps = max(0, sigmas.count - 1)
        var tCPU = 0.0
        var prevD: [Float]? = nil
        var prevH: Float? = nil
        for i in 0..<steps {
            if isCancelled() { throw NSError(domain: "NaKli.Gen", code: -1, userInfo: [NSLocalizedDescriptionKey: "Cancelled"]) }
            onStepStart(i, steps)
            let ts0 = CFAbsoluteTimeGetCurrent()
            let t = sigmas[i], tn = sigmas[i + 1], dt = tn - t
            let (v, c1) = try eval(i, t, lat, i == 0)
            var sCPU = c1
            let tc = CFAbsoluteTimeGetCurrent()
            switch sampler {
            case .euler:
                for j in 0..<lat.count { lat[j] += dt * v[j] }
            case .eulerA:
                if tn <= 1e-6 {
                    for j in 0..<lat.count { lat[j] += dt * v[j] }
                } else {
                    let r = 0.5 * (t - tn) / max(t, 1e-6)
                    let td = tn * (1.0 - r)
                    let cx = (1.0 - tn) / max(1.0 - td, 1e-6)
                    let nStd = sqrt(max(0.0, tn * tn - (cx * td) * (cx * td)))
                    let z = AnimaMath.gaussian(count: lat.count, seed: seed &+ UInt64(i + 1) &* 0x9E3779B97F4A7C15)
                    let dtd = td - t
                    for j in 0..<lat.count { lat[j] = cx * (lat[j] + dtd * v[j]) + nStd * z[j] }
                }
            case .dpm2m:
                let dCur = zip(lat, v).map { $0 - t * $1 }
                if t > 0.9999 || tn <= 1e-6 {
                    for j in 0..<lat.count { lat[j] += dt * v[j] }
                    prevD = nil; prevH = nil
                } else {
                    let l0 = log(max(1.0 - t, 1e-5) / max(t, 1e-5))
                    let l1 = log(max(1.0 - tn, 1e-5) / max(tn, 1e-5))
                    let h = l1 - l0
                    if let pd = prevD, let ph = prevH, abs(h) > 1e-6 {
                        let rr = ph / h, w = 1.0 / (2.0 * rr)
                        let sRat = tn / max(t, 1e-6)
                        let aCoef = (1.0 - tn) * (1.0 - exp(-h))
                        for j in 0..<lat.count {
                            let dm = (1.0 + w) * dCur[j] - w * pd[j]
                            lat[j] = sRat * lat[j] + aCoef * dm
                        }
                    } else {
                        for j in 0..<lat.count { lat[j] += dt * v[j] }
                    }
                    prevD = dCur; prevH = h
                }
            case .heun:
                if tn <= 1e-6 {
                    for j in 0..<lat.count { lat[j] += dt * v[j] }
                } else {
                    var xp = lat
                    for j in 0..<lat.count { xp[j] += dt * v[j] }
                    sCPU += CFAbsoluteTimeGetCurrent() - tc
                    if isCancelled() { throw NSError(domain: "NaKli.Gen", code: -1, userInfo: [NSLocalizedDescriptionKey: "Cancelled"]) }
                    let (v2, c2) = try eval(i, tn, xp, false)
                    sCPU += c2
                    let tc2 = CFAbsoluteTimeGetCurrent()
                    let hdt = 0.5 * dt
                    for j in 0..<lat.count { lat[j] += hdt * (v[j] + v2[j]) }
                    sCPU += CFAbsoluteTimeGetCurrent() - tc2
                    let stepSec = CFAbsoluteTimeGetCurrent() - ts0
                    tCPU += sCPU
                    onStepEnd(i, steps, stepSec, sCPU)
                    continue
                }
            }
            sCPU += CFAbsoluteTimeGetCurrent() - tc
            tCPU += sCPU
            onStepEnd(i, steps, CFAbsoluteTimeGetCurrent() - ts0, sCPU)
        }
        return tCPU
    }
}

struct GenRequest {
    var prompt: String
    var negative: String = ""
    var width: Int = 512
    var height: Int = 512
    var steps: Int = 8
    var cfg: Float = 1.0
    var shift: Float = 3.0
    var seed: UInt64 = 42
    var sampler: FlowSampler = .euler
    var loras: [LoRASlotConfig] = []
}

struct GenResult {
    var image: UIImage
    var pngURL: URL
    var report: String
}

protocol DiffusionBackend: AnyObject {
    var backendID: String { get }
    func clearCache(_ reason: String)
    func generate(_ req: GenRequest, pool: ANEResidencyPool, isCancelled: () -> Bool, onStatus: (String) -> Void) throws -> GenResult
}

final class GenerationEngine {
    let pool = ANEResidencyPool()
    private var backend: DiffusionBackend
    private var memObs: NSObjectProtocol?

    init(backend: DiffusionBackend) {
        self.backend = backend
        memObs = NotificationCenter.default.addObserver(forName: UIApplication.didReceiveMemoryWarningNotification, object: nil, queue: nil) { [weak self] _ in
            self?.pool.handleMemoryWarning()
        }
    }

    deinit { if let o = memObs { NotificationCenter.default.removeObserver(o) } }

    var activeID: String { backend.backendID }

    func switchBackend(_ next: DiffusionBackend) {
        guard next.backendID != backend.backendID else { return }
        backend.clearCache("backend_switch")
        pool.clear("backend_switch")
        backend = next
    }

    func clearCache(_ reason: String = "manual") {
        backend.clearCache(reason)
        pool.clear(reason)
    }

    func generate(_ req: GenRequest, isCancelled: () -> Bool, onStatus: (String) -> Void) throws -> GenResult {
        try backend.generate(req, pool: pool, isCancelled: isCancelled, onStatus: onStatus)
    }
}
