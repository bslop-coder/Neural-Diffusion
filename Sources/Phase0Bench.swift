import CoreML
import CoreVideo
import Foundation
import os

struct BenchConfig {
    static let c = 2048
    static let s = 4096
    static let mlp = 5120
    static let ditFlops = 1_065_151_889_408.0
    static let streamFlops = 85_899_345_920.0
}

func availMB() -> Double {
    Double(os_proc_available_memory()) / 1_048_576.0
}

func makePixelBuffer(width: Int, height: Int, format: OSType) throws -> CVPixelBuffer {
    let attrs: [CFString: Any] = [
        kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
        kCVPixelBufferMetalCompatibilityKey: true
    ]
    var pb: CVPixelBuffer?
    let rc = CVPixelBufferCreate(kCFAllocatorDefault, width, height, format, attrs as CFDictionary, &pb)
    guard rc == kCVReturnSuccess, let out = pb else {
        throw NSError(domain: "NaKli", code: Int(rc), userInfo: [NSLocalizedDescriptionKey: "CVPixelBufferCreate failed \(rc)"])
    }
    let elemBytes = (format == kCVPixelFormatType_OneComponent8) ? 1 : 2
    let bpr = CVPixelBufferGetBytesPerRow(out)
    if bpr != width * elemBytes {
        throw NSError(domain: "NaKli", code: -2, userInfo: [NSLocalizedDescriptionKey: "Unpacked row \(bpr) != \(width * elemBytes)"])
    }
    return out
}

func fillHalf(_ pb: CVPixelBuffer, _ fn: (Int) -> Float16) {
    CVPixelBufferLockBaseAddress(pb, [])
    defer { CVPixelBufferUnlockBaseAddress(pb, []) }
    let n = CVPixelBufferGetWidth(pb) * CVPixelBufferGetHeight(pb)
    let ptr = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: Float16.self)
    for i in 0..<n { ptr[i] = fn(i) }
}

func fillInt8(_ pb: CVPixelBuffer, _ fn: (Int) -> Int8) {
    CVPixelBufferLockBaseAddress(pb, [])
    defer { CVPixelBufferUnlockBaseAddress(pb, []) }
    let n = CVPixelBufferGetWidth(pb) * CVPixelBufferGetHeight(pb)
    let ptr = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: Int8.self)
    for i in 0..<n { ptr[i] = fn(i) }
}

func inspectHalf(_ pb: CVPixelBuffer) -> (nan: Int, inf: Int, meanAbs: Double, maxAbs: Double) {
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    let n = CVPixelBufferGetWidth(pb) * CVPixelBufferGetHeight(pb)
    let ptr = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: Float16.self)
    var nan = 0, inf = 0
    var sum = 0.0, mx = 0.0
    for i in 0..<n {
        let v = Double(ptr[i])
        if v.isNaN { nan += 1 }
        else if v.isInfinite { inf += 1 }
        else {
            let a = abs(v)
            sum += a
            if a > mx { mx = a }
        }
    }
    return (nan, inf, sum / Double(max(1, n - nan - inf)), mx)
}

func auditComputePlan(url: URL, computeUnits: MLComputeUnits, functionName: String? = nil) async throws -> String {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = computeUnits
    if let fn = functionName { cfg.functionName = fn }
    let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)
    let fk = functionName ?? "main"
    guard case let .program(prog) = plan.modelStructure, let mainFn = prog.functions[fk] else {
        return "Plan: non-MLProgram (\(fk))"
    }
    var ane = 0, gpu = 0, cpu = 0
    var fallbacks: [String] = []
    for op in mainFn.block.operations {
        guard let usage = plan.deviceUsage(for: op) else { continue }
        switch usage.preferred {
        case .neuralEngine: ane += 1
        case .gpu: gpu += 1; if fallbacks.count < 6 { fallbacks.append("GPU:\(op.operatorName)") }
        case .cpu: cpu += 1; if fallbacks.count < 6 { fallbacks.append("CPU:\(op.operatorName)") }
        @unknown default: break
        }
    }
    let tot = ane + gpu + cpu
    let fb = fallbacks.isEmpty ? "100% ANE" : fallbacks.joined(separator: ",")
    return "Plan \(ane)/\(tot) ANE (gpu=\(gpu) cpu=\(cpu)) [\(fb)]"
}

func shapeNS(_ dims: [Int]) -> [NSNumber] { dims.map { NSNumber(value: $0) } }

func runSyncDiT(url: URL) throws -> String {
    let m0 = availMB()
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .all
    let tLoad = CFAbsoluteTimeGetCurrent()
    let model = try MLModel(contentsOf: url, configuration: cfg)
    let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad) * 1000.0
    let m1 = availMB()
    let xPB = try makePixelBuffer(width: BenchConfig.s, height: BenchConfig.c, format: kCVPixelFormatType_OneComponent16Half)
    let cosPB = try makePixelBuffer(width: BenchConfig.s, height: 64, format: kCVPixelFormatType_OneComponent16Half)
    let sinPB = try makePixelBuffer(width: BenchConfig.s, height: 64, format: kCVPixelFormatType_OneComponent16Half)
    let yPB = try makePixelBuffer(width: BenchConfig.s, height: BenchConfig.c, format: kCVPixelFormatType_OneComponent16Half)
    fillHalf(xPB) { Float16(Float(($0 & 1023) - 512) * 0.002) }
    fillHalf(cosPB) { Float16(cos(Float($0 % BenchConfig.s) * 0.0015)) }
    fillHalf(sinPB) { Float16(sin(Float($0 % BenchConfig.s) * 0.0015)) }
    let s4 = shapeNS([1, BenchConfig.c, 1, BenchConfig.s])
    let sr = shapeNS([1, 1, 64, BenchConfig.s])
    let inp = try MLDictionaryFeatureProvider(dictionary: [
        "x": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: xPB, shape: s4)),
        "cos": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: cosPB, shape: sr)),
        "sin": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: sinPB, shape: sr))
    ])
    let opts = MLPredictionOptions()
    opts.outputBackings = ["y": MLMultiArray(pixelBuffer: yPB, shape: s4)]
    let tw = CFAbsoluteTimeGetCurrent()
    _ = try model.prediction(from: inp, options: opts)
    let warmMs = (CFAbsoluteTimeGetCurrent() - tw) * 1000.0
    var times: [Double] = []
    for _ in 0..<5 {
        let ts = CFAbsoluteTimeGetCurrent()
        _ = try model.prediction(from: inp, options: opts)
        times.append(CFAbsoluteTimeGetCurrent() - ts)
    }
    let m2 = availMB()
    let avgS = times.reduce(0, +) / Double(times.count)
    let minS = times.min() ?? avgS
    let st = inspectHalf(yPB)
    return String(format: "load=%.1fms mem=%.0f->%.0f->%.0fMB warm=%.1fms avg=%.1fms min=%.1fms avg=%.2fT peak=%.2fT nan=%d inf=%d mean=%.4f max=%.3f",
                  loadMs, m0, m1, m2, warmMs, avgS * 1000.0, minS * 1000.0,
                  BenchConfig.ditFlops / (avgS * 1e12), BenchConfig.ditFlops / (minS * 1e12),
                  st.nan, st.inf, st.meanAbs, st.maxAbs)
}

func runSyncStream(url: URL, int8Input: Bool) throws -> String {
    let m0 = availMB()
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .all
    let tLoad = CFAbsoluteTimeGetCurrent()
    let model = try MLModel(contentsOf: url, configuration: cfg)
    let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad) * 1000.0
    let m1 = availMB()
    let wPB0 = try makePixelBuffer(width: BenchConfig.c, height: BenchConfig.mlp, format: kCVPixelFormatType_OneComponent8)
    let wPB1 = try makePixelBuffer(width: BenchConfig.c, height: BenchConfig.mlp, format: kCVPixelFormatType_OneComponent8)
    fillInt8(wPB0) { Int8(($0 & 63) - 32) }
    fillInt8(wPB1) { Int8((($0 + 17) & 63) - 32) }
    let xFmt = int8Input ? kCVPixelFormatType_OneComponent8 : kCVPixelFormatType_OneComponent16Half
    let xPB = try makePixelBuffer(width: BenchConfig.s, height: BenchConfig.c, format: xFmt)
    if int8Input { fillInt8(xPB) { Int8(($0 & 63) - 32) } }
    else { fillHalf(xPB) { Float16(Float(($0 & 63) - 32) * 0.02) } }
    let mmPB = try makePixelBuffer(width: BenchConfig.s, height: BenchConfig.mlp, format: kCVPixelFormatType_OneComponent16Half)
    let sw = shapeNS([1, 1, BenchConfig.mlp, BenchConfig.c])
    let sx = shapeNS([1, 1, BenchConfig.c, BenchConfig.s])
    let sm = shapeNS([1, 1, BenchConfig.mlp, BenchConfig.s])
    let xVal = MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: xPB, shape: sx))
    let inps = try [wPB0, wPB1].map {
        try MLDictionaryFeatureProvider(dictionary: ["w": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: $0, shape: sw)), "x": xVal])
    }
    let opts = MLPredictionOptions()
    opts.outputBackings = ["mm": MLMultiArray(pixelBuffer: mmPB, shape: sm)]
    for i in 0..<3 { _ = try model.prediction(from: inps[i & 1], options: opts) }
    var times: [Double] = []
    for i in 0..<20 {
        let ts = CFAbsoluteTimeGetCurrent()
        _ = try model.prediction(from: inps[i & 1], options: opts)
        times.append(CFAbsoluteTimeGetCurrent() - ts)
    }
    let m2 = availMB()
    let avgS = times.reduce(0, +) / Double(times.count)
    let minS = times.min() ?? avgS
    let st = inspectHalf(mmPB)
    return String(format: "load=%.1fms mem=%.0f->%.0f->%.0fMB avg=%.2fms min=%.2fms avg=%.2fT peak=%.2fT nan=%d inf=%d mean=%.4f max=%.3f",
                  loadMs, m0, m1, m2, avgS * 1000.0, minS * 1000.0,
                  BenchConfig.streamFlops / (avgS * 1e12), BenchConfig.streamFlops / (minS * 1e12),
                  st.nan, st.inf, st.meanAbs, st.maxAbs)
}

func runSyncAnima4(url: URL) throws -> String {
    let flops = 549_755_813_888.0
    let m0 = availMB()
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .all
    let tLoad = CFAbsoluteTimeGetCurrent()
    let model = try MLModel(contentsOf: url, configuration: cfg)
    let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad) * 1000.0
    let m1 = availMB()
    let xPB = try makePixelBuffer(width: 1024, height: 2048, format: kCVPixelFormatType_OneComponent16Half)
    let ctxPB = try makePixelBuffer(width: 512, height: 1024, format: kCVPixelFormatType_OneComponent16Half)
    let cosPB = try makePixelBuffer(width: 1024, height: 64, format: kCVPixelFormatType_OneComponent16Half)
    let sinPB = try makePixelBuffer(width: 1024, height: 64, format: kCVPixelFormatType_OneComponent16Half)
    let modsPB = try makePixelBuffer(width: 2048, height: 36, format: kCVPixelFormatType_OneComponent16Half)
    let yPB = try makePixelBuffer(width: 1024, height: 2048, format: kCVPixelFormatType_OneComponent16Half)
    fillHalf(xPB) { Float16(Float((($0 * 37) & 255) - 128) * 0.005) }
    fillHalf(ctxPB) { Float16(Float((($0 * 19) & 255) - 128) * 0.005) }
    fillHalf(cosPB) { Float16(cos(Float($0 % 1024) * 0.003)) }
    fillHalf(sinPB) { Float16(sin(Float($0 % 1024) * 0.003)) }
    fillHalf(modsPB) { Float16(Float((($0 * 13) & 255) - 128) * 0.0005) }
    let inp = try MLDictionaryFeatureProvider(dictionary: [
        "x": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: xPB, shape: shapeNS([1, 2048, 1, 1024]))),
        "ctx": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: ctxPB, shape: shapeNS([1, 1024, 1, 512]))),
        "cos": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: cosPB, shape: shapeNS([1, 1, 64, 1024]))),
        "sin": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: sinPB, shape: shapeNS([1, 1, 64, 1024]))),
        "mods": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: modsPB, shape: shapeNS([1, 1, 36, 2048])))
    ])
    let opts = MLPredictionOptions()
    opts.outputBackings = ["y": MLMultiArray(pixelBuffer: yPB, shape: shapeNS([1, 2048, 1, 1024]))]
    let tw = CFAbsoluteTimeGetCurrent()
    _ = try model.prediction(from: inp, options: opts)
    let warmMs = (CFAbsoluteTimeGetCurrent() - tw) * 1000.0
    var times: [Double] = []
    for _ in 0..<5 {
        let ts = CFAbsoluteTimeGetCurrent()
        _ = try model.prediction(from: inp, options: opts)
        times.append(CFAbsoluteTimeGetCurrent() - ts)
    }
    let m2 = availMB()
    let avgS = times.reduce(0, +) / Double(times.count)
    let minS = times.min() ?? avgS
    let st = inspectHalf(yPB)
    let est8 = avgS * 7.0 * 8.0
    return String(format: "load=%.1fms mem=%.0f->%.0f->%.0fMB warm=%.1fms avg=%.1fms min=%.1fms avg=%.2fT peak=%.2fT est512_8st=%.2fs nan=%d inf=%d mean=%.4f",
                  loadMs, m0, m1, m2, warmMs, avgS * 1000.0, minS * 1000.0, flops / (avgS * 1e12), flops / (minS * 1e12), est8, st.nan, st.inf, st.meanAbs)
}

func runSyncFastPath(url: URL, kind: Int) throws -> String {
    let flops = kind >= 2 ? 274_877_906_944.0 : 137_438_953_472.0
    let outN = kind >= 2 ? 2048 : 8192
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .all
    let tLoad = CFAbsoluteTimeGetCurrent()
    let model = try MLModel(contentsOf: url, configuration: cfg)
    let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad) * 1000.0
    let xI8 = kind == 0 || kind == 1
    let xPB = try makePixelBuffer(width: 4096, height: 2048, format: xI8 ? kCVPixelFormatType_OneComponent8 : kCVPixelFormatType_OneComponent16Half)
    if xI8 { fillInt8(xPB) { Int8(($0 & 63) - 32) } }
    else { fillHalf(xPB) { Float16(Float(($0 & 63) - 32) * 0.02) } }
    let sx = shapeNS(kind == 3 ? [1, 2048, 1, 4096] : [1, 1, 2048, 4096])
    let sm = shapeNS(kind == 3 ? [1, outN, 1, 4096] : [1, 1, outN, 4096])
    let mmPB = try makePixelBuffer(width: 4096, height: outN, format: kCVPixelFormatType_OneComponent16Half)
    let xVal = MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: xPB, shape: sx))
    var inps: [MLDictionaryFeatureProvider] = []
    if kind == 0 {
        let w0 = try makePixelBuffer(width: 2048, height: 8192, format: kCVPixelFormatType_OneComponent8)
        let w1 = try makePixelBuffer(width: 2048, height: 8192, format: kCVPixelFormatType_OneComponent8)
        fillInt8(w0) { Int8(($0 & 63) - 32) }
        fillInt8(w1) { Int8((($0 + 17) & 63) - 32) }
        let sw = shapeNS([1, 1, 8192, 2048])
        inps = try [w0, w1].map { try MLDictionaryFeatureProvider(dictionary: ["w": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: $0, shape: sw)), "x": xVal]) }
    } else {
        inps = [try MLDictionaryFeatureProvider(dictionary: ["x": xVal])]
    }
    let opts = MLPredictionOptions()
    opts.outputBackings = ["mm": MLMultiArray(pixelBuffer: mmPB, shape: sm)]
    for i in 0..<3 { _ = try model.prediction(from: inps[i % inps.count], options: opts) }
    var times: [Double] = []
    for i in 0..<20 {
        let ts = CFAbsoluteTimeGetCurrent()
        _ = try model.prediction(from: inps[i % inps.count], options: opts)
        times.append(CFAbsoluteTimeGetCurrent() - ts)
    }
    let avgS = times.reduce(0, +) / Double(times.count)
    let minS = times.min() ?? avgS
    let st = inspectHalf(mmPB)
    return String(format: "load=%.1fms avg=%.2fms min=%.2fms avg=%.2fT peak=%.2fT nan=%d inf=%d mean=%.4f",
                  loadMs, avgS * 1000.0, minS * 1000.0, flops / (avgS * 1e12), flops / (minS * 1e12), st.nan, st.inf, st.meanAbs)
}

func runAnimaBlk(url: URL, nb: Int, s: Int) throws -> String {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine
    let tLoad = CFAbsoluteTimeGetCurrent()
    let model = try MLModel(contentsOf: url, configuration: cfg)
    let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad) * 1000.0
    let xPB = try makePixelBuffer(width: s, height: 2048, format: kCVPixelFormatType_OneComponent16Half)
    let yPB = try makePixelBuffer(width: s, height: 2048, format: kCVPixelFormatType_OneComponent16Half)
    let ctxPB = try makePixelBuffer(width: 128, height: 1024, format: kCVPixelFormatType_OneComponent16Half)
    let cosPB = try makePixelBuffer(width: s, height: 64, format: kCVPixelFormatType_OneComponent16Half)
    let sinPB = try makePixelBuffer(width: s, height: 64, format: kCVPixelFormatType_OneComponent16Half)
    fillHalf(xPB) { Float16(Float(($0 & 63) - 32) * 0.02) }
    fillHalf(ctxPB) { Float16(Float(($0 & 63) - 32) * 0.02) }
    fillHalf(cosPB) { _ in Float16(1.0) }
    fillHalf(sinPB) { _ in Float16(0.0) }
    let emb = try MLMultiArray(shape: shapeNS([1, 2048, 1, 1]), dataType: .float16)
    let ep = emb.dataPointer.assumingMemoryBound(to: Float16.self)
    for i in 0..<2048 { ep[i] = Float16(Float((i & 31) - 16) * 0.02) }
    let inp = try MLDictionaryFeatureProvider(dictionary: [
        "x": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: xPB, shape: shapeNS([1, 2048, 1, s]))),
        "emb": MLFeatureValue(multiArray: emb),
        "ctx": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: ctxPB, shape: shapeNS([1, 1024, 1, 128]))),
        "cos": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: cosPB, shape: shapeNS([1, 64, 1, s]))),
        "sin": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: sinPB, shape: shapeNS([1, 64, 1, s]))),
    ])
    let opts = MLPredictionOptions()
    opts.outputBackings = ["y": MLMultiArray(pixelBuffer: yPB, shape: shapeNS([1, 2048, 1, s]))]
    for _ in 0..<2 { _ = try model.prediction(from: inp, options: opts) }
    var times: [Double] = []
    for _ in 0..<8 {
        let ts = CFAbsoluteTimeGetCurrent()
        _ = try model.prediction(from: inp, options: opts)
        times.append(CFAbsoluteTimeGetCurrent() - ts)
    }
    let avgMs = (times.reduce(0, +) / Double(times.count)) * 1000.0
    let perBlk = avgMs / Double(nb)
    let stepS = perBlk * 28.0 / 1000.0
    let st = inspectHalf(yPB)
    return String(format: "load=%.1fms blk=%.2fms 28blk=%.2fs/step 8st=%.1fs nan=%d inf=%d mean=%.4f",
                  loadMs, perBlk, stepS, stepS * 8.0, st.nan, st.inf, st.meanAbs)
}


func runMFBlk(url: URL, fn: String, s: Int, ctxLen: Int = 512) throws -> String {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine
    cfg.functionName = fn
    let tLoad = CFAbsoluteTimeGetCurrent()
    let model = try MLModel(contentsOf: url, configuration: cfg)
    let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad) * 1000.0
    let xPB = try makePixelBuffer(width: s, height: 2048, format: kCVPixelFormatType_OneComponent16Half)
    let yPB = try makePixelBuffer(width: s, height: 2048, format: kCVPixelFormatType_OneComponent16Half)
    let ctxPB = try makePixelBuffer(width: ctxLen, height: 1024, format: kCVPixelFormatType_OneComponent16Half)
    let cosPB = try makePixelBuffer(width: s, height: 64, format: kCVPixelFormatType_OneComponent16Half)
    let sinPB = try makePixelBuffer(width: s, height: 64, format: kCVPixelFormatType_OneComponent16Half)
    fillHalf(xPB) { Float16(Float(($0 & 63) - 32) * 0.02) }
    fillHalf(ctxPB) { Float16(Float(($0 & 63) - 32) * 0.02) }
    fillHalf(cosPB) { _ in Float16(1.0) }
    fillHalf(sinPB) { _ in Float16(0.0) }
    let emb = try MLMultiArray(shape: shapeNS([1, 2048, 1, 1]), dataType: .float16)
    let ep = emb.dataPointer.assumingMemoryBound(to: Float16.self)
    for i in 0..<2048 { ep[i] = Float16(Float((i & 31) - 16) * 0.02) }
    let lora = try MLMultiArray(shape: shapeNS([1, 6144, 1, 1]), dataType: .float16)
    let lp = lora.dataPointer.assumingMemoryBound(to: Float16.self)
    for i in 0..<6144 { lp[i] = Float16(Float((i & 31) - 16) * 0.01) }
    let inp = try MLDictionaryFeatureProvider(dictionary: [
        "x": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: xPB, shape: shapeNS([1, 2048, 1, s]))),
        "emb": MLFeatureValue(multiArray: emb),
        "lora": MLFeatureValue(multiArray: lora),
        "ctx": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: ctxPB, shape: shapeNS([1, 1024, 1, ctxLen]))),
        "cos": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: cosPB, shape: shapeNS([1, 64, 1, s]))),
        "sin": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: sinPB, shape: shapeNS([1, 64, 1, s]))),
    ])
    let opts = MLPredictionOptions()
    opts.outputBackings = ["y": MLMultiArray(pixelBuffer: yPB, shape: shapeNS([1, 2048, 1, s]))]
    for _ in 0..<2 { _ = try model.prediction(from: inp, options: opts) }
    var times: [Double] = []
    for _ in 0..<6 {
        let ts = CFAbsoluteTimeGetCurrent()
        _ = try model.prediction(from: inp, options: opts)
        times.append(CFAbsoluteTimeGetCurrent() - ts)
    }
    let avgMs = (times.reduce(0, +) / Double(times.count)) * 1000.0
    let stepS = avgMs * 28.0 / 1000.0
    let st = inspectHalf(yPB)
    return String(format: "%@ load=%.1fms blk=%.2fms 28blk=%.2fs/st 8st=%.1fs nan=%d inf=%d mean=%.4f",
                  fn, loadMs, avgMs, stepS, stepS * 8.0, st.nan, st.inf, st.meanAbs)
}


func footprintMB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size) / 4
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    guard kr == KERN_SUCCESS else { return -1 }
    return Double(info.phys_footprint) / 1_048_576.0
}

enum NaKliLog {
    private static let lock = NSLock()
    private static let fmt = ISO8601DateFormatter()
    static var url: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("nakli.log")
    }
    static func write(_ msg: String) {
        lock.lock(); defer { lock.unlock() }
        guard let data = "[\(fmt.string(from: Date()))] \(msg)\n".data(using: .utf8) else { return }
        let u = url, fm = FileManager.default
        if let sz = (try? fm.attributesOfItem(atPath: u.path)[.size] as? Int), sz > 262_144 {
            try? data.write(to: u, options: .atomic)
            return
        }
        if fm.fileExists(atPath: u.path), let fh = try? FileHandle(forWritingTo: u) {
            fh.seekToEndOfFile()
            fh.write(data)
            try? fh.synchronize()
            try? fh.close()
        } else {
            try? data.write(to: u, options: .atomic)
        }
    }
    static func tail(_ lines: Int = 80) -> String {
        guard let s = try? String(contentsOf: url, encoding: .utf8) else { return "(empty)" }
        return s.split(separator: "\n", omittingEmptySubsequences: false).suffix(lines).joined(separator: "\n")
    }
}


func runLoRABlk(url: URL, fn: String, s: Int, ctxLen: Int = 512, r: Int = 32) throws -> String {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine
    cfg.functionName = fn
    let tLoad = CFAbsoluteTimeGetCurrent()
    let model = try MLModel(contentsOf: url, configuration: cfg)
    let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad) * 1000.0
    let xPB = try makePixelBuffer(width: s, height: 2048, format: kCVPixelFormatType_OneComponent16Half)
    let yPB = try makePixelBuffer(width: s, height: 2048, format: kCVPixelFormatType_OneComponent16Half)
    let ctxPB = try makePixelBuffer(width: ctxLen, height: 1024, format: kCVPixelFormatType_OneComponent16Half)
    let cosPB = try makePixelBuffer(width: s, height: 64, format: kCVPixelFormatType_OneComponent16Half)
    let sinPB = try makePixelBuffer(width: s, height: 64, format: kCVPixelFormatType_OneComponent16Half)
    fillHalf(xPB) { Float16(Float(($0 & 63) - 32) * 0.02) }
    fillHalf(ctxPB) { Float16(Float(($0 & 63) - 32) * 0.02) }
    fillHalf(cosPB) { _ in Float16(1.0) }
    fillHalf(sinPB) { _ in Float16(0.0) }
    let emb = try MLMultiArray(shape: shapeNS([1, 2048, 1, 1]), dataType: .float16)
    let ep = emb.dataPointer.assumingMemoryBound(to: Float16.self)
    for i in 0..<2048 { ep[i] = Float16(Float((i & 31) - 16) * 0.02) }
    let lora = try MLMultiArray(shape: shapeNS([1, 6144, 1, 1]), dataType: .float16)
    let lp = lora.dataPointer.assumingMemoryBound(to: Float16.self)
    for i in 0..<6144 { lp[i] = Float16(Float((i & 31) - 16) * 0.01) }
    let slots: [(String, Int, Int)] = [
        ("sq", 2048, 2048), ("sk", 2048, 2048), ("sv", 2048, 2048), ("so", 2048, 2048),
        ("cq", 2048, 2048), ("ck", 1024, 2048), ("cv", 1024, 2048), ("co", 2048, 2048),
        ("fc1", 2048, 8192), ("fc2", 8192, 2048),
    ]
    var dict: [String: Any] = [
        "x": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: xPB, shape: shapeNS([1, 2048, 1, s]))),
        "emb": MLFeatureValue(multiArray: emb),
        "lora": MLFeatureValue(multiArray: lora),
        "ctx": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: ctxPB, shape: shapeNS([1, 1024, 1, ctxLen]))),
        "cos": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: cosPB, shape: shapeNS([1, 64, 1, s]))),
        "sin": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: sinPB, shape: shapeNS([1, 64, 1, s]))),
    ]
    var arrs: [(MLMultiArray, MLMultiArray, Int, Int)] = []
    for (nm, cin, cout) in slots {
        let a = try MLMultiArray(shape: shapeNS([1, 1, r, cin]), dataType: .float16)
        let b = try MLMultiArray(shape: shapeNS([1, 1, cout, r]), dataType: .float16)
        memset(a.dataPointer, 0, r * cin * 2); memset(b.dataPointer, 0, cout * r * 2)
        dict["la_\(nm)"] = MLFeatureValue(multiArray: a); dict["lb_\(nm)"] = MLFeatureValue(multiArray: b)
        arrs.append((a, b, cin, cout))
    }
    let inp = try MLDictionaryFeatureProvider(dictionary: dict)
    let opts = MLPredictionOptions()
    opts.outputBackings = ["y": MLMultiArray(pixelBuffer: yPB, shape: shapeNS([1, 2048, 1, s]))]
    _ = try model.prediction(from: inp, options: opts)
    let zSt = inspectHalf(yPB)
    for (k, t) in arrs.enumerated() {
        let ap = t.0.dataPointer.assumingMemoryBound(to: Float16.self)
        let bp = t.1.dataPointer.assumingMemoryBound(to: Float16.self)
        for i in 0..<(r * t.2) { ap[i] = Float16(Float(((i + k * 5) & 31) - 16) * 0.002) }
        for i in 0..<(t.3 * r) { bp[i] = Float16(Float(((i + k * 3) & 31) - 16) * 0.002) }
    }
    for _ in 0..<2 { _ = try model.prediction(from: inp, options: opts) }
    var times: [Double] = []
    for _ in 0..<6 {
        let ts = CFAbsoluteTimeGetCurrent()
        _ = try model.prediction(from: inp, options: opts)
        times.append(CFAbsoluteTimeGetCurrent() - ts)
    }
    let avgMs = (times.reduce(0, +) / Double(times.count)) * 1000.0
    let st = inspectHalf(yPB)
    return String(format: "%@ load=%.1fms blk=%.2fms 28blk=%.2fs/st 8st=%.1fs zMean=%.4f lMean=%.4f nan=%d inf=%d",
                  fn, loadMs, avgMs, avgMs * 28.0 / 1000.0, avgMs * 28.0 * 8.0 / 1000.0, zSt.meanAbs, st.meanAbs, st.nan, st.inf)
}

struct SysMem {
    let freeMB: Double
    let inactiveMB: Double
    let wireMB: Double
    let compMB: Double
    let usedMB: Double
    let dtAvailMB: Double
    var text: String {
        String(format: "dtA=%.0f sysU=%.0f(w=%.0f c=%.0f) fp=%.0f appF=%.0f",
               dtAvailMB, usedMB, wireMB, compMB, footprintMB(), availMB())
    }
}

func sysMem() -> SysMem {
    let phys = ProcessInfo.processInfo.physicalMemory
    let host = mach_host_self()
    defer { mach_port_deallocate(mach_task_self_, host) }
    var st = vm_statistics64()
    var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &st) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            host_statistics64(host, HOST_VM_INFO64, $0, &count)
        }
    }
    var ps: vm_size_t = 0
    guard kr == KERN_SUCCESS, host_page_size(host, &ps) == KERN_SUCCESS else {
        return SysMem(freeMB: -1, inactiveMB: -1, wireMB: -1, compMB: -1, usedMB: -1, dtAvailMB: -1)
    }
    let mb = Double(ps) / 1_048_576.0
    let usedPg = max(0, Int(st.internal_page_count) - Int(st.purgeable_count) + Int(st.wire_count) + Int(st.compressor_page_count))
    let usedBytes = UInt64(usedPg) * UInt64(ps)
    var dtAv = phys > usedBytes ? phys - usedBytes : 0
    let procAv = UInt64(os_proc_available_memory())
    if procAv > 0 { dtAv = min(dtAv, procAv) }
    return SysMem(freeMB: Double(st.free_count + st.speculative_count) * mb, inactiveMB: Double(st.inactive_count) * mb, wireMB: Double(st.wire_count) * mb, compMB: Double(st.compressor_page_count) * mb, usedMB: Double(usedBytes) / 1_048_576.0, dtAvailMB: Double(dtAv) / 1_048_576.0)
}

final class MemPressure {
    private var src: DispatchSourceMemoryPressure?
    private let lock = NSLock()
    private var level = "Norm"
    var current: String { lock.lock(); defer { lock.unlock() }; return level }
    var isElevated: Bool { current != "Norm" }
    init() {
        let s = DispatchSource.makeMemoryPressureSource(eventMask: [.normal, .warning, .critical], queue: DispatchQueue.global(qos: .utility))
        s.setEventHandler { [weak self] in
            guard let self, let s = self.src else { return }
            let ev = s.data
            let next = ev.contains(.critical) ? "Crit" : (ev.contains(.warning) ? "Warn" : "Norm")
            self.lock.lock(); self.level = next; self.lock.unlock()
            NaKliLog.write("PRESSURE \(next) \(sysMem().text)")
        }
        s.resume()
        self.src = s
    }
    deinit { src?.cancel() }
}

func makeDiagIO(s: Int, chunk: Int, hasLoRA: Bool, ctxLen: Int = 512, r: Int = 32) throws -> (inp: MLDictionaryFeatureProvider, opts: MLPredictionOptions, yPB: CVPixelBuffer) {
    let xPB = try makePixelBuffer(width: s, height: 2048, format: kCVPixelFormatType_OneComponent16Half)
    let yPB = try makePixelBuffer(width: s, height: 2048, format: kCVPixelFormatType_OneComponent16Half)
    let ctxPB = try makePixelBuffer(width: ctxLen, height: 1024, format: kCVPixelFormatType_OneComponent16Half)
    let cosPB = try makePixelBuffer(width: s, height: 64, format: kCVPixelFormatType_OneComponent16Half)
    let sinPB = try makePixelBuffer(width: s, height: 64, format: kCVPixelFormatType_OneComponent16Half)
    fillHalf(xPB) { Float16(Float(($0 & 63) - 32) * 0.02) }
    fillHalf(ctxPB) { Float16(Float(($0 & 63) - 32) * 0.02) }
    fillHalf(cosPB) { _ in Float16(1.0) }
    fillHalf(sinPB) { _ in Float16(0.0) }
    let emb = try MLMultiArray(shape: shapeNS([1, 2048, 1, 1]), dataType: .float16)
    let ep = emb.dataPointer.assumingMemoryBound(to: Float16.self)
    for i in 0..<2048 { ep[i] = Float16(Float((i & 31) - 16) * 0.02) }
    let lora = try MLMultiArray(shape: shapeNS([1, 6144, 1, 1]), dataType: .float16)
    let lp = lora.dataPointer.assumingMemoryBound(to: Float16.self)
    for i in 0..<6144 { lp[i] = Float16(Float((i & 31) - 16) * 0.01) }
    var dict: [String: Any] = [
        "x": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: xPB, shape: shapeNS([1, 2048, 1, s]))),
        "emb": MLFeatureValue(multiArray: emb),
        "lora": MLFeatureValue(multiArray: lora),
        "ctx": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: ctxPB, shape: shapeNS([1, 1024, 1, ctxLen]))),
        "cos": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: cosPB, shape: shapeNS([1, 64, 1, s]))),
        "sin": MLFeatureValue(multiArray: MLMultiArray(pixelBuffer: sinPB, shape: shapeNS([1, 64, 1, s]))),
    ]
    if hasLoRA {
        var za: [String: MLMultiArray] = [:], zb: [String: MLMultiArray] = [:]
        for (nm, cin, cout) in LoRAInfo.slots {
            let a = try MLMultiArray(shape: shapeNS([1, 1, r, cin]), dataType: .float16)
            let b = try MLMultiArray(shape: shapeNS([1, 1, cout, r]), dataType: .float16)
            memset(a.dataPointer, 0, r * cin * 2); memset(b.dataPointer, 0, cout * r * 2)
            za[nm] = a; zb[nm] = b
        }
        for k in 0..<chunk {
            for (nm, _, _) in LoRAInfo.slots {
                dict["la_b\(k)_\(nm)"] = MLFeatureValue(multiArray: za[nm]!)
                dict["lb_b\(k)_\(nm)"] = MLFeatureValue(multiArray: zb[nm]!)
            }
        }
    }
    let opts = MLPredictionOptions()
    opts.outputBackings = ["y": MLMultiArray(pixelBuffer: yPB, shape: shapeNS([1, 2048, 1, s]))]
    return (try MLDictionaryFeatureProvider(dictionary: dict), opts, yPB)
}

func runDiagPkg(url: URL, name: String, s: Int, chunk: Int, hasLoRA: Bool) throws -> String {
    let m0 = sysMem()
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine
    let tl0 = CFAbsoluteTimeGetCurrent()
    let model = try MLModel(contentsOf: url, configuration: cfg)
    let loadMs = (CFAbsoluteTimeGetCurrent() - tl0) * 1000.0
    let m1 = sysMem()
    let io = try makeDiagIO(s: s, chunk: chunk, hasLoRA: hasLoRA)
    let tf0 = CFAbsoluteTimeGetCurrent()
    _ = try model.prediction(from: io.inp, options: io.opts)
    let firstMs = (CFAbsoluteTimeGetCurrent() - tf0) * 1000.0
    let m2 = sysMem()
    _ = try model.prediction(from: io.inp, options: io.opts)
    var times: [Double] = []
    for _ in 0..<5 {
        let ts = CFAbsoluteTimeGetCurrent()
        _ = try model.prediction(from: io.inp, options: io.opts)
        times.append(CFAbsoluteTimeGetCurrent() - ts)
    }
    let avgMs = (times.reduce(0, +) / Double(times.count)) * 1000.0
    let blkMs = avgMs / Double(chunk)
    let st = inspectHalf(io.yPB)
    return String(format: "%@ load=%.0fms(%.0f/b) p1=%.0fms blk=%.2fms 8st=%.1fs | dLoad=%.0f(w%.0f) dExec=%.0f(w%.0f) | nan=%d inf=%d mean=%.4f",
                  name, loadMs, loadMs / Double(chunk), firstMs, blkMs, blkMs * 28.0 * 8.0 / 1000.0,
                  m1.usedMB - m0.usedMB, m1.wireMB - m0.wireMB, m2.usedMB - m1.usedMB, m2.wireMB - m1.wireMB,
                  st.nan, st.inf, st.meanAbs)
}

func runMemProbe(url: URL, name: String, s: Int, chunk: Int, hasLoRA: Bool, maxModels: Int, log: @escaping (String) -> Void) {
    let mp = MemPressure()
    let m0 = sysMem()
    log("BASE \(name) \(m0.text) p=\(mp.current)")
    let io: (inp: MLDictionaryFeatureProvider, opts: MLPredictionOptions, yPB: CVPixelBuffer)
    do { io = try makeDiagIO(s: s, chunk: chunk, hasLoRA: hasLoRA) }
    catch { log("ERR io: \(error.localizedDescription)"); return }
    var models: [MLModel] = []
    var loadMsSum = 0.0
    for i in 1...maxModels {
        if mp.isElevated { log("STOP pressure=\(mp.current) at n=\(i - 1)"); break }
        let pre = sysMem()
        if pre.freeMB > 0 && pre.freeMB < 300 && pre.compMB > 2500 {
            log("STOP lowSysF n=\(i - 1) \(pre.text)"); break
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        do {
            let t0 = CFAbsoluteTimeGetCurrent()
            let m = try MLModel(contentsOf: url, configuration: cfg)
            let lm = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            loadMsSum += lm
            models.append(m)
            _ = try m.prediction(from: io.inp, options: io.opts)
            let post = sysMem()
            let blk = i * chunk
            let perB = (post.usedMB - m0.usedMB) / Double(blk)
            if i == 1 || i == 2 || i % 4 == 0 || blk >= 20 || mp.isElevated {
                log(String(format: "n=%d(%db) lm=%.0fms dU=%+.0f(%.0f/b) dW=%+.0f dC=%+.0f %@ p=%@",
                           i, blk, lm, post.usedMB - m0.usedMB, perB, post.wireMB - m0.wireMB,
                           post.compMB - m0.compMB, post.text, mp.current))
            }
        } catch {
            log("STOP err n=\(i): \(error.localizedDescription)"); break
        }
    }
    let cnt = models.count
    models.removeAll()
    usleep(300_000)
    let end = sysMem()
    let avgLM = cnt > 0 ? loadMsSum / Double(cnt) : 0
    log(String(format: "DONE %@ loaded=%d(%db) avgLoad=%.0fms(%.0f/b) end %@", name, cnt, cnt * chunk, avgLM, avgLM / Double(chunk), end.text))
}

func fillArr(_ shape: [Int], _ v: Float16) throws -> MLMultiArray {
    let a = try MLMultiArray(shape: shapeNS(shape), dataType: .float16)
    let p = a.dataPointer.assumingMemoryBound(to: Float16.self)
    for i in 0..<a.count { p[i] = v }
    return a
}

func runK2Pkg(url: URL, name: String, s: Int, isDyn: Bool) throws -> String {
    let D = 6144, HID = 16384
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine
    let m0 = sysMem()
    let tl0 = CFAbsoluteTimeGetCurrent()
    var model: MLModel? = try MLModel(contentsOf: url, configuration: cfg)
    let loadMs = (CFAbsoluteTimeGetCurrent() - tl0) * 1000.0
    let m1 = sysMem()
    var firstMs = 0.0, avgMs = 0.0
    var nanC = 0, infC = 0, meanAbs = 0.0
    var m2 = m1
    try autoreleasepool {
        if isDyn {
            let x = try fillArr([1, D, s], Float16(0.02))
            let w1 = try fillArr([1, HID, D], Float16(0.005))
            let w3 = try fillArr([1, HID, D], Float16(0.005))
            let w2 = try fillArr([1, D, HID], Float16(0.005))
            let inp = try MLDictionaryFeatureProvider(dictionary: ["x": x, "w1": w1, "w3": w3, "w2": w2])
            let tf0 = CFAbsoluteTimeGetCurrent()
            let o1 = try model!.prediction(from: inp)
            firstMs = (CFAbsoluteTimeGetCurrent() - tf0) * 1000.0
            m2 = sysMem()
            _ = try model!.prediction(from: inp)
            var ts: [Double] = []
            for _ in 0..<3 {
                let t = CFAbsoluteTimeGetCurrent()
                _ = try model!.prediction(from: inp)
                ts.append(CFAbsoluteTimeGetCurrent() - t)
            }
            avgMs = (ts.reduce(0, +) / Double(ts.count)) * 1000.0
            if let y = o1.featureValue(for: "y")?.multiArrayValue {
                let p = y.dataPointer.assumingMemoryBound(to: Float16.self)
                let cnt = y.count; var sum = 0.0
                for i in 0..<cnt {
                    let f = Double(p[i])
                    if f.isNaN { nanC += 1 } else if f.isInfinite { infC += 1 } else { sum += abs(f) }
                }
                meanAbs = sum / Double(max(1, cnt - nanC - infC))
            }
        } else {
            let xPB = try makePixelBuffer(width: s, height: D, format: kCVPixelFormatType_OneComponent16Half)
            let yPB = try makePixelBuffer(width: s, height: D, format: kCVPixelFormatType_OneComponent16Half)
            fillHalf(xPB) { Float16(Double(($0 & 15) - 7) * 0.03) }
            let xArr = MLMultiArray(pixelBuffer: xPB, shape: shapeNS([1, D, 1, s]))
            let dict: [String: Any] = name == "k2o_mlp_only" ? ["x": xArr] : [
                "x": xArr,
                "ps": try fillArr([1, D, 1, 1], 1.0), "sh": try fillArr([1, D, 1, 1], 0.0),
                "pg": try fillArr([1, D, 1, 1], 1.0), "qs": try fillArr([1, D, 1, 1], 1.0),
                "qsh": try fillArr([1, D, 1, 1], 0.0), "qg": try fillArr([1, D, 1, 1], 1.0),
                "cos": try fillArr([1, 64, 1, s], 1.0), "sin": try fillArr([1, 64, 1, s], 0.0),
            ]
            let inp = try MLDictionaryFeatureProvider(dictionary: dict)
            let opts = MLPredictionOptions()
            opts.outputBackings = ["y": MLMultiArray(pixelBuffer: yPB, shape: shapeNS([1, D, 1, s]))]
            let tf0 = CFAbsoluteTimeGetCurrent()
            _ = try model!.prediction(from: inp, options: opts)
            firstMs = (CFAbsoluteTimeGetCurrent() - tf0) * 1000.0
            m2 = sysMem()
            _ = try model!.prediction(from: inp, options: opts)
            var ts: [Double] = []
            for _ in 0..<5 {
                let t = CFAbsoluteTimeGetCurrent()
                _ = try model!.prediction(from: inp, options: opts)
                ts.append(CFAbsoluteTimeGetCurrent() - t)
            }
            avgMs = (ts.reduce(0, +) / Double(ts.count)) * 1000.0
            let st = inspectHalf(yPB)
            nanC = st.nan; infC = st.inf; meanAbs = st.meanAbs
        }
    }
    model = nil
    usleep(200_000)
    let tw0 = CFAbsoluteTimeGetCurrent()
    let mW = try MLModel(contentsOf: url, configuration: cfg)
    let wLoadMs = (CFAbsoluteTimeGetCurrent() - tw0) * 1000.0
    _ = mW
    return String(format: "%@ l=%.0fms wl=%.0fms p1=%.0fms blk=%.1fms 8st=%.1fs | dL=%.0f(w%.0f) dE=%.0f(w%.0f) | nan=%d inf=%d mean=%.4f",
                  name, loadMs, wLoadMs, firstMs, avgMs, avgMs * 28.0 * 8.0 / 1000.0,
                  m1.usedMB - m0.usedMB, m1.wireMB - m0.wireMB, m2.usedMB - m1.usedMB, m2.wireMB - m1.wireMB,
                  nanC, infC, meanAbs)
}
