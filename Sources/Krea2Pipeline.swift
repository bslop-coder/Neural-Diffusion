import CoreML
import Foundation
import UIKit

enum Krea2Assets {
    static let blockNames = (0..<28).map { String(format: "krea2_b%02d", $0) }
    static let auxKeys = ["qwen3vl_embed_tokens.bin", "qwen3vl_tokenizer.json", "krea2_text_fusion", "krea2_tmod", "krea2_stem", "krea2_head"] + (0..<6).map { "qwen3vl_c\($0)" }
    static func ensureDir() { try? FileManager.default.createDirectory(at: AnimaAssets.rootDir(bucket: "Krea2"), withIntermediateDirectories: true) }
    static func scan() -> [String: URL] { AnimaAssets.scan(bucket: "Krea2") }
    static func findVAE(in own: [String: URL]) -> (URL, [String: URL], String)? {
        if let u = own["vae_dec_512"] { return (u, own, "Krea2") }
        let mf = AnimaAssets.scan(bucket: "AnimaMF")
        if let u = mf["vae_dec_512"] { return (u, mf, "AnimaMF") }
        let a5 = AnimaAssets.scan(bucket: "Anima512")
        if let u = a5["vae_dec_512"] { return (u, a5, "Anima512") }
        return nil
    }
    static func status() -> BucketStatus {
        let own = scan(), cov = blockNames.filter { own[$0] != nil }.count
        let missAux = auxKeys.filter { own[$0] == nil }, hasVAE = findVAE(in: own) != nil
        let ready = cov == 28 && missAux.isEmpty && hasVAE
        let summary = ready ? "Krea2: ready (28 blk · s4736)" : (own.isEmpty ? "Krea2: empty" : "Krea2: \(cov)/28 blk -\(missAux.count)aux\(hasVAE ? "" : " -vae")")
        return BucketStatus(bucket: "Krea2", chunkCount: cov, coveredBlocks: cov, hasStem: own["krea2_stem"] != nil, hasHead: own["krea2_head"] != nil, missingShared: hasVAE ? [] : ["vae_dec_512"], ready: ready, summary: summary)
    }
}

enum Krea2Math {
    static let promptPrefix = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
    static let promptSuffix = "<|im_end|>\n<|im_start|>assistant\n"

    static func rope1D(seqLen: Int, dim: Int = 128, theta: Double = 5_000_000.0) throws -> (MLMultiArray, MLMultiArray) {
        let half = dim / 2, freqs = (0..<half).map { Float(1.0 / pow(theta, Double(2 * $0) / Double(dim))) }
        let sh: [NSNumber] = [1, 1, NSNumber(value: half), NSNumber(value: seqLen)]
        let c = try MLMultiArray(shape: sh, dataType: .float16), s = try MLMultiArray(shape: sh, dataType: .float16)
        let scC = c.strides[2].intValue, scT = c.strides[3].intValue, ssC = s.strides[2].intValue, ssT = s.strides[3].intValue
        let cp = c.dataPointer.assumingMemoryBound(to: Float16.self), sp = s.dataPointer.assumingMemoryBound(to: Float16.self)
        for k in 0..<half {
            let f = freqs[k]
            for t in 0..<seqLen { let a = Float(t) * f; cp[k * scC + t * scT] = Float16(cos(a)); sp[k * ssC + t * ssT] = Float16(sin(a)) }
        }
        return (c, s)
    }

    static func rope3D(hp: Int, wp: Int, tlen: Int, padImgSeq: Int = 4096, theta: Double = 1000.0) throws -> (MLMultiArray, MLMultiArray) {
        let realS = hp * wp, imgS = max(realS, padImgSeq), tot = imgS + tlen
        let sh: [NSNumber] = [1, 1, 64, NSNumber(value: tot)]
        let c = try MLMultiArray(shape: sh, dataType: .float16), s = try MLMultiArray(shape: sh, dataType: .float16)
        let scC = c.strides[2].intValue, scT = c.strides[3].intValue, ssC = s.strides[2].intValue, ssT = s.strides[3].intValue
        let cp = c.dataPointer.assumingMemoryBound(to: Float16.self), sp = s.dataPointer.assumingMemoryBound(to: Float16.self)
        for k in 0..<64 { for t in 0..<tot { cp[k * scC + t * scT] = 1; sp[k * ssC + t * ssT] = 0 } }
        let fy = (0..<24).map { Float(1.0 / pow(theta, Double(2 * $0) / 48.0)) }
        let fx = (0..<24).map { Float(1.0 / pow(theta, Double(2 * $0) / 48.0)) }
        for pos in 0..<imgS {
            let py = pos < realS ? Float(pos / wp) : Float(hp + 16), px = pos < realS ? Float(pos % wp) : Float(wp + 16)
            for k in 0..<24 {
                let ay = py * fy[k], ax = px * fx[k]
                cp[(16 + k) * scC + pos * scT] = Float16(cos(ay)); sp[(16 + k) * ssC + pos * ssT] = Float16(sin(ay))
                cp[(40 + k) * scC + pos * scT] = Float16(cos(ax)); sp[(40 + k) * ssC + pos * ssT] = Float16(sin(ax))
            }
        }
        return (c, s)
    }

    static func tEmbVec(_ sigma: Float) throws -> MLMultiArray {
        let a = try MLMultiArray(shape: [1, 256, 1, 1], dataType: .float16)
        let sc = a.strides[1].intValue, p = a.dataPointer.assumingMemoryBound(to: Float16.self), t = sigma * 1000.0
        for i in 0..<128 {
            let f = exp(-log(Float(10_000.0)) * Float(i) / 128.0) * t
            p[i * sc] = Float16(cos(f)); p[(128 + i) * sc] = Float16(sin(f))
        }
        return a
    }

    static func patchify(_ src: [Float], lh: Int, lw: Int, padToSeq: Int = 4096) throws -> MLMultiArray {
        let hp = lh / 2, wp = lw / 2, realS = hp * wp, sq = max(realS, padToSeq)
        let a = try MLMultiArray(shape: [1, 64, 1, NSNumber(value: sq)], dataType: .float16)
        let sC = a.strides[1].intValue, sS = a.strides[3].intValue, p = a.dataPointer.assumingMemoryBound(to: Float16.self)
        for c in 0..<16 {
            let cb = c * lh * lw
            for m in 0..<2 { for n in 0..<2 {
                let db = ((c * 2 + m) * 2 + n) * sC
                for py in 0..<hp {
                    let sr = cb + (py * 2 + m) * lw + n, tr = py * wp
                    for px in 0..<wp { p[db + (tr + px) * sS] = Float16(src[sr + px * 2]) }
                }
                if sq > realS { for t in realS..<sq { p[db + t * sS] = 0 } }
            } }
        }
        return a
    }

    static func unpatchify(_ a: MLMultiArray, lh: Int, lw: Int) -> [Float] {
        let hp = lh / 2, wp = lw / 2
        let sC = a.strides[1].intValue, sS = a.strides[3].intValue, p = a.dataPointer.assumingMemoryBound(to: Float16.self)
        var out = [Float](repeating: 0, count: 16 * lh * lw)
        for c in 0..<16 {
            let cb = c * lh * lw
            for p1 in 0..<2 { for p2 in 0..<2 {
                let sb = ((c * 2 + p1) * 2 + p2) * sC
                for py in 0..<hp {
                    let tr = py * wp, dr = cb + (py * 2 + p1) * lw + p2
                    for px in 0..<wp { out[dr + px * 2] = Float(p[sb + (tr + px) * sS]) }
                }
            } }
        }
        return out
    }
}

private struct K2TextEntry {
    let ctx: MLMultiArray
    let validTxt: Int
    let validEnc: Int
    let rawUser: Int
    let tTxt: Int
    let tEnc: Int
}

final class Krea2Pipeline: DiffusionBackend {
    var backendID: String { "krea2" }
    private let kRes: Float = 4.0
    private let imgSeq = 4096
    private let kDim = 6144
    private let teTaps = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]
    private var ctxCache: [String: K2TextEntry] = [:]
    private let cacheLock = NSLock()
    private var cachedKey = ""
    private var cachedStem: MLModel?
    private var cachedHead: MLModel?
    private var cachedTMod: MLModel?
    private var cachedPing: (MLMultiArray, MLMultiArray)?
    private var cachedOut27: MLMultiArray?

    func clearCache(_ reason: String = "manual") {
        cacheLock.lock()
        cachedKey = ""; cachedStem = nil; cachedHead = nil; cachedTMod = nil
        cachedPing = nil; cachedOut27 = nil
        if reason != "switch" { ctxCache.removeAll() }
        cacheLock.unlock()
    }

    private func thermStr() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "Cool"
        case .fair: return "Warm"
        case .serious: return "Hot"
        case .critical: return "Crit"
        @unknown default: return "?"
        }
    }

    private func err(_ msg: String) -> NSError {
        NSError(domain: "NaKli.Krea2", code: -1, userInfo: [NSLocalizedDescriptionKey: msg])
    }

    private func loadModel(stem: String, assets: [String: URL], cacheBucket: String = "Krea2", onStatus: (String) -> Void) throws -> MLModel {
        let u = try AnimaAssets.compiledModel(stem: stem, assets: assets, cacheBucket: cacheBucket, onStatus: onStatus)
        let cfg = MLModelConfiguration(); cfg.computeUnits = .cpuAndNeuralEngine
        return try MLModel(contentsOf: u, configuration: cfg)
    }

    private func readMeta(assets: [String: URL]) -> (tEnc: Int, tTxt: Int, prefixLen: Int, ropeTheta: Double) {
        let u = assets["krea2_text_meta.json"] ?? AnimaAssets.rootDir(bucket: "Krea2").appendingPathComponent("krea2_text_meta.json")
        guard let d = try? Data(contentsOf: u), let o = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any] else {
            return (674, 640, 34, 5_000_000.0)
        }
        return ((o["t_enc"] as? NSNumber)?.intValue ?? 674, (o["t_txt"] as? NSNumber)?.intValue ?? 640, (o["prefix_len"] as? NSNumber)?.intValue ?? 34, (o["rope_theta"] as? NSNumber)?.doubleValue ?? 5_000_000.0)
    }

    private func feat(_ p: MLFeatureProvider, _ names: [String]) -> MLMultiArray? {
        for n in names { if let a = p.featureValue(for: n)?.multiArrayValue { return a } }
        let keys = p.featureNames.sorted()
        for n in names {
            if let k = keys.first(where: { $0.hasPrefix(n + "_") }), let a = p.featureValue(for: k)?.multiArrayValue { return a }
        }
        return nil
    }

    private func cloneFP16(_ src: MLMultiArray) throws -> MLMultiArray {
        let pb = src.pixelBuffer; if let b = pb { CVPixelBufferLockBaseAddress(b, .readOnly) }
        defer { if let b = pb { CVPixelBufferUnlockBaseAddress(b, .readOnly) } }
        let dst = try MLMultiArray(shape: src.shape, dataType: .float16)
        let c = src.shape[1].intValue, s = src.shape[3].intValue
        let ssC = src.strides[1].intValue, ssT = src.strides[3].intValue
        let dsC = dst.strides[1].intValue, dsT = dst.strides[3].intValue
        if src.dataType == .float32 {
            let sp = src.dataPointer.assumingMemoryBound(to: Float.self), dp = dst.dataPointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<c { for t in 0..<s { dp[i * dsC + t * dsT] = Float16(sp[i * ssC + t * ssT]) } }
        } else {
            let sp = src.dataPointer.assumingMemoryBound(to: UInt16.self), dp = dst.dataPointer.assumingMemoryBound(to: UInt16.self)
            if ssT == 1 && dsT == 1 { for i in 0..<c { memcpy(dp.advanced(by: i * dsC), sp.advanced(by: i * ssC), s * 2) } }
            else { for i in 0..<c { for t in 0..<s { dp[i * dsC + t * dsT] = sp[i * ssC + t * ssT] } } }
        }
        return dst
    }

    private func copyTap(_ tap: MLMultiArray, into h: MLMultiArray, slot: Int, start: Int, count: Int) throws {
        let pb = tap.pixelBuffer; if let b = pb { CVPixelBufferLockBaseAddress(b, .readOnly) }
        defer { if let b = pb { CVPixelBufferUnlockBaseAddress(b, .readOnly) } }
        let dim = h.shape[1].intValue
        guard start + count <= tap.shape[3].intValue else { throw err("Tap slice out of bounds") }
        let tsC = tap.strides[1].intValue, tsT = tap.strides[3].intValue
        let hsN = h.strides[0].intValue, hsC = h.strides[1].intValue, hsT = h.strides[3].intValue
        let base = slot * hsN
        if tap.dataType == .float32 {
            let sp = tap.dataPointer.assumingMemoryBound(to: Float.self), dp = h.dataPointer.assumingMemoryBound(to: Float16.self)
            for c in 0..<dim { let sb = c * tsC + start * tsT, db = base + c * hsC; for t in 0..<count { dp[db + t * hsT] = Float16(sp[sb + t * tsT]) } }
        } else {
            let sp = tap.dataPointer.assumingMemoryBound(to: UInt16.self), dp = h.dataPointer.assumingMemoryBound(to: UInt16.self)
            if tsT == 1 && hsT == 1 { for c in 0..<dim { memcpy(dp.advanced(by: base + c * hsC), sp.advanced(by: c * tsC + start), count * 2) } }
            else { for c in 0..<dim { let sb = c * tsC + start * tsT, db = base + c * hsC; for t in 0..<count { dp[db + t * hsT] = sp[sb + t * tsT] } } }
        }
    }

    private func makeFusionMask(tTxt: Int, validTxt: Int) throws -> MLMultiArray {
        let m = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: tTxt)], dataType: .float16)
        let sW = m.strides[3].intValue, p = m.dataPointer.assumingMemoryBound(to: Float16.self)
        for t in 0..<tTxt { p[t * sW] = t < validTxt ? 0.0 : -10000.0 }
        return m
    }

    private func makeTxtMask(realS: Int, tTxt: Int, validTxt: Int) throws -> MLMultiArray {
        let tot = imgSeq + tTxt
        let m = try MLMultiArray(shape: [1, NSNumber(value: tot), 1, 1], dataType: .float16)
        let sC = m.strides[1].intValue, p = m.dataPointer.assumingMemoryBound(to: Float16.self)
        for k in 0..<tot {
            let ok = k < realS || (k >= imgSeq && k < imgSeq + validTxt)
            p[k * sC] = ok ? 0.0 : -10000.0
        }
        return m
    }

    private func encodePrompt(_ prompt: String, assets: [String: URL], onStatus: (String) -> Void) throws -> K2TextEntry {
        cacheLock.lock(); let hit = ctxCache[prompt]; cacheLock.unlock()
        if let e = hit { return e }
        let meta = readMeta(assets: assets)
        guard let tokURL = assets["qwen3vl_tokenizer.json"], let embURL = assets["qwen3vl_embed_tokens.bin"], assets["krea2_text_fusion"] != nil else {
            throw err("Missing Krea2 text assets")
        }
        let tok = try Qwen3BPE(jsonURL: tokURL)
        let enc = tok.encodeChat(prefix: Krea2Math.promptPrefix, user: prompt, suffix: Krea2Math.promptSuffix, maxLen: meta.tEnc)
        let validTxt = max(1, min(enc.validCount - meta.prefixLen, meta.tTxt))
        var xCur = try EmbedLookup.load(binURL: embURL, tokenIDs: enc.ids, dim: 2560, seqLen: meta.tEnc)
        let (cos1, sin1) = try Krea2Math.rope1D(seqLen: meta.tEnc, dim: 128, theta: meta.ropeTheta)
        let cMask = try AnimaMath.causalMask(seqLen: meta.tEnc, validCount: enc.validCount)
        let h = try MLMultiArray(shape: [12, 2560, 1, NSNumber(value: meta.tTxt)], dataType: .float16)
        for ci in 0..<6 {
            try autoreleasepool {
                onStatus("Encoding text \(ci + 1)/6...")
                let m = try loadModel(stem: "qwen3vl_c\(ci)", assets: assets, onStatus: onStatus)
                let out = try m.prediction(from: MLDictionaryFeatureProvider(dictionary: ["x": xCur, "cos": cos1, "sin": sin1, "mask": cMask]))
                if ci == 0 { NaKliLog.write("K2 TE c0 outs=\(out.featureNames.sorted().map { "\($0):\(out.featureValue(for: $0)?.multiArrayValue?.dataType.rawValue ?? -1)" }.joined(separator: ","))") }
                for s in 0..<2 {
                    let ti = teTaps[ci * 2 + s]
                    let tn = String(format: "t%02d", ti)
                    guard let tap = feat(out, (s == 1 && ci < 5) ? [tn, "x_out"] : [tn]) else {
                        throw err("Missing \(tn) in [\(out.featureNames.sorted().joined(separator: ","))]")
                    }
                    try copyTap(tap, into: h, slot: ci * 2 + s, start: meta.prefixLen, count: meta.tTxt)
                }
                if ci < 5 {
                    let tLast = String(format: "t%02d", teTaps[ci * 2 + 1])
                    guard let xo = feat(out, ["x_out", tLast]) else {
                        throw err("Missing x_out in [\(out.featureNames.sorted().joined(separator: ","))]")
                    }
                    xCur = try cloneFP16(xo)
                }
            }
        }
        let fMask = try makeFusionMask(tTxt: meta.tTxt, validTxt: validTxt)
        let ctxArr: MLMultiArray = try autoreleasepool {
            onStatus("Fusing text...")
            let fm = try loadModel(stem: "krea2_text_fusion", assets: assets, onStatus: onStatus)
            let fo = try fm.prediction(from: MLDictionaryFeatureProvider(dictionary: ["h": h, "mask": fMask]))
            guard let raw = feat(fo, ["txt_ctx"]) else { throw err("Bad txt_ctx in [\(fo.featureNames.sorted().joined(separator: ","))]") }
            let dst = try MLMultiArray(shape: [1, NSNumber(value: kDim), 1, NSNumber(value: meta.tTxt)], dataType: .float16)
            let ssC = raw.strides[1].intValue, ssT = raw.strides[3].intValue, dsC = dst.strides[1].intValue, dsT = dst.strides[3].intValue
            let dp = dst.dataPointer.assumingMemoryBound(to: Float16.self), inv = 1.0 / kRes
            if raw.dataType == .float32 {
                let sp = raw.dataPointer.assumingMemoryBound(to: Float.self)
                for c in 0..<kDim { let sb = c * ssC, db = c * dsC; for t in 0..<meta.tTxt { dp[db + t * dsT] = t < validTxt ? Float16(sp[sb + t * ssT] * inv) : 0 } }
            } else {
                let sp = raw.dataPointer.assumingMemoryBound(to: Float16.self)
                for c in 0..<kDim { let sb = c * ssC, db = c * dsC; for t in 0..<meta.tTxt { dp[db + t * dsT] = t < validTxt ? Float16(Float(sp[sb + t * ssT]) * inv) : 0 } }
            }
            return dst
        }
        let entry = K2TextEntry(ctx: ctxArr, validTxt: validTxt, validEnc: enc.validCount, rawUser: enc.rawUserCount, tTxt: meta.tTxt, tEnc: meta.tEnc)
        cacheLock.lock()
        if ctxCache.count >= 4 { ctxCache.removeAll() }
        ctxCache[prompt] = entry
        cacheLock.unlock()
        return entry
    }

    private func writePing(_ dst: MLMultiArray, stemX: MLMultiArray, realS: Int, txt: MLMultiArray, validTxt: Int, tTxt: Int) {
        let dPB = dst.pixelBuffer; if let pb = dPB { CVPixelBufferLockBaseAddress(pb, []) }
        defer { if let pb = dPB { CVPixelBufferUnlockBaseAddress(pb, []) } }
        let sPB = stemX.pixelBuffer; if let pb = sPB { CVPixelBufferLockBaseAddress(pb, .readOnly) }
        defer { if let pb = sPB { CVPixelBufferUnlockBaseAddress(pb, .readOnly) } }
        let dp = (dPB != nil ? CVPixelBufferGetBaseAddress(dPB!)! : dst.dataPointer).assumingMemoryBound(to: Float16.self)
        let dsC = dPB != nil ? CVPixelBufferGetBytesPerRow(dPB!) / 2 : dst.strides[1].intValue
        let dsT = dPB != nil ? 1 : dst.strides[3].intValue
        let sp = (sPB != nil ? CVPixelBufferGetBaseAddress(sPB!)! : stemX.dataPointer).assumingMemoryBound(to: Float16.self)
        let ssC = sPB != nil ? CVPixelBufferGetBytesPerRow(sPB!) / 2 : stemX.strides[1].intValue
        let ssT = sPB != nil ? 1 : stemX.strides[3].intValue
        let tp = txt.dataPointer.assumingMemoryBound(to: Float16.self), tsC = txt.strides[1].intValue, tsT = txt.strides[3].intValue
        let inv = 1.0 / kRes
        for c in 0..<kDim {
            let db = c * dsC, sb = c * ssC, tb = c * tsC
            for t in 0..<imgSeq { dp[db + t * dsT] = t < realS ? Float16(Float(sp[sb + t * ssT]) * inv) : 0 }
            for t in 0..<tTxt { dp[db + (imgSeq + t) * dsT] = t < validTxt ? tp[tb + t * tsT] : 0 }
        }
    }

    private func runStep(
        pool: ANEResidencyPool, xLat: MLMultiArray, tEmb: MLMultiArray, txt: MLMultiArray, validTxt: Int, tTxt: Int,
        txtMask: MLMultiArray, cos3: MLMultiArray, sin3: MLMultiArray, stem: MLModel, head: MLModel, tmod: MLModel,
        ping: (MLMultiArray, MLMultiArray), out27: MLMultiArray, lh: Int, lw: Int, logTop5: Bool
    ) throws -> ([Float], Double) {
        let tmOut = try tmod.prediction(from: MLDictionaryFeatureProvider(dictionary: ["t_emb": tEmb]))
        guard let ps = tmOut.featureValue(for: "ps")?.multiArrayValue, let sh = tmOut.featureValue(for: "sh")?.multiArrayValue,
              let pg = tmOut.featureValue(for: "pg")?.multiArrayValue, let qs = tmOut.featureValue(for: "qs")?.multiArrayValue,
              let qsh = tmOut.featureValue(for: "qsh")?.multiArrayValue, let qg = tmOut.featureValue(for: "qg")?.multiArrayValue,
              let temb = tmOut.featureValue(for: "temb")?.multiArrayValue else { throw err("Bad tmod outputs") }
        let sOut = try stem.prediction(from: MLDictionaryFeatureProvider(dictionary: ["patches": xLat]))
        guard let stemX = sOut.featureValue(for: "x")?.multiArrayValue else { throw err("Bad stem output") }
        var cpu = 0.0
        let tc0 = CFAbsoluteTimeGetCurrent()
        writePing(ping.0, stemX: stemX, realS: (lh / 2) * (lw / 2), txt: txt, validTxt: validTxt, tTxt: tTxt)
        cpu += CFAbsoluteTimeGetCurrent() - tc0
        var cur = ping.0
        let opts = MLPredictionOptions()
        var bts: [(Int, Double)] = []
        for bi in 0..<28 {
            let tb0 = CFAbsoluteTimeGetCurrent()
            let dst = bi == 27 ? out27 : ((bi & 1) == 0 ? ping.1 : ping.0)
            opts.outputBackings = ["y": dst]
            let feed: [String: Any] = ["x": cur, "ps": ps, "sh": sh, "pg": pg, "qs": qs, "qsh": qsh, "qg": qg, "cos": cos3, "sin": sin3, "txt_mask": txtMask]
            try pool.withBlock(bi) { bm in
                try autoreleasepool { _ = try bm.prediction(from: MLDictionaryFeatureProvider(dictionary: feed), options: opts) }
            }
            if logTop5 { bts.append((bi, (CFAbsoluteTimeGetCurrent() - tb0) * 1000.0)) }
            cur = dst
        }
        if logTop5 {
            let top = bts.sorted { $0.1 > $1.1 }.prefix(5).map { String(format: "b%02d=%.0fms", $0.0, $0.1) }.joined(separator: " ")
            NaKliLog.write("K2 S1 TOP5 \(top) \(sysMem().text)")
        }
        let hOut = try head.prediction(from: MLDictionaryFeatureProvider(dictionary: ["x": cur, "temb": temb]))
        guard let vp = hOut.featureValue(for: "patches")?.multiArrayValue else { throw err("Bad head output") }
        let tc1 = CFAbsoluteTimeGetCurrent()
        let vPB = vp.pixelBuffer; if let pb = vPB { CVPixelBufferLockBaseAddress(pb, .readOnly) }
        let fOut = Krea2Math.unpatchify(vp, lh: lh, lw: lw)
        if let pb = vPB { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        cpu += CFAbsoluteTimeGetCurrent() - tc1
        return (fOut, cpu)
    }

    private func copyLatentTile(_ src: [Float], fullH: Int, fullW: Int, y0: Int, x0: Int, tileH: Int, tileW: Int) throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: [1, 16, NSNumber(value: tileH), NSNumber(value: tileW)], dataType: .float16)
        let sC = arr.strides[1].intValue, sH = arr.strides[2].intValue, sW = arr.strides[3].intValue
        let p = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for c in 0..<16 {
            let cb = c * fullH * fullW, dC = c * sC
            for y in 0..<tileH {
                let sr = cb + (y0 + y) * fullW + x0, dr = dC + y * sH
                for x in 0..<tileW { p[dr + x * sW] = Float16(src[sr + x]) }
            }
        }
        return arr
    }

    private func tileOffsets(total: Int, tile: Int, step: Int) -> [Int] {
        if total <= tile { return [0] }
        var offs: [Int] = [], p = 0
        while p + tile < total { offs.append(p); p += step }
        offs.append(total - tile); return offs
    }

    private func feather1D(pos: Int, tilePx: Int, totalPx: Int, feather: Int) -> [Float] {
        var w = [Float](repeating: 1.0, count: tilePx); let f = min(feather, tilePx / 2)
        if pos > 0 { for i in 0..<f { w[i] *= 0.5 - 0.5 * cos(Float.pi * (Float(i) + 0.5) / Float(f)) } }
        if pos + tilePx < totalPx { for i in 0..<f { w[tilePx - 1 - i] *= 0.5 - 0.5 * cos(Float.pi * (Float(i) + 0.5) / Float(f)) } }
        return w
    }

    private func decodeVAETiled(lat: [Float], lh: Int, lw: Int, vae: MLModel, isCancelled: () -> Bool, onStatus: (String) -> Void) throws -> (UIImage?, Int) {
        let tileL = 64, stepL = 32, tilePx = 512, featherPx = 256, outW = lw * 8, outH = lh * 8
        guard lh >= tileL && lw >= tileL else { throw err("Latent smaller than vae_dec_512 tile") }
        let yOffs = tileOffsets(total: lh, tile: tileL, step: stepL), xOffs = tileOffsets(total: lw, tile: tileL, step: stepL)
        let tot = yOffs.count * xOffs.count, plane = outW * outH
        var acc = [Float](repeating: 0, count: 3 * plane), wSum = [Float](repeating: 0, count: plane), idx = 0
        for y0 in yOffs { for x0 in xOffs {
            if isCancelled() { throw err("Cancelled") }
            idx += 1; onStatus("Decoding VAE \(idx)/\(tot)...")
            try autoreleasepool {
                let z = try copyLatentTile(lat, fullH: lh, fullW: lw, y0: y0, x0: x0, tileH: tileL, tileW: tileL)
                let vo = try vae.prediction(from: MLDictionaryFeatureProvider(dictionary: ["z": z]))
                guard let rgb = vo.featureValue(for: "rgb")?.multiArrayValue else { throw err("Bad VAE output") }
                let sC = rgb.strides[1].intValue, sH = rgb.strides[2].intValue, sW = rgb.strides[3].intValue
                let ptr = rgb.dataPointer.assumingMemoryBound(to: Float16.self), py0 = y0 * 8, px0 = x0 * 8
                let wy = feather1D(pos: py0, tilePx: tilePx, totalPx: outH, feather: featherPx)
                let wx = feather1D(pos: px0, tilePx: tilePx, totalPx: outW, feather: featherPx)
                for y in 0..<tilePx {
                    let wR = wy[y], dr = (py0 + y) * outW + px0, sr = y * sH
                    for x in 0..<tilePx {
                        let w = wR * wx[x], d = dr + x, s = sr + x * sW
                        wSum[d] += w; acc[d] += w * Float(ptr[s]); acc[plane + d] += w * Float(ptr[sC + s]); acc[2 * plane + d] += w * Float(ptr[2 * sC + s])
                    }
                }
            }
        } }
        for i in 0..<plane { let inv = 1.0 / max(wSum[i], 1e-6); acc[i] *= inv; acc[plane + i] *= inv; acc[2 * plane + i] *= inv }
        return (AnimaMath.rgbPlanesToImage(acc, w: outW, h: outH), tot)
    }

    func generate(_ req: GenRequest, pool: ANEResidencyPool, isCancelled: () -> Bool, onStatus: (String) -> Void) throws -> GenResult {
        let own = Krea2Assets.scan()
        let missBlk = Krea2Assets.blockNames.filter { own[$0] == nil }
        guard missBlk.isEmpty else { throw err("Incomplete Krea2: \(28 - missBlk.count)/28 blk") }
        let missAux = Krea2Assets.auxKeys.filter { own[$0] == nil }
        guard missAux.isEmpty else { throw err("Missing Krea2 aux: \(missAux.joined(separator: ","))") }
        guard let (_, vaeAssets, vaeBucket) = Krea2Assets.findVAE(in: own) else { throw err("Missing vae_dec_512") }
        let lh = req.height / 8, lw = req.width / 8, realS = (lh / 2) * (lw / 2)
        guard req.width >= 512 && req.height >= 512 && req.width % 16 == 0 && req.height % 16 == 0 && realS <= imgSeq else {
            throw err("Unsupported res \(req.width)x\(req.height)")
        }
        var minFree = availMB(), peakFP = footprintMB()
        func smp() -> (Double, Double) { let f = availMB(), p = footprintMB(); if f < minFree { minFree = f }; if p > peakFP { peakFP = p }; return (f, p) }
        let pTag = realS == imgSeq ? "(s4736)" : "(s4736p\(imgSeq - realS))"
        NaKliLog.write("K2 START \(req.width)x\(req.height)\(pTag) steps=\(req.steps) sh=\(String(format: "%.2f", req.shift)) smp=\(req.sampler.shortName) plen=\(req.prompt.count) free=\(Int(minFree)) fp=\(Int(peakFP)) \(thermStr())")
        do {
            cacheLock.lock(); let hasCtx = ctxCache[req.prompt] != nil; cacheLock.unlock()
            if !hasCtx { pool.acquireStage(.textEncoder, reserveMB: 950) }
            let t0 = CFAbsoluteTimeGetCurrent()
            let te = try encodePrompt(req.prompt, assets: own, onStatus: onStatus)
            let tTE = CFAbsoluteTimeGetCurrent() - t0
            let (tf, tp) = smp()
            NaKliLog.write(String(format: "K2 TE %.2fs txt=%d/%d raw=%d free=%d fp=%d %@", tTE, te.validTxt, te.tTxt, te.rawUser, Int(tf), Int(tp), thermStr()))
            if isCancelled() { throw err("Cancelled") }
            let sFull = imgSeq + te.tTxt
            let (cos3, sin3) = try Krea2Math.rope3D(hp: lh / 2, wp: lw / 2, tlen: te.tTxt, padImgSeq: imgSeq, theta: 1000.0)
            let txtMask = try makeTxtMask(realS: realS, tTxt: te.tTxt, validTxt: te.validTxt)
            var lat = AnimaMath.gaussian(count: 16 * lh * lw, seed: req.seed)
            let sigmas = (0...req.steps).map { i -> Float in let u = Float(req.steps - i) / Float(req.steps); return (req.shift * u) / (1.0 + (req.shift - 1.0) * u) }
            let desc = ModelDescriptor.fromKrea2(assets: own, blockNames: Krea2Assets.blockNames, seqLen: sFull, kRes: kRes)
            let cacheKey = "Krea2:s\(sFull)"
            var stem: MLModel, head: MLModel, tmod: MLModel, ping: (MLMultiArray, MLMultiArray), out27: MLMultiArray
            let tL0 = CFAbsoluteTimeGetCurrent()
            cacheLock.lock()
            let shHit = cachedKey == cacheKey && cachedStem != nil && cachedHead != nil && cachedTMod != nil && cachedPing != nil && cachedOut27 != nil
            if shHit { stem = cachedStem!; head = cachedHead!; tmod = cachedTMod!; ping = cachedPing!; out27 = cachedOut27!; cacheLock.unlock() }
            else {
                cacheLock.unlock(); clearCache("switch"); pool.clear("switch")
                onStatus("Loading Krea2 stem/head/tmod...")
                stem = try loadModel(stem: "krea2_stem", assets: own, onStatus: onStatus)
                head = try loadModel(stem: "krea2_head", assets: own, onStatus: onStatus)
                tmod = try loadModel(stem: "krea2_tmod", assets: own, onStatus: onStatus)
                let aPB = try makePixelBuffer(width: sFull, height: kDim, format: kCVPixelFormatType_OneComponent16Half)
                let bPB = try makePixelBuffer(width: sFull, height: kDim, format: kCVPixelFormatType_OneComponent16Half)
                let oPB = try makePixelBuffer(width: imgSeq, height: kDim, format: kCVPixelFormatType_OneComponent16Half)
                ping = (MLMultiArray(pixelBuffer: aPB, shape: shapeNS([1, kDim, 1, sFull])), MLMultiArray(pixelBuffer: bPB, shape: shapeNS([1, kDim, 1, sFull])))
                out27 = MLMultiArray(pixelBuffer: oPB, shape: shapeNS([1, kDim, 1, imgSeq]))
                cacheLock.lock(); cachedKey = cacheKey; cachedStem = stem; cachedHead = head; cachedTMod = tmod; cachedPing = ping; cachedOut27 = out27; cacheLock.unlock()
            }
            let stRes = try pool.prepare(desc, isCancelled: isCancelled, onStatus: onStatus)
            let tLoad = (shHit && stRes.hit) ? 0.0 : (CFAbsoluteTimeGetCurrent() - tL0)
            let _ = smp()
            NaKliLog.write(String(format: "K2 LOAD %.2fs hit=%d mode=%@ wm=%d/%d p=%@ %@ %@", tLoad, (shHit && stRes.hit) ? 1 : 0, pool.currentMode, stRes.wm, stRes.total, pool.pressureLevel, sysMem().text, thermStr()))
            let tR0 = CFAbsoluteTimeGetCurrent()
            let tCPU = try FlowSampler.run(
                sampler: req.sampler, lat: &lat, sigmas: sigmas, seed: req.seed, isCancelled: isCancelled,
                onStepStart: { idx, tot in onStatus("Step \(idx + 1)/\(tot)...") },
                eval: { _, sigma, curLat, isFirst in
                    var vOut: [Float] = [], sCPU = 0.0
                    try autoreleasepool {
                        let tc0 = CFAbsoluteTimeGetCurrent()
                        let xLat = try Krea2Math.patchify(curLat, lh: lh, lw: lw, padToSeq: self.imgSeq)
                        let tEmb = try Krea2Math.tEmbVec(sigma); sCPU += CFAbsoluteTimeGetCurrent() - tc0
                        pool.beginPass()
                        let (vf, c1) = try self.runStep(pool: pool, xLat: xLat, tEmb: tEmb, txt: te.ctx, validTxt: te.validTxt, tTxt: te.tTxt, txtMask: txtMask, cos3: cos3, sin3: sin3, stem: stem, head: head, tmod: tmod, ping: ping, out27: out27, lh: lh, lw: lw, logTop5: isFirst)
                        vOut = vf; sCPU += c1
                    }
                    return (vOut, sCPU)
                },
                onStepEnd: { idx, tot, stepSec, sCPU in
                    let _ = smp()
                    let ps = pool.passStats(); let ov = ps.loadSec > 0 ? Int(max(0, min(100, (1.0 - ps.waitSec / ps.loadSec) * 100.0))) : 0
                    let sTag = ps.streamed > 0 ? String(format: " sl=%.2fs sw=%.2fs ov=%d%%", ps.loadSec, ps.waitSec, ov) : ""
                    NaKliLog.write(String(format: "K2 S%d/%d %.0fms cpu=%.0fms%@ %@ %@", idx + 1, tot, stepSec * 1000.0, sCPU * 1000.0, sTag, sysMem().text, self.thermStr()))
                }
            )
            let tRun = CFAbsoluteTimeGetCurrent() - tR0
            if isCancelled() { throw err("Cancelled") }
            pool.acquireStage(.vae, reserveMB: 350)
            let tV0 = CFAbsoluteTimeGetCurrent(); var imgOpt: UIImage?; var tileCount = 1
            try autoreleasepool {
                let vae = try loadModel(stem: "vae_dec_512", assets: vaeAssets, cacheBucket: vaeBucket, onStatus: onStatus)
                let (decoded, usedTiles) = try decodeVAETiled(lat: lat, lh: lh, lw: lw, vae: vae, isCancelled: isCancelled, onStatus: onStatus)
                imgOpt = decoded; tileCount = usedTiles
            }
            guard let img = imgOpt, let png = img.pngData() else { throw err("PNG encode failed") }
            let tVAE = CFAbsoluteTimeGetCurrent() - tV0
            let (vf, vp) = smp()
            NaKliLog.write(String(format: "K2 VAE %.2fs(%dt) free=%d fp=%d %@", tVAE, tileCount, Int(vf), Int(vp), thermStr()))
            let outDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("NaKliOutputs", isDirectory: true)
            try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
            let pngURL = outDir.appendingPathComponent("krea2_\(req.width)x\(req.height)_\(Int(Date().timeIntervalSince1970))_\(req.seed).png")
            try png.write(to: pngURL, options: .atomic)
            let lVar = lat.reduce(Float(0)) { $0 + $1 * $1 } / Float(max(lat.count, 1)), lMax = lat.reduce(Float(0)) { max($0, abs($1)) }
            let cp = te.ctx.dataPointer.assumingMemoryBound(to: Float16.self); var cMax: Float = 0, cBad = false
            for i in 0..<te.ctx.count { let v = Float(cp[i]); if !v.isFinite { cBad = true } else { cMax = max(cMax, abs(v)) } }
            let ctxTag = cBad ? "NaN!" : String(format: "%.1f", cMax), tFlag = te.rawUser > te.tTxt - 5 ? "!" : ""
            let report = String(format: "K2 | TE %.2fs | Load %.2fs | Run %.2fs(%.2fs/st) | CPU %.2fs | VAE %.2fs(%dt) | %.2fs | %dx%d%@ | txt=%d%@@%d | %@ | ctx=%@ | fp=%.0fMB free=%.0fMB | lat=%.2f/%.1f",
                                tTE, tLoad, tRun, tRun / Double(max(req.steps, 1)), tCPU, tVAE, tileCount, tTE + tLoad + tRun + tVAE, req.width, req.height, pTag, te.rawUser, tFlag, te.tTxt, req.sampler.shortName, ctxTag, peakFP, minFree, sqrt(lVar), lMax)
            NaKliLog.write("K2 DONE \(report)")
            return GenResult(image: img, pngURL: pngURL, report: report)
        } catch {
            NaKliLog.write("K2 ERR \(error.localizedDescription) free=\(Int(availMB())) fp=\(Int(footprintMB())) \(thermStr())")
            throw error
        }
    }
}
