import CoreML
import Foundation
import UIKit

struct GenRequest {
    var prompt: String
    var negative: String = ""
    var width: Int = 512
    var height: Int = 512
    var steps: Int = 8
    var cfg: Float = 1.0
    var shift: Float = 3.0
    var seed: UInt64 = 42
    var loras: [LoRASlotConfig] = []
}

struct GenResult {
    var image: UIImage
    var pngURL: URL
    var report: String
}

final class AnimaPipeline {
    private var ctxCache: [String: MLMultiArray] = [:]
    private var tokCache: [String: (q: Int, t: Int)] = [:]
    private var lastTextSeqLen = 0
    private var lastAdapterMasked = false
    private let cacheLock = NSLock()
    private var cachedKey = ""
    private var cachedStem: MLModel?
    private let pool = ANEResidencyPool()
    private var cachedHead: MLModel?
    private var cachedPing: (MLMultiArray, MLMultiArray)?
    private var cachedLoRA: LoRABuffer?
    private var memObs: NSObjectProtocol?

    init() {
        memObs = NotificationCenter.default.addObserver(forName: UIApplication.didReceiveMemoryWarningNotification, object: nil, queue: nil) { [weak self] _ in
            self?.pool.handleMemoryWarning()
        }
    }

    deinit { if let o = memObs { NotificationCenter.default.removeObserver(o) } }

    func clearCache(_ reason: String = "manual") {
        cacheLock.lock()
        let had = !cachedKey.isEmpty
        cachedKey = ""; cachedStem = nil; cachedHead = nil; cachedPing = nil
        if reason != "switch" { cachedLoRA = nil }
        cacheLock.unlock()
        pool.clear(reason)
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

    private func sampleMem(_ minFree: inout Double, _ peakFP: inout Double) -> (Double, Double) {
        let f = availMB(), p = footprintMB()
        if f < minFree { minFree = f }
        if p > peakFP { peakFP = p }
        return (f, p)
    }

    private func err(_ msg: String) -> NSError {
        NSError(domain: "NaKli.Gen", code: -1, userInfo: [NSLocalizedDescriptionKey: msg])
    }

    private func loadModel(stem: String, assets: [String: URL], cacheBucket: String, functionName: String? = nil, onStatus: (String) -> Void) throws -> MLModel {
        let u = try AnimaAssets.compiledModel(stem: stem, assets: assets, cacheBucket: cacheBucket, onStatus: onStatus)
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        if let fn = functionName { cfg.functionName = fn }
        return try MLModel(contentsOf: u, configuration: cfg)
    }

    private func loadSharedModel(stem: String, bucket: String, ditAssets: [String: URL], sharedAssets: [String: URL], onStatus: (String) -> Void) throws -> MLModel {
        let useOwn = ditAssets[stem] != nil
        return try loadModel(stem: stem, assets: useOwn ? ditAssets : sharedAssets, cacheBucket: useOwn ? bucket : "Anima512", onStatus: onStatus)
    }

    private func copyLatentTileToFP16(_ src: [Float], fullH: Int, fullW: Int, y0: Int, x0: Int, tileH: Int, tileW: Int) throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: [1, 16, NSNumber(value: tileH), NSNumber(value: tileW)], dataType: .float16)
        let sC = arr.strides[1].intValue, sH = arr.strides[2].intValue, sW = arr.strides[3].intValue
        let p = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for c in 0..<16 {
            let cBase = c * fullH * fullW
            let dC = c * sC
            for y in 0..<tileH {
                let sRow = cBase + (y0 + y) * fullW + x0
                let dRow = dC + y * sH
                for x in 0..<tileW { p[dRow + x * sW] = Float16(src[sRow + x]) }
            }
        }
        return arr
    }

    private func copyFP16ToFloats(_ arr: MLMultiArray, h: Int, w: Int) -> [Float] {
        let sC = arr.strides[1].intValue, sH = arr.strides[2].intValue, sW = arr.strides[3].intValue
        let p = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        var out = [Float](repeating: 0, count: 16 * h * w)
        for c in 0..<16 {
            for y in 0..<h {
                for x in 0..<w { out[(c * h + y) * w + x] = Float(p[c * sC + y * sH + x * sW]) }
            }
        }
        return out
    }

    private func encodePrompts(
        _ prompts: [String],
        bucket: String,
        ditAssets: [String: URL],
        sharedAssets: [String: URL],
        onStatus: (String) -> Void
    ) throws -> ([String: MLMultiArray], [String: (q: Int, t: Int)], Int, Bool) {
        func find(_ k: String) -> URL? { ditAssets[k] ?? sharedAssets[k] }
        var theta = 1_000_000.0
        var textSeqLen = 128
        var adapterMasked = false
        if let metaU = find("text_meta.json"), let d = try? Data(contentsOf: metaU),
           let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
            if let th = (j["rope_theta"] as? NSNumber)?.doubleValue { theta = th }
            if let sl = (j["seq_len"] as? NSNumber)?.intValue, sl > 0 { textSeqLen = sl }
            if let am = j["adapter_masked"] as? Bool { adapterMasked = am }
        }
        if lastTextSeqLen != textSeqLen || lastAdapterMasked != adapterMasked {
            ctxCache.removeAll()
            tokCache.removeAll()
            lastTextSeqLen = textSeqLen
            lastAdapterMasked = adapterMasked
        }
        var uniquePrompts: [String] = []
        for p in prompts where !uniquePrompts.contains(p) { uniquePrompts.append(p) }
        let need = uniquePrompts.filter { ctxCache[$0] == nil || tokCache[$0] == nil }
        if !need.isEmpty {
            guard let qEmbURL = find("qwen3_embed_tokens.bin"),
                  let qTokURL = find("qwen3_tokenizer.json"),
                  let tEmbURL = find("t5_embed_tokens.bin"),
                  let tTokURL = find("t5_tokenizer.json") else {
                throw err("Missing tokenizer or embed_tokens.bin in Files/NaKli/Anima512")
            }
            let qBPE = try Qwen3BPE(jsonURL: qTokURL)
            let tUni = try T5Unigram(jsonURL: tTokURL)
            let (qc, qs) = try AnimaMath.rope1D(seqLen: textSeqLen, dim: 128, theta: theta)
            let (tc, ts) = try AnimaMath.rope1D(seqLen: textSeqLen, dim: 64, theta: 10_000.0)
            var qHidden: [String: MLMultiArray] = [:]
            var qRawMap: [String: Int] = [:]
            var qLenMap: [String: Int] = [:]
            try autoreleasepool {
                onStatus("Loading Qwen3-0.6B...")
                let qModel = try loadSharedModel(stem: "qwen3_06b_w8a16", bucket: bucket, ditAssets: ditAssets, sharedAssets: sharedAssets, onStatus: onStatus)
                for p in need {
                    onStatus("Encoding text...")
                    let (qids, qlen, qRaw) = qBPE.encode(p, maxLen: textSeqLen)
                    qRawMap[p] = qRaw
                    qLenMap[p] = qlen
                    let x = try EmbedLookup.load(binURL: qEmbURL, tokenIDs: qids, dim: 1024, seqLen: textSeqLen)
                    let mask = try AnimaMath.causalMask(seqLen: textSeqLen, validCount: qlen)
                    let inp = try MLDictionaryFeatureProvider(dictionary: ["x": x, "cos": qc, "sin": qs, "mask": mask])
                    let out = try qModel.prediction(from: inp)
                    guard let h = out.featureValue(for: "hidden")?.multiArrayValue else { throw err("Missing hidden output") }
                    qHidden[p] = h
                }
            }
            try autoreleasepool {
                onStatus("Loading LLM Adapter...")
                let aModel = try loadSharedModel(stem: "llm_adapter", bucket: bucket, ditAssets: ditAssets, sharedAssets: sharedAssets, onStatus: onStatus)
                for p in need {
                    let (tids, tRaw) = tUni.encode(p, maxLen: textSeqLen)
                    let te = try EmbedLookup.load(binURL: tEmbURL, tokenIDs: tids, dim: 1024, seqLen: textSeqLen)
                    var ad: [String: Any] = ["qwen_h": qHidden[p]!, "t5_emb": te, "cos": tc, "sin": ts]
                    if adapterMasked {
                        let tlen = max(1, min(tRaw, textSeqLen))
                        let qlen = max(1, min(qLenMap[p] ?? 1, textSeqLen))
                        ad["sa_mask"] = try AnimaMath.keyMask(seqLen: textSeqLen, validCount: tlen)
                        ad["ca_mask"] = try AnimaMath.keyMask(seqLen: textSeqLen, validCount: qlen)
                        ad["t_valid"] = try AnimaMath.validTokenMask(seqLen: textSeqLen, validCount: tlen)
                    }
                    let inp = try MLDictionaryFeatureProvider(dictionary: ad)
                    let out = try aModel.prediction(from: inp)
                    guard let c = out.featureValue(for: "ctx")?.multiArrayValue else { throw err("Missing ctx output") }
                    ctxCache[p] = c
                    tokCache[p] = (qRawMap[p] ?? 0, tRaw)
                }
            }
            if ctxCache.count > 16 {
                let keep = Set(uniquePrompts)
                ctxCache = ctxCache.filter { keep.contains($0.key) }
                tokCache = tokCache.filter { keep.contains($0.key) }
            }
        }
        var cOut: [String: MLMultiArray] = [:]
        var tOut: [String: (q: Int, t: Int)] = [:]
        for p in uniquePrompts {
            cOut[p] = ctxCache[p]!
            tOut[p] = tokCache[p] ?? (0, 0)
        }
        return (cOut, tOut, textSeqLen, adapterMasked)
    }

    private func patchifyToFP16(_ src: [Float], lh: Int, lw: Int, padToSeq: Int = 0) throws -> MLMultiArray {
        let hp = lh / 2, wp = lw / 2, realS = hp * wp
        let sq = padToSeq > realS ? padToSeq : realS
        let arr = try MLMultiArray(shape: [1, 68, 1, NSNumber(value: sq)], dataType: .float16)
        let sC = arr.strides[1].intValue, sS = arr.strides[3].intValue
        let p = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for ch in 64..<68 { let b = ch * sC; for t in 0..<sq { p[b + t * sS] = 0 } }
        for c in 0..<16 {
            let cb = c * lh * lw
            for m in 0..<2 { for n in 0..<2 {
                let db = ((c * 2 + m) * 2 + n) * sC
                for py in 0..<hp {
                    let sr = cb + (py * 2 + m) * lw + n, tr = py * wp
                    for px in 0..<wp { p[db + (tr + px) * sS] = Float16(src[sr + px * 2]) }
                }
            } }
        }
        if sq > realS { for ch in 0..<64 { let b = ch * sC; for t in realS..<sq { p[b + t * sS] = 0 } } }
        return arr
    }

    private func unpatchifyToFloats(_ arr: MLMultiArray, lh: Int, lw: Int) -> [Float] {
        let hp = lh / 2, wp = lw / 2
        let sC = arr.strides[1].intValue, sS = arr.strides[3].intValue
        let p = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        var out = [Float](repeating: 0, count: 16 * lh * lw)
        for p1 in 0..<2 { for p2 in 0..<2 { for c in 0..<16 {
            let sb = ((p1 * 2 + p2) * 16 + c) * sC, cb = c * lh * lw
            for py in 0..<hp {
                let tr = py * wp, dr = cb + (py * 2 + p1) * lw + p2
                for px in 0..<wp { out[dr + px * 2] = Float(p[sb + (tr + px) * sS]) }
            }
        } } }
        return out
    }

    private func runStep(xLat: MLMultiArray, tSin: MLMultiArray, ctxC: MLMultiArray, ctxU: MLMultiArray?, cfg: Float, cos3: MLMultiArray, sin3: MLMultiArray, stem: MLModel, head: MLModel, pingC: (MLMultiArray, MLMultiArray), pingU: (MLMultiArray, MLMultiArray)?, blockRanges: [ClosedRange<Int>], lh: Int, lw: Int, isMF: Bool, loraBuf: LoRABuffer?, logTop5: Bool = false) throws -> ([Float], Double) {
        let sKey = isMF ? "patches" : "x_lat"
        let sOut = try stem.prediction(from: MLDictionaryFeatureProvider(dictionary: [sKey: xLat, "t_sin": tSin]))
        guard var hC = sOut.featureValue(for: "x")?.multiArrayValue,
              let emb = sOut.featureValue(for: "emb")?.multiArrayValue,
              let lora = sOut.featureValue(for: "lora")?.multiArrayValue else { throw err("Bad stem outputs") }
        var hU = hC
        let paired = ctxU != nil && pingU != nil
        let optsC = MLPredictionOptions(), optsU = MLPredictionOptions()
        var bts: [(Int, Double)] = []
        for (ci, range) in blockRanges.enumerated() {
            let tb0 = CFAbsoluteTimeGetCurrent()
            let obC = (ci & 1) == 0 ? pingC.0 : pingC.1
            optsC.outputBackings = ["y": obC]
            var obU: MLMultiArray? = nil
            if paired { obU = (ci & 1) == 0 ? pingU!.0 : pingU!.1; optsU.outputBackings = ["y": obU!] }
            try pool.withBlock(ci) { bm in
                try autoreleasepool {
                    var dC: [String: Any] = ["x": hC, "emb": emb, "lora": lora, "ctx": ctxC, "cos": cos3, "sin": sin3]
                    if let lb = loraBuf {
                        let multi = range.count > 1
                        for (k, bi) in range.enumerated() {
                            for (sn, _, _) in LoRAInfo.slots {
                                let (ta, tb) = lb.tensors(block: bi, slot: sn)
                                if multi { dC["la_b\(k)_\(sn)"] = ta; dC["lb_b\(k)_\(sn)"] = tb }
                                else { dC["la_\(sn)"] = ta; dC["lb_\(sn)"] = tb }
                            }
                        }
                    }
                    _ = try bm.prediction(from: MLDictionaryFeatureProvider(dictionary: dC), options: optsC)
                    if paired {
                        var dU = dC; dU["x"] = hU; dU["ctx"] = ctxU!
                        _ = try bm.prediction(from: MLDictionaryFeatureProvider(dictionary: dU), options: optsU)
                    }
                }
            }
            if logTop5 { bts.append((range.lowerBound, (CFAbsoluteTimeGetCurrent() - tb0) * 1000.0)) }
            hC = obC
            if let u = obU { hU = u }
        }
        if logTop5 {
            let top = bts.sorted { $0.1 > $1.1 }.prefix(5).map { String(format: "b%02d=%.0fms", $0.0, $0.1) }.joined(separator: " ")
            NaKliLog.write("S1 TOP5 \(top) \(sysMem().text)")
        }
        let oKey = isMF ? "patches" : "v_pred"
        let hOutC = try head.prediction(from: MLDictionaryFeatureProvider(dictionary: ["x": hC, "emb": emb, "lora": lora]))
        guard let vC = hOutC.featureValue(for: oKey)?.multiArrayValue else { throw err("Bad head output") }
        var cpu = 0.0
        let tc0 = CFAbsoluteTimeGetCurrent()
        let fC = isMF ? unpatchifyToFloats(vC, lh: lh, lw: lw) : copyFP16ToFloats(vC, h: lh, w: lw)
        cpu += CFAbsoluteTimeGetCurrent() - tc0
        if !paired { return (fC, cpu) }
        let hOutU = try head.prediction(from: MLDictionaryFeatureProvider(dictionary: ["x": hU, "emb": emb, "lora": lora]))
        guard let vU = hOutU.featureValue(for: oKey)?.multiArrayValue else { throw err("Bad head output") }
        let tc1 = CFAbsoluteTimeGetCurrent()
        let fU = isMF ? unpatchifyToFloats(vU, lh: lh, lw: lw) : copyFP16ToFloats(vU, h: lh, w: lw)
        let fOut = zip(fU, fC).map { $0 + cfg * ($1 - $0) }
        cpu += CFAbsoluteTimeGetCurrent() - tc1
        return (fOut, cpu)
    }

    private func tileOffsets(total: Int, tile: Int, step: Int) -> [Int] {
        if total <= tile { return [0] }
        var offs: [Int] = []
        var p = 0
        while p + tile < total {
            offs.append(p)
            p += step
        }
        offs.append(total - tile)
        return offs
    }

    private func feather1D(pos: Int, tilePx: Int, totalPx: Int, feather: Int) -> [Float] {
        var w = [Float](repeating: 1.0, count: tilePx)
        let f = min(feather, tilePx / 2)
        if pos > 0 {
            for i in 0..<f {
                let t = (Float(i) + 0.5) / Float(f)
                w[i] *= 0.5 - 0.5 * cos(Float.pi * t)
            }
        }
        if pos + tilePx < totalPx {
            for i in 0..<f {
                let t = (Float(i) + 0.5) / Float(f)
                w[tilePx - 1 - i] *= 0.5 - 0.5 * cos(Float.pi * t)
            }
        }
        return w
    }

    private func decodeVAETiled(
        lat: [Float],
        lh: Int,
        lw: Int,
        vae: MLModel,
        isCancelled: () -> Bool,
        onStatus: (String) -> Void
    ) throws -> (UIImage?, Int) {
        let tileL = 64, stepL = 32
        let tilePx = tileL * 8, featherPx = (tileL - stepL) * 8
        guard lh >= tileL && lw >= tileL else {
            throw err("Latent \(lw*8)x\(lh*8) smaller than vae_dec_512 tile")
        }
        let outW = lw * 8, outH = lh * 8
        if lh == tileL && lw == tileL {
            onStatus("Decoding VAE...")
            let z = try copyLatentTileToFP16(lat, fullH: lh, fullW: lw, y0: 0, x0: 0, tileH: tileL, tileW: tileL)
            let vOut = try vae.prediction(from: MLDictionaryFeatureProvider(dictionary: ["z": z]))
            guard let rgb = vOut.featureValue(for: "rgb")?.multiArrayValue else { throw err("Bad VAE output") }
            return (AnimaMath.rgbToImage(rgb, w: outW, h: outH), 1)
        }
        let yOffs = tileOffsets(total: lh, tile: tileL, step: stepL)
        let xOffs = tileOffsets(total: lw, tile: tileL, step: stepL)
        let totalTiles = yOffs.count * xOffs.count
        let plane = outW * outH
        var acc = [Float](repeating: 0, count: 3 * plane)
        var wSum = [Float](repeating: 0, count: plane)
        var idx = 0
        for y0 in yOffs {
            for x0 in xOffs {
                if isCancelled() { throw err("Cancelled") }
                idx += 1
                onStatus("Decoding VAE \(idx)/\(totalTiles)...")
                try autoreleasepool {
                    let z = try copyLatentTileToFP16(lat, fullH: lh, fullW: lw, y0: y0, x0: x0, tileH: tileL, tileW: tileL)
                    let vOut = try vae.prediction(from: MLDictionaryFeatureProvider(dictionary: ["z": z]))
                    guard let rgb = vOut.featureValue(for: "rgb")?.multiArrayValue else { throw err("Bad VAE output") }
                    let sC = rgb.strides[1].intValue, sH = rgb.strides[2].intValue, sW = rgb.strides[3].intValue
                    let ptr = rgb.dataPointer.assumingMemoryBound(to: Float16.self)
                    let py0 = y0 * 8, px0 = x0 * 8
                    let wy = feather1D(pos: py0, tilePx: tilePx, totalPx: outH, feather: featherPx)
                    let wx = feather1D(pos: px0, tilePx: tilePx, totalPx: outW, feather: featherPx)
                    for y in 0..<tilePx {
                        let wRow = wy[y]
                        let dstRow = (py0 + y) * outW + px0
                        let srcRow = y * sH
                        for x in 0..<tilePx {
                            let w = wRow * wx[x]
                            let d = dstRow + x
                            let s = srcRow + x * sW
                            wSum[d] += w
                            acc[d] += w * Float(ptr[s])
                            acc[plane + d] += w * Float(ptr[sC + s])
                            acc[2 * plane + d] += w * Float(ptr[2 * sC + s])
                        }
                    }
                }
            }
        }
        for i in 0..<plane {
            let inv = 1.0 / max(wSum[i], 1e-6)
            acc[i] *= inv
            acc[plane + i] *= inv
            acc[2 * plane + i] *= inv
        }
        return (AnimaMath.rgbPlanesToImage(acc, w: outW, h: outH), totalTiles)
    }

    func generate(_ req: GenRequest, isCancelled: () -> Bool, onStatus: (String) -> Void) throws -> GenResult {
        let realSeq = (req.width / 16) * (req.height / 16)
        let rawMF = AnimaAssets.scan(bucket: "AnimaMF")
        let isSF = AnimaAssets.isSF(in: rawMF)
        let mfAssets = isSF ? AnimaAssets.resolveSF(from: rawMF, seqLen: 4096) : rawMF
        let (mfChunks, mfCov) = AnimaAssets.discoverChunks(in: mfAssets)
        let sfOK = isSF && mfAssets["dit_stem"] != nil && mfAssets["dit_head"] != nil && realSeq <= 4096 && req.width >= 512 && req.height >= 512 && req.width % 16 == 0 && req.height % 16 == 0 && (0..<28).allSatisfy { mfCov.contains($0) }
        let useMF = sfOK || (!isSF && mfAssets["dit_stem"] != nil && mfAssets["dit_head"] != nil && AnimaAssets.mfBuckets(in: mfAssets).contains(realSeq) && (0..<28).allSatisfy { mfCov.contains($0) })
        let seqLen = sfOK ? 4096 : realSeq
        let bucket = useMF ? "AnimaMF" : AnimaBucket.name(width: req.width, height: req.height)
        let mfFn: String? = (useMF && !sfOK) ? "s\(seqLen)" : nil
        let ditAssets = useMF ? mfAssets : AnimaAssets.scan(bucket: bucket)
        let sharedAssets = bucket == "Anima512" ? ditAssets : AnimaAssets.scan(bucket: "Anima512")
        let (chunks, cov) = useMF ? (mfChunks, mfCov) : AnimaAssets.discoverChunks(in: ditAssets)
        if let firstMiss = (0..<28).first(where: { !cov.contains($0) }) {
            throw err("Incomplete \(bucket): missing DiT block \(firstMiss) (\(cov.count)/28)")
        }
        let lh = req.height / 8, lw = req.width / 8
        let useCFG = req.cfg > 1.001
        var minFree = availMB(), peakFP = footprintMB()
        let rTag = useMF ? (sfOK ? (realSeq == 4096 ? "(s4096)" : "(s4096p\(4096 - realSeq))") : "(\(mfFn!))") : ""
        NaKliLog.write("START \(req.width)x\(req.height)\(rTag) b=\(bucket) steps=\(req.steps) cfg=\(req.cfg) plen=\(req.prompt.count) free=\(Int(minFree)) fp=\(Int(peakFP)) \(thermStr())")
        do {
            let plist = useCFG ? [req.prompt, req.negative] : [req.prompt]
            if !plist.allSatisfy({ ctxCache[$0] != nil }) { pool.acquireStage(.textEncoder, reserveMB: 550) }
            let t0 = CFAbsoluteTimeGetCurrent()
            let (ctxMap, tokMap, textSeqLen, adapterMasked) = try encodePrompts(plist, bucket: bucket, ditAssets: ditAssets, sharedAssets: sharedAssets, onStatus: onStatus)
            let tTE = CFAbsoluteTimeGetCurrent() - t0
            let (tf, tp) = sampleMem(&minFree, &peakFP)
            let (qTok, tTok) = tokMap[req.prompt] ?? (0, 0)
            NaKliLog.write(String(format: "TE %.2fs tok=%d/%d@%d free=%d fp=%d %@", tTE, qTok, tTok, textSeqLen, Int(tf), Int(tp), thermStr()))
            if isCancelled() { throw err("Cancelled") }
            let (cos3, sin3) = try AnimaMath.rope3D(hp: lh / 2, wp: lw / 2, headDim: 128, padToSeq: seqLen)
            var lat = AnimaMath.gaussian(count: 16 * lh * lw, seed: req.seed)
            let sigmas = (0...req.steps).map { i -> Float in let u = Float(req.steps - i) / Float(req.steps); return (req.shift * u) / (1.0 + (req.shift - 1.0) * u) }
            let desc = ModelDescriptor.fromAnima(bucket: bucket, assets: ditAssets, blockNames: chunks, seqLen: seqLen, isMF: useMF, isSF: sfOK)
            let cacheKey = sfOK ? "AnimaSF:c\(desc.chunkSize):s4096" : (useMF ? "AnimaMF:c\(desc.chunkSize):\(mfFn!)" : "\(bucket):\(lh)x\(lw)")
            var stem: MLModel, head: MLModel, ping: (MLMultiArray, MLMultiArray)
            let tL0 = CFAbsoluteTimeGetCurrent()
            cacheLock.lock()
            let shHit = cachedKey == cacheKey && cachedStem != nil && cachedHead != nil && cachedPing != nil
            if shHit { stem = cachedStem!; head = cachedHead!; ping = cachedPing!; cacheLock.unlock() }
            else {
                cacheLock.unlock(); clearCache("switch")
                onStatus("Loading \(bucket) stem...")
                stem = try loadModel(stem: "dit_stem", assets: ditAssets, cacheBucket: desc.cacheBucket, functionName: mfFn, onStatus: onStatus)
                onStatus("Loading \(bucket) head...")
                head = try loadModel(stem: "dit_head", assets: ditAssets, cacheBucket: desc.cacheBucket, functionName: mfFn, onStatus: onStatus)
                let aPB = try makePixelBuffer(width: seqLen, height: 2048, format: kCVPixelFormatType_OneComponent16Half)
                let bPB = try makePixelBuffer(width: seqLen, height: 2048, format: kCVPixelFormatType_OneComponent16Half)
                ping = (MLMultiArray(pixelBuffer: aPB, shape: shapeNS([1, 2048, 1, seqLen])), MLMultiArray(pixelBuffer: bPB, shape: shapeNS([1, 2048, 1, seqLen])))
                cacheLock.lock(); cachedKey = cacheKey; cachedStem = stem; cachedHead = head; cachedPing = ping; cacheLock.unlock()
            }
            let stRes = try pool.prepare(desc, isCancelled: isCancelled, onStatus: onStatus)
            let tLoad = (shHit && stRes.hit) ? 0.0 : (CFAbsoluteTimeGetCurrent() - tL0)
            let _ = sampleMem(&minFree, &peakFP)
            NaKliLog.write(String(format: "LOAD %.2fs hit=%d c=%d mode=%@ wm=%d/%d p=%@ %@ %@", tLoad, (shHit && stRes.hit) ? 1 : 0, desc.chunkSize, pool.currentMode, stRes.wm, stRes.total, pool.pressureLevel, sysMem().text, thermStr()))
            var pingU: (MLMultiArray, MLMultiArray)? = nil
            if useCFG {
                let uA = try makePixelBuffer(width: seqLen, height: 2048, format: kCVPixelFormatType_OneComponent16Half)
                let uB = try makePixelBuffer(width: seqLen, height: 2048, format: kCVPixelFormatType_OneComponent16Half)
                pingU = (MLMultiArray(pixelBuffer: uA, shape: shapeNS([1, 2048, 1, seqLen])), MLMultiArray(pixelBuffer: uB, shape: shapeNS([1, 2048, 1, seqLen])))
            }
            let mMeta: (buckets: [Int], loraRank: Int, kRes: Float) = useMF ? AnimaAssets.mfMeta(in: rawMF) : ([], 0, 16.0)
            var loraBuf: LoRABuffer? = nil
            if mMeta.loraRank > 0 {
                let act = req.loras.filter { !$0.file.isEmpty && abs($0.strength) > 1e-4 }
                let lk = act.isEmpty ? "none:\(mMeta.loraRank)" : "\(mMeta.loraRank)|\(mMeta.kRes)|" + act.map { "\($0.file)=\(String(format: "%.3f", $0.strength))" }.joined(separator: ",")
                if let cl = cachedLoRA, cl.key == lk { loraBuf = cl }
                else {
                    onStatus(act.isEmpty ? "Preparing LoRA..." : "Fusing \(act.count) LoRA(s)...")
                    let tl0 = CFAbsoluteTimeGetCurrent()
                    let nb = try LoRALoader.load(configs: req.loras, rank: mMeta.loraRank, kRes: mMeta.kRes)
                    cachedLoRA = nb; loraBuf = nb
                    NaKliLog.write(String(format: "LORA_PREP %.2fs %@", CFAbsoluteTimeGetCurrent() - tl0, nb.summary))
                }
            }
            let tR0 = CFAbsoluteTimeGetCurrent()
            var tCPU = 0.0
            for i in 0..<req.steps {
                if isCancelled() { throw err("Cancelled") }
                onStatus("Step \(i + 1)/\(req.steps)...")
                let ts0 = CFAbsoluteTimeGetCurrent(); var sCPU = 0.0
                try autoreleasepool {
                    let tc0 = CFAbsoluteTimeGetCurrent()
                    let xLat = useMF ? try patchifyToFP16(lat, lh: lh, lw: lw, padToSeq: seqLen) : try copyLatentTileToFP16(lat, fullH: lh, fullW: lw, y0: 0, x0: 0, tileH: lh, tileW: lw)
                    let tSin = try AnimaMath.tSinVec(sigmas[i]); sCPU += CFAbsoluteTimeGetCurrent() - tc0
                    pool.beginPass()
                    let (vFin, c1) = try runStep(xLat: xLat, tSin: tSin, ctxC: ctxMap[req.prompt]!, ctxU: useCFG ? ctxMap[req.negative]! : nil, cfg: req.cfg, cos3: cos3, sin3: sin3, stem: stem, head: head, pingC: ping, pingU: pingU, blockRanges: desc.blockRanges, lh: lh, lw: lw, isMF: useMF, loraBuf: loraBuf, logTop5: i == 0); sCPU += c1
                    let tc2 = CFAbsoluteTimeGetCurrent(); let dt = sigmas[i + 1] - sigmas[i]
                    for j in 0..<lat.count { lat[j] += dt * vFin[j] }; sCPU += CFAbsoluteTimeGetCurrent() - tc2
                }
                tCPU += sCPU
                let (sf, sp) = sampleMem(&minFree, &peakFP)
                let ps = pool.passStats(); let ov = ps.loadSec > 0 ? Int(max(0, min(100, (1.0 - ps.waitSec / ps.loadSec) * 100.0))) : 0; let sTag = ps.streamed > 0 ? String(format: " sl=%.2fs sw=%.2fs ov=%d%%", ps.loadSec, ps.waitSec, ov) : ""; NaKliLog.write(String(format: "S%d/%d %.0fms cpu=%.0fms%@ %@ %@", i + 1, req.steps, (CFAbsoluteTimeGetCurrent() - ts0) * 1000.0, sCPU * 1000.0, sTag, sysMem().text, thermStr()))
            }
            let tRun = CFAbsoluteTimeGetCurrent() - tR0
            if isCancelled() { throw err("Cancelled") }
            pool.acquireStage(.vae, reserveMB: 350)
            let tV0 = CFAbsoluteTimeGetCurrent(); var imgOpt: UIImage?; var tileCount = 1
            try autoreleasepool {
                let vae = try loadSharedModel(stem: "vae_dec_512", bucket: bucket, ditAssets: ditAssets, sharedAssets: sharedAssets, onStatus: onStatus)
                let (decoded, usedTiles) = try decodeVAETiled(lat: lat, lh: lh, lw: lw, vae: vae, isCancelled: isCancelled, onStatus: onStatus)
                imgOpt = decoded; tileCount = usedTiles
            }
            guard let img = imgOpt, let png = img.pngData() else { throw err("PNG encode failed") }
            let tVAE = CFAbsoluteTimeGetCurrent() - tV0
            let (vf, vp) = sampleMem(&minFree, &peakFP)
            NaKliLog.write(String(format: "VAE %.2fs(%dt) free=%d fp=%d %@", tVAE, tileCount, Int(vf), Int(vp), thermStr()))
            let outDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("NaKliOutputs", isDirectory: true)
            try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
            let pngURL = outDir.appendingPathComponent("nakli_\(req.width)x\(req.height)_\(Int(Date().timeIntervalSince1970))_\(req.seed).png")
            try png.write(to: pngURL, options: .atomic)
            let lVar = lat.reduce(Float(0)) { $0 + $1 * $1 } / Float(max(lat.count, 1))
            let lMax = lat.reduce(Float(0)) { max($0, abs($1)) }
            let qFlag = qTok > textSeqLen ? "!" : "", tFlag = tTok > textSeqLen ? "!" : ""
            let vaeTag = tileCount > 1 ? String(format: "VAE %.2fs(%dt)", tVAE, tileCount) : String(format: "VAE %.2fs", tVAE)
            let ctxArr = ctxMap[req.prompt]!; let cp = ctxArr.dataPointer.assumingMemoryBound(to: Float16.self)
            var cMax: Float = 0, cBad = false
            for i in 0..<ctxArr.count { let v = Float(cp[i]); if !v.isFinite { cBad = true } else { cMax = max(cMax, abs(v)) } }
            let ctxTag = cBad ? "NaN!" : String(format: "%.1f", cMax), mTag = adapterMasked ? "m" : ""
            let avgS = tRun / Double(max(req.steps, 1))
            let lTag = (loraBuf != nil && loraBuf!.summary != "None") ? " | \(loraBuf!.summary)" : ""
            let report = String(format: "TE %.2fs | Load %.2fs | Run %.2fs(%.2fs/st) | CPU %.2fs | %@ | %.2fs | %dx%d%@ | tok=%d%@/%d%@@%d%@ | ctx=%@%@ | fp=%.0fMB free=%.0fMB | lat=%.2f/%.1f",
                                tTE, tLoad, tRun, avgS, tCPU, vaeTag, tTE + tLoad + tRun + tVAE, req.width, req.height, rTag, qTok, qFlag, tTok, tFlag, textSeqLen, mTag, ctxTag, lTag, peakFP, minFree, sqrt(lVar), lMax)
            NaKliLog.write("DONE \(report)")
            return GenResult(image: img, pngURL: pngURL, report: report)
        } catch {
            NaKliLog.write("ERR \(error.localizedDescription) free=\(Int(availMB())) fp=\(Int(footprintMB())) \(thermStr())")
            throw error
        }
    }
}
