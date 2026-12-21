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
}

struct GenResult {
    var image: UIImage
    var pngURL: URL
    var report: String
}

final class AnimaPipeline {
    private var ctxCache: [String: MLMultiArray] = [:]
    private let chunks = ["dit_b00_03", "dit_b04_07", "dit_b08_11", "dit_b12_15", "dit_b16_19", "dit_b20_23", "dit_b24_27"]

    private func err(_ msg: String) -> NSError {
        NSError(domain: "NaKli.Gen", code: -1, userInfo: [NSLocalizedDescriptionKey: msg])
    }

    private func loadModel(stem: String, assets: [String: URL], onStatus: (String) -> Void) throws -> MLModel {
        let u = try AnimaAssets.compiledModel(stem: stem, assets: assets, onStatus: onStatus)
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        return try MLModel(contentsOf: u, configuration: cfg)
    }

    private func copyLatentToFP16(_ src: [Float], h: Int, w: Int) throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: [1, 16, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
        let sC = arr.strides[1].intValue, sH = arr.strides[2].intValue, sW = arr.strides[3].intValue
        let p = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for c in 0..<16 {
            for y in 0..<h {
                for x in 0..<w { p[c * sC + y * sH + x * sW] = Float16(src[(c * h + y) * w + x]) }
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

    private func encodePrompts(_ prompts: [String], assets: [String: URL], onStatus: (String) -> Void) throws -> [String: MLMultiArray] {
        let need = prompts.filter { ctxCache[$0] == nil }
        if need.isEmpty { return Dictionary(uniqueKeysWithValues: prompts.map { ($0, ctxCache[$0]!) }) }
        guard let qEmbURL = assets["qwen3_embed_tokens.bin"],
              let qTokURL = assets["qwen3_tokenizer.json"],
              let tEmbURL = assets["t5_embed_tokens.bin"],
              let tTokURL = assets["t5_tokenizer.json"] else {
            throw err("Missing tokenizer or embed_tokens.bin in Files/NaKli/Anima512")
        }
        var theta = 1_000_000.0
        if let metaU = assets["text_meta.json"], let d = try? Data(contentsOf: metaU),
           let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
           let th = (j["rope_theta"] as? NSNumber)?.doubleValue { theta = th }
        let qBPE = try Qwen3BPE(jsonURL: qTokURL)
        let tUni = try T5Unigram(jsonURL: tTokURL)
        let (qc, qs) = try AnimaMath.rope1D(seqLen: 128, dim: 128, theta: theta)
        let (tc, ts) = try AnimaMath.rope1D(seqLen: 128, dim: 64, theta: 10_000.0)
        var qHidden: [String: MLMultiArray] = [:]
        try autoreleasepool {
            onStatus("Loading Qwen3-0.6B...")
            let qModel = try loadModel(stem: "qwen3_06b_w8a16", assets: assets, onStatus: onStatus)
            for p in need {
                onStatus("Encoding text...")
                let (qids, qlen) = qBPE.encode(p, maxLen: 128)
                let x = try EmbedLookup.load(binURL: qEmbURL, tokenIDs: qids, dim: 1024, seqLen: 128)
                let mask = try AnimaMath.causalMask(seqLen: 128, validCount: qlen)
                let inp = try MLDictionaryFeatureProvider(dictionary: ["x": x, "cos": qc, "sin": qs, "mask": mask])
                let out = try qModel.prediction(from: inp)
                guard let h = out.featureValue(for: "hidden")?.multiArrayValue else { throw err("Missing hidden output") }
                qHidden[p] = h
            }
        }
        try autoreleasepool {
            onStatus("Loading LLM Adapter...")
            let aModel = try loadModel(stem: "llm_adapter", assets: assets, onStatus: onStatus)
            for p in need {
                let tids = tUni.encode(p, maxLen: 128)
                let te = try EmbedLookup.load(binURL: tEmbURL, tokenIDs: tids, dim: 1024, seqLen: 128)
                let inp = try MLDictionaryFeatureProvider(dictionary: ["qwen_h": qHidden[p]!, "t5_emb": te, "cos": tc, "sin": ts])
                let out = try aModel.prediction(from: inp)
                guard let c = out.featureValue(for: "ctx")?.multiArrayValue else { throw err("Missing ctx output") }
                ctxCache[p] = c
            }
        }
        if ctxCache.count > 16 {
            let keep = Set(prompts)
            ctxCache = ctxCache.filter { keep.contains($0.key) }
        }
        return Dictionary(uniqueKeysWithValues: prompts.map { ($0, ctxCache[$0]!) })
    }

    private func runOnePass(xLat: MLMultiArray, tSin: MLMultiArray, ctx: MLMultiArray, cos3: MLMultiArray, sin3: MLMultiArray, stem: MLModel, blks: [MLModel], head: MLModel, lh: Int, lw: Int) throws -> [Float] {
        let sOut = try stem.prediction(from: MLDictionaryFeatureProvider(dictionary: ["x_lat": xLat, "t_sin": tSin]))
        guard var h = sOut.featureValue(for: "x")?.multiArrayValue,
              let emb = sOut.featureValue(for: "emb")?.multiArrayValue,
              let lora = sOut.featureValue(for: "lora")?.multiArrayValue else { throw err("Bad stem outputs") }
        for bm in blks {
            let bOut = try bm.prediction(from: MLDictionaryFeatureProvider(dictionary: ["x": h, "emb": emb, "lora": lora, "ctx": ctx, "cos": cos3, "sin": sin3]))
            guard let nh = bOut.featureValue(for: "y")?.multiArrayValue else { throw err("Bad block output") }
            h = nh
        }
        let hOut = try head.prediction(from: MLDictionaryFeatureProvider(dictionary: ["x": h, "emb": emb, "lora": lora]))
        guard let v = hOut.featureValue(for: "v_pred")?.multiArrayValue else { throw err("Bad head output") }
        return copyFP16ToFloats(v, h: lh, w: lw)
    }

    func generate(_ req: GenRequest, isCancelled: () -> Bool, onStatus: (String) -> Void) throws -> GenResult {
        let assets = AnimaAssets.scan()
        let lh = req.height / 8, lw = req.width / 8
        let useCFG = req.cfg > 1.001
        let t0 = CFAbsoluteTimeGetCurrent()
        let plist = useCFG ? [req.prompt, req.negative] : [req.prompt]
        let ctxMap = try encodePrompts(plist, assets: assets, onStatus: onStatus)
        let tTE = CFAbsoluteTimeGetCurrent() - t0
        if isCancelled() { throw err("Cancelled") }
        let (cos3, sin3) = try AnimaMath.rope3D(hp: lh / 2, wp: lw / 2, headDim: 128)
        var lat = AnimaMath.gaussian(count: 16 * lh * lw, seed: req.seed)
        let sigmas = (0...req.steps).map { i -> Float in
            let u = Float(req.steps - i) / Float(req.steps)
            return (req.shift * u) / (1.0 + (req.shift - 1.0) * u)
        }
        let tD0 = CFAbsoluteTimeGetCurrent()
        try autoreleasepool {
            onStatus("Loading Anima DiT...")
            let stem = try loadModel(stem: "dit_stem", assets: assets, onStatus: onStatus)
            var blks: [MLModel] = []
            for nm in chunks { blks.append(try loadModel(stem: nm, assets: assets, onStatus: onStatus)) }
            let head = try loadModel(stem: "dit_head", assets: assets, onStatus: onStatus)
            for i in 0..<req.steps {
                if isCancelled() { throw err("Cancelled") }
                onStatus("Step \(i + 1)/\(req.steps)...")
                let xLat = try copyLatentToFP16(lat, h: lh, w: lw)
                let tSin = try AnimaMath.tSinVec(sigmas[i])
                let vCond = try runOnePass(xLat: xLat, tSin: tSin, ctx: ctxMap[req.prompt]!, cos3: cos3, sin3: sin3, stem: stem, blks: blks, head: head, lh: lh, lw: lw)
                let vFin: [Float]
                if useCFG {
                    let vUnc = try runOnePass(xLat: xLat, tSin: tSin, ctx: ctxMap[req.negative]!, cos3: cos3, sin3: sin3, stem: stem, blks: blks, head: head, lh: lh, lw: lw)
                    vFin = zip(vUnc, vCond).map { $0 + req.cfg * ($1 - $0) }
                } else { vFin = vCond }
                let dt = sigmas[i + 1] - sigmas[i]
                for j in 0..<lat.count { lat[j] += dt * vFin[j] }
            }
        }
        let tDiT = CFAbsoluteTimeGetCurrent() - tD0
        if isCancelled() { throw err("Cancelled") }
        let tV0 = CFAbsoluteTimeGetCurrent()
        var imgOpt: UIImage?
        try autoreleasepool {
            onStatus("Decoding VAE...")
            let vae = try loadModel(stem: "vae_dec_512", assets: assets, onStatus: onStatus)
            let z = try copyLatentToFP16(lat, h: lh, w: lw)
            let vOut = try vae.prediction(from: MLDictionaryFeatureProvider(dictionary: ["z": z]))
            guard let rgb = vOut.featureValue(for: "rgb")?.multiArrayValue else { throw err("Bad VAE output") }
            imgOpt = AnimaMath.rgbToImage(rgb, w: req.width, h: req.height)
        }
        guard let img = imgOpt, let png = img.pngData() else { throw err("PNG encode failed") }
        let tVAE = CFAbsoluteTimeGetCurrent() - tV0
        let outDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("NaKliOutputs", isDirectory: true)
        try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let pngURL = outDir.appendingPathComponent("nakli_\(Int(Date().timeIntervalSince1970))_\(req.seed).png")
        try png.write(to: pngURL, options: .atomic)
        let lVar = lat.reduce(Float(0)) { $0 + $1 * $1 } / Float(max(lat.count, 1))
        let lMax = lat.reduce(Float(0)) { max($0, abs($1)) }
        let report = String(format: "TE %.2fs | DiT %.2fs | VAE %.2fs | %.2fs | lat=%.2f/%.1f", tTE, tDiT, tVAE, tTE + tDiT + tVAE, sqrt(lVar), lMax)
        return GenResult(image: img, pngURL: pngURL, report: report)
    }
}
