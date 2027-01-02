import CoreML
import Darwin
import Foundation

enum EmbedLookup {
    static func load(binURL: URL, tokenIDs: [Int], dim: Int = 1024, seqLen: Int = 128) throws -> MLMultiArray {
        let fd = Darwin.open(binURL.path, O_RDONLY)
        guard fd >= 0 else {
            throw NSError(domain: "NaKli.Emb", code: Int(errno), userInfo: [NSLocalizedDescriptionKey: "Cannot open \(binURL.lastPathComponent)"])
        }
        defer { Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0 else {
            throw NSError(domain: "NaKli.Emb", code: -1, userInfo: [NSLocalizedDescriptionKey: "fstat failed"])
        }
        let rowBytes = dim * 2
        let maxRows = Int(st.st_size) / rowBytes
        let arr = try MLMultiArray(shape: [1, NSNumber(value: dim), 1, NSNumber(value: seqLen)], dataType: .float16)
        let sC = arr.strides[1].intValue
        let sT = arr.strides[3].intValue
        let dst = arr.dataPointer.assumingMemoryBound(to: UInt16.self)
        var row = [UInt16](repeating: 0, count: dim)
        for t in 0..<seqLen {
            let tid = t < tokenIDs.count ? max(0, min(tokenIDs[t], maxRows - 1)) : 0
            let off = off_t(tid) * off_t(rowBytes)
            row.withUnsafeMutableBytes { raw in
                var got = 0
                let base = raw.baseAddress!
                while got < rowBytes {
                    let n = Darwin.pread(fd, base.advanced(by: got), rowBytes - got, off + off_t(got))
                    if n > 0 { got += n }
                    else if n < 0 && errno == EINTR { continue }
                    else { break }
                }
            }
            for c in 0..<dim {
                dst[c * sC + t * sT] = row[c]
            }
        }
        return arr
    }
}

enum AnimaBucket {
    static func name(width: Int, height: Int) -> String {
        if width == 512 && height == 512 { return "Anima512" }
        if width == 1024 && height == 1024 { return "Anima1024" }
        return "Anima\(width)x\(height)"
    }
}

struct BucketStatus {
    var bucket: String
    var chunkCount: Int
    var coveredBlocks: Int
    var hasStem: Bool
    var hasHead: Bool
    var missingShared: [String]
    var ready: Bool
    var summary: String
}

enum AnimaAssets {
    static let sharedKeys = [
        "qwen3_06b_w8a16",
        "llm_adapter",
        "vae_dec_512",
        "qwen3_embed_tokens.bin",
        "qwen3_tokenizer.json",
        "t5_embed_tokens.bin",
        "t5_tokenizer.json"
    ]

    static func rootDir(bucket: String = "Anima512") -> URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(bucket, isDirectory: true)
    }

    static func compiledDir(bucket: String = "Anima512") -> URL {
        let appSup = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let u = appSup.appendingPathComponent("NaKliCompiled/\(bucket)", isDirectory: true)
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        DownloadVerify.excludeBackup(u)
        return u
    }

    static func ensureDirs() {
        try? FileManager.default.createDirectory(at: rootDir(bucket: "AnimaMF"), withIntermediateDirectories: true)
        LoRAInfo.ensureDir()
    }

    static func isSF(in assets: [String: URL]) -> Bool {
        assets["sf_4096_dit_stem"] != nil && assets["sfw_dit_stem"] != nil
    }

    static func resolveSF(from assets: [String: URL], seqLen: Int = 4096) -> [String: URL] {
        var out: [String: URL] = [:]
        let pref = "sf_\(seqLen)_"
        for (k, u) in assets {
            if k.hasPrefix("sf_") || k.hasPrefix("sfw_") || k.hasPrefix("dit_b") || k == "dit_stem" || k == "dit_head" { continue }
            out[k] = u
        }
        for (k, u) in assets where k.hasPrefix(pref) {
            let stem = String(k.dropFirst(pref.count))
            if let wb = assets["sfw_\(stem)"] { out[stem] = u; out["sfw_\(stem)"] = wb }
        }
        return out
    }

    static func mfBuckets(in assets: [String: URL]) -> [Int] {
        if isSF(in: assets) { return [4096] }
        guard let u = assets["dit_meta.json"], let d = try? Data(contentsOf: u),
              let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
              (j["format"] as? String) == "mf",
              let arr = j["buckets"] as? [NSNumber] else { return [] }
        return arr.map(\.intValue).filter { $0 > 0 }.sorted()
    }

    static func mfMeta(in assets: [String: URL]) -> (buckets: [Int], loraRank: Int, kRes: Float) {
        if isSF(in: assets) {
            var lr = 32, kr: Float = 16.0
            if let u = assets["dit_meta.json"], let d = try? Data(contentsOf: u), let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
                if let r = (j["lora_rank"] as? NSNumber)?.intValue { lr = r }
                if let k = (j["k_res"] as? NSNumber)?.floatValue { kr = k }
            }
            return ([4096], lr, kr)
        }
        guard let u = assets["dit_meta.json"], let d = try? Data(contentsOf: u),
              let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
              (j["format"] as? String) == "mf",
              let arr = j["buckets"] as? [NSNumber] else { return ([], 0, 16.0) }
        let lr = (j["lora_rank"] as? NSNumber)?.intValue ?? 0
        let kr = (j["k_res"] as? NSNumber)?.floatValue ?? 16.0
        return (arr.map(\.intValue).filter { $0 > 0 }.sorted(), lr, kr)
    }

    static func scan(bucket: String = "Anima512") -> [String: URL] {
        let fm = FileManager.default
        let docs = fm.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let root = rootDir(bucket: bucket)
        let bases = [root, docs.appendingPathComponent("NaKliModels/\(bucket)", isDirectory: true)]
        var found: [String: URL] = [:]
        for base in bases where fm.fileExists(atPath: base.path) {
            DownloadVerify.excludeBackup(base)
            guard let en = fm.enumerator(at: base, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else { continue }
            for case let u as URL in en {
                let name = u.lastPathComponent
                let ext = u.pathExtension
                let p = u.path
                if p.contains("/sf/") {
                    if ext == "mlpackage" || ext == "mlmodelc" {
                        if p.contains("/sf/s4096/") { found["sf_4096_\(u.deletingPathExtension().lastPathComponent)"] = u }
                        en.skipDescendants()
                    }
                    continue
                }
                if p.contains("/sf_weights/") {
                    if ext == "bin" { found["sfw_\(u.deletingPathExtension().lastPathComponent)"] = u }
                    continue
                }
                if ext == "mlmodelc" || ext == "mlpackage" {
                    let stem = u.deletingPathExtension().lastPathComponent
                    if ext == "mlmodelc" || found[stem + ".mlmodelc"] == nil {
                        found[name] = u
                        if found[stem] == nil || ext == "mlmodelc" { found[stem] = u }
                    }
                    en.skipDescendants()
                } else if ext == "bin" || ext == "json" {
                    if found[name] == nil { found[name] = u }
                }
            }
        }
        return found
    }

    static func discoverChunks(in assets: [String: URL]) -> (stems: [String], covered: Set<Int>) {
        var items: [(start: Int, end: Int, stem: String)] = []
        var seen = Set<String>()
        for k in assets.keys where !k.contains(".") && k.hasPrefix("dit_b") && seen.insert(k).inserted {
            let parts = k.dropFirst(5).split(separator: "_")
            guard let s = parts.first.flatMap({ Int($0) }), s >= 0 else { continue }
            let e = parts.count >= 2 ? (Int(parts[1]) ?? s) : s
            guard e >= s && e < 64 else { continue }
            items.append((s, e, k))
        }
        items.sort { $0.start < $1.start }
        var cov = Set<Int>()
        for it in items {
            for b in it.start...it.end { cov.insert(b) }
        }
        return (items.map(\.stem), cov)
    }

    static func status(bucket: String) -> BucketStatus {
        let rawOwn = scan(bucket: bucket)
        let own = (bucket == "AnimaMF" && isSF(in: rawOwn)) ? resolveSF(from: rawOwn, seqLen: 4096) : rawOwn
        let shared = bucket == "Anima512" ? own : scan(bucket: "Anima512")
        let (stems, cov) = discoverChunks(in: own)
        let hasStem = own["dit_stem"] != nil
        let hasHead = own["dit_head"] != nil
        let missingShared = sharedKeys.filter { own[$0] == nil && shared[$0] == nil }
        let missingBlocks = (0..<28).filter { !cov.contains($0) }
        let ready = hasStem && hasHead && missingBlocks.isEmpty && missingShared.isEmpty
        let summary: String
        if ready {
            summary = "\(bucket): ready (\(stems.count) chunks)"
        } else if own.isEmpty {
            summary = "\(bucket): empty"
        } else {
            var bits = ["\(cov.count)/28 blk"]
            if !hasStem { bits.append("-stem") }
            if !hasHead { bits.append("-head") }
            if !missingShared.isEmpty { bits.append("-shared(\(missingShared.count))") }
            summary = "\(bucket): " + bits.joined(separator: " ")
        }
        return BucketStatus(
            bucket: bucket,
            chunkCount: stems.count,
            coveredBlocks: cov.count,
            hasStem: hasStem,
            hasHead: hasHead,
            missingShared: missingShared,
            ready: ready,
            summary: summary
        )
    }

    static func compiledModel(stem: String, assets: [String: URL], cacheBucket: String = "Anima512", onStatus: (String) -> Void) throws -> URL {
        guard let src = assets[stem] else {
            throw NSError(domain: "NaKli.Assets", code: -1, userInfo: [NSLocalizedDescriptionKey: "Missing \(stem).mlpackage in Files/NaKli/\(cacheBucket)"])
        }
        if src.pathExtension == "mlmodelc" { return src }
        let cached = compiledDir(bucket: cacheBucket).appendingPathComponent("\(stem).mlmodelc", isDirectory: true)
        let fm = FileManager.default
        let mmURL = src.appendingPathComponent("Data/com.apple.CoreML/model.mlmodel")
        let sVals = try? mmURL.resourceValues(forKeys: [.contentModificationDateKey, .fileSizeKey])
        let sDate = sVals?.contentModificationDate ?? (try? src.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate
        let sSz = sVals?.fileSize ?? 0
        let stampURL = cached.appendingPathComponent(".stamp")
        let stamp = "\(sSz)|\(Int(sDate?.timeIntervalSince1970 ?? 0))"
        if fm.fileExists(atPath: cached.appendingPathComponent("model.mil").path) {
            if let oldSt = try? String(contentsOf: stampURL, encoding: .utf8) {
                if oldSt == stamp { return cached }
            } else if stem != "krea2_b02" {
                let cDate = (try? cached.appendingPathComponent("model.mil").resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate
                if let sDate, let cDate, cDate >= sDate { return cached }
            }
        }
        onStatus("Compiling \(cacheBucket)/\(stem)...")
        var stage: URL? = nil
        var compSrc = src
        if let wBin = assets["sfw_\(stem)"] {
            let st = compiledDir(bucket: cacheBucket).appendingPathComponent("_stg_\(stem).mlpackage", isDirectory: true)
            try? fm.removeItem(at: st)
            try fm.createDirectory(at: st.appendingPathComponent("Data/com.apple.CoreML/weights", isDirectory: true), withIntermediateDirectories: true)
            func lk(_ a: URL, _ b: URL) throws { if (try? fm.linkItem(at: a, to: b)) == nil { try fm.copyItem(at: a, to: b) } }
            try lk(src.appendingPathComponent("Manifest.json"), st.appendingPathComponent("Manifest.json"))
            try lk(src.appendingPathComponent("Data/com.apple.CoreML/model.mlmodel"), st.appendingPathComponent("Data/com.apple.CoreML/model.mlmodel"))
            try lk(wBin, st.appendingPathComponent("Data/com.apple.CoreML/weights/weight.bin"))
            stage = st; compSrc = st
        }
        defer { if let st = stage { try? fm.removeItem(at: st) } }
        let tc0 = CFAbsoluteTimeGetCurrent()
        NaKliLog.write("COMP start \(cacheBucket)/\(stem) sz=\(sSz) fp=\(Int(footprintMB())) \(sysMem().text)")
        let tmp = try MLModel.compileModel(at: compSrc)
        NaKliLog.write(String(format: "COMP done %@/%@ %.0fms fp=%d %@", cacheBucket, stem, (CFAbsoluteTimeGetCurrent() - tc0) * 1000.0, Int(footprintMB()), sysMem().text))
        if fm.fileExists(atPath: cached.path) { _ = try fm.replaceItemAt(cached, withItemAt: tmp) }
        else { try fm.moveItem(at: tmp, to: cached) }
        try? stamp.write(to: stampURL, atomically: true, encoding: .utf8)
        let isSFW = assets["sfw_\(stem)"] != nil
        let rawW = src.appendingPathComponent("Data/com.apple.CoreML/weights/weight.bin")
        let wOpt: URL? = assets["sfw_\(stem)"] ?? (fm.fileExists(atPath: rawW.path) ? rawW : nil)
        if let wBin = wOpt {
            let cw = cached.appendingPathComponent("weights/weight.bin")
            let bak = cached.appendingPathComponent("weights/_wb.bak")
            var canLink = isSFW
            if !canLink && fm.fileExists(atPath: cw.path) {
                let sz1 = (try? wBin.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
                let sz2 = (try? cw.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
                if sz1 > 0 && sz1 == sz2, let a = try? FileHandle(forReadingFrom: wBin), let b = try? FileHandle(forReadingFrom: cw) {
                    defer { try? a.close(); try? b.close() }
                    let n = min(4096, sz1)
                    if let ah = try? a.read(upToCount: n), let bh = try? b.read(upToCount: n), ah == bh {
                        if sz1 <= n { canLink = true }
                        else if (try? a.seek(toOffset: UInt64(sz1 - n))) != nil, (try? b.seek(toOffset: UInt64(sz1 - n))) != nil,
                                let at = try? a.read(upToCount: n), let bt = try? b.read(upToCount: n), at == bt { canLink = true }
                    }
                }
            }
            if canLink && fm.fileExists(atPath: cw.path) {
                try? fm.removeItem(at: bak)
                if (try? fm.moveItem(at: cw, to: bak)) != nil {
                    if (try? fm.linkItem(at: wBin, to: cw)) != nil { try? fm.removeItem(at: bak) }
                    else { try? fm.moveItem(at: bak, to: cw) }
                }
            }
        }
        return cached
    }
}

struct ResSpec: Hashable, Identifiable {
    let w: Int
    let h: Int
    var s: Int { (w / 16) * (h / 16) }
    var id: String { "\(w)x\(h)" }
    var label: String { "\(w)×\(h)" }
    var ratio: String {
        func g(_ a: Int, _ b: Int) -> Int { b == 0 ? a : g(b, a % b) }
        let d = g(w, h)
        return "\(w / d):\(h / d)"
    }
}

enum AnimaRes {
    static let all: [ResSpec] = [
        ResSpec(w: 1024, h: 1024), ResSpec(w: 768, h: 1360), ResSpec(w: 1360, h: 768),
        ResSpec(w: 832, h: 1248), ResSpec(w: 1248, h: 832), ResSpec(w: 720, h: 1440), ResSpec(w: 1440, h: 720),
        ResSpec(w: 912, h: 1136), ResSpec(w: 1136, h: 912), ResSpec(w: 880, h: 1168), ResSpec(w: 1168, h: 880),
        ResSpec(w: 800, h: 1280), ResSpec(w: 1280, h: 800), ResSpec(w: 688, h: 1488), ResSpec(w: 1488, h: 688),
        ResSpec(w: 1536, h: 656), ResSpec(w: 656, h: 1536), ResSpec(w: 512, h: 2048), ResSpec(w: 2048, h: 512),
    ]
    static let presets: [ResSpec] = [
        ResSpec(w: 1024, h: 1024), ResSpec(w: 768, h: 1360), ResSpec(w: 1360, h: 768),
        ResSpec(w: 832, h: 1248), ResSpec(w: 1248, h: 832), ResSpec(w: 880, h: 1168), ResSpec(w: 1168, h: 880),
        ResSpec(w: 912, h: 1136), ResSpec(w: 1136, h: 912), ResSpec(w: 800, h: 1280), ResSpec(w: 1280, h: 800),
        ResSpec(w: 688, h: 1488), ResSpec(w: 1536, h: 656),
    ]
    static func compatible(mfBuckets: [Int], has512: Bool, has1024: Bool) -> [ResSpec] {
        let bs = Set(mfBuckets)
        if bs.contains(4096) { return all.filter { $0.s <= 4096 && $0.w >= 512 && $0.h >= 512 } }
        return all.filter { bs.contains($0.s) || (has512 && $0.w == 512 && $0.h == 512) || (has1024 && $0.w == 1024 && $0.h == 1024) }
    }
}
