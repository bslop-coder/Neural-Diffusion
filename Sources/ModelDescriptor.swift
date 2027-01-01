import Foundation

struct ResBucketSpec {
    let seqLen: Int
    let functionName: String?
    let execReserveMB: Double
}

struct ModelDescriptor {
    let id: String
    let family: String
    let quant: String
    let bucket: String
    let assets: [String: URL]
    let blockNames: [String]
    let chunkSize: Int
    let blockRanges: [ClosedRange<Int>]
    let blockBytes: [Int64]
    let functionName: String?
    let seqLen: Int
    let execReserveMB: Double
    let loraRank: Int
    let kRes: Float
    let isSF: Bool
    let cacheBucket: String

    var totalBytes: Int64 { blockBytes.reduce(0, +) }
    var isMF: Bool { functionName != nil || isSF }

    static func dirBytes(_ url: URL) -> Int64 {
        var isDir: ObjCBool = false
        let fm = FileManager.default
        guard fm.fileExists(atPath: url.path, isDirectory: &isDir) else { return 0 }
        if !isDir.boolValue {
            return Int64((try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        }
        guard let en = fm.enumerator(at: url, includingPropertiesForKeys: [.fileSizeKey]) else { return 0 }
        var sum: Int64 = 0
        for case let f as URL in en {
            sum += Int64((try? f.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        }
        return sum
    }

    static func estimateExecMB(seqLen: Int, loraRank: Int) -> Double {
        let perTok = loraRank > 0 ? 0.056 : 0.032
        return max(40.0, Double(seqLen) * perTok)
    }

    static func parseRange(_ stem: String, fallback: Int) -> ClosedRange<Int> {
        if stem.hasPrefix("dit_b") {
            let parts = stem.dropFirst(5).split(separator: "_")
            if let s = parts.first.flatMap({ Int($0) }), s >= 0 {
                let e = parts.count >= 2 ? (Int(parts[1]) ?? s) : s
                if e >= s && e < 64 { return s...e }
            }
        }
        return fallback...fallback
    }

    static func fromAnima(bucket: String, assets: [String: URL], blockNames: [String], seqLen: Int, isMF: Bool, isSF: Bool = false) -> ModelDescriptor {
        var loraRank = 0
        var kRes: Float = 16.0
        var family = "anima"
        var quant = "w8a8_a16"
        var metaChunk = 1
        var execOverride: Double? = nil
        if let u = assets["dit_meta.json"], let d = try? Data(contentsOf: u),
           let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
            if let lr = (j["lora_rank"] as? NSNumber)?.intValue { loraRank = lr }
            if let kr = (j["k_res"] as? NSNumber)?.floatValue { kRes = kr }
            if let fam = j["family"] as? String { family = fam }
            if let q = j["quant"] as? String { quant = q }
            if let ch = (j["chunk"] as? NSNumber)?.intValue, ch > 0 { metaChunk = ch }
            if let em = (j["exec_mb"] as? [String: NSNumber])?[String(seqLen)]?.doubleValue { execOverride = em }
        }
        let sizes = blockNames.map { nm -> Int64 in
            var sum: Int64 = 0
            if let u = assets[nm] { sum += dirBytes(u) }
            if isSF, let wb = assets["sfw_\(nm)"] { sum += dirBytes(wb) }
            return sum > 0 ? sum : 80_000_000
        }
        let fn: String? = (isMF && !isSF) ? "s\(seqLen)" : nil
        let ranges = blockNames.enumerated().map { parseRange($0.element, fallback: $0.offset) }
        let chSize = max(1, ranges.first?.count ?? metaChunk)
        let mid = isSF ? "\(family):\(bucket):sf:c\(chSize):s\(seqLen)" : (isMF ? "\(family):\(bucket):c\(chSize):\(fn!)" : "\(family):\(bucket):c\(chSize):\(seqLen)")
        let cb = isSF ? "AnimaSF_s\(seqLen)" : bucket
        let execMB = execOverride ?? estimateExecMB(seqLen: seqLen, loraRank: loraRank)
        return ModelDescriptor(
            id: mid, family: family, quant: quant, bucket: bucket, assets: assets,
            blockNames: blockNames, chunkSize: chSize, blockRanges: ranges, blockBytes: sizes, functionName: fn,
            seqLen: seqLen, execReserveMB: execMB, loraRank: loraRank, kRes: kRes, isSF: isSF, cacheBucket: cb
        )
    }

    static func fromKrea2(assets: [String: URL], blockNames: [String], seqLen: Int, kRes: Float) -> ModelDescriptor {
        let sizes = blockNames.map { nm -> Int64 in if let u = assets[nm] { return dirBytes(u) }; return 220_000_000 }
        let ranges = blockNames.indices.map { $0...$0 }
        return ModelDescriptor(
            id: "krea2:Krea2:s\(seqLen)", family: "krea2", quant: "w4_w8_mix", bucket: "Krea2", assets: assets,
            blockNames: blockNames, chunkSize: 1, blockRanges: ranges, blockBytes: sizes, functionName: nil,
            seqLen: seqLen, execReserveMB: 285.0, loraRank: 0, kRes: kRes, isSF: false, cacheBucket: "Krea2"
        )
    }
}
