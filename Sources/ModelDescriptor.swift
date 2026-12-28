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
    let blockBytes: [Int64]
    let functionName: String?
    let seqLen: Int
    let execReserveMB: Double
    let loraRank: Int
    let kRes: Float

    var totalBytes: Int64 { blockBytes.reduce(0, +) }
    var isMF: Bool { functionName != nil }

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
        let base = Double(seqLen) * 0.048 + 16.0
        let loraMul = loraRank > 0 ? 1.24 : 1.0
        return max(64.0, base * loraMul)
    }

    static func fromAnima(bucket: String, assets: [String: URL], blockNames: [String], seqLen: Int, isMF: Bool) -> ModelDescriptor {
        var loraRank = 0
        var kRes: Float = 16.0
        var family = "anima"
        var quant = "w8a8_a16"
        var execOverride: Double? = nil
        if let u = assets["dit_meta.json"], let d = try? Data(contentsOf: u),
           let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
            if let lr = (j["lora_rank"] as? NSNumber)?.intValue { loraRank = lr }
            if let kr = (j["k_res"] as? NSNumber)?.floatValue { kRes = kr }
            if let fam = j["family"] as? String { family = fam }
            if let q = j["quant"] as? String { quant = q }
            if let em = (j["exec_mb"] as? [String: NSNumber])?[String(seqLen)]?.doubleValue { execOverride = em }
        }
        let sizes = blockNames.map { nm -> Int64 in
            if let u = assets[nm] { return dirBytes(u) }
            return 80_000_000
        }
        let fn: String? = isMF ? "s\(seqLen)" : nil
        let mid = isMF ? "\(family):\(bucket):\(fn!)" : "\(family):\(bucket):\(seqLen)"
        let execMB = execOverride ?? estimateExecMB(seqLen: seqLen, loraRank: loraRank)
        return ModelDescriptor(
            id: mid, family: family, quant: quant, bucket: bucket, assets: assets,
            blockNames: blockNames, blockBytes: sizes, functionName: fn,
            seqLen: seqLen, execReserveMB: execMB, loraRank: loraRank, kRes: kRes
        )
    }
}
