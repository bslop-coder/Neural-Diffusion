import Accelerate
import CoreML
import Foundation

struct LoRASlotConfig: Equatable {
    var file: String = ""
    var strength: Float = 0.8
}

enum LoRAInfo {
    static let slots: [(name: String, cin: Int, cout: Int)] = [
        ("sq", 2048, 2048), ("sk", 2048, 2048), ("sv", 2048, 2048), ("so", 2048, 2048),
        ("cq", 2048, 2048), ("ck", 1024, 2048), ("cv", 1024, 2048), ("co", 2048, 2048),
        ("fc1", 2048, 8192), ("fc2", 8192, 2048),
    ]
    static let slotMap: [String: (cin: Int, cout: Int)] = Dictionary(uniqueKeysWithValues: slots.map { ($0.name, ($0.cin, $0.cout)) })
    static let resScaled: Set<String> = ["so", "co", "fc2"]

    static func dirURL() -> URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("LoRAs", isDirectory: true)
    }

    static func ensureDir() {
        try? FileManager.default.createDirectory(at: dirURL(), withIntermediateDirectories: true)
    }

    static func listFiles() -> [String] {
        ensureDir()
        let items = (try? FileManager.default.contentsOfDirectory(at: dirURL(), includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])) ?? []
        return items.filter { $0.pathExtension.lowercased() == "safetensors" }.map(\.lastPathComponent).sorted()
    }

    static func parseKey(_ raw: String) -> (blk: Int, slot: String, kind: String)? {
        let kind: String
        let base: String
        if raw.hasSuffix(".lora_A.weight") { kind = "a"; base = String(raw.dropLast(14)) }
        else if raw.hasSuffix(".lora_B.weight") { kind = "b"; base = String(raw.dropLast(14)) }
        else if raw.hasSuffix(".lora_down.weight") { kind = "a"; base = String(raw.dropLast(17)) }
        else if raw.hasSuffix(".lora_up.weight") { kind = "b"; base = String(raw.dropLast(15)) }
        else if raw.hasSuffix(".alpha") { kind = "alpha"; base = String(raw.dropLast(6)) }
        else { return nil }
        var rest = base
        if rest.hasPrefix("model.diffusion_model.blocks.") { rest = String(rest.dropFirst(29)) }
        else if rest.hasPrefix("diffusion_model.blocks.") { rest = String(rest.dropFirst(23)) }
        else if rest.hasPrefix("blocks.") { rest = String(rest.dropFirst(7)) }
        else if rest.hasPrefix("lora_unet_blocks_") { rest = String(rest.dropFirst(17)) }
        else { return nil }
        guard let sep = rest.firstIndex(where: { $0 == "." || $0 == "_" }),
              let bi = Int(rest[..<sep]), bi >= 0 && bi < 28 else { return nil }
        let sub = rest[rest.index(after: sep)...].replacingOccurrences(of: "_", with: ".")
        let slot: String
        switch sub {
        case "self.attn.q.proj": slot = "sq"
        case "self.attn.k.proj": slot = "sk"
        case "self.attn.v.proj": slot = "sv"
        case "self.attn.output.proj", "self.attn.o.proj": slot = "so"
        case "cross.attn.q.proj": slot = "cq"
        case "cross.attn.k.proj": slot = "ck"
        case "cross.attn.v.proj": slot = "cv"
        case "cross.attn.output.proj", "cross.attn.o.proj": slot = "co"
        case "mlp.layer1": slot = "fc1"
        case "mlp.layer2": slot = "fc2"
        default: return nil
        }
        return (bi, slot, kind)
    }

    static func readFloats(_ st: SafeTensorsFile, _ name: String) throws -> ([Float], [Int]) {
        guard let m = st.meta[name] else {
            throw NSError(domain: "NaKli.LoRA", code: -1, userInfo: [NSLocalizedDescriptionKey: "Missing \(name)"])
        }
        let data = try st.readData(name)
        let n = m.shape.reduce(1, *)
        var out = [Float](repeating: 0, count: n)
        data.withUnsafeBytes { raw in
            switch m.dtype {
            case "F32":
                let p = raw.bindMemory(to: UInt32.self)
                for i in 0..<n { out[i] = Float(bitPattern: UInt32(littleEndian: p[i])) }
            case "F16":
                let p = raw.bindMemory(to: UInt16.self)
                for i in 0..<n { out[i] = Float(Float16(bitPattern: UInt16(littleEndian: p[i]))) }
            case "BF16":
                let p = raw.bindMemory(to: UInt16.self)
                for i in 0..<n { out[i] = Float(bitPattern: UInt32(UInt16(littleEndian: p[i])) << 16) }
            default:
                break
            }
        }
        return (out, m.shape)
    }
}

final class LoRABuffer {
    let key: String
    let rank: Int
    let zeroA: [String: MLMultiArray]
    let zeroB: [String: MLMultiArray]
    let layers: [Int: [String: (MLMultiArray, MLMultiArray)]]
    let summary: String

    init(key: String, rank: Int, zeroA: [String: MLMultiArray], zeroB: [String: MLMultiArray],
         layers: [Int: [String: (MLMultiArray, MLMultiArray)]], summary: String) {
        self.key = key; self.rank = rank; self.zeroA = zeroA; self.zeroB = zeroB
        self.layers = layers; self.summary = summary
    }

    func tensors(block: Int, slot: String) -> (MLMultiArray, MLMultiArray) {
        if let p = layers[block]?[slot] { return p }
        return (zeroA[slot]!, zeroB[slot]!)
    }

    static func empty(rank: Int) throws -> LoRABuffer {
        var za: [String: MLMultiArray] = [:], zb: [String: MLMultiArray] = [:]
        for (nm, cin, cout) in LoRAInfo.slots {
            let a = try MLMultiArray(shape: shapeNS([1, 1, rank, cin]), dataType: .float16)
            let b = try MLMultiArray(shape: shapeNS([1, 1, cout, rank]), dataType: .float16)
            memset(a.dataPointer, 0, rank * cin * 2); memset(b.dataPointer, 0, cout * rank * 2)
            za[nm] = a; zb[nm] = b
        }
        return LoRABuffer(key: "none:\(rank)", rank: rank, zeroA: za, zeroB: zb, layers: [:], summary: "None")
    }
}

enum LoRALoader {
    private static func thinQR(rows m: Int, cols k: Int, mat: [Float]) -> (q: [Float], r: [Float]) {
        var q = mat
        var r = [Float](repeating: 0, count: k * k)
        let mm = Int32(m)
        q.withUnsafeMutableBufferPointer { qb in
            let qp = qb.baseAddress!
            for j in 0..<k {
                let vj = qp + j * m
                for _ in 0..<2 {
                    for p in 0..<j {
                        let vp = qp + p * m
                        let d = cblas_sdot(mm, vp, 1, vj, 1)
                        r[p * k + j] += d
                        cblas_saxpy(mm, -d, vp, 1, vj, 1)
                    }
                }
                let nrm = cblas_snrm2(mm, vj, 1)
                if nrm > 1e-12 {
                    r[j * k + j] = nrm
                    cblas_sscal(mm, 1.0 / nrm, vj, 1)
                } else {
                    r[j * k + j] = 0
                    memset(vj, 0, m * 4)
                }
            }
        }
        return (q, r)
    }

    private static func jacobiSVD(_ m: [Float], k: Int) -> (ut: [Float], s: [Float], vt: [Float]) {
        var wt = [Float](repeating: 0, count: k * k)
        for i in 0..<k { for j in 0..<k { wt[j * k + i] = m[i * k + j] } }
        var vt = [Float](repeating: 0, count: k * k)
        for i in 0..<k { vt[i * k + i] = 1.0 }
        let kk = Int32(k)
        for _ in 0..<30 {
            var conv = true
            for p in 0..<(k - 1) {
                for q in (p + 1)..<k {
                    var a: Float = 0, b: Float = 0, c: Float = 0
                    wt.withUnsafeBufferPointer { wb in
                        let wp = wb.baseAddress! + p * k, wq = wb.baseAddress! + q * k
                        a = cblas_sdot(kk, wp, 1, wp, 1)
                        b = cblas_sdot(kk, wq, 1, wq, 1)
                        c = cblas_sdot(kk, wp, 1, wq, 1)
                    }
                    if abs(c) <= 1e-6 * sqrt(max(a * b, 1e-30)) { continue }
                    conv = false
                    let tau = (b - a) / (2.0 * c)
                    let t = (tau >= 0 ? Float(1.0) : Float(-1.0)) / (abs(tau) + sqrt(1.0 + tau * tau))
                    let cs = 1.0 / sqrt(1.0 + t * t), sn = t * cs
                    for i in 0..<k {
                        let x = wt[p * k + i], y = wt[q * k + i]
                        wt[p * k + i] = cs * x - sn * y; wt[q * k + i] = sn * x + cs * y
                        let vx = vt[p * k + i], vy = vt[q * k + i]
                        vt[p * k + i] = cs * vx - sn * vy; vt[q * k + i] = sn * vx + cs * vy
                    }
                }
            }
            if conv { break }
        }
        var sv = [Float](repeating: 0, count: k)
        wt.withUnsafeMutableBufferPointer { wb in
            for p in 0..<k {
                let row = wb.baseAddress! + p * k
                let nrm = cblas_snrm2(kk, row, 1)
                sv[p] = nrm
                if nrm > 1e-12 { cblas_sscal(kk, 1.0 / nrm, row, 1) } else { memset(row, 0, k * 4) }
            }
        }
        return (wt, sv, vt)
    }

    static func load(configs: [LoRASlotConfig], rank: Int, kRes: Float) throws -> LoRABuffer {
        let active = configs.filter { !$0.file.isEmpty && abs($0.strength) > 1e-4 }
        let base = try LoRABuffer.empty(rank: rank)
        if active.isEmpty { return base }
        let key = "\(rank)|\(kRes)|" + active.map { "\($0.file)=\(String(format: "%.3f", $0.strength))" }.joined(separator: ",")
        let dir = LoRAInfo.dirURL()
        var bucket: [Int: [String: [([Float], [Float], Int, Float)]]] = [:]
        var doraWarn = false, matched = 0, usedSVD = 0
        for cfg in active {
            let st = try SafeTensorsFile(url: dir.appendingPathComponent(cfg.file))
            var grp: [Int: [String: [String: String]]] = [:]
            for k in st.meta.keys {
                if k.contains("dora_scale") { doraWarn = true }
                guard let pk = LoRAInfo.parseKey(k) else { continue }
                grp[pk.blk, default: [:]][pk.slot, default: [:]][pk.kind] = k
            }
            for (bi, sdict) in grp {
                for (sn, kd) in sdict {
                    guard let ak = kd["a"], let bk = kd["b"], let dim = LoRAInfo.slotMap[sn] else { continue }
                    let (af, ashp) = try LoRAInfo.readFloats(st, ak)
                    let (bf, bshp) = try LoRAInfo.readFloats(st, bk)
                    guard ashp.count == 2, bshp.count == 2, ashp[0] == bshp[1], ashp[1] == dim.cin, bshp[0] == dim.cout else { continue }
                    let r = ashp[0]
                    var scale = cfg.strength
                    if let alpk = kd["alpha"], let al = try? LoRAInfo.readFloats(st, alpk), let av = al.0.first, av != 0 {
                        scale *= av / Float(r)
                    }
                    bucket[bi, default: [:]][sn, default: []].append((af, bf, r, scale))
                    matched += 1
                }
            }
        }
        var layers: [Int: [String: (MLMultiArray, MLMultiArray)]] = [:]
        for (bi, sdict) in bucket {
            var outS: [String: (MLMultiArray, MLMultiArray)] = [:]
            for (sn, parts) in sdict {
                guard let dim = LoRAInfo.slotMap[sn] else { continue }
                let cin = dim.cin, cout = dim.cout
                let rs = parts.reduce(0) { $0 + $1.2 }
                let bDiv: Float = LoRAInfo.resScaled.contains(sn) ? (1.0 / kRes) : 1.0
                let la = try MLMultiArray(shape: shapeNS([1, 1, rank, cin]), dataType: .float16)
                let lb = try MLMultiArray(shape: shapeNS([1, 1, cout, rank]), dataType: .float16)
                memset(la.dataPointer, 0, rank * cin * 2); memset(lb.dataPointer, 0, cout * rank * 2)
                let ap = la.dataPointer.assumingMemoryBound(to: Float16.self)
                let bp = lb.dataPointer.assumingMemoryBound(to: Float16.self)
                if rs <= rank {
                    var off = 0
                    for (af, bf, r, sc) in parts {
                        for k in 0..<r {
                            for j in 0..<cin { ap[(off + k) * cin + j] = Float16(af[k * cin + j]) }
                            for i in 0..<cout { bp[i * rank + (off + k)] = Float16(bf[i * r + k] * sc * bDiv) }
                        }
                        off += r
                    }
                } else {
                    usedSVD += 1
                    var acat = [Float](repeating: 0, count: rs * cin)
                    var bt = [Float](repeating: 0, count: rs * cout)
                    var off = 0
                    for (af, bf, r, sc) in parts {
                        for k in 0..<r {
                            memcpy(&acat[(off + k) * cin], Array(af[(k * cin)..<((k + 1) * cin)]), cin * 4)
                            for i in 0..<cout { bt[(off + k) * cout + i] = bf[i * r + k] * sc }
                        }
                        off += r
                    }
                    let (qa, ra) = thinQR(rows: cin, cols: rs, mat: acat)
                    let (qb, rb) = thinQR(rows: cout, cols: rs, mat: bt)
                    var core = [Float](repeating: 0, count: rs * rs)
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(rs), Int32(rs), Int32(rs), 1.0, rb, Int32(rs), ra, Int32(rs), 0.0, &core, Int32(rs))
                    let (ut, sv, vt) = jacobiSVD(core, k: rs)
                    let ord = (0..<rs).sorted { sv[$0] > sv[$1] }.prefix(rank)
                    let tr = ord.count
                    var us = [Float](repeating: 0, count: tr * rs)
                    var vs = [Float](repeating: 0, count: tr * rs)
                    for (ti, p) in ord.enumerated() {
                        let w = sqrt(max(sv[p], 0))
                        for q in 0..<rs { us[ti * rs + q] = ut[p * rs + q] * w; vs[ti * rs + q] = vt[p * rs + q] * w }
                    }
                    var ao = [Float](repeating: 0, count: tr * cin)
                    var bto = [Float](repeating: 0, count: tr * cout)
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Int32(tr), Int32(cin), Int32(rs), 1.0, vs, Int32(rs), qa, Int32(cin), 0.0, &ao, Int32(cin))
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Int32(tr), Int32(cout), Int32(rs), 1.0, us, Int32(rs), qb, Int32(cout), 0.0, &bto, Int32(cout))
                    for k in 0..<tr {
                        for j in 0..<cin { ap[k * cin + j] = Float16(ao[k * cin + j]) }
                        for i in 0..<cout { bp[i * rank + k] = Float16(bto[k * cout + i] * bDiv) }
                    }
                }
                outS[sn] = (la, lb)
            }
            layers[bi] = outS
        }
        let tag = "\(active.count)L \(matched)p" + (usedSVD > 0 ? " svd:\(usedSVD)" : "") + (doraWarn ? " !dora" : "")
        NaKliLog.write("LORA \(tag) \(key)")
        return LoRABuffer(key: key, rank: rank, zeroA: base.zeroA, zeroB: base.zeroB, layers: layers, summary: tag)
    }
}
