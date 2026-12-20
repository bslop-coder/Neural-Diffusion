import CoreML
import Foundation
import UIKit

private final class WanVAEMIL {
    var mil = ""
    let blobs: StreamingWeightBlobWriter
    var vid = 0, convCount = 0, matmulCount = 0, softmaxCount = 0, siluCount = 0

    init(blobs: StreamingWeightBlobWriter) { self.blobs = blobs }
    func next(_ p: String) -> String { vid += 1; return "\(p)_\(vid)" }

    func addBlob(_ shape: [Int], _ data: Data, _ pfx: String) throws -> String {
        let off = try blobs.add(data)
        let nm = next(pfx)
        let shp = shape.map(String.init).joined(separator: ",")
        mil += "        tensor<fp16, [\(shp)]> \(nm) = const()[name = string(\"\(nm)\"), val = tensor<fp16, [\(shp)]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(\(off))))];\n"
        return nm
    }

    func conv(_ x: String, _ ic: Int, _ oc: Int, _ k: Int, _ pad: Int, _ h: Int, _ w: Int, _ wd: Data, _ bd: Data) throws -> String {
        let wn = try addBlob([oc, ic, k, k], wd, "cw")
        let bn = try addBlob([oc], bd, "cb")
        let yn = next("cv")
        mil += "        tensor<fp16, [1,\(oc),\(h),\(w)]> \(yn) = conv(bias = \(bn), dilations = d11, groups = cgrp, pad = \(pad == 0 ? "p0" : "p1"), pad_type = \(pad == 0 ? "ptv" : "ptc"), strides = s11, weight = \(wn), x = \(x))[name = string(\"\(yn)\")];\n"
        convCount += 1
        return yn
    }

    func rmsNorm(_ x: String, _ c: Int, _ h: Int, _ w: Int, _ gd: Data) throws -> String {
        let gn = try addBlob([1, c, 1, 1], gd, "ng")
        let xs = next("xs"), x2 = next("sq"), mn = next("mn"), ad = next("ad"), rs = next("rs"), sc1 = next("s1"), nm = next("nm"), sc = next("sc")
        mil += "        tensor<fp16, [1,\(c),\(h),\(w)]> \(xs) = mul(x = \(x), y = q25)[name = string(\"\(xs)\")];\n"
        mil += "        tensor<fp16, [1,\(c),\(h),\(w)]> \(x2) = mul(x = \(xs), y = \(xs))[name = string(\"\(x2)\")];\n"
        mil += "        tensor<fp16, [1,1,\(h),\(w)]> \(mn) = reduce_mean(axes = ax1, keep_dims = tr, x = \(x2))[name = string(\"\(mn)\")];\n"
        mil += "        tensor<fp16, [1,1,\(h),\(w)]> \(ad) = add(x = \(mn), y = eps)[name = string(\"\(ad)\")];\n"
        mil += "        tensor<fp16, [1,1,\(h),\(w)]> \(rs) = rsqrt(x = \(ad))[name = string(\"\(rs)\")];\n"
        mil += "        tensor<fp16, [1,1,\(h),\(w)]> \(sc1) = mul(x = \(rs), y = q25)[name = string(\"\(sc1)\")];\n"
        mil += "        tensor<fp16, [1,\(c),\(h),\(w)]> \(nm) = mul(x = \(x), y = \(sc1))[name = string(\"\(nm)\")];\n"
        mil += "        tensor<fp16, [1,\(c),\(h),\(w)]> \(sc) = mul(x = \(nm), y = \(gn))[name = string(\"\(sc)\")];\n"
        return sc
    }

    func silu(_ x: String, _ c: Int, _ h: Int, _ w: Int) -> String {
        let yn = next("si")
        mil += "        tensor<fp16, [1,\(c),\(h),\(w)]> \(yn) = silu(x = \(x))[name = string(\"\(yn)\")];\n"
        siluCount += 1; return yn
    }

    func add(_ a: String, _ b: String, _ c: Int, _ h: Int, _ w: Int) -> String {
        let yn = next("ad")
        mil += "        tensor<fp16, [1,\(c),\(h),\(w)]> \(yn) = add(x = \(a), y = \(b))[name = string(\"\(yn)\")];\n"
        return yn
    }

    func upsample(_ x: String, _ c: Int, _ h: Int, _ w: Int) -> String {
        let yn = next("up")
        mil += "        tensor<fp16, [1,\(c),\(h * 2),\(w * 2)]> \(yn) = upsample_nearest_neighbor(scale_factor_height = sc2, scale_factor_width = sc2, x = \(x))[name = string(\"\(yn)\")];\n"
        return yn
    }

    func attn(_ x: String, _ c: Int, _ h: Int, _ w: Int, _ gd: Data, _ qw: Data, _ qb: Data, _ kw: Data, _ kb: Data, _ vw: Data, _ vb: Data, _ pw: Data, _ pb: Data) throws -> String {
        let n = try rmsNorm(x, c, h, w, gd)
        let q1 = try conv(n, c, c, 1, 0, h, w, qw, qb), k1 = try conv(n, c, c, 1, 0, h, w, kw, kb), v1 = try conv(n, c, c, 1, 0, h, w, vw, vb)
        let hw = h * w, scVal = String(format: "%.8f", 1.0 / Double(c).squareRoot())
        let sc = next("as"), shwc = next("s3a"), schW = next("s3b"), sh4 = next("s4a"), sk4 = next("s4b"), s4out = next("s4c")
        mil += "        fp16 \(sc) = const()[name = string(\"\(sc)\"), val = fp16(\(scVal))];\n"
        mil += "        tensor<int32, [3]> \(schW) = const()[name = string(\"\(schW)\"), val = tensor<int32, [3]>([1,\(c),\(hw)])];\n"
        mil += "        tensor<int32, [3]> \(shwc) = const()[name = string(\"\(shwc)\"), val = tensor<int32, [3]>([1,\(hw),\(c)])];\n"
        mil += "        tensor<int32, [4]> \(sh4) = const()[name = string(\"\(sh4)\"), val = tensor<int32, [4]>([1,1,\(hw),\(c)])];\n"
        mil += "        tensor<int32, [4]> \(sk4) = const()[name = string(\"\(sk4)\"), val = tensor<int32, [4]>([1,1,\(c),\(hw)])];\n"
        mil += "        tensor<int32, [4]> \(s4out) = const()[name = string(\"\(s4out)\"), val = tensor<int32, [4]>([1,\(c),\(h),\(w)])];\n"
        let q3 = next("q3"), qt = next("qt"), q4 = next("q4"), k3 = next("k3"), k4 = next("k4"), ks = next("ks"), v3 = next("v3"), vt = next("vt"), v4 = next("v4")
        mil += "        tensor<fp16, [1,\(c),\(hw)]> \(q3) = reshape(shape = \(schW), x = \(q1))[name = string(\"\(q3)\")];\n"
        mil += "        tensor<fp16, [1,\(hw),\(c)]> \(qt) = transpose(perm = p_att, x = \(q3))[name = string(\"\(qt)\")];\n"
        mil += "        tensor<fp16, [1,1,\(hw),\(c)]> \(q4) = reshape(shape = \(sh4), x = \(qt))[name = string(\"\(q4)\")];\n"
        mil += "        tensor<fp16, [1,\(c),\(hw)]> \(k3) = reshape(shape = \(schW), x = \(k1))[name = string(\"\(k3)\")];\n"
        mil += "        tensor<fp16, [1,1,\(c),\(hw)]> \(k4) = reshape(shape = \(sk4), x = \(k3))[name = string(\"\(k4)\")];\n"
        mil += "        tensor<fp16, [1,1,\(c),\(hw)]> \(ks) = mul(x = \(k4), y = \(sc))[name = string(\"\(ks)\")];\n"
        mil += "        tensor<fp16, [1,\(c),\(hw)]> \(v3) = reshape(shape = \(schW), x = \(v1))[name = string(\"\(v3)\")];\n"
        mil += "        tensor<fp16, [1,\(hw),\(c)]> \(vt) = transpose(perm = p_att, x = \(v3))[name = string(\"\(vt)\")];\n"
        mil += "        tensor<fp16, [1,1,\(hw),\(c)]> \(v4) = reshape(shape = \(sh4), x = \(vt))[name = string(\"\(v4)\")];\n"
        let szFull = next("szf")
        mil += "        tensor<int32, [4]> \(szFull) = const()[name = string(\"\(szFull)\"), val = tensor<int32, [4]>([1,1,128,\(c)])];\n"
        var slices: [String] = []
        var off = 0
        while off < hw {
            let cur = min(128, hw - off)
            var szn = szFull
            if cur < 128 {
                szn = next("szt")
                mil += "        tensor<int32, [4]> \(szn) = const()[name = string(\"\(szn)\"), val = tensor<int32, [4]>([1,1,\(cur),\(c)])];\n"
            }
            let bg = next("bg"), qi = next("qi"), si = next("si"), pi = next("pi"), oi = next("oi")
            mil += "        tensor<int32, [4]> \(bg) = const()[name = string(\"\(bg)\"), val = tensor<int32, [4]>([0,0,\(off),0])];\n"
            mil += "        tensor<fp16, [1,1,\(cur),\(c)]> \(qi) = slice_by_size(begin = \(bg), size = \(szn), x = \(q4))[name = string(\"\(qi)\")];\n"
            mil += "        tensor<fp16, [1,1,\(cur),\(hw)]> \(si) = matmul(transpose_x = fls, transpose_y = fls, x = \(qi), y = \(ks))[name = string(\"\(si)\")];\n"
            mil += "        tensor<fp16, [1,1,\(cur),\(hw)]> \(pi) = softmax(axis = sax, x = \(si))[name = string(\"\(pi)\")];\n"
            mil += "        tensor<fp16, [1,1,\(cur),\(c)]> \(oi) = matmul(transpose_x = fls, transpose_y = fls, x = \(pi), y = \(v4))[name = string(\"\(oi)\")];\n"
            slices.append(oi); matmulCount += 2; softmaxCount += 1; off += 128
        }
        let oc = next("oc"), o3 = next("o3"), ot = next("ot"), o4 = next("o4")
        mil += "        tensor<fp16, [1,1,\(hw),\(c)]> \(oc) = concat(axis = cax2, interleave = fls, values = (\(slices.joined(separator: ", "))))[name = string(\"\(oc)\")];\n"
        mil += "        tensor<fp16, [1,\(hw),\(c)]> \(o3) = reshape(shape = \(shwc), x = \(oc))[name = string(\"\(o3)\")];\n"
        mil += "        tensor<fp16, [1,\(c),\(hw)]> \(ot) = transpose(perm = p_att, x = \(o3))[name = string(\"\(ot)\")];\n"
        mil += "        tensor<fp16, [1,\(c),\(h),\(w)]> \(o4) = reshape(shape = \(s4out), x = \(ot))[name = string(\"\(o4)\")];\n"
        return add(x, try conv(o4, c, c, 1, 0, h, w, pw, pb), c, h, w)
    }
}

enum WanVAEBuilder {
    private static func slice3D(_ bf16: Data, _ oc: Int, _ ic: Int) -> Data {
        let pairs = oc * ic
        var out = Data(count: pairs * 9 * 2)
        bf16.withUnsafeBytes { sb in
            out.withUnsafeMutableBytes { db in
                let sp = sb.bindMemory(to: UInt16.self), dp = db.bindMemory(to: Float16.self)
                for p in 0..<pairs {
                    let src = (p * 3 + 2) * 9, dst = p * 9
                    for k in 0..<9 { dp[dst + k] = Float16(Float(bitPattern: UInt32(sp[src + k]) << 16)) }
                }
            }
        }
        return out
    }

    static func build(st: SafeTensorsFile, outURL: URL, latSize: Int, linkWeightsFrom: URL? = nil) throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: outURL.appendingPathComponent("model.mil").path) { return }
        let tmp = outURL.deletingLastPathComponent().appendingPathComponent(UUID().uuidString + ".mlmodelc")
        try fm.createDirectory(at: tmp.appendingPathComponent("weights"), withIntermediateDirectories: true)
        let wBin = tmp.appendingPathComponent("weights/weight.bin")
        let blobs = try StreamingWeightBlobWriter(url: wBin)
        let b = WanVAEMIL(blobs: blobs)
        b.mil = """
        program(1.3)
        [buildInfo = dict<string, string>({{"coremlc-component-MIL", "3520.4.1"}, {"coremlc-version", "3520.5.1"}, {"coremltools-component-milinternal", ""}, {"coremltools-version", "9.0"}})]
        {
            func main<ios19>(tensor<fp16, [1, 16, \(latSize), \(latSize)]> z) {
                bool fls = const()[name = string("fls"), val = bool(false)];
                bool tr = const()[name = string("tr"), val = bool(true)];
                int32 cgrp = const()[name = string("cgrp"), val = int32(1)];
                int32 cax2 = const()[name = string("cax2"), val = int32(2)];
                int32 sax = const()[name = string("sax"), val = int32(3)];
                tensor<int32, [1]> ax1 = const()[name = string("ax1"), val = tensor<int32, [1]>([1])];
                tensor<int32, [2]> d11 = const()[name = string("d11"), val = tensor<int32, [2]>([1, 1])];
                tensor<int32, [2]> s11 = const()[name = string("s11"), val = tensor<int32, [2]>([1, 1])];
                tensor<int32, [4]> p0 = const()[name = string("p0"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                tensor<int32, [4]> p1 = const()[name = string("p1"), val = tensor<int32, [4]>([1, 1, 1, 1])];
                string ptv = const()[name = string("ptv"), val = string("valid")];
                string ptc = const()[name = string("ptc"), val = string("custom")];
                fp16 eps = const()[name = string("eps"), val = fp16(0.00001)];
                fp16 q25 = const()[name = string("q25"), val = fp16(0.25)];
                fp32 sc2 = const()[name = string("sc2"), val = fp32(2.0)];
                tensor<int32, [3]> p_att = const()[name = string("p_att"), val = tensor<int32, [3]>([0, 2, 1])];

        """
        func f16(_ k: String) throws -> Data { TensorCast.bf16ToFp16(try st.readData(k)) }
        func c3d(_ k: String, _ oc: Int, _ ic: Int) throws -> Data { slice3D(try st.readData(k), oc, ic) }
        func res(_ p: String, _ x: String, _ ic: Int, _ oc: Int, _ h: Int, _ w: Int, _ sc: Bool) throws -> String {
            var h0 = try b.rmsNorm(x, ic, h, w, try f16("\(p).residual.0.gamma"))
            h0 = b.silu(h0, ic, h, w)
            h0 = try b.conv(h0, ic, oc, 3, 1, h, w, try c3d("\(p).residual.2.weight", oc, ic), try f16("\(p).residual.2.bias"))
            h0 = try b.rmsNorm(h0, oc, h, w, try f16("\(p).residual.3.gamma"))
            h0 = b.silu(h0, oc, h, w)
            h0 = try b.conv(h0, oc, oc, 3, 1, h, w, try c3d("\(p).residual.6.weight", oc, oc), try f16("\(p).residual.6.bias"))
            let r = sc ? try b.conv(x, ic, oc, 1, 0, h, w, try f16("\(p).shortcut.weight"), try f16("\(p).shortcut.bias")) : x
            return b.add(r, h0, oc, h, w)
        }
        let pqw = try f16("conv2.weight"), pqb = try f16("conv2.bias")
        var cur = try b.conv("z", 16, 16, 1, 0, latSize, latSize, pqw, pqb)
        cur = try b.conv(cur, 16, 384, 3, 1, latSize, latSize, try c3d("decoder.conv1.weight", 384, 16), try f16("decoder.conv1.bias"))
        cur = try res("decoder.middle.0", cur, 384, 384, latSize, latSize, false)
        let qkvW = try st.readData("decoder.middle.1.to_qkv.weight"), qkvB = try st.readData("decoder.middle.1.to_qkv.bias")
        let wc = qkvW.count / 3, bc = qkvB.count / 3
        cur = try b.attn(cur, 384, latSize, latSize, try f16("decoder.middle.1.norm.gamma"),
                         TensorCast.bf16ToFp16(qkvW.subdata(in: 0..<wc)), TensorCast.bf16ToFp16(qkvB.subdata(in: 0..<bc)),
                         TensorCast.bf16ToFp16(qkvW.subdata(in: wc..<(2 * wc))), TensorCast.bf16ToFp16(qkvB.subdata(in: bc..<(2 * bc))),
                         TensorCast.bf16ToFp16(qkvW.subdata(in: (2 * wc)..<(3 * wc))), TensorCast.bf16ToFp16(qkvB.subdata(in: (2 * bc)..<(3 * bc))),
                         try f16("decoder.middle.1.proj.weight"), try f16("decoder.middle.1.proj.bias"))
        cur = try res("decoder.middle.2", cur, 384, 384, latSize, latSize, false)
        let chs = [96, 192, 384, 384]
        var prevC = 384, curH = latSize, k = 0
        for i in stride(from: 3, through: 0, by: -1) {
            let ch = chs[i]
            for _ in 0..<3 { cur = try res("decoder.upsamples.\(k)", cur, prevC, ch, curH, curH, prevC != ch); prevC = ch; k += 1 }
            if i > 0 {
                let nc = ch / 2
                cur = b.upsample(cur, ch, curH, curH); curH *= 2
                cur = try b.conv(cur, ch, nc, 3, 1, curH, curH, try f16("decoder.upsamples.\(k).resample.1.weight"), try f16("decoder.upsamples.\(k).resample.1.bias"))
                prevC = nc; k += 1
            }
        }
        cur = try b.rmsNorm(cur, 96, curH, curH, try f16("decoder.head.0.gamma"))
        cur = b.silu(cur, 96, curH, curH)
        let last = try b.conv(cur, 96, 3, 3, 1, curH, curH, try c3d("decoder.head.2.weight", 3, 96), try f16("decoder.head.2.bias"))
        b.mil += "        tensor<fp16, [1,3,\(curH),\(curH)]> out = identity(x = \(last))[name = string(\"out\")];\n    } -> (out);\n}\n"
        try blobs.finish()
        if let srcW = linkWeightsFrom { try? fm.removeItem(at: wBin); try fm.linkItem(at: srcW, to: wBin) }
        try CoreMLSpecWriter.writePackage(
            dir: tmp, mil: b.mil,
            inputs: [MILTensorSpec(name: "z", shape: [1, 16, latSize, latSize], dtypeCode: 0x10010)],
            outputs: [MILTensorSpec(name: "out", shape: [1, 3, curH, curH], dtypeCode: 0x10010)],
            hist: ["Ios18.conv": b.convCount, "Ios18.matmul": b.matmulCount, "Ios15.softmax": b.softmaxCount, "Ios15.silu": b.siluCount],
            name: "wan_vae_\(curH)"
        )
        try? fm.removeItem(at: outURL); try fm.moveItem(at: tmp, to: outURL)
    }
}

enum WanVAERunner {
    private static let latMean: [Float] = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]
    private static let latStd: [Float] = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160]

    static func decode(latent: [Float], latH: Int, compiledDir: URL) throws -> UIImage {
        var z = latent
        let plane = latH * latH
        for c in 0..<16 {
            let m = latMean[c], s = latStd[c], off = c * plane
            for i in 0..<plane { z[off + i] = z[off + i] * s + m }
        }
        let tileLat = (latH == 64) ? 64 : 72
        let tilePx = tileLat * 8, imgPx = latH * 8
        let mdlName = (latH == 64) ? "wan_vae_512.mlmodelc" : "wan_vae_576.mlmodelc"
        let origins = (latH == 64) ? [(0, 0)] : [(0, 0), (0, 56), (56, 0), (56, 56)]
        var rgbAcc = [Float](repeating: 0, count: 3 * imgPx * imgPx)
        var wAcc = [Float](repeating: 0, count: imgPx * imgPx)
        try autoreleasepool {
            let cfg = MLModelConfiguration(); cfg.computeUnits = .cpuAndNeuralEngine
            let model = try MLModel(contentsOf: compiledDir.appendingPathComponent(mdlName), configuration: cfg)
            let inArr = try MLMultiArray(shape: [1, 16, NSNumber(value: tileLat), NSNumber(value: tileLat)], dataType: .float16)
            for (ty, tx) in origins {
                let ip = inArr.dataPointer.assumingMemoryBound(to: Float16.self)
                for c in 0..<16 {
                    let srcC = c * plane, dstC = c * tileLat * tileLat
                    for y in 0..<tileLat { for x in 0..<tileLat { ip[dstC + y * tileLat + x] = Float16(z[srcC + (ty + y) * latH + (tx + x)]) } }
                }
                let out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["z": MLFeatureValue(multiArray: inArr)]))
                let outArr = out.featureValue(for: "out")!.multiArrayValue!
                let op = outArr.dataPointer.assumingMemoryBound(to: Float16.self)
                let py0 = ty * 8, px0 = tx * 8, tPlane = tilePx * tilePx, iPlane = imgPx * imgPx
                for y in 0..<tilePx {
                    let wy: Float = (latH == 64) ? 1.0 : min(1.0, Float(min(y + 1, tilePx - y)) / 64.0)
                    for x in 0..<tilePx {
                        let wx: Float = (latH == 64) ? 1.0 : min(1.0, Float(min(x + 1, tilePx - x)) / 64.0)
                        let w = wy * wx, di = (py0 + y) * imgPx + (px0 + x), si = y * tilePx + x
                        wAcc[di] += w
                        for c in 0..<3 { rgbAcc[c * iPlane + di] += Float(op[c * tPlane + si]) * w }
                    }
                }
            }
        }
        var rgba = [UInt8](repeating: 255, count: imgPx * imgPx * 4)
        let iPlane = imgPx * imgPx
        for i in 0..<iPlane {
            let invW = 1.0 / max(wAcc[i], 1e-6)
            for c in 0..<3 {
                let v = (rgbAcc[c * iPlane + i] * invW * 0.5 + 0.5) * 255.0
                rgba[i * 4 + c] = UInt8(max(0, min(255, Int(v.rounded()))))
            }
        }
        let ctx = CGContext(data: &rgba, width: imgPx, height: imgPx, bitsPerComponent: 8, bytesPerRow: imgPx * 4, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        return UIImage(cgImage: ctx.makeImage()!)
    }
}
