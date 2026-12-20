import CoreML
import Foundation
import Tokenizers
import llama

enum LLMAdapterBuilder {
    static let len = 128

    static func build(st: SafeTensorsFile, outURL: URL) throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: outURL.appendingPathComponent("model.mil").path) { return }
        let tmp = outURL.deletingLastPathComponent().appendingPathComponent(UUID().uuidString + ".mlmodelc")
        try fm.createDirectory(at: tmp.appendingPathComponent("weights"), withIntermediateDirectories: true)
        let blobs = try StreamingWeightBlobWriter(url: tmp.appendingPathComponent("weights/weight.bin"))
        var mil = """
        program(1.3)
        [buildInfo = dict<string, string>({{"coremlc-component-MIL", "3520.4.1"}, {"coremlc-version", "3520.5.1"}, {"coremltools-component-milinternal", ""}, {"coremltools-version", "9.0"}})]
        {
            func main<ios19>(tensor<fp16, [1, 1024, 1, 128]> qwen, tensor<int32, [1, 128]> tids, tensor<fp16, [1, 1, 128, 128]> smask, tensor<fp16, [1, 1, 128, 128]> cmask) {
                bool fls = const()[name = string("fls"), val = bool(false)];
                bool tr = const()[name = string("tr"), val = bool(true)];
                int32 ax0 = const()[name = string("ax0"), val = int32(0)];
                int32 ax1 = const()[name = string("ax1"), val = int32(1)];
                int32 ax2 = const()[name = string("ax2"), val = int32(2)];
                int32 ax3 = const()[name = string("ax3"), val = int32(3)];
                int32 cgrp = const()[name = string("cgrp"), val = int32(1)];
                tensor<int32, [2]> d11 = const()[name = string("d11"), val = tensor<int32, [2]>([1, 1])];
                tensor<int32, [2]> s11 = const()[name = string("s11"), val = tensor<int32, [2]>([1, 1])];
                tensor<int32, [4]> p0 = const()[name = string("p0"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                string ptv = const()[name = string("ptv"), val = string("valid")];
                string gmode = const()[name = string("gmode"), val = string("EXACT")];
                fp16 eps = const()[name = string("eps"), val = fp16(0.00001)];
                fp16 s0625 = const()[name = string("s0625"), val = fp16(0.0625)];
                fp16 ascl = const()[name = string("ascl"), val = fp16(0.125)];
                tensor<int32, [4]> p_0231 = const()[name = string("p_0231"), val = tensor<int32, [4]>([0, 2, 3, 1])];
                tensor<int32, [4]> p_0132 = const()[name = string("p_0132"), val = tensor<int32, [4]>([0, 1, 3, 2])];
                tensor<int32, [4]> s_e4 = const()[name = string("s_e4"), val = tensor<int32, [4]>([1, 128, 1, 1024])];
                tensor<int32, [4]> s_14 = const()[name = string("s_14"), val = tensor<int32, [4]>([1, 16, 64, 128])];
                tensor<int32, [4]> s_c4 = const()[name = string("s_c4"), val = tensor<int32, [4]>([1, 1024, 1, 128])];
                tensor<int32, [4]> s_r0 = const()[name = string("s_r0"), val = tensor<int32, [4]>([1, 16, 32, 128])];
                tensor<int32, [4]> b_h0 = const()[name = string("b_h0"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                tensor<int32, [4]> b_h1 = const()[name = string("b_h1"), val = tensor<int32, [4]>([0, 0, 32, 0])];

        """
        var vid = 0, convC = 0, matmulC = 0, softmaxC = 0
        func nx(_ p: String) -> String { vid += 1; return "\(p)_\(vid)" }
        func blob(_ k: String, _ shp: [Int]) throws -> String {
            let off = try blobs.add(TensorCast.bf16ToFp16(try st.readData(k)))
            let nm = nx("w"), ss = shp.map(String.init).joined(separator: ",")
            mil += "        tensor<fp16, [\(ss)]> \(nm) = const()[name = string(\"\(nm)\"), val = tensor<fp16, [\(ss)]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(\(off))))];\n"
            return nm
        }
        func rawBlob(_ d: Data, _ shp: [Int]) throws -> String {
            let off = try blobs.add(d)
            let nm = nx("rc"), ss = shp.map(String.init).joined(separator: ",")
            mil += "        tensor<fp16, [\(ss)]> \(nm) = const()[name = string(\"\(nm)\"), val = tensor<fp16, [\(ss)]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(\(off))))];\n"
            return nm
        }
        var cosArr = Data(count: 32 * len * 2), sinArr = Data(count: 32 * len * 2)
        cosArr.withUnsafeMutableBytes { cb in sinArr.withUnsafeMutableBytes { sb in
            let cp = cb.bindMemory(to: Float16.self), sp = sb.bindMemory(to: Float16.self)
            for d in 0..<32 {
                let freq = Float(1.0 / pow(10000.0, Double(d * 2) / 64.0))
                for pos in 0..<len {
                    let ang = Float(pos) * freq
                    cp[d * len + pos] = Float16(cos(ang)); sp[d * len + pos] = Float16(sin(ang))
                }
            }
        }}
        let rCos = try rawBlob(cosArr, [1, 1, 32, len]), rSin = try rawBlob(sinArr, [1, 1, 32, len])
        let embW = try blob("model.diffusion_model.llm_adapter.embed.weight", [32128, 1024])
        let gth = nx("gth"), eg = nx("eg")
        mil += "        tensor<fp16, [1, 128, 1024]> \(gth) = gather(axis = ax0, batch_dims = ax0, indices = tids, validate_indices = fls, x = \(embW))[name = string(\"\(gth)\")];\n"
        mil += "        tensor<fp16, [1, 128, 1, 1024]> \(eg) = reshape(shape = s_e4, x = \(gth))[name = string(\"\(eg)\")];\n"
        var x = nx("x0")
        mil += "        tensor<fp16, [1, 1024, 1, 128]> \(x) = transpose(perm = p_0231, x = \(eg))[name = string(\"\(x)\")];\n"
        mil += "        tensor<int32, [1]> ax_v1 = const()[name = string(\"ax_v1\"), val = tensor<int32, [1]>([1])];\n"
        mil += "        tensor<int32, [1]> ax_v2 = const()[name = string(\"ax_v2\"), val = tensor<int32, [1]>([2])];\n"

        func rms(_ v: String, _ dim: Int, _ key: String, _ isHead: Bool) throws -> String {
            let w = try blob(key, isHead ? [1, 1, dim, 1] : [1, dim, 1, 1])
            let shp = isHead ? "1,16,\(dim),\(len)" : "1,\(dim),1,\(len)"
            let mShp = isHead ? "1,16,1,\(len)" : "1,1,1,\(len)"
            let ax = isHead ? "ax_v2" : "ax_v1"
            let xs = nx("xs"), x2 = nx("x2"), mn = nx("mn"), ad = nx("ad"), rs = nx("rs"), sc = nx("sc"), nm = nx("nm"), out = nx("rm")
            mil += "        tensor<fp16, [\(shp)]> \(xs) = mul(x = \(v), y = s0625)[name = string(\"\(xs)\")];\n"
            mil += "        tensor<fp16, [\(shp)]> \(x2) = mul(x = \(xs), y = \(xs))[name = string(\"\(x2)\")];\n"
            mil += "        tensor<fp16, [\(mShp)]> \(mn) = reduce_mean(axes = \(ax), keep_dims = tr, x = \(x2))[name = string(\"\(mn)\")];\n"
            mil += "        tensor<fp16, [\(mShp)]> \(ad) = add(x = \(mn), y = eps)[name = string(\"\(ad)\")];\n"
            mil += "        tensor<fp16, [\(mShp)]> \(rs) = rsqrt(x = \(ad))[name = string(\"\(rs)\")];\n"
            mil += "        tensor<fp16, [\(mShp)]> \(sc) = mul(x = \(rs), y = s0625)[name = string(\"\(sc)\")];\n"
            mil += "        tensor<fp16, [\(shp)]> \(nm) = mul(x = \(v), y = \(sc))[name = string(\"\(nm)\")];\n"
            mil += "        tensor<fp16, [\(shp)]> \(out) = mul(x = \(nm), y = \(w))[name = string(\"\(out)\")];\n"
            return out
        }
        func conv1(_ v: String, _ ic: Int, _ oc: Int, _ wk: String, _ bk: String?) throws -> String {
            let wn = try blob(wk, [oc, ic, 1, 1]), yn = nx("cv")
            if let bk {
                let bn = try blob(bk, [oc])
                mil += "        tensor<fp16, [1,\(oc),1,\(len)]> \(yn) = conv(bias = \(bn), dilations = d11, groups = cgrp, pad = p0, pad_type = ptv, strides = s11, weight = \(wn), x = \(v))[name = string(\"\(yn)\")];\n"
            } else {
                mil += "        tensor<fp16, [1,\(oc),1,\(len)]> \(yn) = conv(dilations = d11, groups = cgrp, pad = p0, pad_type = ptv, strides = s11, weight = \(wn), x = \(v))[name = string(\"\(yn)\")];\n"
            }
            convC += 1; return yn
        }
        func rope(_ v: String) -> String {
            let t1 = nx("t1"), t2 = nx("t2"), a1 = nx("a1"), a2 = nx("a2"), b1 = nx("b1"), b2 = nx("b2"), o1 = nx("o1"), o2 = nx("o2"), rc = nx("rp")
            mil += "        tensor<fp16, [1,16,32,\(len)]> \(t1) = slice_by_size(begin = b_h0, size = s_r0, x = \(v))[name = string(\"\(t1)\")];\n"
            mil += "        tensor<fp16, [1,16,32,\(len)]> \(t2) = slice_by_size(begin = b_h1, size = s_r0, x = \(v))[name = string(\"\(t2)\")];\n"
            mil += "        tensor<fp16, [1,16,32,\(len)]> \(a1) = mul(x = \(t1), y = \(rCos))[name = string(\"\(a1)\")];\n"
            mil += "        tensor<fp16, [1,16,32,\(len)]> \(a2) = mul(x = \(t2), y = \(rSin))[name = string(\"\(a2)\")];\n"
            mil += "        tensor<fp16, [1,16,32,\(len)]> \(o1) = sub(x = \(a1), y = \(a2))[name = string(\"\(o1)\")];\n"
            mil += "        tensor<fp16, [1,16,32,\(len)]> \(b1) = mul(x = \(t2), y = \(rCos))[name = string(\"\(b1)\")];\n"
            mil += "        tensor<fp16, [1,16,32,\(len)]> \(b2) = mul(x = \(t1), y = \(rSin))[name = string(\"\(b2)\")];\n"
            mil += "        tensor<fp16, [1,16,32,\(len)]> \(o2) = add(x = \(b1), y = \(b2))[name = string(\"\(o2)\")];\n"
            mil += "        tensor<fp16, [1,16,64,\(len)]> \(rc) = concat(axis = ax2, interleave = fls, values = (\(o1), \(o2)))[name = string(\"\(rc)\")];\n"
            return rc
        }
        func attn(_ qIn: String, _ kvIn: String, _ pfx: String, _ mask: String) throws -> String {
            let q4 = nx("q4"), k4 = nx("k4"), v4 = nx("v4")
            mil += "        tensor<fp16, [1,16,64,\(len)]> \(q4) = reshape(shape = s_14, x = \(try conv1(qIn, 1024, 1024, "\(pfx).q_proj.weight", nil)))[name = string(\"\(q4)\")];\n"
            mil += "        tensor<fp16, [1,16,64,\(len)]> \(k4) = reshape(shape = s_14, x = \(try conv1(kvIn, 1024, 1024, "\(pfx).k_proj.weight", nil)))[name = string(\"\(k4)\")];\n"
            mil += "        tensor<fp16, [1,16,64,\(len)]> \(v4) = reshape(shape = s_14, x = \(try conv1(kvIn, 1024, 1024, "\(pfx).v_proj.weight", nil)))[name = string(\"\(v4)\")];\n"
            let qr = rope(try rms(q4, 64, "\(pfx).q_norm.weight", true)), kr = rope(try rms(k4, 64, "\(pfx).k_norm.weight", true))
            let qt = nx("qt"), qs = nx("qs"), vt = nx("vt"), sc = nx("sc"), sm = nx("sm"), pr = nx("pr"), av = nx("av"), at = nx("at"), ar = nx("ar")
            mil += "        tensor<fp16, [1,16,\(len),64]> \(qt) = transpose(perm = p_0132, x = \(qr))[name = string(\"\(qt)\")];\n"
            mil += "        tensor<fp16, [1,16,\(len),64]> \(qs) = mul(x = \(qt), y = ascl)[name = string(\"\(qs)\")];\n"
            mil += "        tensor<fp16, [1,16,\(len),64]> \(vt) = transpose(perm = p_0132, x = \(v4))[name = string(\"\(vt)\")];\n"
            mil += "        tensor<fp16, [1,16,\(len),\(len)]> \(sc) = matmul(transpose_x = fls, transpose_y = fls, x = \(qs), y = \(kr))[name = string(\"\(sc)\")];\n"
            mil += "        tensor<fp16, [1,16,\(len),\(len)]> \(sm) = add(x = \(sc), y = \(mask))[name = string(\"\(sm)\")];\n"
            mil += "        tensor<fp16, [1,16,\(len),\(len)]> \(pr) = softmax(axis = ax3, x = \(sm))[name = string(\"\(pr)\")];\n"
            mil += "        tensor<fp16, [1,16,\(len),64]> \(av) = matmul(transpose_x = fls, transpose_y = fls, x = \(pr), y = \(vt))[name = string(\"\(av)\")];\n"
            mil += "        tensor<fp16, [1,16,64,\(len)]> \(at) = transpose(perm = p_0132, x = \(av))[name = string(\"\(at)\")];\n"
            mil += "        tensor<fp16, [1,1024,1,\(len)]> \(ar) = reshape(shape = s_c4, x = \(at))[name = string(\"\(ar)\")];\n"
            matmulC += 2; softmaxC += 1
            return try conv1(ar, 1024, 1024, "\(pfx).o_proj.weight", nil)
        }
        for i in 0..<6 {
            let p = "model.diffusion_model.llm_adapter.blocks.\(i)"
            let sa = try attn(try rms(x, 1024, "\(p).norm_self_attn.weight", false), try rms(x, 1024, "\(p).norm_self_attn.weight", false), "\(p).self_attn", "smask")
            let x1 = nx("xa"); mil += "        tensor<fp16, [1,1024,1,\(len)]> \(x1) = add(x = \(x), y = \(sa))[name = string(\"\(x1)\")];\n"
            let ca = try attn(try rms(x1, 1024, "\(p).norm_cross_attn.weight", false), "qwen", "\(p).cross_attn", "cmask")
            let x2 = nx("xb"); mil += "        tensor<fp16, [1,1024,1,\(len)]> \(x2) = add(x = \(x1), y = \(ca))[name = string(\"\(x2)\")];\n"
            let h1 = try conv1(try rms(x2, 1024, "\(p).norm_mlp.weight", false), 1024, 4096, "\(p).mlp.0.weight", "\(p).mlp.0.bias")
            let g1 = nx("ge"); mil += "        tensor<fp16, [1,4096,1,\(len)]> \(g1) = gelu(mode = gmode, x = \(h1))[name = string(\"\(g1)\")];\n"
            let m2 = try conv1(g1, 4096, 1024, "\(p).mlp.2.weight", "\(p).mlp.2.bias")
            let x3 = nx("xc"); mil += "        tensor<fp16, [1,1024,1,\(len)]> \(x3) = add(x = \(x2), y = \(m2))[name = string(\"\(x3)\")];\n"
            x = x3
        }
        let op = try conv1(x, 1024, 1024, "model.diffusion_model.llm_adapter.out_proj.weight", "model.diffusion_model.llm_adapter.out_proj.bias")
        let nm = try rms(op, 1024, "model.diffusion_model.llm_adapter.norm.weight", false)
        mil += "        tensor<fp16, [1,1024,1,\(len)]> out = identity(x = \(nm))[name = string(\"out\")];\n    } -> (out);\n}\n"
        try blobs.finish()
        try CoreMLSpecWriter.writePackage(
            dir: tmp, mil: mil,
            inputs: [
                MILTensorSpec(name: "qwen", shape: [1, 1024, 1, len], dtypeCode: 0x10010),
                MILTensorSpec(name: "tids", shape: [1, len], dtypeCode: 0x20020),
                MILTensorSpec(name: "smask", shape: [1, 1, len, len], dtypeCode: 0x10010),
                MILTensorSpec(name: "cmask", shape: [1, 1, len, len], dtypeCode: 0x10010),
            ],
            outputs: [MILTensorSpec(name: "out", shape: [1, 1024, 1, len], dtypeCode: 0x10010)],
            hist: ["Ios18.conv": convC, "Ios18.matmul": matmulC, "Ios15.softmax": softmaxC, "Ios18.gather": 1],
            name: "anima_llm_adapter"
        )
        try? fm.removeItem(at: outURL); try fm.moveItem(at: tmp, to: outURL)
    }
}
