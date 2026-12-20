import Foundation

struct MILTensorSpec {
    let name: String
    let shape: [Int]
    let dtypeCode: UInt64
    var dtypeName: String {
        switch dtypeCode {
        case 0x20020: return "Int32"
        case 0x20008: return "Int8"
        default: return "Float16"
        }
    }
}

final class StreamingWeightBlobWriter {
    private let fh: FileHandle
    private(set) var offset: UInt64 = 64
    private(set) var count: UInt32 = 0

    init(url: URL) throws {
        FileManager.default.createFile(atPath: url.path, contents: nil)
        self.fh = try FileHandle(forWritingTo: url)
        try fh.write(contentsOf: Data(count: 64))
    }

    func add(_ bytes: Data) throws -> UInt64 {
        let rem = Int(offset & 63)
        if rem != 0 {
            let pad = 64 - rem
            try fh.write(contentsOf: Data(count: pad))
            offset += UInt64(pad)
        }
        let hdrOff = offset
        var hdr = Data(count: 64)
        hdr.withUnsafeMutableBytes { raw in
            let p = raw.baseAddress!
            p.storeBytes(of: UInt32(0xdeadbeef).littleEndian, toByteOffset: 0, as: UInt32.self)
            p.storeBytes(of: UInt32(1).littleEndian, toByteOffset: 4, as: UInt32.self)
            p.storeBytes(of: UInt64(bytes.count).littleEndian, toByteOffset: 8, as: UInt64.self)
            p.storeBytes(of: (hdrOff + 64).littleEndian, toByteOffset: 16, as: UInt64.self)
        }
        try fh.write(contentsOf: hdr)
        try fh.write(contentsOf: bytes)
        offset += 64 + UInt64(bytes.count)
        count += 1
        return hdrOff
    }

    func finish() throws {
        let rem = Int(offset & 63)
        if rem != 0 {
            try fh.write(contentsOf: Data(count: 64 - rem))
        }
        try fh.seek(toOffset: 0)
        var head = Data(count: 8)
        head.withUnsafeMutableBytes { raw in
            raw.baseAddress!.storeBytes(of: count.littleEndian, toByteOffset: 0, as: UInt32.self)
            raw.baseAddress!.storeBytes(of: UInt32(2).littleEndian, toByteOffset: 4, as: UInt32.self)
        }
        try fh.write(contentsOf: head)
        try fh.close()
    }
}

enum CoreMLSpecWriter {
    private static let kHeader: [UInt8] = [
        0xf6, 0x01, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x67, 0x65, 0x6e, 0x65, 0x72, 0x69, 0x63, 0x0a, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3d, 0x00, 0x00, 0x00
    ]
    private static let kTrailer: [UInt8] = [
        0xf6, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
    ]
    private static let kMetaField: [UInt8] = [
        0xa2, 0x06, 0xa0, 0x01, 0xa2, 0x06, 0x3a, 0x0a, 0x2c, 0x63, 0x6f, 0x6d, 0x2e, 0x67, 0x69, 0x74,
        0x68, 0x75, 0x62, 0x2e, 0x61, 0x70, 0x70, 0x6c, 0x65, 0x2e, 0x63, 0x6f, 0x72, 0x65, 0x6d, 0x6c,
        0x74, 0x6f, 0x6f, 0x6c, 0x73, 0x2e, 0x63, 0x6f, 0x6e, 0x76, 0x65, 0x72, 0x73, 0x69, 0x6f, 0x6e,
        0x5f, 0x64, 0x61, 0x74, 0x65, 0x12, 0x0a, 0x32, 0x30, 0x32, 0x36, 0x2d, 0x31, 0x32, 0x2d, 0x31,
        0x39, 0xa2, 0x06, 0x32, 0x0a, 0x23, 0x63, 0x6f, 0x6d, 0x2e, 0x67, 0x69, 0x74, 0x68, 0x75, 0x62,
        0x2e, 0x61, 0x70, 0x70, 0x6c, 0x65, 0x2e, 0x63, 0x6f, 0x72, 0x65, 0x6d, 0x6c, 0x74, 0x6f, 0x6f,
        0x6c, 0x73, 0x2e, 0x73, 0x6f, 0x75, 0x72, 0x63, 0x65, 0x12, 0x0b, 0x6d, 0x69, 0x6c, 0x69, 0x6e,
        0x74, 0x65, 0x72, 0x6e, 0x61, 0x6c, 0xa2, 0x06, 0x2b, 0x0a, 0x24, 0x63, 0x6f, 0x6d, 0x2e, 0x67,
        0x69, 0x74, 0x68, 0x75, 0x62, 0x2e, 0x61, 0x70, 0x70, 0x6c, 0x65, 0x2e, 0x63, 0x6f, 0x72, 0x65,
        0x6d, 0x6c, 0x74, 0x6f, 0x6f, 0x6c, 0x73, 0x2e, 0x76, 0x65, 0x72, 0x73, 0x69, 0x6f, 0x6e, 0x12,
        0x03, 0x39, 0x2e, 0x30
    ]

    private static func appendUvarint(_ d: inout Data, _ v: UInt64) {
        var val = v
        repeat {
            var b = UInt8(val & 0x7f)
            val >>= 7
            if val != 0 { b |= 0x80 }
            d.append(b)
        } while val != 0
    }

    private static func appendFeature(_ payload: inout Data, tag: UInt8, spec: MILTensorSpec) {
        var dims = Data()
        for s in spec.shape { appendUvarint(&dims, UInt64(s)) }
        var nested = Data([0x0a])
        appendUvarint(&nested, UInt64(dims.count))
        nested.append(dims)
        nested.append(0x10)
        appendUvarint(&nested, spec.dtypeCode)
        var inner = Data([0x2a])
        appendUvarint(&inner, UInt64(nested.count))
        inner.append(nested)
        let nameData = Data(spec.name.utf8)
        var body = Data([0x0a])
        appendUvarint(&body, UInt64(nameData.count))
        body.append(nameData)
        body.append(0x1a)
        appendUvarint(&body, UInt64(inner.count))
        body.append(inner)
        payload.append(tag)
        appendUvarint(&payload, UInt64(body.count))
        payload.append(body)
    }

    static func writePackage(dir: URL, mil: String, inputs: [MILTensorSpec], outputs: [MILTensorSpec], hist: [String: Int], precision: String = "Float16", storage: String = "Float16", name: String = "model") throws {
        var payload = Data()
        for s in inputs { appendFeature(&payload, tag: 0x0a, spec: s) }
        for s in outputs { appendFeature(&payload, tag: 0x52, spec: s) }
        payload.append(contentsOf: kMetaField)
        var cdata = Data(kHeader)
        var plen = UInt64(payload.count).littleEndian
        withUnsafeBytes(of: &plen) { cdata.replaceSubrange(0x4b..<0x53, with: $0) }
        cdata.append(payload)
        cdata.append(contentsOf: kTrailer)
        try cdata.write(to: dir.appendingPathComponent("coremldata.bin"))
        try Data(mil.utf8).write(to: dir.appendingPathComponent("model.mil"))
        let mid = UUID().uuidString, wid = UUID().uuidString
        let manifest: [String: Any] = [
            "fileFormatVersion": "1.0.0",
            "itemInfoEntries": [
                mid: ["author": "com.apple.CoreML", "description": "CoreML Model Specification", "name": "model", "path": "model.mil"],
                wid: ["author": "com.apple.CoreML", "description": "CoreML Model Weights", "name": "weights", "path": "weights"],
            ],
            "rootModelIdentifier": mid,
        ]
        try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted]).write(to: dir.appendingPathComponent("Manifest.json"))
        func sch(_ s: MILTensorSpec) -> [String: Any] {
            let l = s.shape.map(String.init).joined(separator: ", ")
            return ["hasShapeFlexibility": "0", "isOptional": "0", "dataType": s.dtypeName, "formattedType": "MultiArray (\(s.dtypeName) \(s.shape.map(String.init).joined(separator: " x ")))", "shortDescription": "", "shape": "[\(l)]", "name": s.name, "type": "MultiArray"]
        }
        let meta: [String: Any] = [
            "metadataOutputVersion": "3.0", "storagePrecision": storage, "outputSchema": outputs.map(sch), "inputSchema": inputs.map(sch),
            "modelParameters": [] as [Any], "stateSchema": [] as [Any], "specificationVersion": 10, "mlProgramOperationTypeHistogram": hist,
            "computePrecision": precision, "isUpdatable": "0", "modelType": ["name": "MLModelType_mlProgram"], "generatedClassName": name, "method": "predict",
            "availability": ["macOS": "16.0", "tvOS": "19.0", "visionOS": "3.0", "watchOS": "12.0", "iOS": "19.0", "macCatalyst": "19.0"],
            "userDefinedMetadata": ["com.github.apple.coremltools.version": "9.0", "com.github.apple.coremltools.source": "milinternal"],
        ]
        try JSONSerialization.data(withJSONObject: [meta], options: [.prettyPrinted]).write(to: dir.appendingPathComponent("metadata.json"))
    }
}

enum TensorCast {
    static func bf16ToFp16(_ bf16: Data, scale: Float = 1.0) -> Data {
        let n = bf16.count / 2
        var out = Data(count: n * 2)
        bf16.withUnsafeBytes { sb in
            out.withUnsafeMutableBytes { db in
                let sp = sb.bindMemory(to: UInt16.self)
                let dp = db.bindMemory(to: Float16.self)
                for i in 0..<n { dp[i] = Float16(Float(bitPattern: UInt32(sp[i]) << 16) * scale) }
            }
        }
        return out
    }

    static func bf16ToInt8PerRow(_ bf16: Data, rows: Int, cols: Int, divisor: Float = 1.0) -> (int8: Data, scaleFp16: Data) {
        var qi = Data(count: rows * cols), qs = Data(count: rows * 2)
        let invD = 1.0 / divisor
        bf16.withUnsafeBytes { sb in
            let sp = sb.bindMemory(to: UInt16.self)
            qi.withUnsafeMutableBytes { qb in
                qs.withUnsafeMutableBytes { scb in
                    let qp = qb.bindMemory(to: Int8.self), scp = scb.bindMemory(to: Float16.self)
                    for r in 0..<rows {
                        let base = r * cols
                        var mx: Float = 0
                        for c in 0..<cols {
                            let v = abs(Float(bitPattern: UInt32(sp[base + c]) << 16) * invD)
                            if v > mx { mx = v }
                        }
                        let sc16 = Float16(max(mx / 127.0, 1e-6))
                        let invS = 1.0 / Float(sc16)
                        scp[r] = sc16
                        for c in 0..<cols {
                            let q = Int((Float(bitPattern: UInt32(sp[base + c]) << 16) * invD * invS).rounded())
                            qp[base + c] = Int8(max(-127, min(127, q)))
                        }
                    }
                }
            }
        }
        return (qi, qs)
    }
}
