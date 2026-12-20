import Darwin
import Foundation

struct SafeTensorMeta {
    let dtype: String
    let shape: [Int]
    let offset: UInt64
    let byteCount: Int
}

final class SafeTensorsFile {
    private let fd: Int32
    let fileSize: UInt64
    let meta: [String: SafeTensorMeta]

    init(url: URL) throws {
        let f = Darwin.open(url.path, O_RDONLY)
        guard f >= 0 else {
            throw NSError(domain: "NaKli.ST", code: Int(errno), userInfo: [NSLocalizedDescriptionKey: "Cannot open \(url.lastPathComponent)"])
        }
        var st = stat()
        guard Darwin.fstat(f, &st) == 0 else {
            Darwin.close(f)
            throw NSError(domain: "NaKli.ST", code: -1, userInfo: [NSLocalizedDescriptionKey: "fstat failed"])
        }
        self.fd = f
        self.fileSize = UInt64(st.st_size)
        guard self.fileSize >= 16 else {
            throw NSError(domain: "NaKli.ST", code: -2, userInfo: [NSLocalizedDescriptionKey: "Truncated safetensors"])
        }
        let hdrLenData = try SafeTensorsFile.pread(fd: f, offset: 0, count: 8)
        let hdrLen = hdrLenData.withUnsafeBytes { UInt64(littleEndian: $0.load(as: UInt64.self)) }
        guard hdrLen > 2, hdrLen < 64_000_000, 8 + hdrLen <= self.fileSize else {
            throw NSError(domain: "NaKli.ST", code: -3, userInfo: [NSLocalizedDescriptionKey: "Invalid safetensors header length"])
        }
        let jsonData = try SafeTensorsFile.pread(fd: f, offset: 8, count: Int(hdrLen))
        guard let raw = try JSONSerialization.jsonObject(with: jsonData) as? [String: Any] else {
            throw NSError(domain: "NaKli.ST", code: -4, userInfo: [NSLocalizedDescriptionKey: "Bad safetensors JSON"])
        }
        let dataBase = 8 + hdrLen
        var parsed: [String: SafeTensorMeta] = [:]
        for (k, v) in raw where k != "__metadata__" {
            guard let dict = v as? [String: Any],
                  let dt = dict["dtype"] as? String,
                  let shp = dict["shape"] as? [Int],
                  let offs = dict["data_offsets"] as? [NSNumber], offs.count == 2 else { continue }
            let s0 = offs[0].uint64Value
            let s1 = offs[1].uint64Value
            guard s1 >= s0, dataBase + s1 <= self.fileSize else {
                throw NSError(domain: "NaKli.ST", code: -5, userInfo: [NSLocalizedDescriptionKey: "Corrupt offset for \(k)"])
            }
            parsed[k] = SafeTensorMeta(dtype: dt, shape: shp, offset: dataBase + s0, byteCount: Int(s1 - s0))
        }
        self.meta = parsed
    }

    deinit {
        if fd >= 0 { Darwin.close(fd) }
    }

    func readData(_ name: String) throws -> Data {
        guard let m = meta[name] else {
            throw NSError(domain: "NaKli.ST", code: -6, userInfo: [NSLocalizedDescriptionKey: "Missing tensor \(name)"])
        }
        return try SafeTensorsFile.pread(fd: fd, offset: m.offset, count: m.byteCount)
    }

    static func validate(url: URL) -> Bool {
        (try? SafeTensorsFile(url: url)) != nil
    }

    private static func pread(fd: Int32, offset: UInt64, count: Int) throws -> Data {
        var out = Data(count: count)
        var done = 0
        try out.withUnsafeMutableBytes { raw in
            let base = raw.baseAddress!
            while done < count {
                let n = Darwin.pread(fd, base.advanced(by: done), count - done, off_t(offset) + off_t(done))
                if n > 0 { done += n }
                else if n < 0 && errno == EINTR { continue }
                else { throw NSError(domain: "NaKli.ST", code: Int(errno), userInfo: [NSLocalizedDescriptionKey: "pread failed"]) }
            }
        }
        return out
    }
}
