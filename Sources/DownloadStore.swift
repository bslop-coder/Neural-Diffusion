import CryptoKit
import Foundation

enum FileIntegrityKind: String, Codable {
    case safetensors, gguf, json, text
}

struct DownloadSpec: Identifiable {
    let id: String
    let title: String
    let url: URL
    let filename: String
    let kind: FileIntegrityKind
    var hfRepo: String? = nil
    var hfPath: String? = nil
    var sha256: String? = nil
    var expectedBytes: Int64? = nil
}

struct DownloadMeta: Codable {
    var expectedBytes: Int64 = -1
    var sha256: String? = nil
    var etag: String? = nil
    var partBytes: Int64 = 0
}

enum DownloadVerify {
    static func fileSize(_ url: URL) -> Int64 {
        guard let a = try? FileManager.default.attributesOfItem(atPath: url.path),
              let n = a[.size] as? NSNumber else { return 0 }
        return n.int64Value
    }

    static func excludeBackup(_ url: URL) {
        var u = url
        var rv = URLResourceValues()
        rv.isExcludedFromBackup = true
        try? u.setResourceValues(rv)
    }

    static func hasDiskSpace(at url: URL, needed: Int64) -> Bool {
        guard needed > 0,
              let rv = try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
              let avail = rv.volumeAvailableCapacityForImportantUsage else { return true }
        return avail >= Int64(Double(needed) * 1.3)
    }

    static func parseContentRange(_ value: String?) -> (start: Int64, total: Int64)? {
        guard let value, value.lowercased().hasPrefix("bytes ") else { return nil }
        let body = value.dropFirst(6).split(separator: "/")
        guard body.count == 2, let total = Int64(body[1]) else { return nil }
        let range = body[0].split(separator: "-")
        guard range.count == 2, let start = Int64(range[0]) else { return nil }
        return (start, total)
    }

    static func sha256Hex(url: URL) -> String? {
        guard let fh = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? fh.close() }
        var h = SHA256()
        do {
            while let chunk = try fh.read(upToCount: 4_194_304), !chunk.isEmpty {
                autoreleasepool { h.update(data: chunk) }
            }
        } catch { return nil }
        return h.finalize().map { String(format: "%02x", $0) }.joined()
    }

    static func append(src: URL, to dst: URL) -> Bool {
        let fm = FileManager.default
        if !fm.fileExists(atPath: dst.path) {
            return (try? fm.moveItem(at: src, to: dst)) != nil
        }
        guard let inp = try? FileHandle(forReadingFrom: src) else { return false }
        defer { try? inp.close() }
        guard let out = try? FileHandle(forWritingTo: dst) else { return false }
        defer { try? out.close() }
        do {
            try out.seekToEnd()
            while let buf = try inp.read(upToCount: 4_194_304), !buf.isEmpty {
                try autoreleasepool { try out.write(contentsOf: buf) }
            }
            try out.synchronize()
            return true
        } catch { return false }
    }
}

enum DownloadLog {
    private static let q = DispatchQueue(label: "com.bslop.nakli.log")
    static var url: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("download.log")
    }
    static func write(_ msg: String) {
        q.async {
            let line = "\(ISO8601DateFormatter().string(from: Date())) \(msg)\n"
            guard let d = line.data(using: .utf8) else { return }
            if !FileManager.default.fileExists(atPath: url.path) {
                try? d.write(to: url, options: .atomic); return
            }
            guard let fh = try? FileHandle(forWritingTo: url) else { return }
            defer { try? fh.close() }
            try? fh.seekToEnd()
            try? fh.write(contentsOf: d)
        }
    }
}
