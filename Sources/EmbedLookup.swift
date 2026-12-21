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

enum AnimaAssets {
    static var rootDir: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("Anima512", isDirectory: true)
    }

    static var compiledDir: URL {
        let appSup = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let u = appSup.appendingPathComponent("NaKliCompiled/Anima512", isDirectory: true)
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        DownloadVerify.excludeBackup(u)
        return u
    }

    static func scan() -> [String: URL] {
        let fm = FileManager.default
        let docs = fm.urls(for: .documentDirectory, in: .userDomainMask)[0]
        try? fm.createDirectory(at: rootDir, withIntermediateDirectories: true)
        let bases = [rootDir, docs.appendingPathComponent("NaKliModels/Anima512", isDirectory: true)]
        var found: [String: URL] = [:]
        for base in bases where fm.fileExists(atPath: base.path) {
            guard let en = fm.enumerator(at: base, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else { continue }
            for case let u as URL in en {
                let name = u.lastPathComponent
                let ext = u.pathExtension
                if ext == "mlmodelc" || ext == "mlpackage" {
                    let key = name
                    let stem = u.deletingPathExtension().lastPathComponent
                    if ext == "mlmodelc" || found[stem + ".mlmodelc"] == nil {
                        found[key] = u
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

    static func compiledModel(stem: String, assets: [String: URL], onStatus: (String) -> Void) throws -> URL {
        guard let src = assets[stem] else {
            throw NSError(domain: "NaKli.Assets", code: -1, userInfo: [NSLocalizedDescriptionKey: "Missing \(stem).mlpackage in Files/NaKli/Anima512"])
        }
        if src.pathExtension == "mlmodelc" { return src }
        let cached = compiledDir.appendingPathComponent("\(stem).mlmodelc", isDirectory: true)
        let fm = FileManager.default
        if fm.fileExists(atPath: cached.appendingPathComponent("model.mil").path) {
            let sDate = (try? src.appendingPathComponent("Data/com.apple.CoreML/model.mlmodel").resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate ?? (try? src.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate
            let cDate = (try? cached.appendingPathComponent("model.mil").resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate
            if let sDate, let cDate, cDate >= sDate { return cached }
        }
        onStatus("Compiling \(stem)...")
        let tmp = try MLModel.compileModel(at: src)
        if fm.fileExists(atPath: cached.path) { _ = try fm.replaceItemAt(cached, withItemAt: tmp) }
        else { try fm.moveItem(at: tmp, to: cached) }
        return cached
    }
}
