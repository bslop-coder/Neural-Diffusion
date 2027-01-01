import Foundation

final class Qwen3BPE {
    private let vocab: [String: Int]
    private let ranks: [String: Int]
    private let byteMap: [Character]
    private let regex: NSRegularExpression
    private let specials: [String: Int]
    let padID = 151643

    init(jsonURL: URL) throws {
        let data = try Data(contentsOf: jsonURL)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let v = model["vocab"] as? [String: Int] else {
            throw NSError(domain: "NaKli.Tok", code: -1, userInfo: [NSLocalizedDescriptionKey: "Bad Qwen3 tokenizer JSON"])
        }
        self.vocab = v
        var r: [String: Int] = [:]
        if let mStr = model["merges"] as? [String] {
            for (i, line) in mStr.enumerated() { r[line] = i }
        } else if let mArr = model["merges"] as? [[String]] {
            for (i, pair) in mArr.enumerated() where pair.count == 2 { r[pair[0] + " " + pair[1]] = i }
        }
        self.ranks = r
        var table = [Character](repeating: " ", count: 256)
        var extra = 0
        for b in 0..<256 {
            let direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)
            if direct { table[b] = Character(Unicode.Scalar(b)!) }
            else { table[b] = Character(Unicode.Scalar(256 + extra)!); extra += 1 }
        }
        var sp: [String: Int] = [:]
        if let adds = root["added_tokens"] as? [[String: Any]] {
            for a in adds { if let c = a["content"] as? String, let i = (a["id"] as? NSNumber)?.intValue { sp[c] = i } }
        }
        self.specials = sp
        self.byteMap = table
        self.regex = try NSRegularExpression(pattern: #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)
    }

    private func bpe(_ word: String) -> [String] {
        var syms = word.map { String($0) }
        while syms.count > 1 {
            var bestRank = Int.max
            var bestIdx = -1
            for i in 0..<(syms.count - 1) {
                if let rk = ranks[syms[i] + " " + syms[i + 1]], rk < bestRank {
                    bestRank = rk; bestIdx = i
                }
            }
            if bestIdx < 0 { break }
            syms[bestIdx] = syms[bestIdx] + syms[bestIdx + 1]
            syms.remove(at: bestIdx + 1)
        }
        return syms
    }

    private func encodeSeg(_ text: String) -> [Int] {
        var out: [Int] = []
        let nsRange = NSRange(text.startIndex..., in: text)
        for m in regex.matches(in: text, range: nsRange) {
            guard let r = Range(m.range, in: text) else { continue }
            var mapped = ""
            for b in text[r].utf8 { mapped.append(byteMap[Int(b)]) }
            for tok in bpe(mapped) { if let id = vocab[tok] { out.append(id) } }
        }
        return out
    }

    private func encodeWithSpecials(_ text: String) -> [Int] {
        let keys = specials.keys.filter { $0.hasPrefix("<|") }.sorted { $0.count > $1.count }
        guard !keys.isEmpty else { return encodeSeg(text) }
        var out: [Int] = [], idx = text.startIndex, buf = ""
        while idx < text.endIndex {
            var matched: String? = nil
            for k in keys where text[idx...].hasPrefix(k) { matched = k; break }
            if let k = matched {
                if !buf.isEmpty { out.append(contentsOf: encodeSeg(buf)); buf = "" }
                out.append(specials[k]!); idx = text.index(idx, offsetBy: k.count)
            } else { buf.append(text[idx]); idx = text.index(after: idx) }
        }
        if !buf.isEmpty { out.append(contentsOf: encodeSeg(buf)) }
        return out
    }

    func encodeChat(prefix: String, user: String, suffix: String, maxLen: Int) -> (ids: [Int], validCount: Int, rawUserCount: Int) {
        let p = encodeWithSpecials(prefix), s = encodeWithSpecials(suffix), u = encodeWithSpecials(user)
        let budget = max(0, maxLen - p.count - s.count)
        var ids = p + Array(u.prefix(budget)) + s
        let valid = max(1, min(ids.count, maxLen))
        if ids.count < maxLen { ids.append(contentsOf: repeatElement(padID, count: maxLen - ids.count)) }
        else if ids.count > maxLen { ids = Array(ids.prefix(maxLen)) }
        return (ids, valid, u.count)
    }

    func encode(_ text: String, maxLen: Int = 128) -> (ids: [Int], validCount: Int, rawCount: Int) {
        var out: [Int] = []
        var rawCount = 0
        let nsRange = NSRange(text.startIndex..., in: text)
        for m in regex.matches(in: text, range: nsRange) {
            guard let r = Range(m.range, in: text) else { continue }
            var mapped = ""
            for b in text[r].utf8 { mapped.append(byteMap[Int(b)]) }
            for tok in bpe(mapped) {
                if let id = vocab[tok] {
                    rawCount += 1
                    if out.count < maxLen { out.append(id) }
                }
            }
        }
        let valid = max(1, min(out.count, maxLen))
        if out.count < maxLen { out.append(contentsOf: repeatElement(padID, count: maxLen - out.count)) }
        return (out, valid, rawCount)
    }
}

final class T5Unigram {
    private let pieces: [String: (id: Int, score: Double)]
    private let maxPieceLen: Int

    init(jsonURL: URL) throws {
        let data = try Data(contentsOf: jsonURL)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let raw = model["vocab"] as? [[Any]] else {
            throw NSError(domain: "NaKli.Tok", code: -2, userInfo: [NSLocalizedDescriptionKey: "Bad T5 tokenizer JSON"])
        }
        var map: [String: (Int, Double)] = [:]
        map.reserveCapacity(raw.count)
        var maxL = 1
        for (i, item) in raw.enumerated() where item.count >= 2 {
            guard let s = item[0] as? String, let sc = (item[1] as? NSNumber)?.doubleValue else { continue }
            if map[s] == nil { map[s] = (i, sc) }
            if s.count > maxL { maxL = s.count }
        }
        self.pieces = map
        self.maxPieceLen = min(maxL, 32)
    }

    func encode(_ text: String, maxLen: Int = 128) -> (ids: [Int], rawCount: Int) {
        let cleaned = text.split(whereSeparator: { $0.isWhitespace }).joined(separator: "\u{2581}")
        var ids: [Int] = []
        if !cleaned.isEmpty {
            let chars = Array("\u{2581}" + cleaned)
            let n = chars.count
            var best = [Double](repeating: -Double.infinity, count: n + 1)
            var prev = [Int](repeating: 0, count: n + 1)
            var tok = [Int](repeating: 2, count: n + 1)
            best[0] = 0.0
            for i in 0..<n where best[i].isFinite {
                let lim = min(n, i + maxPieceLen)
                var matched1 = false
                for j in (i + 1)...lim {
                    let sub = String(chars[i..<j])
                    if let hit = pieces[sub] {
                        if j == i + 1 { matched1 = true }
                        let cand = best[i] + hit.score
                        if cand > best[j] { best[j] = cand; prev[j] = i; tok[j] = hit.id }
                    }
                }
                if !matched1 {
                    let cand = best[i] - 100.0
                    if cand > best[i + 1] { best[i + 1] = cand; prev[i + 1] = i; tok[i + 1] = 2 }
                }
            }
            var cur = n
            while cur > 0 { ids.append(tok[cur]); cur = prev[cur] }
            ids.reverse()
        }
        let rawCount = ids.count + 1 // includes EOS token
        if ids.count >= maxLen { ids = Array(ids.prefix(maxLen - 1)) }
        ids.append(1)
        if ids.count < maxLen { ids.append(contentsOf: repeatElement(0, count: maxLen - ids.count)) }
        return (ids, rawCount)
    }
}
