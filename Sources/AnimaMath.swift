import CoreGraphics
import CoreML
import Foundation
import UIKit

enum AnimaMath {
    static func fill4D(_ arr: MLMultiArray, _ fn: (Int, Int) -> Float) {
        let sC = arr.strides[1].intValue
        let sW = arr.strides[3].intValue
        let cN = arr.shape[1].intValue
        let wN = arr.shape[3].intValue
        let p = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for c in 0..<cN {
            for w in 0..<wN { p[c * sC + w * sW] = Float16(fn(c, w)) }
        }
    }

    static func rope1D(seqLen: Int, dim: Int, theta: Double) throws -> (MLMultiArray, MLMultiArray) {
        let half = dim / 2
        let shape: [NSNumber] = [1, NSNumber(value: half), 1, NSNumber(value: seqLen)]
        let cArr = try MLMultiArray(shape: shape, dataType: .float16)
        let sArr = try MLMultiArray(shape: shape, dataType: .float16)
        let freqs = (0..<half).map { Float(1.0 / pow(theta, Double(2 * $0) / Double(dim))) }
        fill4D(cArr) { c, p in cos(Float(p) * freqs[c]) }
        fill4D(sArr) { c, p in sin(Float(p) * freqs[c]) }
        return (cArr, sArr)
    }

    static func rope3D(hp: Int, wp: Int, headDim: Int = 128, padToSeq: Int = 0) throws -> (MLMultiArray, MLMultiArray) {
        let realS = hp * wp
        let s = padToSeq > realS ? padToSeq : realS
        let dh = (headDim / 6) * 2
        let dt = headDim - 2 * dh
        let nt = dt / 2
        let nh = dh / 2
        let hBase = 10000.0 * pow(4.0, Double(dh) / Double(dh - 2))
        let hFreq = (0..<nh).map { Float(1.0 / pow(hBase, Double(2 * $0) / Double(dh))) }
        let shape: [NSNumber] = [1, NSNumber(value: headDim / 2), 1, NSNumber(value: s)]
        let cArr = try MLMultiArray(shape: shape, dataType: .float16)
        let sArr = try MLMultiArray(shape: shape, dataType: .float16)
        fill4D(cArr) { c, pos in
            if c < nt { return 1.0 }
            let y = pos < realS ? (pos / wp) : (hp + 16)
            let x = pos < realS ? (pos % wp) : (wp + 16)
            if c < nt + nh { return cos(Float(y) * hFreq[c - nt]) }
            return cos(Float(x) * hFreq[c - nt - nh])
        }
        fill4D(sArr) { c, pos in
            if c < nt { return 0.0 }
            let y = pos < realS ? (pos / wp) : (hp + 16)
            let x = pos < realS ? (pos % wp) : (wp + 16)
            if c < nt + nh { return sin(Float(y) * hFreq[c - nt]) }
            return sin(Float(x) * hFreq[c - nt - nh])
        }
        return (cArr, sArr)
    }

    static func causalMask(seqLen: Int = 128, validCount: Int) throws -> MLMultiArray {
        let m = try MLMultiArray(shape: [1, NSNumber(value: seqLen), 1, NSNumber(value: seqLen)], dataType: .float16)
        let vc = max(1, min(validCount, seqLen))
        fill4D(m) { k, q in (k <= q && k < vc) ? 0.0 : -10000.0 }
        return m
    }

    static func keyMask(seqLen: Int, validCount: Int) throws -> MLMultiArray {
        let m = try MLMultiArray(shape: [1, NSNumber(value: seqLen), 1, 1], dataType: .float16)
        let vc = max(1, min(validCount, seqLen))
        let sC = m.strides[1].intValue
        let p = m.dataPointer.assumingMemoryBound(to: Float16.self)
        for k in 0..<seqLen { p[k * sC] = k < vc ? 0.0 : -10000.0 }
        return m
    }

    static func validTokenMask(seqLen: Int, validCount: Int) throws -> MLMultiArray {
        let m = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: seqLen)], dataType: .float16)
        let vc = max(1, min(validCount, seqLen))
        let sW = m.strides[3].intValue
        let p = m.dataPointer.assumingMemoryBound(to: Float16.self)
        for t in 0..<seqLen { p[t * sW] = t < vc ? 1.0 : 0.0 }
        return m
    }

    static func tSinVec(_ sigma: Float, dim: Int = 2048) throws -> MLMultiArray {
        let half = dim / 2
        let arr = try MLMultiArray(shape: [1, NSNumber(value: dim), 1, 1], dataType: .float16)
        let p = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        let sC = arr.strides[1].intValue
        for i in 0..<half {
            let ang = sigma * Float(exp(-log(10000.0) * Double(i) / Double(half)))
            p[i * sC] = Float16(cos(ang))
            p[(half + i) * sC] = Float16(sin(ang))
        }
        return arr
    }

    static func gaussian(count: Int, seed: UInt64) -> [Float] {
        var st = seed == 0 ? 0x9E3779B97F4A7C15 : seed
        func nextU() -> Double {
            st &+= 0x9E3779B97F4A7C15
            var z = st
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            z = z ^ (z >> 31)
            return max(Double(z >> 11) / Double(1 << 53), 1e-12)
        }
        var out = [Float](repeating: 0, count: count)
        var i = 0
        while i < count {
            let r = sqrt(-2.0 * log(nextU()))
            let th = 2.0 * Double.pi * nextU()
            out[i] = Float(r * cos(th))
            if i + 1 < count { out[i + 1] = Float(r * sin(th)) }
            i += 2
        }
        return out
    }

    static func rgbToImage(_ arr: MLMultiArray, w: Int, h: Int) -> UIImage? {
        let sC = arr.strides[1].intValue
        let sH = arr.strides[2].intValue
        let sW = arr.strides[3].intValue
        let p = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        var rgba = [UInt8](repeating: 255, count: w * h * 4)
        for y in 0..<h {
            for x in 0..<w {
                let o = (y * w + x) * 4
                for c in 0..<3 {
                    let v = Float(p[c * sC + y * sH + x * sW])
                    let u = max(0.0, min(255.0, (v * 0.5 + 0.5) * 255.0))
                    rgba[o + c] = UInt8(u)
                }
            }
        }
        guard let prov = CGDataProvider(data: Data(rgba) as CFData),
              let cg = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue), provider: prov, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else { return nil }
        return UIImage(cgImage: cg)
    }

    static func rgbPlanesToImage(_ rgb: [Float], w: Int, h: Int) -> UIImage? {
        let plane = w * h
        guard rgb.count >= 3 * plane else { return nil }
        var rgba = [UInt8](repeating: 255, count: plane * 4)
        for i in 0..<plane {
            let o = i * 4
            for c in 0..<3 {
                let v = rgb[c * plane + i]
                let u = v.isFinite ? max(0.0, min(255.0, (v * 0.5 + 0.5) * 255.0)) : 0.0
                rgba[o + c] = UInt8(u)
            }
        }
        guard let prov = CGDataProvider(data: Data(rgba) as CFData),
              let cg = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue), provider: prov, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else { return nil }
        return UIImage(cgImage: cg)
    }
}
