import Foundation
import OmniQuantSwift

let rows = 512
let cols = 512
var weights = [Float](repeating: 0.0, count: rows * cols)
var x = [Float](repeating: 0.0, count: cols)

for i in 0..<weights.count {
    weights[i] = sin(Float(i) * 0.137) * 0.15
}
weights[0] = 6.0  // Isolated magnitude outlier skewing global per-tensor scale
for c in 0..<cols {
    x[c] = cos(Float(c) * 0.29)
}

var yFP32 = [Float](repeating: 0.0, count: rows)
for r in 0..<rows {
    var acc: Float = 0.0
    let off = r * cols
    for c in 0..<cols { acc += weights[off + c] * x[c] }
    yFP32[r] = acc
}

let naiveInt4 = GroupQuantizer.quantize(weights: weights, rows: rows, cols: cols, bits: 4, groupSize: rows * cols)
let group32Int4 = GroupQuantizer.quantize(weights: weights, rows: rows, cols: cols, bits: 4, groupSize: 32)
let group32Int8 = GroupQuantizer.quantize(weights: weights, rows: rows, cols: cols, bits: 8, groupSize: 32)

let t0 = DispatchTime.now().uptimeNanoseconds
let yNaive = GroupQuantizer.matvec(naiveInt4, input: x)
let yG32 = GroupQuantizer.matvec(group32Int4, input: x)
let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 2_000_000.0
let yG8 = GroupQuantizer.matvec(group32Int8, input: x)

let cosNaive = GroupQuantizer.cosineSimilarity(Array(yFP32[1..<rows]), Array(yNaive[1..<rows]))
let cosG32 = GroupQuantizer.cosineSimilarity(Array(yFP32[1..<rows]), Array(yG32[1..<rows]))
let cosG8 = GroupQuantizer.cosineSimilarity(Array(yFP32[1..<rows]), Array(yG8[1..<rows]))

print("=== OmniNano-X Apple Silicon Swift Quantization Benchmark ===")
print(String(format: "Naive Per-Tensor INT4 cos=%.5f | Group-32 INT4 cos=%.5f | Group-32 INT8 cos=%.5f | Swift MatVec=%.3f ms", cosNaive, cosG32, cosG8, elapsedMs))
