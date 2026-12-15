import Foundation

/// Packed symmetric group-wise quantized weight tensor for Apple Silicon / ANE-style inference.
public struct QuantizedMatrix: Sendable {
    public let rows: Int
    public let cols: Int
    public let groupSize: Int
    public let bits: Int
    public let qValues: [Int8]
    public let scales: [Float]

    public init(rows: Int, cols: Int, groupSize: Int, bits: Int, qValues: [Int8], scales: [Float]) {
        self.rows = rows
        self.cols = cols
        self.groupSize = groupSize
        self.bits = bits
        self.qValues = qValues
        self.scales = scales
    }
}

/// Group-32 symmetric quantization and on-device inference kernels in Swift.
public enum GroupQuantizer {
    public static func quantize(
        weights: [Float],
        rows: Int,
        cols: Int,
        bits: Int = 4,
        groupSize: Int = 32
    ) -> QuantizedMatrix {
        precondition(bits == 4 || bits == 8, "Only 4-bit and 8-bit symmetric quantization supported")
        precondition(weights.count == rows * cols, "Weight buffer size mismatch")

        let qmax = Float((1 << (bits - 1)) - 1)
        let numGroups = (weights.count + groupSize - 1) / groupSize
        var qVals = [Int8](repeating: 0, count: weights.count)
        var scales = [Float](repeating: 1e-8, count: numGroups)

        for g in 0..<numGroups {
            let start = g * groupSize
            let end = min(weights.count, start + groupSize)
            var maxAbs: Float = 0.0
            for i in start..<end {
                let v = abs(weights[i])
                if v > maxAbs { maxAbs = v }
            }
            let scale = max(1e-8, maxAbs / qmax)
            scales[g] = scale
            let invScale = 1.0 / scale
            for i in start..<end {
                let rounded = Int((weights[i] * invScale).rounded())
                let clamped = max(-Int(qmax), min(Int(qmax), rounded))
                qVals[i] = Int8(clamped)
            }
        }
        return QuantizedMatrix(
            rows: rows, cols: cols, groupSize: groupSize, bits: bits, qValues: qVals, scales: scales
        )
    }

    public static func matvec(_ matrix: QuantizedMatrix, input: [Float]) -> [Float] {
        precondition(input.count == matrix.cols, "Input vector dimension mismatch")
        var output = [Float](repeating: 0.0, count: matrix.rows)
        let gSize = matrix.groupSize
        let cols = matrix.cols
        for r in 0..<matrix.rows {
            var acc: Float = 0.0
            let rowOffset = r * cols
            for c in 0..<cols {
                let idx = rowOffset + c
                let scale = matrix.scales[idx / gSize]
                acc += Float(matrix.qValues[idx]) * scale * input[c]
            }
            output[r] = acc
        }
        return output
    }

    public static func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count, "Vector length mismatch")
        var dot: Float = 0.0
        var normA: Float = 0.0
        var normB: Float = 0.0
        for i in 0..<a.count {
            dot += a[i] * b[i]
            normA += a[i] * a[i]
            normB += b[i] * b[i]
        }
        let denom = (sqrt(normA) * sqrt(normB)) + 1e-12
        return dot / denom
    }
}
