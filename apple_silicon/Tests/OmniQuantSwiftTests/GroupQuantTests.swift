import XCTest
@testable import OmniQuantSwift

final class GroupQuantTests: XCTestCase {
    func testGroup32OutlierPreservationBeatsPerTensor() {
        let rows = 64
        let cols = 128
        var weights = [Float](repeating: 0.0, count: rows * cols)
        for i in 0..<weights.count {
            weights[i] = sin(Float(i) * 0.21) * 0.15
        }
        // Single extreme outlier weight in group 0 blows up global per-tensor INT4 scale
        weights[0] = 6.0

        var x = [Float](repeating: 0.0, count: cols)
        for c in 0..<cols { x[c] = cos(Float(c) * 0.31) }

        var yFP32 = [Float](repeating: 0.0, count: rows)
        for r in 0..<rows {
            var acc: Float = 0.0
            for c in 0..<cols { acc += weights[r * cols + c] * x[c] }
            yFP32[r] = acc
        }

        let naive = GroupQuantizer.quantize(weights: weights, rows: rows, cols: cols, bits: 4, groupSize: rows * cols)
        let g32 = GroupQuantizer.quantize(weights: weights, rows: rows, cols: cols, bits: 4, groupSize: 32)

        let yNaive = GroupQuantizer.matvec(naive, input: x)
        let yG32 = GroupQuantizer.matvec(g32, input: x)

        // Check downstream rows (1..<rows) not containing the isolated outlier
        let cosNaive = GroupQuantizer.cosineSimilarity(Array(yFP32[1..<rows]), Array(yNaive[1..<rows]))
        let cosG32 = GroupQuantizer.cosineSimilarity(Array(yFP32[1..<rows]), Array(yG32[1..<rows]))
        XCTAssertGreaterThan(cosG32, 0.99)
        XCTAssertGreaterThan(cosG32, cosNaive + 0.15)
    }
}
