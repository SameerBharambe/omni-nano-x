import XCTest
@testable import OmniQuantSwift

final class GroupQuantTests: XCTestCase {
    func testGroup32OutlierPreservationBeatsPerTensor() {
        let rows = 64
        let cols = 128
        var weights = [Float](repeating: 0.0, count: rows * cols)
        for i in 0..<weights.count {
            let base = sin(Float(i) * 0.21) * 0.15
            weights[i] = (i < 32) ? base * 18.0 : base
        }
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

        let cosNaive = GroupQuantizer.cosineSimilarity(yFP32, GroupQuantizer.matvec(naive, input: x))
        let cosG32 = GroupQuantizer.cosineSimilarity(yFP32, GroupQuantizer.matvec(g32, input: x))
        XCTAssertGreaterThan(cosG32, 0.985)
        XCTAssertGreaterThan(cosG32, cosNaive + 0.10)
    }
}
