package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertContentEquals
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32

/**
 * An elementwise operation on two shapes that broadcast in any way (#1639) is the same operation on
 * the two operands repeated to the full shape. The values against PyTorch, and the gradients, are
 * suite TS-019 of skainet-ground-truth; this test is about which element meets which.
 */
class GeneralBroadcastTest {
    private val ctx = DirectCpuExecutionContext()

    private fun fill(size: Int, seed: Int) = FloatArray(size) { i -> (((i * 31 + seed * 17) % 23) - 11) / 11f + 2.5f }

    /** [values] of shape [dims], repeated to [full] (aligned at the right). */
    private fun repeated(values: FloatArray, dims: IntArray, full: IntArray): FloatArray {
        val lead = full.size - dims.size
        return FloatArray(full.fold(1, Int::times)) { flat ->
            var rest = flat
            var source = 0
            var step = 1
            for (i in full.size - 1 downTo 0) {
                val index = rest % full[i]
                rest /= full[i]
                val d = if (i >= lead) dims[i - lead] else 1
                if (d != 1) source += index * step
                step *= d
            }
            values[source]
        }
    }

    private fun tensor(values: FloatArray, dims: IntArray): Tensor<FP32, Float> = ctx.fromFloatArray(Shape(*dims), FP32::class, values)

    /** (a's shape, b's shape, the broadcast shape) */
    private val cases: List<Triple<IntArray, IntArray, IntArray>> = listOf(
        Triple(intArrayOf(2, 3, 5, 5), intArrayOf(2, 3, 5, 1), intArrayOf(2, 3, 5, 5)),      // softmax gradient
        Triple(intArrayOf(4, 1), intArrayOf(4, 6), intArrayOf(4, 6)),
        Triple(intArrayOf(2, 3, 4, 5), intArrayOf(2, 1, 4, 5), intArrayOf(2, 3, 4, 5)),      // a 1 in the middle
        Triple(intArrayOf(2, 3, 4, 5), intArrayOf(1, 3, 1, 5), intArrayOf(2, 3, 4, 5)),
        Triple(intArrayOf(2, 3, 4, 5), intArrayOf(4, 1), intArrayOf(2, 3, 4, 5)),            // lower rank
        Triple(intArrayOf(4, 1), intArrayOf(1, 5), intArrayOf(4, 5)),                        // both broadcast
        Triple(intArrayOf(2, 1, 4, 1), intArrayOf(1, 3, 1, 5), intArrayOf(2, 3, 4, 5)),
        Triple(intArrayOf(3, 1, 5), intArrayOf(2, 1, 4, 1), intArrayOf(2, 3, 4, 5)),         // unequal rank, both broadcast
        Triple(intArrayOf(2, 3, 1, 6, 6), intArrayOf(2, 1, 1, 6, 1), intArrayOf(2, 3, 1, 6, 6)),
    )

    private fun check(name: String, op: (Tensor<FP32, Float>, Tensor<FP32, Float>) -> Tensor<FP32, Float>) {
        for ((a, b, full) in cases) {
            val av = fill(a.fold(1, Int::times), 1)
            val bv = fill(b.fold(1, Int::times), 2)
            val actual = op(tensor(av, a), tensor(bv, b))
            val expected = op(tensor(repeated(av, a, full), full), tensor(repeated(bv, b, full), full))
            val label = "$name ${a.toList()} with ${b.toList()}"
            assertContentEquals(full, actual.shape.dimensions, label)
            assertContentEquals(expected.data.copyToFloatArray(), actual.data.copyToFloatArray(), label)
        }
    }

    @Test fun add() = check("add") { a, b -> ctx.ops.add(a, b) }

    @Test fun subtract() = check("subtract") { a, b -> ctx.ops.subtract(a, b) }

    @Test fun multiply() = check("multiply") { a, b -> ctx.ops.multiply(a, b) }

    @Test fun divide() = check("divide") { a, b -> ctx.ops.divide(a, b) }
}
