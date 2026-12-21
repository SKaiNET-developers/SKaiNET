package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.lang.types.Int64

/**
 * 64-bit integers on the CPU backend against PyTorch: the cases of ground truth suite TS-025
 * ([Int64OpsGroundTruth]), on every target. The suite stores an integer tensor as exact
 * integers and a boolean tensor as 1 and 0.
 *
 * `convert` is checked here. The other operations of the suite get their Int64 kernels in the
 * next step of issue #1719; [NOT_YET] names them, so that a case is either checked or listed.
 */
class Int64OpsGroundTruthTest {
    private val ctx = DirectCpuExecutionContext()
    private val ops = ctx.ops

    private fun input(t: Int64OpsGroundTruth.Tensor, type: String): Tensor<*, *> {
        val shape = Shape(*t.shape)
        return when (type) {
            "int64" -> ctx.fromLongArray(shape, assertNotNull(t.longs).also { assertEquals(64, t.bits) })
            "int32" -> {
                val longs = assertNotNull(t.longs).also { assertEquals(32, t.bits) }
                ctx.fromIntArray<Int32, Int>(shape, Int32::class, IntArray(longs.size) { longs[it].toInt() })
            }
            "float32" -> ctx.fromFloatArray<FP32, Float>(shape, FP32::class, t.data)
            "bool" -> ctx.fromBooleanArray(shape, BooleanArray(t.data.size) { t.data[it] != 0f })
            else -> error("unknown type '$type'")
        }
    }

    private fun type(name: String): DType = when (name) {
        "int64" -> Int64
        "int32" -> Int32
        "float32" -> FP32
        "bool" -> Bool
        else -> error("unknown type '$name'")
    }

    @Test
    fun every_conversion_matches_pytorch_exactly() {
        val conversions = Int64OpsGroundTruth.cases.filter { it.operation == "convert" }
        assertEquals(6, conversions.size)
        for (case in conversions) {
            val from = assertNotNull(case.strings["from"], case.name)
            val to = assertNotNull(case.strings["to"], case.name)
            val result = ops.convert(input(case.inputs[0], from), type(to))
            assertEquals(case.result.shape.toList(), result.shape.dimensions.toList(), "shape of ${case.name}")
            assertEquals<Any>(type(to)::class, result.dtype, "type of ${case.name}")
            @Suppress("UNCHECKED_CAST")
            when (to) {
                "int64" -> assertContentEquals(case.result.longs, (result as Tensor<Int64, *>).toLongArray(), case.name)
                "int32" -> {
                    val ints = result as Tensor<Int32, Int>
                    val expected = assertNotNull(case.result.longs, case.name)
                    for (i in expected.indices) assertEquals(expected[i], ints.data[i].toLong(), "${case.name} at $i")
                }
                // The nearest float32, as PyTorch rounds; a boolean is 1 or 0.
                else -> assertContentEquals(case.result.data, result.data.copyToFloatArray(), case.name)
            }
        }
    }

    @Test
    fun the_fixture_holds_integers_a_float_cannot() {
        val longs = assertNotNull(Int64OpsGroundTruth.case("int64_to_bool").inputs[0].longs)
        assertTrue(9_007_199_254_740_993L in longs)
        assertTrue(Long.MIN_VALUE in longs)
        assertTrue(16_777_217L in longs)
        // What a fixture of floats would have held instead. Read from a float array: on
        // Kotlin/JS a Float outside an array is a double and keeps the integer.
        assertEquals(16_777_216f, floatArrayOf(16_777_217L.toFloat())[0])
    }

    @Test
    fun every_case_is_checked_or_named_as_not_yet() {
        val operations = Int64OpsGroundTruth.cases.map { it.operation }.toSet()
        assertEquals(NOT_YET + "convert", operations)
        assertEquals(32, Int64OpsGroundTruth.cases.size)
    }

    private companion object {
        /** Operations of the suite without an Int64 kernel yet (#1719, step 3). */
        val NOT_YET = setOf(
            "add", "subtract", "multiply", "divide",
            "greater", "greater_equal", "less", "less_equal", "equal", "not_equal",
            "where", "sum", "index_select", "gather", "argmax",
        )
    }
}
