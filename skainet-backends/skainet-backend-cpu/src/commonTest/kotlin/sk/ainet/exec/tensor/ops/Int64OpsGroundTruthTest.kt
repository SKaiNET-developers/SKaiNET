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
 * `convert`, the arithmetic, the comparisons, `where`, `sum`, `indexSelect`, `gather` and
 * `argMax` are checked here. [NOT_YET] names the operations of the suite that are not, so that
 * a case is either checked or listed; since `argMax` gives Int64 positions (#1766) it is empty.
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

    private fun longs(t: Int64OpsGroundTruth.Tensor): Tensor<Int64, Long> =
        ctx.fromLongArray(Shape(*t.shape), assertNotNull(t.longs).also { assertEquals(64, t.bits) })

    private fun mask(t: Int64OpsGroundTruth.Tensor): Tensor<Bool, Boolean> =
        ctx.fromBooleanArray(Shape(*t.shape), BooleanArray(t.data.size) { t.data[it] != 0f })

    private fun run(case: Int64OpsGroundTruth.Case): Tensor<*, *>? {
        val inputs = case.inputs
        return when (case.operation) {
            "add" -> ops.add(longs(inputs[0]), longs(inputs[1]))
            "subtract" -> ops.subtract(longs(inputs[0]), longs(inputs[1]))
            "multiply" -> ops.multiply(longs(inputs[0]), longs(inputs[1]))
            "divide" -> ops.divide(longs(inputs[0]), longs(inputs[1]))
            "greater" -> ops.greater(longs(inputs[0]), longs(inputs[1]))
            "greater_equal" -> ops.greaterEqual(longs(inputs[0]), longs(inputs[1]))
            "less" -> ops.less(longs(inputs[0]), longs(inputs[1]))
            "less_equal" -> ops.lessEqual(longs(inputs[0]), longs(inputs[1]))
            "equal" -> ops.equal(longs(inputs[0]), longs(inputs[1]))
            "not_equal" -> ops.notEqual(longs(inputs[0]), longs(inputs[1]))
            "where" -> ops.where(mask(inputs[0]), longs(inputs[1]), longs(inputs[2]))
            // The reference keeps the summed axis on request; `sum` drops it, so it is put back.
            "sum" -> ops.sum(longs(inputs[0]), case.int("dim")).let { sum ->
                if (case.int("keepdim") == 1) ops.reshape(sum, Shape(*case.result.shape)) else sum
            }
            "index_select" -> ops.indexSelect(table(inputs[0]), indices(inputs[1]), assertNotNull(case.int("dim")))
            "gather" -> ops.gather(table(inputs[0]), indices(inputs[1]), assertNotNull(case.int("dim")))
            // The positions of a float tensor, as int64.
            "argmax" -> ops.argMax(table(inputs[0]), assertNotNull(case.int("dim")))
            else -> null
        }
    }

    /** A table of the suite: Int64 when the case stores integers, FP32 otherwise. */
    @Suppress("UNCHECKED_CAST")
    private fun table(t: Int64OpsGroundTruth.Tensor): Tensor<DType, Any?> =
        (if (t.longs != null) longs(t) else ctx.fromFloatArray<FP32, Float>(Shape(*t.shape), FP32::class, t.data))
            as Tensor<DType, Any?>

    @Suppress("UNCHECKED_CAST")
    private fun indices(t: Int64OpsGroundTruth.Tensor): Tensor<DType, *> = longs(t) as Tensor<DType, *>

    @Test
    fun operations_match_pytorch_exactly() {
        var checked = 0
        for (case in Int64OpsGroundTruth.cases) {
            val result = run(case) ?: continue
            checked++
            assertEquals(case.result.shape.toList(), result.shape.dimensions.toList(), "shape of ${case.name}")
            val expected = case.result.longs
            if (expected != null) {
                assertEquals<Any>(Int64::class, result.dtype, "type of ${case.name}")
                @Suppress("UNCHECKED_CAST")
                assertContentEquals(expected, (result as Tensor<Int64, *>).toLongArray(), case.name)
            } else if (case.operation in MOVES_FLOATS) {
                assertEquals<Any>(FP32::class, result.dtype, "type of ${case.name}")
                assertContentEquals(case.result.data, result.data.copyToFloatArray(), case.name)
            } else {
                assertEquals<Any>(Bool::class, result.dtype, "type of ${case.name}")
                assertContentEquals(case.result.data, result.data.copyToFloatArray(), case.name)
            }
        }
        assertEquals(26, checked)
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
        assertEquals(NOT_YET + CHECKED, operations)
        assertEquals(32, Int64OpsGroundTruth.cases.size)
    }

    private companion object {
        val CHECKED = setOf(
            "convert", "add", "subtract", "multiply", "divide",
            "greater", "greater_equal", "less", "less_equal", "equal", "not_equal", "where", "sum", "index_select", "gather", "argmax",
        )

        /** Operations whose result is a float table when the case has no integers in it. */
        val MOVES_FLOATS = setOf("index_select", "gather")

        /** Operations of the suite that are not checked yet. */
        val NOT_YET = emptySet<String>()
    }
}
