package sk.ainet.compile.hlo

import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.tensor.ops.VoidTensorOps
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.lang.types.Int64
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFalse

/**
 * Tape-records operations on integer tensors and exports them (#1719). An `Int64` tensor is
 * `i64` in the module and an `Int32` tensor `i32`, in the operands as in the results, and a
 * constant of an integer tensor is an integer.
 *
 * Before, a recorded `Int64` tensor was written as `f32` wherever the operation did not name the
 * element types itself (`sum`, `mean`, `narrow`, `concat`, `convert`, `clamp`, the scalar forms),
 * and both integer types got float constants such as `dense<0.0> : tensor<i32>`.
 */
class IntegerTensorsTapeToHloTest {

    private val types = listOf("i64", "i32")

    @Test
    fun the_operands_and_results_keep_the_integer_type() {
        for (type in types) {
            assertContains(
                export(type, "narrow") { ops, a, _ -> ops.narrow(a, 1, 1, 2) },
                "stablehlo.slice %arg0 [0:2:1, 1:3:1] : (tensor<2x4x$type>) -> tensor<2x2x$type>",
            )
            assertContains(
                export(type, "concat") { ops, a, b -> ops.concat(listOf(a, b), 0) },
                "stablehlo.concatenate %arg0, %arg1, dim = 0 : (tensor<2x4x$type>, tensor<2x4x$type>) -> tensor<4x4x$type>",
            )
            assertContains(
                export(type, "transpose") { ops, a, _ -> ops.transpose(a) },
                "(tensor<2x4x$type>) -> tensor<4x2x$type>",
            )
            assertContains(export(type, "abs") { ops, a, _ -> ops.abs(a) }, "stablehlo.abs %arg0 : tensor<2x4x$type>")
            assertContains(export(type, "sign") { ops, a, _ -> ops.sign(a) }, "stablehlo.sign %arg0 : tensor<2x4x$type>")
        }
    }

    @Test
    fun a_conversion_names_the_integer_type_it_starts_from() {
        for (type in types) {
            assertContains(
                export(type, "to_float") { ops, a, _ -> ops.convert(a, FP32) },
                "stablehlo.convert %arg0 : (tensor<2x4x$type>) -> tensor<2x4xf32>",
            )
        }
    }

    @Test
    fun an_index_tensor_is_an_integer_operand_of_gather() {
        for (type in types) {
            val content = export(type, "index_select") { ops, a, b ->
                @Suppress("UNCHECKED_CAST")
                ops.indexSelect(a, ops.reshape(b, Shape(8)) as Tensor<DType, *>, 1)
            }
            assertContains(content, ": (tensor<2x4x$type>, tensor<8x$type>) -> tensor<2x8x$type>")
        }
    }

    @Test
    fun a_sum_starts_from_an_integer_zero() {
        for (type in types) {
            val content = export(type, "sum") { ops, a, _ -> ops.sum(a, 1) }
            assertContains(content, "stablehlo.constant dense<0> : tensor<$type>")
            assertContains(content, "applies stablehlo.add across dimensions = [1] : (tensor<2x4x$type>, tensor<$type>) -> tensor<2x$type>")
        }
    }

    @Test
    fun a_mean_divides_by_an_integer_count() {
        for (type in types) {
            val content = export(type, "mean") { ops, a, _ -> ops.mean(a, 1) }
            assertContains(content, "stablehlo.constant dense<0> : tensor<$type>")
            assertContains(content, "stablehlo.constant dense<4> : tensor<2x$type>")
            // Integer division cuts toward zero, as the CPU backend does.
            assertContains(content, Regex("stablehlo.divide %\\w+, %\\w+ : tensor<2x$type>"))
        }
    }

    @Test
    fun a_scalar_is_an_integer_constant() {
        for (type in types) {
            val content = export(type, "mul_scalar") { ops, a, _ -> ops.mulScalar(a, 3) }
            assertContains(content, "stablehlo.constant dense<3> : tensor<2x4x$type>")
            assertContains(content, Regex("stablehlo.multiply %arg0, %\\w+ : tensor<2x4x$type>"))
        }
        // The scalar of a reversed form is the first operand.
        val reversed = export("i64", "rsub_scalar") { ops, a, _ -> ops.rsubScalar(7, a) }
        assertContains(reversed, "stablehlo.constant dense<7> : tensor<2x4xi64>")
        assertContains(reversed, Regex("stablehlo.subtract %\\w+, %arg0 : tensor<2x4xi64>"))
    }

    @Test
    fun a_long_scalar_keeps_every_bit() {
        // 2^53 + 1: a float64 holds 9007199254740992 in its place.
        val content = export("i64", "add_scalar") { ops, a, _ -> ops.addScalar(a, 9_007_199_254_740_993L) }
        assertContains(content, "stablehlo.constant dense<9007199254740993> : tensor<2x4xi64>")
    }

    @Test
    fun the_bounds_of_clamp_are_the_integers_the_floats_hold() {
        for (type in types) {
            val content = export(type, "clamp") { ops, a, _ -> ops.clamp(a, -5.9f, 5.9f) }
            assertContains(content, "stablehlo.constant dense<-5> : tensor<2x4x$type>")
            assertContains(content, "stablehlo.constant dense<5> : tensor<2x4x$type>")
        }
        // An infinite bound is the end of the range of the type.
        val open = export("i32", "clamp_open") { ops, a, _ -> ops.clamp(a, 0f, Float.POSITIVE_INFINITY) }
        assertContains(open, "stablehlo.constant dense<0> : tensor<2x4xi32>")
        assertContains(open, "stablehlo.constant dense<${Int.MAX_VALUE}> : tensor<2x4xi32>")
        val wide = export("i64", "clamp_open") { ops, a, _ -> ops.clamp(a, Float.NEGATIVE_INFINITY, 0f) }
        assertContains(wide, "stablehlo.constant dense<${Long.MIN_VALUE}> : tensor<2x4xi64>")
    }

    @Test
    fun arg_max_starts_its_maximum_from_the_smallest_integer() {
        val content = export("i64", "arg_max") { ops, a, _ -> ops.argMax(a, 1) }
        assertContains(content, "stablehlo.constant dense<${Long.MIN_VALUE}> : tensor<i64>")
        // A float tensor keeps -inf.
        assertEquals("0xFF800000", TypeMapper().lowestLiteral("f32"))
        assertEquals(Int.MIN_VALUE.toString(), TypeMapper().lowestLiteral("i32"))
    }

    @Test
    fun a_float_tensor_is_written_as_before() {
        val mapper = TypeMapper()
        assertEquals("3.0", mapper.splatLiteral(3, "f32"))
        assertEquals("0.5", mapper.splatLiteral(0.5, "bf16"))
        assertEquals("3", mapper.splatLiteral(3.9, "i32"))
        assertEquals("-3", mapper.splatLiteral(-3.9, "i64"))
    }

    private fun export(
        type: String,
        name: String,
        body: (TensorOps, Tensor<DType, Any?>, Tensor<DType, Any?>) -> Tensor<*, *>,
    ): String {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = VoidTensorOps())
        @Suppress("UNCHECKED_CAST")
        fun operand(): Tensor<DType, Any?> = when (type) {
            "i64" -> ctx.fromLongArray(Shape(2, 4), LongArray(8))
            else -> ctx.fromIntArray<Int32, Int>(Shape(2, 4), Int32::class, IntArray(8))
        } as Tensor<DType, Any?>
        val a = operand()
        val b = operand()
        val ids = listOf(a, b).map { ctx.session.refOf(it as Tensor<*, *>).id }.toSet()

        val (tape, _) = ctx.record { body(ctx.ops, a, b) }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = ids)
        val content = StableHloConverterFactory.createExtended().convert(graph, name).content

        assertFalse(content.contains("No converter found"), content)
        assertFalse(content.contains("Unsupported"), content)
        // No float anywhere in a module of integer operations that does not convert.
        if (!name.startsWith("to_float")) assertFalse(content.contains("xf32>") || content.contains("<f32>"), content)
        // And no float literal in an integer constant.
        assertFalse(Regex("dense<-?[0-9]+\\.[0-9E+-]+> : tensor<[^>]*i(32|64)>").containsMatchIn(content), content)
        return content
    }
}
