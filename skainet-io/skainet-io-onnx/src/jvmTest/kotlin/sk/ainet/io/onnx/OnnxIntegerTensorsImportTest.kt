package sk.ainet.io.onnx

import onnx.AttributeProto
import onnx.GraphProto
import onnx.ModelProto
import onnx.NodeProto
import onnx.TensorProto
import onnx.TensorShapeProto
import onnx.TypeProto
import onnx.ValueInfoProto
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.exec.ComputeGraphExecutor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.lang.types.Int64
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * Models with INT64 and INT32 values (#1719): a constant and a graph input are integer tensors
 * when the graph runs, and so is the result. The values are integers no float holds (2^53 + 1
 * for INT64, 2^24 + 1 for INT32), so a path through floats shows. The expected values follow
 * the ONNX definitions and are computed by hand.
 */
class OnnxIntegerTensorsImportTest {

    private val ctx = DirectCpuExecutionContext(phase = Phase.EVAL)
    private val ops = DefaultCpuOps(DenseTensorDataFactory())

    private val int64 = TensorProto.DataType.INT64
    private val int32 = TensorProto.DataType.INT32

    private fun valueInfo(name: String, vararg dims: Long, type: TensorProto.DataType = int64) = ValueInfoProto(
        name = name,
        type = TypeProto(
            value = TypeProto.Value.TensorType(
                TypeProto.Tensor(
                    elemType = type.value,
                    shape = TensorShapeProto(
                        dim = dims.map { TensorShapeProto.Dimension(value = TensorShapeProto.Dimension.Value.DimValue(it)) }
                    ),
                )
            )
        ),
    )

    private fun longInit(name: String, dims: List<Long>, vararg values: Long) =
        TensorProto(name = name, dims = dims, dataType = int64.value, int64Data = values.toList())

    private fun intInit(name: String, dims: List<Long>, vararg values: Int) =
        TensorProto(name = name, dims = dims, dataType = int32.value, int32Data = values.toList())

    private fun node(opType: String, inputs: List<String>, vararg attributes: AttributeProto) =
        NodeProto(name = "y", opType = opType, input = inputs, output = listOf("y"), attribute = attributes.toList())

    private fun axes(vararg values: Long) =
        AttributeProto(name = "axes", ints = values.toList(), type = AttributeProto.AttributeType.INTS)

    private fun attr(name: String, value: Long) =
        AttributeProto(name = name, i = value, type = AttributeProto.AttributeType.INT)

    private fun longs(vararg dims: Int, values: LongArray): Tensor<*, *> = ctx.fromLongArray(Shape(*dims), values)

    private fun ints(vararg dims: Int, values: IntArray): Tensor<*, *> =
        ctx.fromIntArray<Int32, Int>(Shape(*dims), Int32::class, values)

    /** Imports a model of [node] and runs it; nothing declares the type or shape of the result. */
    private fun run(
        node: NodeProto,
        inputs: List<ValueInfoProto>,
        initializers: List<TensorProto> = emptyList(),
        feeds: Map<String, Tensor<*, *>>,
    ): Tensor<*, *> {
        val view = ModelProto(graph = GraphProto(node = listOf(node), input = inputs, initializer = initializers)).toGraphView()
        assertEquals(emptyList(), OnnxToComputeGraphImporter().problems(view))
        val graph = OnnxToComputeGraphImporter().import(view)
        return ComputeGraphExecutor(graph, ops).executeMixed(OnnxWeightLoader.loadConstants(graph, ctx) + feeds).getValue("y")
    }

    private fun Tensor<*, *>.longValues(): List<Long> {
        assertEquals<Any>(Int64::class, dtype, "the type of the result")
        @Suppress("UNCHECKED_CAST")
        return (this as Tensor<Int64, Long>).toLongArray().toList()
    }

    /** The values of an Int32 result, read through Int64, which holds each of them. */
    private fun Tensor<*, *>.intValues(): List<Long> {
        assertEquals<Any>(Int32::class, dtype, "the type of the result")
        @Suppress("UNCHECKED_CAST")
        return (ops.convert(this as Tensor<Int32, Int>, Int64) as Tensor<Int64, Long>).toLongArray().toList()
    }

    private fun Tensor<*, *>.booleans(): List<Boolean> {
        assertEquals<Any>(Bool::class, dtype, "the type of the result")
        return data.copyToFloatArray().map { it != 0f }
    }

    private val x = longs(2, 3, values = longArrayOf(BIG, -BIG, 3, -4, 0, 7))
    private val xInfo = listOf(valueInfo("x", 2, 3))
    private val c = listOf(longInit("c", listOf(3), 1, 2, BIG))

    private fun binary(opType: String) = run(node(opType, listOf("x", "c")), xInfo, c, mapOf("x" to x))

    @Test
    fun a_constant_keeps_its_integer_type_and_every_bit() {
        val view = ModelProto(
            graph = GraphProto(
                node = listOf(node("Add", listOf("x", "c"))),
                input = xInfo + valueInfo("x32", 1, type = int32),
                initializer = c + intInit("c32", listOf(2), SMALL, -1),
            )
        ).toGraphView()
        val graph = OnnxToComputeGraphImporter().import(view)
        val constants = OnnxWeightLoader.loadConstants(graph, ctx)
        assertEquals(listOf(1L, 2L, BIG), constants.getValue("c").longValues())
    }

    @Test
    fun arithmetic_is_done_on_the_integers() {
        assertEquals(listOf(BIG + 1, -BIG + 2, 3 + BIG, -3L, 2L, 7 + BIG), binary("Add").longValues())
        assertEquals(listOf(BIG - 1, -BIG - 2, 3 - BIG, -5L, -2L, 7 - BIG), binary("Sub").longValues())
        assertEquals(listOf(BIG, -BIG * 2, 3 * BIG, -4L, 0L, 7 * BIG), binary("Mul").longValues())
        // Division cuts toward zero: -(2^53 + 1) / 2 is -2^52.
        assertEquals(listOf(BIG, -(1L shl 52), 0L, -4L, 0L, 0L), binary("Div").longValues())
        assertEquals(listOf(BIG + 1, -BIG + 2, 3 + BIG, -3L, 2L, 7 + BIG), binary("Sum").longValues())
    }

    @Test
    fun the_larger_and_the_smaller_are_chosen_by_comparing_integers() {
        assertEquals(listOf(BIG, 2L, BIG, 1L, 2L, BIG), binary("Max").longValues())
        assertEquals(listOf(1L, -BIG, 3L, -4L, 0L, 7L), binary("Min").longValues())
        // The difference of the two ends of the range does not fit in 64 bits.
        val ends = run(
            node("Max", listOf("x", "c")),
            listOf(valueInfo("x", 2)),
            listOf(longInit("c", listOf(2), Long.MAX_VALUE, Long.MIN_VALUE)),
            mapOf("x" to longs(2, values = longArrayOf(Long.MIN_VALUE, Long.MAX_VALUE))),
        )
        assertEquals(listOf(Long.MAX_VALUE, Long.MAX_VALUE), ends.longValues())
    }

    @Test
    fun a_comparison_tells_apart_two_integers_that_are_one_float() {
        val near = run(
            node("Equal", listOf("x", "c")),
            listOf(valueInfo("x", 3)),
            listOf(longInit("c", listOf(3), BIG, BIG, BIG)),
            mapOf("x" to longs(3, values = longArrayOf(BIG - 1, BIG, BIG + 1))),
        )
        assertEquals(listOf(false, true, false), near.booleans())
        assertEquals(listOf(true, false, false, false, false, false), binary("Greater").booleans())
        assertEquals(listOf(false, true, true, true, true, true), binary("Less").booleans())
        assertEquals(listOf(true, false, false, false, false, false), binary("GreaterOrEqual").booleans())
        assertEquals(listOf(false, true, true, true, true, true), binary("LessOrEqual").booleans())
    }

    @Test
    fun the_operators_of_one_tensor_keep_the_integers() {
        fun unary(opType: String) = run(node(opType, listOf("x")), xInfo, feeds = mapOf("x" to x)).longValues()
        assertEquals(listOf(BIG, BIG, 3L, 4L, 0L, 7L), unary("Abs"))
        assertEquals(listOf(-BIG, BIG, -3L, 4L, 0L, -7L), unary("Neg"))
        assertEquals(listOf(1L, -1L, 1L, -1L, 0L, 1L), unary("Sign"))
        assertEquals(listOf(BIG, 0L, 3L, 0L, 0L, 7L), unary("Relu"))
        assertEquals(listOf(BIG, -BIG, 3L, -4L, 0L, 7L), unary("Identity"))
    }

    @Test
    fun a_reduction_gives_integers() {
        val axis = listOf(longInit("axes", listOf(1), 1))
        fun reduce(opType: String) = run(node(opType, listOf("x", "axes")), xInfo, axis, mapOf("x" to x))
        assertEquals(listOf(3L, 3L), reduce("ReduceSum").longValues())
        assertEquals(listOf(BIG, 7L), reduce("ReduceMax").longValues())
        assertEquals(listOf(-BIG, -4L), reduce("ReduceMin").longValues())
        assertEquals(listOf(1L, 1L), reduce("ReduceMean").longValues())
        assertEquals(listOf(2, 1), reduce("ReduceMax").shape.dimensions.toList())
    }

    @Test
    fun clip_takes_integer_bounds() {
        val list = longs(3, values = longArrayOf(BIG, -4, 7))
        fun clip(low: Long, high: Long) = run(
            node("Clip", listOf("x", "low", "high")),
            listOf(valueInfo("x", 3)),
            listOf(longInit("low", emptyList(), low), longInit("high", emptyList(), high)),
            mapOf("x" to list),
        ).longValues()
        assertEquals(listOf(5L, -1L, 5L), clip(-1, 5))
        // A bound no float holds is compared as the integer it is: 2^53 + 1 stays, 2^53 + 2 would not.
        assertEquals(listOf(BIG, 0L, 7L), clip(0, BIG))
        assertEquals(listOf(BIG - 1, 0L, 7L), clip(0, BIG - 1))
    }

    @Test
    fun reduce_prod_multiplies_along_the_axes() {
        val f = ctx.fromFloatArray<FP32, Float>(Shape(2, 3), FP32::class, floatArrayOf(2f, 3f, 4f, 0.5f, -2f, 5f))
        val info = listOf(valueInfo("f", 2, 3, type = TensorProto.DataType.FLOAT))
        // The axes as an attribute, the form up to opset 17; keepdims is 1 unless the node says otherwise.
        val kept = run(node("ReduceProd", listOf("f"), axes(1)), info, feeds = mapOf("f" to f))
        assertEquals(listOf(24f, -5f), kept.data.copyToFloatArray().toList())
        assertEquals(listOf(2, 1), kept.shape.dimensions.toList())
        // The axes as a constant input, the form from opset 18.
        val dropped = run(
            node("ReduceProd", listOf("f", "axes"), attr("keepdims", 0)), info, listOf(longInit("axes", listOf(1), 0)),
            mapOf("f" to f),
        )
        assertEquals(listOf(1f, -6f, 20f), dropped.data.copyToFloatArray().toList())
        assertEquals(listOf(3), dropped.shape.dimensions.toList())
        // No axes: every element.
        val all = run(node("ReduceProd", listOf("f"), attr("keepdims", 0)), info, feeds = mapOf("f" to f))
        assertEquals(listOf(-120f), all.data.copyToFloatArray().toList())
        // Integers stay integers: 2^31 * 2^31 is beyond every float's exact range of neighbours.
        val big = 1L shl 31
        val longs = run(
            node("ReduceProd", listOf("x"), axes(0), attr("keepdims", 0)),
            listOf(valueInfo("x", 3)),
            feeds = mapOf("x" to longs(3, values = longArrayOf(big, big + 1, 1))),
        )
        assertEquals(listOf(big * (big + 1)), longs.longValues())
    }

    @Test
    fun cum_sum_runs_along_a_constant_axis() {
        val f = ctx.fromFloatArray<FP32, Float>(Shape(2, 3), FP32::class, floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f))
        val info = listOf(valueInfo("f", 2, 3, type = TensorProto.DataType.FLOAT))
        fun cumSum(axis: Long, vararg attributes: AttributeProto) = run(
            node("CumSum", listOf("f", "axis"), *attributes), info, listOf(longInit("axis", emptyList(), axis)), mapOf("f" to f),
        )
        assertEquals(listOf(1f, 3f, 6f, 4f, 9f, 15f), cumSum(1).data.copyToFloatArray().toList())
        assertEquals(listOf(1f, 3f, 6f, 4f, 9f, 15f), cumSum(-1).data.copyToFloatArray().toList())
        assertEquals(listOf(1f, 2f, 3f, 5f, 7f, 9f), cumSum(0).data.copyToFloatArray().toList())
        assertEquals(listOf(2, 3), cumSum(0).shape.dimensions.toList())
        // The axis in a tensor of one element, and as Int32, are the other forms an exporter writes.
        val int32Axis = run(
            node("CumSum", listOf("f", "axis")), info, listOf(intInit("axis", listOf(1), 1)), mapOf("f" to f),
        )
        assertEquals(listOf(1f, 3f, 6f, 4f, 9f, 15f), int32Axis.data.copyToFloatArray().toList())
        // Integers stay integers.
        val longs = run(
            node("CumSum", listOf("x", "axis")), listOf(valueInfo("x", 3)), listOf(longInit("axis", emptyList(), 0)),
            mapOf("x" to longs(3, values = longArrayOf(BIG, 1, 1))),
        )
        assertEquals(listOf(BIG, BIG + 1, BIG + 2), longs.longValues())
        for (flag in listOf("reverse", "exclusive")) {
            val refused = assertFailsWith<Throwable> { cumSum(1, attr(flag, 1)) }
            assertTrue("CumSum" in refused.message.orEmpty() && flag in refused.message.orEmpty(), refused.message)
        }
    }

    @Test
    fun mod_is_the_remainder_in_either_form() {
        val info = listOf(valueInfo("a", 4), valueInfo("b", 4))
        val feeds = mapOf(
            "a" to longs(4, values = longArrayOf(7, -7, 7, -7)),
            "b" to longs(4, values = longArrayOf(3, 3, -3, -3)),
        )
        // fmod=0, the default: the sign of the divisor.
        assertEquals(listOf(1L, 2L, -2L, -1L), run(node("Mod", listOf("a", "b")), info, feeds = feeds).longValues())
        // fmod=1: the sign of the dividend.
        assertEquals(listOf(1L, -1L, 1L, -1L), run(node("Mod", listOf("a", "b"), attr("fmod", 1)), info, feeds = feeds).longValues())
        // Integers beyond 2^53 are not rounded on the way.
        val wide = run(
            node("Mod", listOf("a", "b")), listOf(valueInfo("a", 1), valueInfo("b", 1)),
            feeds = mapOf("a" to longs(1, values = longArrayOf(BIG + 1)), "b" to longs(1, values = longArrayOf(BIG))),
        )
        assertEquals(listOf(1L), wide.longValues())
        // Floats, with fmod=1 as ONNX asks for them.
        val floatInfo = listOf(
            valueInfo("a", 3, type = TensorProto.DataType.FLOAT), valueInfo("b", 3, type = TensorProto.DataType.FLOAT),
        )
        val floats = run(
            node("Mod", listOf("a", "b"), attr("fmod", 1)), floatInfo,
            feeds = mapOf(
                "a" to ctx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(5.5f, -5.5f, 5.5f)),
                "b" to ctx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(2f, 2f, -2f)),
            ),
        )
        assertEquals(listOf(1.5f, -1.5f, 1.5f), floats.data.copyToFloatArray().toList())
    }

    @Test
    fun arg_min_gives_int64_indices() {
        val f = ctx.fromFloatArray<FP32, Float>(Shape(2, 3), FP32::class, floatArrayOf(4f, 1f, 1f, 2f, 9f, 0f))
        val info = listOf(valueInfo("f", 2, 3, type = TensorProto.DataType.FLOAT))
        // keepdims is 1 unless the node says otherwise; equal values give the lowest index.
        val kept = run(node("ArgMin", listOf("f"), attr("axis", 1)), info, feeds = mapOf("f" to f))
        assertEquals(listOf(1L, 2L), kept.longValues())
        assertEquals(listOf(2, 1), kept.shape.dimensions.toList())
        val dropped = run(node("ArgMin", listOf("f"), attr("axis", -2), attr("keepdims", 0)), info, feeds = mapOf("f" to f))
        assertEquals(listOf(1L, 0L, 1L), dropped.longValues())
        assertEquals(listOf(3), dropped.shape.dimensions.toList())
        // Two integers that are one float: the smaller is the first.
        val close = run(
            node("ArgMin", listOf("x"), attr("axis", 0), attr("keepdims", 0)),
            listOf(valueInfo("x", 3)),
            feeds = mapOf("x" to longs(3, values = longArrayOf(BIG, BIG - 1, BIG))),
        )
        assertEquals(listOf(1L), close.longValues())
        val refused = assertFailsWith<Throwable> {
            run(node("ArgMin", listOf("f"), attr("axis", 1), attr("select_last_index", 1)), info, feeds = mapOf("f" to f))
        }
        assertTrue("ArgMin" in refused.message.orEmpty() && "select_last_index" in refused.message.orEmpty(), refused.message)
    }

    @Test
    fun arg_max_gives_int64_indices() {
        val ofLongs = run(node("ArgMax", listOf("x"), attr("axis", 1)), xInfo, feeds = mapOf("x" to x))
        assertEquals(listOf(0L, 2L), ofLongs.longValues())
        assertEquals(listOf(2, 1), ofLongs.shape.dimensions.toList())
        // 2^53 and 2^53 + 1 are one float; the larger integer is the second.
        val close = run(
            node("ArgMax", listOf("x"), attr("axis", 0), attr("keepdims", 0)),
            listOf(valueInfo("x", 3)),
            feeds = mapOf("x" to longs(3, values = longArrayOf(BIG - 1, BIG, 0))),
        )
        assertEquals(listOf(1L), close.longValues())
        val ofFloats = run(
            node("ArgMax", listOf("f"), attr("axis", 1)),
            listOf(valueInfo("f", 2, 2, type = TensorProto.DataType.FLOAT)),
            feeds = mapOf("f" to ctx.fromFloatArray<FP32, Float>(Shape(2, 2), FP32::class, floatArrayOf(1f, 5f, 4f, 2f))),
        )
        assertEquals(listOf(1L, 0L), ofFloats.longValues())
        val ofInts = run(
            node("ArgMax", listOf("x"), attr("axis", 0), attr("keepdims", 0)),
            listOf(valueInfo("x", 3, type = int32)),
            feeds = mapOf("x" to ints(3, values = intArrayOf(SMALL - 1, SMALL, 0))),
        )
        assertEquals(listOf(1L), ofInts.longValues())
    }

    @Test
    fun cast_converts_between_the_integer_types_and_floats() {
        fun cast(to: TensorProto.DataType, from: ValueInfoProto, feed: Tensor<*, *>) =
            run(node("Cast", listOf(from.name), attr("to", to.value.toLong())), listOf(from), feeds = mapOf(from.name to feed))
        val floats = ctx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(1.9f, -1.9f, 7f))
        // A fraction is dropped toward zero.
        assertEquals(listOf(1L, -1L, 7L), cast(int64, valueInfo("f", 3, type = TensorProto.DataType.FLOAT), floats).longValues())
        val small = ints(2, values = intArrayOf(SMALL, -5))
        assertEquals(listOf(SMALL.toLong(), -5L), cast(int64, valueInfo("x", 2, type = int32), small).longValues())
        assertEquals(listOf(3L, -4L), cast(int32, valueInfo("x", 2), longs(2, values = longArrayOf(3, -4))).intValues())
        val asFloat = cast(TensorProto.DataType.FLOAT, valueInfo("x", 2), longs(2, values = longArrayOf(3, -4)))
        assertEquals<Any>(FP32::class, asFloat.dtype)
        assertContentEquals(floatArrayOf(3f, -4f), asFloat.data.copyToFloatArray())
    }

    @Test
    fun the_shape_operators_move_integers_unchanged() {
        fun shaped(node: NodeProto, vararg initializers: TensorProto) = run(node, xInfo, initializers.toList(), mapOf("x" to x))
        val transposed = shaped(node("Transpose", listOf("x"), AttributeProto(name = "perm", ints = listOf(1, 0), type = AttributeProto.AttributeType.INTS)))
        assertEquals(listOf(BIG, -4L, -BIG, 0L, 3L, 7L), transposed.longValues())
        assertEquals(listOf(BIG, -BIG, 3L, -4L, 0L, 7L), shaped(node("Reshape", listOf("x", "s")), longInit("s", listOf(2), 3, 2)).longValues())
        val joined = shaped(node("Concat", listOf("x", "row"), attr("axis", 0)), longInit("row", listOf(1, 3), 1, 2, BIG))
        assertEquals(listOf(BIG, -BIG, 3L, -4L, 0L, 7L, 1L, 2L, BIG), joined.longValues())
        val sliced = shaped(
            node("Slice", listOf("x", "starts", "ends", "axes")),
            longInit("starts", listOf(1), 1), longInit("ends", listOf(1), 3), longInit("axes", listOf(1), 1),
        )
        assertEquals(listOf(-BIG, 3L, 0L, 7L), sliced.longValues())
        val expanded = run(
            node("Expand", listOf("x", "s")), listOf(valueInfo("x", 3)), listOf(longInit("s", listOf(2), 2, 3)),
            mapOf("x" to longs(3, values = longArrayOf(BIG, -4, 7))),
        )
        assertEquals(listOf(BIG, -4L, 7L, BIG, -4L, 7L), expanded.longValues())
    }

    @Test
    fun where_chooses_between_integer_branches() {
        val chosen = run(
            node("Where", listOf("mask", "x", "c")),
            listOf(valueInfo("mask", 3, type = TensorProto.DataType.BOOL), valueInfo("x", 3)),
            c,
            mapOf("mask" to ctx.fromBooleanArray(Shape(3), booleanArrayOf(true, false, false)), "x" to longs(3, values = longArrayOf(-BIG, 5, 6))),
        )
        assertEquals(listOf(-BIG, 2L, BIG), chosen.longValues())
    }

    @Test
    fun gather_takes_integer_indices_and_integer_data() {
        val indices = longs(2, values = longArrayOf(2, 0))
        val fromList = run(
            node("Gather", listOf("x", "i")), listOf(valueInfo("x", 3), valueInfo("i", 2)),
            feeds = mapOf("x" to longs(3, values = longArrayOf(BIG, -4, 7)), "i" to indices),
        )
        assertEquals(listOf(7L, BIG), fromList.longValues())
        assertEquals(listOf(2), fromList.shape.dimensions.toList())

        val table = TensorProto(
            name = "table", dims = listOf(3, 2), dataType = TensorProto.DataType.FLOAT.value,
            floatData = listOf(1f, 2f, 3f, 4f, 5f, 6f),
        )
        for (feed in listOf(indices, ints(2, values = intArrayOf(2, 0)))) {
            val type = if (feed.dtype == Int64::class) int64 else int32
            val rows = run(node("Gather", listOf("table", "i")), listOf(valueInfo("i", 2, type = type)), listOf(table), mapOf("i" to feed))
            assertEquals<Any>(FP32::class, rows.dtype)
            assertContentEquals(floatArrayOf(5f, 6f, 1f, 2f), rows.data.copyToFloatArray())
        }
    }

    @Test
    fun int32_values_are_exact_too() {
        val small = ints(2, 3, values = intArrayOf(SMALL, -5, 3, -4, 0, 7))
        val info = listOf(valueInfo("x", 2, 3, type = int32))
        val constant = listOf(intInit("c", listOf(3), SMALL - 1, 2, 3))
        fun binary(opType: String) = run(node(opType, listOf("x", "c")), info, constant, mapOf("x" to small))
        assertEquals(listOf(2L * SMALL - 1, -3L, 6L, SMALL - 5L, 2L, 10L), binary("Add").intValues())
        assertEquals(listOf(SMALL.toLong(), 2L, 3L, SMALL - 1L, 2L, 7L), binary("Max").intValues())
        // 2^24 + 1 and 2^24 are one float.
        assertEquals(listOf(false, false, true, false, false, false), binary("Equal").booleans())
        assertEquals(listOf(true, false, false, false, false, true), binary("Greater").booleans())
    }

    @Test
    fun an_integer_constant_does_not_mix_with_a_float_tensor() {
        // The input is declared INT64; a float tensor given for it is refused with both types named.
        val floats = ctx.fromFloatArray<FP32, Float>(Shape(2, 3), FP32::class, FloatArray(6))
        val failure = assertFailsWith<IllegalStateException> {
            run(node("Add", listOf("x", "c")), xInfo, c, mapOf("x" to floats))
        }
        val message = failure.message.orEmpty()
        assertTrue("FP32" in message && "Int64" in message, message)
    }

    private companion object {
        /** 2^53 + 1: the first integer a float64 does not hold. */
        const val BIG = 9_007_199_254_740_993L

        /** 2^24 + 1: the first integer a float32 does not hold. */
        const val SMALL = 16_777_217
    }
}
