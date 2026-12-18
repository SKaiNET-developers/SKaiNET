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
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * ONNX `If` with an import-time-constant condition (#1279): the taken branch inlines, its
 * initializers hoist, and the Silero shape — `If(Equal(sr_input, 16000))` — resolves by
 * pinning the deciding input.
 */
class OnnxIfImportTest {

    private val ctx = DirectCpuExecutionContext(phase = Phase.EVAL)
    private val ops = DefaultCpuOps(DenseTensorDataFactory())

    private fun tensor(shape: Shape, data: FloatArray): Tensor<FP32, Float> =
        ctx.fromFloatArray(shape, FP32::class, data)

    private fun valueInfo(name: String, vararg dims: Long, elemType: Int = TensorProto.DataType.FLOAT.value) =
        ValueInfoProto(
            name = name,
            type = TypeProto(
                value = TypeProto.Value.TensorType(
                    TypeProto.Tensor(
                        elemType = elemType,
                        shape = TensorShapeProto(
                            dim = dims.map { TensorShapeProto.Dimension(value = TensorShapeProto.Dimension.Value.DimValue(it)) }
                        )
                    )
                )
            )
        )

    /** then: y = x + 1 (initializer `one` in the branch); else: y = x * 3 (initializer `three`). */
    private fun sileroShapedModel(): ModelProto {
        fun branch(prefix: String, opType: String, constName: String, constValue: Float) = GraphProto(
            node = listOf(
                NodeProto(
                    name = "$prefix/op",
                    opType = opType,
                    input = listOf("x", constName),
                    output = listOf("$prefix/out"),
                ),
            ),
            initializer = listOf(
                TensorProto(
                    name = constName,
                    dims = listOf(1L),
                    dataType = TensorProto.DataType.FLOAT.value,
                    floatData = listOf(constValue),
                ),
            ),
            output = listOf(valueInfo("$prefix/out", 1, 2)),
        )
        return ModelProto(
            graph = GraphProto(
                node = listOf(
                    NodeProto(
                        name = "c16k",
                        opType = "Constant",
                        output = listOf("sr16k"),
                        attribute = listOf(
                            AttributeProto(
                                name = "value",
                                t = TensorProto(dataType = TensorProto.DataType.INT64.value, int64Data = listOf(16000L)),
                                type = AttributeProto.AttributeType.TENSOR,
                            )
                        ),
                    ),
                    NodeProto(name = "eq", opType = "Equal", input = listOf("sr", "sr16k"), output = listOf("is16k")),
                    NodeProto(
                        name = "if0",
                        opType = "If",
                        input = listOf("is16k"),
                        output = listOf("y"),
                        attribute = listOf(
                            AttributeProto(
                                name = "then_branch",
                                g = branch("16k", "Add", "one", 1f),
                                type = AttributeProto.AttributeType.GRAPH,
                            ),
                            AttributeProto(
                                name = "else_branch",
                                g = branch("8k", "Mul", "three", 3f),
                                type = AttributeProto.AttributeType.GRAPH,
                            ),
                        ),
                    ),
                ),
                input = listOf(
                    valueInfo("x", 1, 2),
                    valueInfo("sr", elemType = TensorProto.DataType.INT64.value),
                ),
                output = listOf(valueInfo("y", 1, 2)),
            )
        )
    }

    @Test
    fun if_pinnedTo16k_inlinesTheThenBranch() {
        val graph = OnnxToComputeGraphImporter().import(
            sileroShapedModel().toGraphView(),
            OnnxImportOptions(pinnedInputs = mapOf("sr" to 16000L)),
        )

        assertTrue(graph.nodes.none { it.operation.name == "If" }, "If must inline")
        assertTrue(graph.nodes.any { it.id == "16k/op" }, "then branch must be spliced in")
        assertTrue(graph.nodes.none { it.id == "8k/op" }, "else branch must not appear")
        assertTrue(graph.nodes.any { it.id == "init_one" }, "branch initializer must hoist")

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf(
                "x" to tensor(Shape(1, 2), floatArrayOf(1f, 2f)),
                "one" to tensor(Shape(1), floatArrayOf(1f)),
            )
        ).getValue("16k/op")

        assertEquals(2f, result.data.get(0, 0) as Float)
        assertEquals(3f, result.data.get(0, 1) as Float)
    }

    @Test
    fun if_pinnedTo8k_inlinesTheElseBranch() {
        val graph = OnnxToComputeGraphImporter().import(
            sileroShapedModel().toGraphView(),
            OnnxImportOptions(pinnedInputs = mapOf("sr" to 8000L)),
        )

        assertTrue(graph.nodes.any { it.id == "8k/op" }, "else branch must be spliced in")
        assertTrue(graph.nodes.none { it.id == "16k/op" }, "then branch must not appear")

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf(
                "x" to tensor(Shape(1, 2), floatArrayOf(1f, 2f)),
                "three" to tensor(Shape(1), floatArrayOf(3f)),
            )
        ).getValue("8k/op")

        assertEquals(3f, result.data.get(0, 0) as Float)
        assertEquals(6f, result.data.get(0, 1) as Float)
    }

    @Test
    fun if_withoutPinnedInput_staysPlaceholderNamingTheCondition() {
        val graph = OnnxToComputeGraphImporter().import(
            sileroShapedModel().toGraphView(),
            OnnxImportOptions(lenient = true),
        )

        val ifNode = graph.nodes.first { it.id == "if0" }
        assertEquals("If", ifNode.operation.name)
        val reason = ifNode.operation.parameters["reason"] as String
        assertTrue("pinnedInputs" in reason && "is16k" in reason, reason)
    }
}
