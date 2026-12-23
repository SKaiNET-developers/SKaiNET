package sk.ainet.docs.samples

import onnx.AttributeProto
import onnx.GraphProto
import onnx.ModelProto
import onnx.NodeProto
import onnx.OperatorSetIdProto
import onnx.TensorProto
import onnx.TensorShapeProto
import onnx.TypeProto
import onnx.ValueInfoProto
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.io.onnx.OnnxImportException
import sk.ainet.io.onnx.OnnxImportOptions
import sk.ainet.io.onnx.OnnxImportProblem
import sk.ainet.io.onnx.OnnxToComputeGraphImporter
import sk.ainet.io.onnx.OnnxWeightLoader
import sk.ainet.io.onnx.toGraphView
import sk.ainet.lang.graph.ComputeGraph
import sk.ainet.lang.graph.exec.ComputeGraphExecutor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int64

/**
 * The samples of `explanation/onnx-import.adoc`. The model is written in code, so the page
 * needs no file: the end of an image classifier, from the feature map to the class probabilities.
 */
object OnnxImportSample {

    private fun floats(name: String, values: FloatArray, vararg dims: Long) = TensorProto(
        name = name,
        dims = dims.toList(),
        dataType = TensorProto.DataType.FLOAT.value,
        floatData = values.toList(),
    )

    private fun image(name: String, vararg dims: Long) = ValueInfoProto(
        name = name,
        type = TypeProto(
            value = TypeProto.Value.TensorType(
                TypeProto.Tensor(
                    elemType = TensorProto.DataType.FLOAT.value,
                    shape = TensorShapeProto(
                        dim = dims.map { TensorShapeProto.Dimension(value = TensorShapeProto.Dimension.Value.DimValue(it)) }
                    ),
                )
            )
        ),
    )

    // tag::model[]
    /** Two feature maps of 2 x 2 in, the probabilities of three classes out. */
    fun classifierHead(opset: Long = 20, extraNodes: List<NodeProto> = emptyList()): ModelProto = ModelProto(
        opsetImport = listOf(OperatorSetIdProto(version = opset)), // <1>
        graph = GraphProto(
            input = listOf(image("features", 1, 2, 2, 2)),
            initializer = listOf( // <2>
                floats("fc.weight", floatArrayOf(1f, 0f, 0f, 1f, 1f, 1f), 3, 2),
                floats("fc.bias", floatArrayOf(0f, 0f, -1f), 3),
            ),
            node = listOf( // <3>
                NodeProto(name = "pool", opType = "GlobalAveragePool", input = listOf("features"), output = listOf("pooled")),
                NodeProto(name = "flatten", opType = "Flatten", input = listOf("pooled"), output = listOf("flat")),
                NodeProto(
                    name = "fc", opType = "Gemm", input = listOf("flat", "fc.weight", "fc.bias"), output = listOf("logits"),
                    // PyTorch stores a linear layer's weight as [out, in] and exports it with transB = 1.
                    attribute = listOf(AttributeProto(name = "transB", i = 1, type = AttributeProto.AttributeType.INT)),
                ),
                NodeProto(name = "probabilities", opType = "Softmax", input = listOf("logits"), output = listOf("probabilities")),
            ) + extraNodes,
        ),
    )
    // end::model[]

    // tag::import[]
    fun import(model: ModelProto): ComputeGraph =
        OnnxToComputeGraphImporter().import(model.toGraphView())
    // end::import[]

    // tag::run[]
    fun run(model: ModelProto, features: FloatArray): FloatArray {
        val ctx = DirectCpuExecutionContext(phase = Phase.EVAL)
        val graph = import(model)

        val weights: Map<String, Tensor<FP32, Float>> = // <1>
            OnnxWeightLoader.loadInitializers(model, ctx).tensors.associate { it.name to it.tensor }
        val input = ctx.fromFloatArray<FP32, Float>(Shape(1, 2, 2, 2), FP32::class, features)

        val results = ComputeGraphExecutor(graph, DefaultCpuOps(DenseTensorDataFactory()))
            .execute(weights + ("features" to input)) // <2>
        return results.getValue("probabilities").data.copyToFloatArray() // <3>
    }
    // end::run[]

    // tag::mask-model[]
    /** Keeps the positive scores and fills the rest with minus infinity. */
    fun maskScores(): ModelProto = ModelProto(
        opsetImport = listOf(OperatorSetIdProto(version = 20)),
        graph = GraphProto(
            input = listOf(image("scores", 4)),
            initializer = listOf(
                floats("zero", floatArrayOf(0f), 1),
                floats("minus_infinity", floatArrayOf(Float.NEGATIVE_INFINITY), 1),
            ),
            node = listOf(
                NodeProto(name = "keep", opType = "Greater", input = listOf("scores", "zero"), output = listOf("keep")), // <1>
                NodeProto(
                    name = "masked", opType = "Where", input = listOf("keep", "scores", "minus_infinity"), output = listOf("masked"),
                ),
            ),
        ),
    )
    // end::mask-model[]

    // tag::mask-run[]
    fun runMaskScores(scores: FloatArray): FloatArray {
        val ctx = DirectCpuExecutionContext(phase = Phase.EVAL)
        val graph = import(maskScores())

        val constants: Map<String, Tensor<*, *>> = OnnxWeightLoader.loadConstants(graph, ctx) // <1>
        val input = ctx.fromFloatArray<FP32, Float>(Shape(4), FP32::class, scores)

        val results = ComputeGraphExecutor(graph, DefaultCpuOps(DenseTensorDataFactory()))
            .executeMixed(constants + ("scores" to input)) // <2>
        return results.getValue("masked").data.copyToFloatArray()
    }
    // end::mask-run[]

    private fun longs(name: String, vararg values: Long) = TensorProto(
        name = name,
        dims = listOf(values.size.toLong()),
        dataType = TensorProto.DataType.INT64.value,
        int64Data = values.toList(),
    )

    private fun positions(name: String, count: Long) = ValueInfoProto(
        name = name,
        type = TypeProto(
            value = TypeProto.Value.TensorType(
                TypeProto.Tensor(
                    elemType = TensorProto.DataType.INT64.value,
                    shape = TensorShapeProto(
                        dim = listOf(TensorShapeProto.Dimension(value = TensorShapeProto.Dimension.Value.DimValue(count))),
                    ),
                ),
            ),
        ),
    )

    // tag::index-model[]
    /** The position of the cell (row, column) in a table of 5000 columns, in 64-bit integers. */
    fun flatIndex(): ModelProto = ModelProto(
        opsetImport = listOf(OperatorSetIdProto(version = 20)),
        graph = GraphProto(
            input = listOf(positions("rows", 3), positions("columns", 3)), // <1>
            initializer = listOf(longs("width", 5_000L)),                  // <2>
            node = listOf(
                NodeProto(name = "start", opType = "Mul", input = listOf("rows", "width"), output = listOf("start_of_row")),
                NodeProto(name = "index", opType = "Add", input = listOf("start_of_row", "columns"), output = listOf("index")),
            ),
        ),
    )
    // end::index-model[]

    // tag::index-run[]
    fun runFlatIndex(rows: LongArray, columns: LongArray): LongArray {
        val ctx = DirectCpuExecutionContext(phase = Phase.EVAL)
        val graph = import(flatIndex())

        val constants: Map<String, Tensor<*, *>> = OnnxWeightLoader.loadConstants(graph, ctx) // <1>
        val inputs = mapOf(
            "rows" to ctx.fromLongArray(Shape(3), rows),       // <2>
            "columns" to ctx.fromLongArray(Shape(3), columns),
        )

        val results = ComputeGraphExecutor(graph, DefaultCpuOps(DenseTensorDataFactory()))
            .executeMixed(constants + inputs)
        @Suppress("UNCHECKED_CAST")
        return (results.getValue("index") as Tensor<Int64, *>).toLongArray() // <3>
    }
    // end::index-run[]

    // tag::refused[]
    /** The same model with a node the importer has no operation for, written at opset 9. */
    fun modelThatCanNotRun(): ModelProto = classifierHead(
        opset = 9,
        extraNodes = listOf(
            NodeProto(name = "norm", opType = "LRN", input = listOf("probabilities"), output = listOf("normalized")),
        ),
    )

    fun whyNot(model: ModelProto): String = try {
        import(model)
        "imported"
    } catch (e: OnnxImportException) {
        e.message.orEmpty()
    }
    // end::refused[]

    // tag::lenient[]
    fun problemsOf(model: ModelProto): List<OnnxImportProblem> =
        OnnxToComputeGraphImporter().problems(model.toGraphView()) // <1>

    fun inspect(model: ModelProto): List<String> =
        OnnxToComputeGraphImporter()
            .import(model.toGraphView(), OnnxImportOptions(lenient = true)) // <2>
            .nodes.map { "${it.id}: ${it.operation.name}" }
    // end::lenient[]
}
