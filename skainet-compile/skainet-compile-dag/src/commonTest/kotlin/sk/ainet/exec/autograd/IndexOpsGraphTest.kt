package sk.ainet.exec.autograd

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultExecutionTape
import sk.ainet.lang.graph.RecordingExecutionContext
import sk.ainet.lang.dag.add
import sk.ainet.lang.dag.gatherElements
import sk.ainet.lang.dag.gatherNd
import sk.ainet.lang.dag.nonMaxSuppression
import sk.ainet.lang.dag.reshape
import sk.ainet.lang.dag.roiAlign
import sk.ainet.lang.dag.scatterNd
import sk.ainet.lang.dag.topK
import sk.ainet.lang.graph.dsl.toComputeGraph
import sk.ainet.lang.graph.exec.ComputeGraphExecutor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int64
import sk.ainet.lang.graph.recording
import sk.ainet.context.CpuExecutionContext

/**
 * `topK`, `gatherElements` and `gatherNd` in a recorded graph: `topK` is one node with two
 * outputs of different element types, and the graph executor replays all three to the eager
 * values.
 */
class IndexOpsGraphTest {

    private val dataFactory = DenseTensorDataFactory()

    @Test
    fun recorded_index_operations_replay_to_the_eager_values() {
        val ctx = CpuExecutionContext(tensorDataFactory = dataFactory).recording()
        val x = ctx.fromFloatArray<FP32, Float>(Shape(2, 4), FP32::class, floatArrayOf(1f, 9f, 3f, 7f, -2f, -8f, 0f, -1f))
        val rows = ctx.fromLongArray(Shape(2, 2), longArrayOf(1L, 3L, 0L, 0L))

        ctx.startRecording()
        val ops = ctx.ops
        val top = ops.topK(x, 2, -1, true)
        // The positions of a topK read the values back, element by element.
        @Suppress("UNCHECKED_CAST")
        val again = ops.gatherElements(x, top.indices as Tensor<DType, *>, 1)
        @Suppress("UNCHECKED_CAST")
        val picked = ops.gatherNd(x, rows as Tensor<DType, *>, 0)
        val eager = ops.add(ops.add(top.values, again), ops.reshape(picked, Shape(2, 1)))
        val tape = ctx.stopRecording() as DefaultExecutionTape

        assertContentEquals(floatArrayOf(9f, 7f, 0f, -1f), top.values.data.copyToFloatArray())
        assertContentEquals(longArrayOf(1, 3, 2, 3), top.indices.toLongArray())
        assertContentEquals(floatArrayOf(9f, 7f, 0f, -1f), again.data.copyToFloatArray())
        assertContentEquals(floatArrayOf(-1f, 1f), picked.data.copyToFloatArray())

        val graph = tape.toComputeGraph(synthesizeExternalInputs = true, embedConstants = false)
        val topNode = graph.nodes.single { it.operation.name == "topK" }
        assertEquals(listOf("FP32", "Int64"), topNode.outputs.map { it.dtype })
        assertEquals(listOf(listOf(2, 2), listOf(2, 2)), topNode.outputs.map { it.shape })
        val elements = graph.nodes.single { it.operation.name == "gatherElements" }
        assertEquals(listOf("FP32", "Int64"), elements.inputs.map { it.dtype })
        val last = graph.nodes.last { it.operation.name == "add" }

        val session = ctx.session
        @Suppress("UNCHECKED_CAST")
        val inputs = mapOf(session.refOf(x).id to x, session.refOf(rows).id to rows) as Map<String, Tensor<DType, Any>>
        val outputs = ComputeGraphExecutor(graph, DefaultCpuOps(dataFactory)).execute<DType, Any>(inputs)
        assertContentEquals(eager.data.copyToFloatArray(), outputs.getValue(last.id).data.copyToFloatArray())
        assertContentEquals(floatArrayOf(17f, 13f, 1f, -1f), eager.data.copyToFloatArray())
    }

    @Test
    fun recorded_scatter_and_suppression_replay_to_the_eager_values() {
        val ctx = CpuExecutionContext(tensorDataFactory = dataFactory).recording()
        // Three boxes: the first two overlap, the third is alone.
        val boxes = ctx.fromFloatArray<FP32, Float>(
            Shape(1, 3, 4), FP32::class, floatArrayOf(0f, 0f, 2f, 2f, 0f, 0.5f, 2f, 2.5f, 5f, 5f, 6f, 6f),
        )
        val scores = ctx.fromFloatArray<FP32, Float>(Shape(1, 1, 3), FP32::class, floatArrayOf(0.5f, 0.9f, 0.7f))
        val table = ctx.fromFloatArray<FP32, Float>(Shape(2, 2), FP32::class, floatArrayOf(1f, 2f, 3f, 4f))
        val rows = ctx.fromLongArray(Shape(2, 2), longArrayOf(0L, 1L, 0L, 1L))
        val updates = ctx.fromFloatArray<FP32, Float>(Shape(2), FP32::class, floatArrayOf(10f, 20f))

        ctx.startRecording()
        val ops = ctx.ops
        val kept = ops.nonMaxSuppression(boxes, scores, 3, 0.5f, 0f, false)
        @Suppress("UNCHECKED_CAST")
        val written = ops.scatterNd(table, rows as Tensor<DType, *>, updates, sk.ainet.lang.tensor.ops.ScatterReduction.ADD)
        val eager = ops.relu(written)
        val tape = ctx.stopRecording() as DefaultExecutionTape

        assertContentEquals(longArrayOf(0, 0, 1, 0, 0, 2), kept.toLongArray())
        assertContentEquals(floatArrayOf(1f, 32f, 3f, 4f), eager.data.copyToFloatArray())

        val graph = tape.toComputeGraph(synthesizeExternalInputs = true, embedConstants = false)
        val suppression = graph.nodes.single { it.operation.name == "nonMaxSuppression" }
        assertEquals("Int64", suppression.outputs.single().dtype)
        assertEquals(0.5f, suppression.operation.parameters["iouThreshold"])
        val scatter = graph.nodes.single { it.operation.name == "scatterNd" }
        assertEquals("ADD", scatter.operation.parameters["reduction"])
        assertEquals(listOf("FP32", "Int64", "FP32"), scatter.inputs.map { it.dtype })
        val last = graph.nodes.last { it.operation.name == "relu" }

        val session = ctx.session
        @Suppress("UNCHECKED_CAST")
        val inputs = mapOf(
            session.refOf(boxes).id to boxes, session.refOf(scores).id to scores, session.refOf(table).id to table,
            session.refOf(rows).id to rows, session.refOf(updates).id to updates,
        ) as Map<String, Tensor<DType, Any>>
        val executor = ComputeGraphExecutor(graph, DefaultCpuOps(dataFactory))
        val outputs = executor.execute<DType, Any>(inputs)
        assertContentEquals(eager.data.copyToFloatArray(), outputs.getValue(last.id).data.copyToFloatArray())
        @Suppress("UNCHECKED_CAST")
        val replayed = outputs.getValue(suppression.id) as Tensor<Int64, Long>
        assertContentEquals(longArrayOf(0, 0, 1, 0, 0, 2), replayed.toLongArray())
    }

    @Test
    fun a_scatter_built_with_the_graph_dsl_keeps_its_reduction() {
        val program = sk.ainet.lang.dag.dag {
            val x = input<FP32>("x", sk.ainet.lang.tensor.ops.TensorSpec("x", listOf(4), "FP32"))
            val rows = input<Int64>("rows", sk.ainet.lang.tensor.ops.TensorSpec("rows", listOf(2, 1), "Int64"))
            val updates = input<FP32>("updates", sk.ainet.lang.tensor.ops.TensorSpec("updates", listOf(2), "FP32"))
            output(scatterNd(x, rows, updates, sk.ainet.lang.tensor.ops.ScatterReduction.ADD, id = "written"))
        }
        val graph = program.toComputeGraph()
        val ctx = CpuExecutionContext(tensorDataFactory = dataFactory).recording()
        @Suppress("UNCHECKED_CAST")
        val inputs = mapOf(
            "x" to ctx.fromFloatArray<FP32, Float>(Shape(4), FP32::class, floatArrayOf(1f, 2f, 3f, 4f)),
            "rows" to ctx.fromLongArray(Shape(2, 1), longArrayOf(1L, 1L)),
            "updates" to ctx.fromFloatArray<FP32, Float>(Shape(2), FP32::class, floatArrayOf(10f, 20f)),
        ) as Map<String, Tensor<DType, Any>>
        val outputs = ComputeGraphExecutor(graph, DefaultCpuOps(dataFactory)).execute<DType, Any>(inputs)
        assertContentEquals(floatArrayOf(1f, 32f, 3f, 4f), outputs.getValue("written").data.copyToFloatArray())
    }

    @Test
    fun a_detector_tail_built_with_the_graph_dsl_runs_in_the_executor() {
        // Suppress, take the box column of the rows, and read the scores of the kept boxes;
        // next to it, the two best scores and their positions.
        val program = sk.ainet.lang.dag.dag {
            val boxes = input<FP32>("boxes", sk.ainet.lang.tensor.ops.TensorSpec("boxes", listOf(1, 3, 4), "FP32"))
            val scores = input<FP32>("scores", sk.ainet.lang.tensor.ops.TensorSpec("scores", listOf(1, 1, 3), "FP32"))
            val rows = nonMaxSuppression(boxes, scores, maxOutputBoxesPerClass = 3, iouThreshold = 0.5f, id = "kept")
            val picked = gatherNd(scores, rows, batchDims = 0, id = "picked")
            val list = reshape(scores, Shape(3))
            val top = topK(list, k = 2, largest = false, id = "top")
            // The positions read the values back.
            output(picked, add(top.values, gatherElements(list, top.indices, 0), id = "twice"))
        }
        val kept = program.nodes.single { it.id == "kept" }.outputs.single().spec
        assertEquals(null, kept.shape)
        assertEquals("Int64", kept.dtype)
        val top = program.nodes.single { it.id == "top" }.outputs.map { it.spec }
        assertEquals(listOf("FP32", "Int64"), top.map { it.dtype })
        assertEquals(listOf(listOf(2), listOf(2)), top.map { it.shape })
        // A value behind the suppression has no shape either.
        assertEquals(null, program.nodes.single { it.id == "picked" }.outputs.single().spec.shape)

        val graph = program.toComputeGraph()
        val ctx = CpuExecutionContext(tensorDataFactory = dataFactory).recording()
        @Suppress("UNCHECKED_CAST")
        val inputs = mapOf(
            // The first two boxes overlap, the third is alone.
            "boxes" to ctx.fromFloatArray<FP32, Float>(
                Shape(1, 3, 4), FP32::class, floatArrayOf(0f, 0f, 2f, 2f, 0f, 0.5f, 2f, 2.5f, 5f, 5f, 6f, 6f),
            ),
            "scores" to ctx.fromFloatArray<FP32, Float>(Shape(1, 1, 3), FP32::class, floatArrayOf(0.5f, 0.9f, 0.7f)),
        ) as Map<String, Tensor<DType, Any>>
        val executor = ComputeGraphExecutor(graph, DefaultCpuOps(dataFactory))
        val outputs = executor.execute<DType, Any>(inputs)
        // Boxes 1 and 2 are kept; the executor returns the nodes nothing reads.
        assertContentEquals(floatArrayOf(0.9f, 0.7f), outputs.getValue("picked").data.copyToFloatArray())
        // The two smallest scores, each added to itself.
        assertContentEquals(floatArrayOf(1f, 1.4f), outputs.getValue("twice").data.copyToFloatArray())
    }

    @Test
    fun a_recorded_and_a_dsl_built_roi_align_run_to_the_eager_values() {
        // A 4 by 4 map whose value is 10 * row + column; one region over pixels 0..2.
        val ramp = FloatArray(16) { (it / 4) * 10f + it % 4 }
        val ctx = CpuExecutionContext(tensorDataFactory = dataFactory).recording()
        val map = ctx.fromFloatArray<FP32, Float>(Shape(1, 1, 4, 4), FP32::class, ramp)
        val rois = ctx.fromFloatArray<FP32, Float>(Shape(1, 4), FP32::class, floatArrayOf(0f, 0f, 2f, 2f))
        val batch = ctx.fromLongArray(Shape(1), longArrayOf(0L))
        val max = sk.ainet.lang.tensor.ops.RoiAlignMode.MAX

        ctx.startRecording()
        @Suppress("UNCHECKED_CAST")
        val eager = ctx.ops.roiAlign(map, rois, batch as Tensor<DType, *>, 1, 1, 2, 1f, false, max)
        val tape = ctx.stopRecording() as DefaultExecutionTape
        assertContentEquals(floatArrayOf(5.5f), eager.data.copyToFloatArray())

        val recorded = tape.toComputeGraph(synthesizeExternalInputs = true, embedConstants = false)
        val node = recorded.nodes.single { it.operation.name == "roiAlign" }
        assertEquals("MAX", node.operation.parameters["mode"])
        assertEquals(listOf(1, 1, 1, 1), node.outputs.single().shape)
        val session = ctx.session
        @Suppress("UNCHECKED_CAST")
        val byRef = mapOf(session.refOf(map).id to map, session.refOf(rois).id to rois, session.refOf(batch).id to batch)
            as Map<String, Tensor<DType, Any>>
        val replayed = ComputeGraphExecutor(recorded, DefaultCpuOps(dataFactory)).execute<DType, Any>(byRef)
        assertContentEquals(floatArrayOf(5.5f), replayed.getValue(node.id).data.copyToFloatArray())

        val program = sk.ainet.lang.dag.dag {
            val m = input<FP32>("map", sk.ainet.lang.tensor.ops.TensorSpec("map", listOf(1, 1, 4, 4), "FP32"))
            val r = input<FP32>("rois", sk.ainet.lang.tensor.ops.TensorSpec("rois", listOf(1, 4), "FP32"))
            val b = input<Int64>("batch", sk.ainet.lang.tensor.ops.TensorSpec("batch", listOf(1), "Int64"))
            output(roiAlign(m, r, b, 2, 2, 1, 1f, false, sk.ainet.lang.tensor.ops.RoiAlignMode.AVERAGE, id = "grid"))
        }
        assertEquals(listOf(1, 1, 2, 2), program.nodes.single { it.id == "grid" }.outputs.single().spec.shape)
        @Suppress("UNCHECKED_CAST")
        val byName = mapOf("map" to map, "rois" to rois, "batch" to batch) as Map<String, Tensor<DType, Any>>
        val built = ComputeGraphExecutor(program.toComputeGraph(), DefaultCpuOps(dataFactory)).execute<DType, Any>(byName)
        assertContentEquals(floatArrayOf(5.5f, 6.5f, 15.5f, 16.5f), built.getValue("grid").data.copyToFloatArray())
    }
}
