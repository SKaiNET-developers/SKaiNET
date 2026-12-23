package sk.ainet.tape

import kotlin.test.Test
import kotlin.test.assertEquals
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.VoidOpsTensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.ops.FakeQuantMode
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.tensor.ops.VoidTensorOps
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32

/**
 * `Execution.recordingOps` records every operation it is asked for (#1730). Before, about fifty
 * of them were passed on to the base without a trace on the tape.
 */
class RecordingDecoratorCoverageTest {
    private val dataFactory = DenseTensorDataFactory()

    private fun floats(vararg dims: Int): Tensor<FP32, Float> =
        VoidOpsTensor(dataFactory.full(Shape(*dims), FP32::class, 1.0f), FP32::class)

    private fun mask(vararg dims: Int): Tensor<Bool, Boolean> =
        VoidOpsTensor(dataFactory.zeros(Shape(*dims), Bool::class), Bool::class)

    @Suppress("UNCHECKED_CAST")
    private fun indices(count: Int): Tensor<DType, *> =
        VoidOpsTensor<Int32, Int>(dataFactory.zeros(Shape(count), Int32::class), Int32::class) as Tensor<DType, *>

    private fun recorded(block: (TensorOps) -> Unit): List<RecordedOperation> =
        Execution.withTape { block(Execution.recordingOps(VoidTensorOps())) }.operations

    @Test
    fun permute_is_recorded_with_its_axes_operand_result_and_shape() {
        val x = floats(2, 3, 4)
        var y: Tensor<FP32, Float>? = null
        val ops = recorded { y = it.permute(x, intArrayOf(2, 0, 1)) }
        assertEquals(listOf("permute"), ops.map { it.operation.name })
        val permute = ops.single()
        // Three axes turned: not a matrix transpose, so the axes are what tells it apart.
        assertEquals(listOf(2, 0, 1), permute.operation.parameters["axes"])
        assertEquals(listOf(2, 3, 4), permute.inputs.single().shape)
        assertEquals(listOf(4, 2, 3), permute.outputs.single().shape)
        assertEquals(x.hashCode(), permute.inputs.single().metadata["tid"])
        assertEquals(y.hashCode(), permute.outputs.single().metadata["tid"])
    }

    @Test
    fun an_operation_on_the_result_of_permute_is_wired_to_it() {
        val x = floats(2, 3)
        val ops = recorded { it.relu(it.permute(x, intArrayOf(1, 0))) }
        assertEquals(listOf("permute", "relu"), ops.map { it.operation.name })
        assertEquals(ops[0].outputs.single().metadata["tid"], ops[1].inputs.single().metadata["tid"])
    }

    @Test
    fun every_operation_that_was_passed_on_unrecorded_is_on_the_tape() {
        val x = floats(2, 4)
        val image = floats(1, 2, 4, 4)
        val m = mask(2, 4)
        val calls: List<Pair<String, (TensorOps) -> Unit>> = listOf(
            "split" to { it.split(x, 2, 1) },
            "leakyRelu" to { it.leakyRelu(x, 0.1f) },
            "elu" to { it.elu(x, 1.0f) },
            "avgPool2d" to { it.avgPool2d(image, 2 to 2, 2 to 2, 0 to 0, true) },
            "sum" to { it.sum(x, 1) },
            "prod" to { it.prod(x, 1) },
            "cumSum" to { it.cumSum(x, 1) },
            "remainder" to { it.remainder(x, x) },
            "fmod" to { it.fmod(x, x) },
            "mean" to { it.mean(x, null) },
            "variance" to { it.variance(x, 1) },
            "argMax" to { it.argMax(x, 1) },
            "argMin" to { it.argMin(x, 1) },
            "sqrt" to { it.sqrt(x) },
            "log" to { it.log(x) },
            "log2" to { it.log2(x) },
            "log10" to { it.log10(x) },
            "abs" to { it.abs(x) },
            "sign" to { it.sign(x) },
            "floor" to { it.floor(x) },
            "ceil" to { it.ceil(x) },
            "round" to { it.round(x) },
            "exp" to { it.exp(x) },
            "expm1" to { it.expm1(x) },
            "log1p" to { it.log1p(x) },
            "sin" to { it.sin(x) },
            "cos" to { it.cos(x) },
            "stopGradient" to { it.stopGradient(x) },
            "clamp" to { it.clamp(x, 0f, 1f) },
            "tril" to { it.tril(x, 0) },
            "fakeQuantize" to { it.fakeQuantize(x, FakeQuantMode.entries.first()) },
            "lt" to { it.lt(x, 0f) },
            "ge" to { it.ge(x, 0f) },
            "greater" to { it.greater(x, x) },
            "greaterEqual" to { it.greaterEqual(x, x) },
            "less" to { it.less(x, x) },
            "lessEqual" to { it.lessEqual(x, x) },
            "equal" to { it.equal(x, x) },
            "notEqual" to { it.notEqual(x, x) },
            "logicalNot" to { it.logicalNot(m) },
            "logicalAnd" to { it.logicalAnd(m, m) },
            "logicalOr" to { it.logicalOr(m, m) },
            "logicalXor" to { it.logicalXor(m, m) },
            "where" to { it.where(m, x, x) },
            "narrow" to { it.narrow(x, 1, 1, 2) },
            "pad2d" to { it.pad2d(image, 1, 1, 1, 1) },
            "unfold" to { it.unfold(x, 1, 2, 2) },
            "convert" to { it.convert(x, Int32) },
            "gather" to { it.gather(x, indices(3), 0) },
            "indexSelect" to { it.indexSelect(x, indices(3), 1) },
            "convTranspose1d" to { it.convTranspose1d(floats(1, 2, 4), floats(2, 3, 2), null, 1, 0, 0, 1, 1) },
            "convTranspose2d" to {
                it.convTranspose2d(image, floats(2, 3, 2, 2), null, 1 to 1, 0 to 0, 0 to 0, 1 to 1, 1)
            },
        )
        for ((name, call) in calls) {
            assertEquals(listOf(name), recorded(call).map { it.operation.name }, "recorded for $name")
        }
    }

    @Test
    fun the_arguments_that_are_not_tensors_are_parameters_of_the_node() {
        val x = floats(2, 4)
        fun parameters(call: (TensorOps) -> Unit): Map<String, Any> = recorded(call).single().operation.parameters
        assertEquals(mapOf<String, Any>("dim" to 1, "start" to 1, "length" to 2), parameters { it.narrow(x, 1, 1, 2) })
        assertEquals(mapOf<String, Any>("dim" to 1), parameters { it.sum(x, 1) })
        // A reduction over everything has no axis to name.
        assertEquals(emptyMap(), parameters { it.sum(x, null) })
        assertEquals(mapOf<String, Any>("dim" to 1), parameters { it.indexSelect(x, indices(3), 1) })
        assertEquals(mapOf<String, Any>("minVal" to 0f, "maxVal" to 1f), parameters { it.clamp(x, 0f, 1f) })
        assertEquals(mapOf<String, Any>("splitSize" to 2, "dim" to 1), parameters { it.split(x, 2, 1) })
    }

    @Test
    fun operands_of_other_types_and_several_results_are_all_on_the_node() {
        val x = floats(2, 4)
        val m = mask(2, 4)
        val where = recorded { it.where(m, x, x) }.single()
        assertEquals(listOf("Bool", "FP32", "FP32"), where.inputs.map { it.dtype })
        val greater = recorded { it.greater(x, x) }.single()
        assertEquals(listOf("Bool"), greater.outputs.map { it.dtype })
        val gather = recorded { it.gather(x, indices(3), 0) }.single()
        assertEquals(listOf("FP32", "Int32"), gather.inputs.map { it.dtype })
        // 4 columns in runs of 2: two parts, and both are results of the one node.
        val split = recorded { it.split(x, 2, 1) }.single()
        assertEquals(listOf(listOf(2, 2), listOf(2, 2)), split.outputs.map { it.shape })
    }
}
