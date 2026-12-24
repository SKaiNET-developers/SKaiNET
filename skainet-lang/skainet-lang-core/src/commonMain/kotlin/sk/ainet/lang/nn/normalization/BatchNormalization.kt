package sk.ainet.lang.nn.normalization

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.topology.ModuleBuffer
import sk.ainet.lang.nn.topology.ModuleBuffers
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.ModuleParameters
import sk.ainet.lang.nn.topology.declaredParameter
import sk.ainet.lang.nn.topology.materializeDeclared
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.*
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.DType
import kotlin.reflect.KClass

/**
 * BatchNormalization layer for training stability and performance.
 * Normalizes the input across the batch dimension.
 * https://arxiv.org/abs/1607.06450
 *
 * @param numFeatures Number of features (channels)
 * @param eps Small value added to the denominator for numerical stability
 * @param momentum Momentum for running statistics update during training
 * @param affine Whether to learn affine parameters (gamma and beta)
 * @param name Name of the module
 * @param initGamma Initial gamma (scale) parameter
 * @param initBeta Initial beta (shift) parameter
 */
public class BatchNormalization<T : DType, V>(
    private val numFeatures: Int,
    private val eps: Double = 1e-5,
    private val momentum: Double = 0.1,
    private val affine: Boolean = true,
    override val name: String = "BatchNormalization",
    initGamma: Tensor<T, V>? = null,
    initBeta: Tensor<T, V>? = null,
    // Logical element type prescribed by the DSL; keeps placeholder weights typed.
    private val dtype: KClass<T>? = null,
) : Module<T, V>(), ModuleParameters<T, V>, ModuleBuffers<T, V> {

    override val attributes: Map<String, Any?>
        get() = linkedMapOf("features" to numFeatures, "eps" to eps, "momentum" to momentum, "affine" to affine)

    // Running statistics for inference mode
    private var runningMean: Tensor<T, V>? = null
    private var runningVar: Tensor<T, V>? = null
    private var isTraining: Boolean = true

    override val params: List<ModuleParameter<T, V>> = if (affine) {
        listOf(
            ModuleParameter.WeightParameter("$name.weight", initGamma ?: createOnesParameter()),
            ModuleParameter.BiasParameter("$name.bias", initBeta ?: createZerosParameter())
        )
    } else {
        emptyList()
    }

    /** The running statistics, `running_mean` and `running_var`, each one value per feature. */
    override val buffers: List<ModuleBuffer<T, V>> = listOf(
        RunningStatistic("running_mean", { runningMean }, { runningMean = it }),
        RunningStatistic("running_var", { runningVar }, { runningVar = it }),
    )

    override val roles: Set<String> get() = NORM_ROLES

    override val modules: List<Module<T, V>>
        get() = emptyList()

    /**
     * A running statistic in shape (C), the shape the layer keeps it in.
     */
    private inner class RunningStatistic(
        override val name: String,
        private val get: () -> Tensor<T, V>?,
        private val set: (Tensor<T, V>?) -> Unit,
    ) : ModuleBuffer<T, V> {
        override val shape: Shape = Shape(numFeatures)

        override var value: Tensor<T, V>?
            get() = get.invoke()
            set(tensor) {
                require(tensor == null || tensor.shape == shape) {
                    "Buffer '$name' of '${this@BatchNormalization.name}' has shape $shape, got ${tensor?.shape}"
                }
                set.invoke(tensor)
            }
    }

    // Declared, not created: the layer has no context here. `forward` turns them into real tensors.
    private fun createOnesParameter(): Tensor<T, V> = declaredParameter(Shape(numFeatures), 1f, dtype)

    private fun createZerosParameter(): Tensor<T, V> = declaredParameter(Shape(numFeatures), 0f, dtype)

    /**
     * Set the module to training mode
     */
    public fun train() {
        isTraining = true
    }

    /**
     * Set the module to evaluation mode
     */
    public fun eval() {
        isTraining = false
    }

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            // Default scale and shift become real tensors here, before any kernel or op reads them.
            materializeDeclared(params, ctx, input.dtype)
            // Gate behavior via execution phase. Keep legacy isTraining as fallback if needed.
            val train = ctx.inTraining
            if (train) {
                forwardTraining(input)
            } else {
                forwardInference(input)
            }
        }

    context(ctx: ExecutionContext)
    private fun forwardTraining(input: Tensor<T, V>): Tensor<T, V> {
        // Calculate batch statistics
        val batchMean = calculateBatchMean(input)
        val batchVar = calculateBatchVariance(input, batchMean)

        // Update running statistics
        updateRunningStatistics(batchMean, batchVar)

        // Normalize
        return normalize(input, batchMean, batchVar)
    }

    context(ctx: ExecutionContext)
    private fun forwardInference(input: Tensor<T, V>): Tensor<T, V> {
        val mean = runningMean ?: throw IllegalStateException("Running mean not initialized")
        val variance = runningVar ?: throw IllegalStateException("Running variance not initialized")
        
        return normalize(input, mean, variance)
    }

    context(ctx: ExecutionContext)
    private fun calculateBatchMean(input: Tensor<T, V>): Tensor<T, V> {
        // Calculate mean across all dimensions except channel (dim=1)
        val reduceDims = (0 until input.rank).filter { it != 1 }.sortedDescending()
        var result: Tensor<T, V> = input
        for (dim in reduceDims) {
            result = result.mean(dim)
        }
        // result shape is (C)
        return result
    }

    context(ctx: ExecutionContext)
    private fun calculateBatchVariance(input: Tensor<T, V>, mean: Tensor<T, V>): Tensor<T, V> {
        // Variance across the same dimensions as mean (all except channel)
        val reduceDims = (0 until input.rank).filter { it != 1 }.sortedDescending()
        var result: Tensor<T, V> = input
        for (dim in reduceDims) {
            result = result.variance(dim)
        }
        // (C), as the mean: the running variance is kept in the shape of the buffer.
        val channels = Shape(numFeatures)
        return if (result.shape == channels) result else result.reshape(channels)
    }

    context(ctx: ExecutionContext)
    private fun reshapeForBroadcast(stat: Tensor<T, V>, targetShape: Shape): Tensor<T, V> {
        // stat is (C). We need (1,C,1,1,...) to match target rank
        if (targetShape.rank == 1) return stat // degenerate
        val dims = IntArray(targetShape.rank) { idx -> if (idx == 1) numFeatures else 1 }
        return stat.reshape(Shape(dims))
    }

    context(ctx: ExecutionContext)
    private fun updateRunningStatistics(batchMean: Tensor<T, V>, batchVar: Tensor<T, V>) {
        if (runningMean == null) {
            runningMean = batchMean
            runningVar = batchVar
        } else {
            // runningMean = (1 - momentum) * runningMean + momentum * batchMean
            // runningVar = (1 - momentum) * runningVar + momentum * batchVar
            val rm = runningMean!!
            // A restored variance is (C); the batch's has the broadcast shape.
            val rv = runningVar!!.let { if (it.shape == batchVar.shape) it else it.reshape(batchVar.shape) }
            val oneMinus = fullLike(rm, 1.0 - momentum)
            val mom = fullLike(rm, momentum)
            runningMean = rm * oneMinus + batchMean * mom
            runningVar = rv * fullLike(rv, 1.0 - momentum) + batchVar * fullLike(rv, momentum)
        }
    }

    context(ctx: ExecutionContext)
    private fun normalize(input: Tensor<T, V>, mean: Tensor<T, V>, variance: Tensor<T, V>): Tensor<T, V> {
        // normalized = (input - mean) / sqrt(variance + eps)
        val broadcastMean = reshapeForBroadcast(mean, input.shape)
        val broadcastVar = reshapeForBroadcast(variance, input.shape)
        val epsTensor = fullLike(broadcastVar, eps)
        val denom = (broadcastVar + epsTensor).sqrt()
        val normalized = (input - broadcastMean) / denom
        
        return if (affine) {
            var gamma = params[0].value // (C)
            var beta = params[1].value  // (C)
            // Reshape to broadcast along the channel dim.
            val bshape = input.shape
            if (bshape.rank >= 2) {
                val dims = IntArray(bshape.rank) { idx -> if (idx == 1) numFeatures else 1 }
                gamma = ctx.ops.reshape(gamma, Shape(dims))
                beta = ctx.ops.reshape(beta, Shape(dims))
            }
            normalized * gamma + beta
        } else {
            normalized
        }
    }

    private fun fullLike(reference: Tensor<T, V>, value: Double): Tensor<T, V> {
        val factory = DenseTensorDataFactory()
        val data = factory.full<T, V>(reference.shape, reference.dtype, value)
        return DataTensor(data, reference.dtype)
    }
}
