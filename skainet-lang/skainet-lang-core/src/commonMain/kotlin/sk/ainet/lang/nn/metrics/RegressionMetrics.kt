package sk.ainet.lang.nn.metrics

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType
import kotlin.math.abs

/**
 * Mean absolute error of a regression: the mean of `|prediction - target|` over every element
 * of every batch. It is in the unit of the target.
 */
public class MeanAbsoluteError : Metric {
    private val errors = ErrorAccumulator { abs(it) }
    override val name: String = "mae"

    override fun <T : DType, V> update(predictions: Tensor<T, V>, targets: Tensor<out DType, *>, ctx: ExecutionContext) {
        errors.add(name, predictions, targets)
    }

    override fun compute(): Double = errors.mean()

    override fun reset() {
        errors.reset()
    }
}

/**
 * Mean squared error of a regression: the mean of `(prediction - target)²` over every element
 * of every batch.
 */
public class MeanSquaredError : Metric {
    private val errors = ErrorAccumulator { it * it }
    override val name: String = "mse"

    override fun <T : DType, V> update(predictions: Tensor<T, V>, targets: Tensor<out DType, *>, ctx: ExecutionContext) {
        errors.add(name, predictions, targets)
    }

    override fun compute(): Double = errors.mean()

    override fun reset() {
        errors.reset()
    }
}

/** Factory function for [MeanAbsoluteError]. */
public fun meanAbsoluteError(): Metric = MeanAbsoluteError()

/** Factory function for [MeanSquaredError]. */
public fun meanSquaredError(): Metric = MeanSquaredError()

/**
 * The sum of `cost(prediction - target)` and the element count. The sum is a double, so many
 * batches of 32-bit values do not lose the small errors. Without an element the mean is 0,
 * as the other metrics return 0 before their first batch.
 */
private class ErrorAccumulator(private val cost: (Double) -> Double) {
    private var sum = 0.0
    private var count = 0L

    fun add(metric: String, predictions: Tensor<*, *>, targets: Tensor<*, *>) {
        require(predictions.shape == targets.shape) {
            "$metric: predictions ${predictions.shape} and targets ${targets.shape} must have the same shape"
        }
        val predicted = predictions.data.copyToFloatArray()
        val expected = targets.data.copyToFloatArray()
        for (i in predicted.indices) {
            sum += cost(predicted[i].toDouble() - expected[i].toDouble())
        }
        count += predicted.size
    }

    fun mean(): Double = if (count == 0L) 0.0 else sum / count

    fun reset() {
        sum = 0.0
        count = 0
    }
}
