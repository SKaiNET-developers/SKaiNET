package sk.ainet.lang.nn.training

import sk.ainet.lang.nn.topology.ModuleNode
import sk.ainet.lang.nn.topology.SelectedLayer
import sk.ainet.lang.tensor.FLOATING_TYPES
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.TensorHistogram
import sk.ainet.lang.tensor.TensorStats
import sk.ainet.lang.tensor.histogram
import sk.ainet.lang.tensor.stats
import kotlin.math.sqrt

/**
 * What a training run reports of the model, for a live view: which layers, how often, and what of them.
 *
 * ```kotlin
 * val watch = Watch(model.select(".block"), every = 10)
 * run.stepFlow(ctx, data, watch = watch).collect { report ->
 *     for (p in report.watched) chart.add(report.step, p.name, p.gradients?.std)
 * }
 * ```
 *
 * A watched step reads every watched parameter a few times, so watch the layers you look at and not every
 * step of a long run.
 *
 * @property layers the layers whose parameters are reported, as `model.select(...)` gives them.
 * @property every the first step is watched, then every [every]th.
 * @property weights report the statistics of the weights, after the update of the step.
 * @property gradients report the statistics of the gradients the update of the step used.
 * @property updateRatio report how much the step changed each parameter, relative to its size.
 * @property histogramBuckets the number of buckets of a histogram of the weights and of the gradients; 0 for none.
 */
public class Watch @kotlin.jvm.JvmOverloads constructor(
    public val layers: List<SelectedLayer>,
    public val every: Int = 1,
    public val weights: Boolean = true,
    public val gradients: Boolean = true,
    public val updateRatio: Boolean = true,
    public val histogramBuckets: Int = 0,
) {
    init {
        require(every >= 1) { "every must be at least 1, was $every" }
        require(histogramBuckets >= 0) { "histogramBuckets must not be negative, was $histogramBuckets" }
        require(layers.isNotEmpty()) { "A watch needs at least one layer" }
    }

    public companion object {
        /** A watch of every layer of [model] that has parameters. */
        @kotlin.jvm.JvmStatic
        @kotlin.jvm.JvmOverloads
        public fun all(
            model: ModuleNode,
            every: Int = 1,
            weights: Boolean = true,
            gradients: Boolean = true,
            updateRatio: Boolean = true,
            histogramBuckets: Int = 0,
        ): Watch {
            val found = ArrayList<SelectedLayer>()
            fun walk(node: ModuleNode, path: String) {
                if (node.params.isNotEmpty()) found += SelectedLayer(path.ifEmpty { node.name }, node)
                for (child in node.children) walk(child, if (path.isEmpty()) child.name else "$path/${child.name}")
            }
            walk(model, "")
            return Watch(found, every, weights, gradients, updateRatio, histogramBuckets)
        }
    }
}

/**
 * One parameter of a watched layer at one training step. Plain numbers: it holds no tensor.
 *
 * @property name the path of the layer and the name of the parameter, such as `blocks/linear-0.weight`.
 * @property weights the statistics of the parameter after the update of the step.
 * @property gradients the statistics of the gradient the update used; `null` when the parameter had none.
 * @property updateRatio the size of the change the step made, divided by the size of the parameter before it
 *   (both as Euclidean norms). Around 0.001 is usual for a learning rate that fits; far above, the rate is too
 *   high; far below, the layer hardly learns. `null` when the parameter was all zeros, or is not floating-point.
 * @property weightHistogram the weights in buckets, when the watch asks for histograms.
 * @property gradientHistogram the gradients in buckets, when the watch asks for histograms.
 */
public data class WatchedParameter(
    val name: String,
    val weights: TensorStats? = null,
    val gradients: TensorStats? = null,
    val updateRatio: Double? = null,
    val weightHistogram: TensorHistogram? = null,
    val gradientHistogram: TensorHistogram? = null,
) {
    /** `false` when a weight or a gradient is not a number or infinite: the step where a run goes wrong. */
    val isFinite: Boolean
        get() = (weights?.isFinite ?: true) && (gradients?.isFinite ?: true) && (updateRatio?.isFinite() ?: true)
}

/** The observation of one step: gradients and the weights before the update, then the weights after it. */
internal class WatchedStep(private val watch: Watch) {
    private class Entry(val name: String, val parameter: sk.ainet.lang.nn.topology.ModuleParameter<*, *>) {
        var gradients: TensorStats? = null
        var gradientHistogram: TensorHistogram? = null
        var before: FloatArray? = null
        var done: WatchedParameter? = null
    }

    private val entries: List<Entry> = watch.layers.flatMap { layer ->
        layer.module.params.map { p ->
            // A parameter is named after its layer already: `linear-0.weight` below `blocks/linear-0`.
            val own = p.name.removePrefix(layer.module.name + ".")
            Entry(if (own == p.name) "${layer.path}/${p.name}" else "${layer.path}.$own", p)
        }
    }

    fun afterBackward() {
        for (e in entries) {
            val value: Tensor<*, *> = e.parameter.value
            val grad = value.grad
            if (grad != null && watch.gradients) e.gradients = grad.stats()
            if (grad != null && watch.histogramBuckets > 0 && watch.gradients) e.gradientHistogram = grad.histogram(watch.histogramBuckets)
            if (watch.updateRatio && value.dtype.simpleName in FLOATING_TYPES) e.before = value.data.copyToFloatArray()
        }
    }

    fun afterUpdate() {
        for (e in entries) {
            val value: Tensor<*, *> = e.parameter.value
            val before = e.before
            val ratio = if (before == null) null else {
                val after = value.data.copyToFloatArray()
                var change = 0.0
                var size = 0.0
                for (i in before.indices) {
                    val d = (after[i] - before[i]).toDouble()
                    change += d * d
                    size += before[i].toDouble() * before[i]
                }
                if (size == 0.0) null else sqrt(change) / sqrt(size)
            }
            e.before = null
            e.done = WatchedParameter(
                name = e.name,
                weights = if (watch.weights) value.stats() else null,
                gradients = e.gradients,
                updateRatio = ratio,
                weightHistogram = if (watch.weights && watch.histogramBuckets > 0) value.histogram(watch.histogramBuckets) else null,
                gradientHistogram = e.gradientHistogram,
            )
        }
    }

    fun result(): List<WatchedParameter> = entries.mapNotNull { it.done }
}
