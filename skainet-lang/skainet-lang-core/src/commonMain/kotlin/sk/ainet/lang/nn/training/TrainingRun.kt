package sk.ainet.lang.nn.training

import sk.ainet.context.ExecutionContext
import sk.ainet.context.eval
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.TrainingRunner
import sk.ainet.lang.nn.loss.Loss
import sk.ainet.lang.nn.metrics.Metric
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType

/** One batch: the input and its target. */
public typealias Batch<T, V> = Pair<Tensor<T, V>, Tensor<out DType, *>>

/**
 * This run, step by step: a lazy sequence with one [StepReport] per training step.
 *
 * Nothing is trained until the sequence is pulled, and pulling one report trains one step. A
 * report is handed out only after its step is complete, so wherever the consumer stops, the
 * model is in a consistent state. [data] is iterated once per epoch, and the sequence has no
 * end of its own: bound it with `take`, [stopWhen] or [untilNoImprovement].
 *
 * The sequence can be consumed once, because consuming it changes the model.
 *
 * @param ctx a context that records gradients, as [TrainingRunner.step] needs
 * @param data the batches of one epoch; must not be empty
 */
public fun <T : DType, V> TrainingRunner<T, V>.steps(
    ctx: ExecutionContext,
    data: Iterable<Batch<T, V>>,
): Sequence<StepReport> = steps(ctx, data, firstEpoch = 1)

/**
 * This run, step by step, with the epochs counted from [firstEpoch]. For a run that continues from a
 * [TrainingCheckpoint]: `firstEpoch = restored.epoch + 1`.
 */
public fun <T : DType, V> TrainingRunner<T, V>.steps(
    ctx: ExecutionContext,
    data: Iterable<Batch<T, V>>,
    firstEpoch: Int,
): Sequence<StepReport> {
    require(firstEpoch >= 1) { "firstEpoch must be at least 1, found $firstEpoch" }
    return stepsFrom(firstEpoch, ctx, data)
}

/**
 * This run, step by step, with what [watch] sees of the model in [StepReport.watched]:
 *
 * ```kotlin
 * run.steps(ctx, data, Watch(model.select(".block"), every = 10))
 *     .stopWhen("a value is not finite") { report -> report.watched.any { !it.isFinite } }
 *     .forEach { report -> report.watched.forEach { println("${it.name} ${it.gradients}") } }
 * ```
 *
 * A step that is not watched costs what it costs without a watch.
 */
public fun <T : DType, V> TrainingRunner<T, V>.steps(
    ctx: ExecutionContext,
    data: Iterable<Batch<T, V>>,
    watch: Watch,
    firstEpoch: Int = 1,
): Sequence<StepReport> {
    require(firstEpoch >= 1) { "firstEpoch must be at least 1, found $firstEpoch" }
    return stepsFrom(firstEpoch, ctx, data, watch)
}

private fun <T : DType, V> TrainingRunner<T, V>.stepsFrom(
    firstEpoch: Int,
    ctx: ExecutionContext,
    data: Iterable<Batch<T, V>>,
    watch: Watch? = null,
): Sequence<StepReport> = sequence {
    var taken = 0L
    var epoch = firstEpoch - 1
    while (true) {
        epoch++
        val batches = data.iterator()
        require(batches.hasNext()) { "The training data has no batch" }
        var step = 0
        while (batches.hasNext()) {
            val (x, y) = batches.next()
            step++
            val watching = if (watch != null && taken % watch.every == 0L) WatchedStep(watch) else null
            taken++
            val loss = scalarOf(
                if (watching == null) step(ctx, x, y)
                else sk.ainet.lang.nn.trainStepObserved(
                    model, this@stepsFrom.loss, optimizer, ctx, x, y, watching::afterBackward, watching::afterUpdate,
                ),
            )
            yield(StepReport(epoch, step, loss, endsEpoch = !batches.hasNext(), watched = watching?.result() ?: emptyList()))
        }
    }
}.constrainOnce()

/**
 * These steps as epochs: one [EpochReport] after the last step of every epoch, with the mean
 * loss of the epoch's steps and, when [validate] is given, its result.
 *
 * When the steps end inside an epoch, because an operator on the steps ended the run, the
 * epoch is reported with `complete = false` and is not evaluated. The reason the steps ended
 * for is carried to the epoch's report.
 */
public fun Sequence<StepReport>.epochs(validate: (() -> Evaluation)? = null): Sequence<EpochReport> = sequence {
    val tally = EpochTally()
    for (report in this@epochs) {
        tally.add(report)
        if (report.endsEpoch) yield(tally.report(validate?.invoke(), complete = true))
        if (tally.reason != null) break
    }
    if (tally.pending) yield(tally.report(validation = null, complete = false))
}

/** The steps of the epoch that is running: what [epochs] keeps, for a sequence and for a flow. */
internal class EpochTally {
    private var epoch = 0
    private var steps = 0
    private var lossSum = 0.0

    /** The reason the last step added was ended for. */
    var reason: String? = null
        private set

    /** Whether steps were added since the last report. */
    val pending: Boolean get() = steps > 0

    fun add(report: StepReport) {
        epoch = report.epoch
        steps++
        lossSum += report.loss
        reason = report.stoppedBy
    }

    /** The report of the steps added so far; the next step starts a new epoch. */
    fun report(validation: Evaluation?, complete: Boolean): EpochReport {
        val report = EpochReport(epoch, steps, lossSum / steps, validation, complete, stoppedBy = reason)
        steps = 0
        lossSum = 0.0
        return report
    }
}

/**
 * This run, epoch by epoch: a lazy sequence with one [EpochReport] per epoch. Short for
 * `steps(ctx, train).epochs { evaluate(ctx, validation, metrics) }`.
 *
 * ```kotlin
 * val history = run.epochs(ctx, train, validation)
 *     .onEach { println(it) }
 *     .stopWhen("the loss is not finite") { !it.loss.isFinite() }
 *     .untilNoImprovement(patience = 3) { it.validation!!.loss!! }
 *     .take(50)
 *     .toList()
 * ```
 *
 * The epoch limit is `take`, the history is `toList()`, and the reason the run ended for is
 * `history.last().stoppedBy`. To end a run inside an epoch, put the condition on [steps].
 */
public fun <T : DType, V> TrainingRunner<T, V>.epochs(
    ctx: ExecutionContext,
    train: Iterable<Batch<T, V>>,
    validation: Iterable<Batch<T, V>>? = null,
    metrics: List<Metric> = emptyList(),
): Sequence<EpochReport> =
    epochs(ctx, train, validation, metrics, firstEpoch = 1)

/**
 * This run, epoch by epoch, counted from [firstEpoch]. For a run that continues:
 *
 * ```kotlin
 * val last = run.restore(checkpoint).epoch
 * run.epochs(ctx, train, validation, firstEpoch = last + 1).take(50 - last).toList()
 * ```
 *
 * `take` counts the epochs of this sequence and not the ones before it.
 */
public fun <T : DType, V> TrainingRunner<T, V>.epochs(
    ctx: ExecutionContext,
    train: Iterable<Batch<T, V>>,
    validation: Iterable<Batch<T, V>>? = null,
    metrics: List<Metric> = emptyList(),
    firstEpoch: Int,
): Sequence<EpochReport> =
    steps(ctx, train, firstEpoch).epochs(validation?.let { data -> { evaluate(ctx, data, metrics) } })

/**
 * Ends the run with the first report [condition] holds for. That report is the last one of
 * the sequence and carries [reason] in [TrainingReport.stoppedBy].
 */
public fun <R : TrainingReport<R>> Sequence<R>.stopWhen(reason: String, condition: (R) -> Boolean): Sequence<R> =
    sequence {
        for (report in this@stopWhen) {
            if (report.stoppedBy == null && condition(report)) {
                yield(report.stopped(reason))
                return@sequence
            }
            yield(report)
            if (report.stoppedBy != null) return@sequence
        }
    }

/**
 * Early stopping: ends the run when [value] has not improved for [patience] reports in a row.
 *
 * Lower is better. A report improves when its value is below the best value so far by more
 * than [minDelta]; for a value where higher is better, such as an accuracy, pass its negative.
 * A value that is not a number does not improve. The report that used up the patience is the
 * last one and says so in [TrainingReport.stoppedBy].
 */
public fun <R : TrainingReport<R>> Sequence<R>.untilNoImprovement(
    patience: Int,
    minDelta: Double = 0.0,
    value: (R) -> Double,
): Sequence<R> {
    val watch = NoImprovement(patience, minDelta)
    return stopWhen(watch.reason) { report -> watch.usedUp(value(report)) }
}

/** The patience of [untilNoImprovement], for a sequence and for a flow. */
internal class NoImprovement(private val patience: Int, private val minDelta: Double) {
    init {
        require(patience >= 1) { "patience must be at least 1, found $patience" }
        require(minDelta >= 0.0) { "minDelta must not be negative, found $minDelta" }
    }

    private var best = Double.POSITIVE_INFINITY
    private var waited = 0

    val reason: String get() = "no improvement in $patience report(s)"

    /** Takes the value of the next report and says whether the patience is used up with it. */
    fun usedUp(current: Double): Boolean {
        if (current < best - minDelta) {
            best = current
            waited = 0
        } else {
            waited++
        }
        return waited >= patience
    }
}

/**
 * Runs [model] over [data] without training it and returns the mean loss and the metrics.
 *
 * The model runs in the evaluation phase ([eval]), whatever the phase of [ctx] is. Every
 * metric is reset first, so the values describe [data] alone. The loss is the mean of the
 * batches' losses, so a smaller last batch weighs as much as a full one.
 */
public fun <T : DType, V> evaluate(
    model: Module<T, V>,
    ctx: ExecutionContext,
    data: Iterable<Batch<T, V>>,
    loss: Loss? = null,
    metrics: List<Metric> = emptyList(),
): Evaluation = evaluateBatches(model, ctx, data, loss, metrics) {}

/** [evaluate], with [afterBatch] called after every batch. Inline, so that [afterBatch] may suspend. */
internal inline fun <T : DType, V> evaluateBatches(
    model: Module<T, V>,
    ctx: ExecutionContext,
    data: Iterable<Batch<T, V>>,
    loss: Loss?,
    metrics: List<Metric>,
    afterBatch: () -> Unit,
): Evaluation = eval(ctx) { evalCtx ->
    metrics.forEach { it.reset() }
    var batches = 0
    var lossSum = 0.0
    for ((x, y) in data) {
        val predictions = model.forward(x, evalCtx)
        if (loss != null) lossSum += scalarOf(loss.forward(predictions, y, evalCtx))
        metrics.forEach { it.update(predictions, y, evalCtx) }
        batches++
        afterBatch()
    }
    require(batches > 0) { "The evaluation data has no batch" }
    Evaluation(
        loss = if (loss != null) lossSum / batches else null,
        metrics = metrics.associate { it.name to it.compute() },
        batches = batches,
    )
}

/** Evaluates this run's model on [data] with the run's loss. See [evaluate]. */
public fun <T : DType, V> TrainingRunner<T, V>.evaluate(
    ctx: ExecutionContext,
    data: Iterable<Batch<T, V>>,
    metrics: List<Metric> = emptyList(),
): Evaluation = evaluate(model, ctx, data, loss, metrics)

internal fun scalarOf(tensor: Tensor<*, *>): Double =
    (tensor.data.get(*IntArray(tensor.shape.rank)) as Number).toDouble()
