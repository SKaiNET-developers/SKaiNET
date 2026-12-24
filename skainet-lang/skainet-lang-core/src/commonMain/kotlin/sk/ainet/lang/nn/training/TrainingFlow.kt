package sk.ainet.lang.nn.training

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.emitAll
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.transformWhile
import kotlinx.coroutines.yield
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.dsl.TrainingRunner
import sk.ainet.lang.nn.metrics.Metric
import sk.ainet.lang.types.DType

/**
 * This run, epoch by epoch, for a program that has other things to do while it trains: a user
 * interface, a progress display, a cancel button.
 *
 * ```kotlin
 * val training = scope.launch {
 *     run.epochFlow(ctx, train, validation)
 *         .untilNoImprovement(patience = 3) { it.validation!!.loss!! }
 *         .take(50)
 *         .collect { report -> chart.add(report.epoch, report.loss) }
 * }
 * cancelButton.onClick { training.cancel() }
 * ```
 *
 * The reports are those of [epochs]. The difference is that the run gives way after every
 * training step and after every validation batch, so other coroutines on the same thread get
 * their turn; in a browser, where training shares one thread with the page, the page stays
 * responsive. Cancelling the collecting coroutine ends the run after the step that is running,
 * and the model is in a consistent state.
 *
 * Nothing is trained until the flow is collected. Training runs in the context of the collector;
 * `flowOn(Dispatchers.Default)` moves it to a background thread where there is one. Every
 * collection trains the model further, with the epochs counted from [firstEpoch] again.
 */
public fun <T : DType, V> TrainingRunner<T, V>.epochFlow(
    ctx: ExecutionContext,
    train: Iterable<Batch<T, V>>,
    validation: Iterable<Batch<T, V>>? = null,
    metrics: List<Metric> = emptyList(),
    firstEpoch: Int = 1,
): Flow<EpochReport> {
    val validate: (suspend () -> Evaluation)? = validation?.let { data -> { evaluateYielding(ctx, data, metrics) } }
    return stepFlow(ctx, train, firstEpoch).epochs(validate)
}

/**
 * This run, step by step, as a flow that gives way after every step. See [epochFlow]; this is
 * the flow to put a condition on that ends a run inside an epoch.
 *
 * The flow has no end of its own: bound it with `take`, [stopWhen] or [untilNoImprovement].
 *
 * @param data the batches of one epoch; must not be empty
 * @param firstEpoch the number of the first epoch; `restored.epoch + 1` for a run that continues
 * @param watch what to report of the model in [StepReport.watched], for a live view of the run; `null` for nothing
 */
public fun <T : DType, V> TrainingRunner<T, V>.stepFlow(
    ctx: ExecutionContext,
    data: Iterable<Batch<T, V>>,
    firstEpoch: Int = 1,
    watch: Watch? = null,
): Flow<StepReport> {
    require(firstEpoch >= 1) { "firstEpoch must be at least 1, found $firstEpoch" }
    return flow {
        for (report in if (watch == null) steps(ctx, data, firstEpoch) else steps(ctx, data, watch, firstEpoch)) {
            emit(report)
            yield()
        }
    }
}

/**
 * These steps as epochs, as [Sequence.epochs][epochs] makes them: one [EpochReport] after the
 * last step of every epoch, and one with `complete = false` when the steps end inside an epoch.
 *
 * [validate] may suspend. [evaluateYielding] gives way between its batches:
 *
 * ```kotlin
 * run.stepFlow(ctx, train)
 *     .stopWhen("the step budget is used up") { it.epoch == 3 && it.step == 2 }
 *     .epochs { run.evaluateYielding(ctx, validation) }
 * ```
 */
public fun Flow<StepReport>.epochs(validate: (suspend () -> Evaluation)? = null): Flow<EpochReport> = flow {
    val tally = EpochTally()
    emitAll(
        this@epochs.transformWhile { report ->
            tally.add(report)
            if (report.endsEpoch) emit(tally.report(validate?.invoke(), complete = true))
            tally.reason == null
        },
    )
    if (tally.pending) emit(tally.report(validation = null, complete = false))
}

/**
 * Ends the run with the first report [condition] holds for. That report is the last one of the
 * flow and carries [reason] in [TrainingReport.stoppedBy].
 */
public fun <R : TrainingReport<R>> Flow<R>.stopWhen(reason: String, condition: (R) -> Boolean): Flow<R> =
    transformWhile { report ->
        if (report.stoppedBy == null && condition(report)) {
            emit(report.stopped(reason))
            false
        } else {
            emit(report)
            report.stoppedBy == null
        }
    }

/**
 * Early stopping: ends the run when [value] has not improved for [patience] reports in a row.
 * The rules are those of [Sequence.untilNoImprovement][untilNoImprovement]: lower is better, and
 * a value improves when it is below the best one so far by more than [minDelta].
 */
public fun <R : TrainingReport<R>> Flow<R>.untilNoImprovement(
    patience: Int,
    minDelta: Double = 0.0,
    value: (R) -> Double,
): Flow<R> {
    require(patience >= 1) { "patience must be at least 1, found $patience" }
    require(minDelta >= 0.0) { "minDelta must not be negative, found $minDelta" }
    return flow {
        // The patience belongs to one collection.
        val watch = NoImprovement(patience, minDelta)
        emitAll(stopWhen(watch.reason) { report -> watch.usedUp(value(report)) })
    }
}

/**
 * [evaluate] for a coroutine: evaluates this run's model on [data] with the run's loss and gives
 * way after every batch, so a large validation set does not hold the thread until it is done.
 */
public suspend fun <T : DType, V> TrainingRunner<T, V>.evaluateYielding(
    ctx: ExecutionContext,
    data: Iterable<Batch<T, V>>,
    metrics: List<Metric> = emptyList(),
): Evaluation = evaluateBatches(model, ctx, data, loss, metrics) { yield() }
