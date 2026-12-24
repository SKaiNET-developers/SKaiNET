package sk.ainet.lang.nn.training

/**
 * What a training run reports: a step or an epoch that has finished. A report is plain data.
 *
 * A run is a lazy sequence of reports, and what to do about a report is an operator on that
 * sequence. When an operator ends the run, it says why on the last report it lets through.
 */
public interface TrainingReport<out R> {
    /** Why the run ended with this report, or `null` when it did not end here. */
    public val stoppedBy: String?

    /** This report as the last one of the run, ended for [reason]. */
    public fun stopped(reason: String): R
}

/** One finished training step: forward, backward and the optimizer step are done. */
public data class StepReport(
    /** The epoch the step belongs to, counted from 1. */
    val epoch: Int,
    /** The step within its epoch, counted from 1. */
    val step: Int,
    /** The loss of the step's batch, before the update. */
    val loss: Double,
    /** Whether this was the last batch of the epoch. */
    val endsEpoch: Boolean,
    override val stoppedBy: String? = null,
    /** What a [Watch] saw in this step: one entry for each watched parameter. Empty on a step that is not watched. */
    val watched: List<WatchedParameter> = emptyList(),
) : TrainingReport<StepReport> {
    override fun stopped(reason: String): StepReport = copy(stoppedBy = reason)
}

/** One epoch of training. */
public data class EpochReport(
    /** The epoch, counted from 1. */
    val epoch: Int,
    /** The steps taken in this epoch. */
    val steps: Int,
    /** The mean of the steps' losses. */
    val loss: Double,
    /** The evaluation after the epoch, or `null` when the run has no validation data. */
    val validation: Evaluation? = null,
    /** `false` when the run ended before the epoch's last batch. Such an epoch is not evaluated. */
    val complete: Boolean = true,
    override val stoppedBy: String? = null,
) : TrainingReport<EpochReport> {
    override fun stopped(reason: String): EpochReport = copy(stoppedBy = reason)
}

/** The result of [evaluate]: a model run over a data set without training it. */
public data class Evaluation(
    /** The mean of the batches' losses, or `null` when no loss was given. */
    val loss: Double?,
    /** The value of every metric, by [sk.ainet.lang.nn.metrics.Metric.name]. */
    val metrics: Map<String, Double>,
    /** The batches the data set had. */
    val batches: Int,
)
