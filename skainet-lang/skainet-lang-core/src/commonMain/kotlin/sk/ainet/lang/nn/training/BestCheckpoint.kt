package sk.ainet.lang.nn.training

import sk.ainet.lang.nn.dsl.TrainingRunner
import sk.ainet.lang.types.DType

/**
 * Keeps the checkpoint of the best epoch in memory (SKEEP-011).
 *
 * ```kotlin
 * val best = BestCheckpoint(run, include = CheckpointContent.WEIGHTS) { it.validation!!.loss!! }
 *
 * run.epochs(ctx, train, validation)
 *     .onEach(best::offer)
 *     .untilNoImprovement(patience = 3) { it.validation!!.loss!! }
 *     .take(50)
 *     .toList()
 *
 * best.restore()
 * ```
 *
 * Lower is better, as in [untilNoImprovement]; for a value where higher is better, such as an accuracy, return its
 * negative. A tie keeps the earlier epoch, and a value that is not a number is never the best.
 *
 * Every improvement copies what [include] names, and while it is copied the previous best is still in memory.
 *
 * @param run the run whose epochs are offered
 * @param include [CheckpointContent.WEIGHTS] to use the best model afterwards, [CheckpointContent.TRAINING] to
 *   continue training from it. There is no default, because with Adam the second takes about three times the memory.
 * @param value the value to compare, taken from the report of an epoch
 */
public class BestCheckpoint<T : DType, V>(
    private val run: TrainingRunner<T, V>,
    private val include: CheckpointContent,
    private val value: (EpochReport) -> Double,
) {
    /** The best epoch so far, or `null` before the first one. */
    public var checkpoint: TrainingCheckpoint? = null
        private set

    /** The value of the best epoch, or `null` before the first one. */
    public var bestValue: Double? = null
        private set

    /**
     * Takes a checkpoint if [report] is better than every one before. Call it right after the epoch, before the
     * run trains on. An epoch that was cut short is ignored, because it has not been evaluated.
     */
    public fun offer(report: EpochReport) {
        if (!report.complete) return
        val current = value(report)
        val best = bestValue
        if (current.isNaN() || (best != null && current >= best)) return
        checkpoint = run.checkpoint(report.epoch, include)
        bestValue = current
    }

    /**
     * Puts the run back to the best epoch. See [TrainingRunner.restore][sk.ainet.lang.nn.training.restore].
     *
     * @throws IllegalStateException if no epoch has been kept
     */
    public fun restore(): RestoreReport =
        run.restore(checkNotNull(checkpoint) { "There is no best epoch: none was offered that is complete and has a number as its value" })
}
