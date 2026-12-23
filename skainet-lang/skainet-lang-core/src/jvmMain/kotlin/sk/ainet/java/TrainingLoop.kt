package sk.ainet.java

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.loss.Loss
import sk.ainet.lang.nn.optim.Optimizer
import sk.ainet.lang.nn.dsl.TrainingRunner
import sk.ainet.lang.nn.trainStep
import sk.ainet.lang.nn.training.Batch
import sk.ainet.lang.nn.training.CheckpointContent
import sk.ainet.lang.nn.training.EpochReport
import sk.ainet.lang.nn.training.RestoreReport
import sk.ainet.lang.nn.training.TrainingCheckpoint
import sk.ainet.lang.nn.training.checkpoint
import sk.ainet.lang.nn.training.epochFlow
import sk.ainet.lang.nn.training.epochs
import sk.ainet.lang.nn.training.restore
import sk.ainet.lang.nn.training.untilNoImprovement
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.future.future
import java.util.concurrent.CompletableFuture
import java.util.concurrent.Executors

/**
 * Result from a training run.
 *
 * @param epochs Number of epochs completed.
 * @param finalLoss The loss value from the final training step.
 */
public data class TrainingResult(
    val epochs: Int,
    val finalLoss: Float
)

/**
 * Java-friendly training loop wrapping SKaiNET's trainStep function.
 *
 * Example usage from Java:
 * ```java
 * TrainingLoop loop = TrainingLoop.builder()
 *     .model(model)
 *     .loss(Losses.crossEntropy())
 *     .optimizer(Optimizers.adam(0.001))
 *     .context(ctx)
 *     .build();
 *
 * // Single step
 * float stepLoss = loop.step(inputBatch, targetBatch);
 *
 * // Full training
 * TrainingResult result = loop.train(dataIterator, 10);
 * ```
 */
public class TrainingLoop private constructor(
    private val model: Module<DType, Any?>,
    private val loss: Loss,
    private val optimizer: Optimizer,
    private val ctx: ExecutionContext
) {
    init {
        // Register model parameters with the optimizer
        model.trainableParameters().forEach { param ->
            optimizer.addParameter(param)
        }
    }

    private val runner = TrainingRunner(model, loss, optimizer)

    /**
     * Perform a single training step.
     *
     * @param x Input tensor.
     * @param y Target tensor.
     * @return The loss value as a float.
     */
    @Suppress("UNCHECKED_CAST")
    public fun step(x: Tensor<*, *>, y: Tensor<*, *>): Float {
        val lossT = trainStep(
            model = model,
            loss = loss,
            optimizer = optimizer,
            ctx = ctx,
            x = x as Tensor<DType, Any?>,
            y = y
        )
        // The loss is a scalar, a tensor without dimensions, so it is read without an index.
        return (lossT.data.get(*IntArray(lossT.shape.rank)) as Number).toFloat()
    }

    /**
     * Train the model for the specified number of epochs using an iterable of
     * (input, target) pairs per epoch.
     *
     * @param epochDataProvider Function that returns an Iterator of (x, y) tensor pairs
     *        for each epoch. Called once per epoch.
     * @param epochs Number of training epochs.
     * @return Training result with final loss.
     */
    public fun train(
        epochDataProvider: java.util.function.Supplier<Iterator<Pair<Tensor<*, *>, Tensor<*, *>>>>,
        epochs: Int
    ): TrainingResult {
        var lastLoss = 0f
        for (epoch in 1..epochs) {
            val dataIter = epochDataProvider.get()
            while (dataIter.hasNext()) {
                val (x, y) = dataIter.next()
                lastLoss = step(x, y)
            }
        }
        return TrainingResult(epochs, lastLoss)
    }

    /**
     * Train for at most [epochs] epochs and return one report per epoch.
     *
     * @param epochDataProvider returns the (x, y) batches of one epoch; called once per epoch.
     * @param epochs the epoch limit.
     * @return the history; the last report's `stoppedBy` is `null` when the limit ended the run.
     */
    public fun fit(
        epochDataProvider: java.util.function.Supplier<Iterator<Pair<Tensor<*, *>, Tensor<*, *>>>>,
        epochs: Int
    ): List<EpochReport> = fit(epochDataProvider, null, epochs, 0)

    /**
     * Train for at most [epochs] epochs, evaluate on the validation data after every epoch, and
     * end the run early when the validation loss has not improved for [patience] epochs.
     *
     * @param epochDataProvider returns the (x, y) batches of one epoch; called once per epoch.
     * @param validationDataProvider returns the validation batches; called once per epoch.
     *        `null` for a run without validation, where [patience] watches the training loss.
     * @param epochs the epoch limit.
     * @param patience the epochs without improvement that end the run; 0 for no early stopping.
     * @return the history; the last report's `stoppedBy` says why an early stop ended the run.
     */
    public fun fit(
        epochDataProvider: java.util.function.Supplier<Iterator<Pair<Tensor<*, *>, Tensor<*, *>>>>,
        validationDataProvider: java.util.function.Supplier<Iterator<Pair<Tensor<*, *>, Tensor<*, *>>>>?,
        epochs: Int,
        patience: Int
    ): List<EpochReport> = fit(epochDataProvider, validationDataProvider, epochs, patience, 1, null)

    /**
     * Train as the other `fit` does, with the epochs counted from [firstEpoch] and [onEpoch] called after
     * every epoch, before the next one starts. This is the place to save a checkpoint:
     *
     * ```java
     * loop.fit(train, validation, 50, 0, 1, report -> Checkpoints.save("run.safetensors", loop, report.getEpoch()));
     * ```
     *
     * and to continue a run in a new process:
     *
     * ```java
     * int done = Checkpoints.restore("run.safetensors", loop).getEpoch();
     * loop.fit(train, validation, 50 - done, 0, done + 1, onEpoch);
     * ```
     *
     * @param epochs the limit for this call; the last epoch is at most `firstEpoch + epochs - 1`.
     * @param firstEpoch the number of the first epoch; 1 for a new run.
     * @param onEpoch called with the report of every epoch; `null` for nothing. An exception it throws
     *        ends the run and leaves `fit`.
     */
    @Suppress("UNCHECKED_CAST")
    public fun fit(
        epochDataProvider: java.util.function.Supplier<Iterator<Pair<Tensor<*, *>, Tensor<*, *>>>>,
        validationDataProvider: java.util.function.Supplier<Iterator<Pair<Tensor<*, *>, Tensor<*, *>>>>?,
        epochs: Int,
        patience: Int,
        firstEpoch: Int,
        onEpoch: java.util.function.Consumer<EpochReport>?
    ): List<EpochReport> {
        require(epochs >= 1) { "epochs must be at least 1, found $epochs" }
        require(patience >= 0) { "patience must not be negative, found $patience" }
        require(firstEpoch >= 1) { "firstEpoch must be at least 1, found $firstEpoch" }
        fun batches(provider: java.util.function.Supplier<Iterator<Pair<Tensor<*, *>, Tensor<*, *>>>>) =
            Iterable { provider.get() as Iterator<Batch<DType, Any?>> }

        var reports = runner
            .epochs(ctx, batches(epochDataProvider), validationDataProvider?.let { batches(it) }, firstEpoch = firstEpoch)
        if (onEpoch != null) reports = reports.onEach { onEpoch.accept(it) }
        if (patience > 0) {
            reports = reports.untilNoImprovement(patience) { it.validation?.loss ?: it.loss }
        }
        return reports.take(epochs).toList()
    }

    /**
     * [fit] in the background: returns at once, and the future completes with the history.
     *
     * ```java
     * CompletableFuture<List<EpochReport>> training = loop.fitAsync(train, 50,
     *         report -> SwingUtilities.invokeLater(() -> chart.add(report.getEpoch(), report.getLoss())));
     * cancelButton.addActionListener(e -> training.cancel(true));
     * ```
     *
     * Cancelling the future ends the run after the training step that is running; the model is in a
     * consistent state and can be trained further. [onEpoch] is called on the training thread.
     *
     * @param epochDataProvider returns the (x, y) batches of one epoch; called once per epoch.
     * @param epochs the epoch limit.
     * @param onEpoch called with the report of every epoch; `null` for nothing. An exception it throws
     *        ends the run and completes the future with it.
     */
    public fun fitAsync(
        epochDataProvider: java.util.function.Supplier<Iterator<Pair<Tensor<*, *>, Tensor<*, *>>>>,
        epochs: Int,
        onEpoch: java.util.function.Consumer<EpochReport>?
    ): CompletableFuture<List<EpochReport>> = fitAsync(epochDataProvider, null, epochs, 0, 1, onEpoch)

    /**
     * [fit] in the background, with validation, early stopping and the number of the first epoch as the
     * `fit` with the same parameters has them. See the other `fitAsync` for cancelling.
     */
    @Suppress("UNCHECKED_CAST")
    public fun fitAsync(
        epochDataProvider: java.util.function.Supplier<Iterator<Pair<Tensor<*, *>, Tensor<*, *>>>>,
        validationDataProvider: java.util.function.Supplier<Iterator<Pair<Tensor<*, *>, Tensor<*, *>>>>?,
        epochs: Int,
        patience: Int,
        firstEpoch: Int,
        onEpoch: java.util.function.Consumer<EpochReport>?
    ): CompletableFuture<List<EpochReport>> {
        require(epochs >= 1) { "epochs must be at least 1, found $epochs" }
        require(patience >= 0) { "patience must not be negative, found $patience" }
        require(firstEpoch >= 1) { "firstEpoch must be at least 1, found $firstEpoch" }
        fun batches(provider: java.util.function.Supplier<Iterator<Pair<Tensor<*, *>, Tensor<*, *>>>>) =
            Iterable { provider.get() as Iterator<Batch<DType, Any?>> }

        var reports = runner
            .epochFlow(ctx, batches(epochDataProvider), validationDataProvider?.let { batches(it) }, firstEpoch = firstEpoch)
        if (onEpoch != null) reports = reports.onEach { onEpoch.accept(it) }
        if (patience > 0) {
            reports = reports.untilNoImprovement(patience) { it.validation?.loss ?: it.loss }
        }
        // One thread at a time: a step is never run by two threads, and the next one sees its result.
        return CoroutineScope(Dispatchers.Default.limitedParallelism(1)).future { reports.take(epochs).toList() }
    }

    /**
     * Train asynchronously using virtual threads.
     *
     * @param epochDataProvider Function that returns an Iterator of (x, y) tensor pairs.
     * @param epochs Number of training epochs.
     * @return A CompletableFuture that completes with the training result.
     */
    public fun trainAsync(
        epochDataProvider: java.util.function.Supplier<Iterator<Pair<Tensor<*, *>, Tensor<*, *>>>>,
        epochs: Int
    ): CompletableFuture<TrainingResult> {
        return CompletableFuture.supplyAsync(
            { train(epochDataProvider, epochs) },
            Executors.newVirtualThreadPerTaskExecutor()
        )
    }

    /**
     * A copy of the weights, the buffers of the layers and the optimizer state after [epoch], which later
     * training does not change (SKEEP-011). It is as large as all of them together: with Adam about three
     * times the weights.
     *
     * @param epoch the last finished epoch.
     * @throws IllegalArgumentException if the optimizer's state can't be read, or two tensors of the model
     *         have the same id.
     */
    public fun checkpoint(epoch: Int): TrainingCheckpoint = runner.checkpoint(epoch, CheckpointContent.TRAINING)

    /**
     * Puts the model and the optimizer back to [checkpoint]. Continue with `firstEpoch = report.getEpoch() + 1`.
     *
     * @throws IllegalArgumentException if [checkpoint] does not fit. The message lists every problem, and
     *         the model and the optimizer are as before.
     */
    public fun restore(checkpoint: TrainingCheckpoint): RestoreReport = runner.restore(checkpoint)

    /** Returns the model being trained. */
    public fun model(): Module<DType, Any?> = model

    /** Returns the execution context the loop trains in. */
    public fun context(): ExecutionContext = ctx

    public companion object {
        @JvmStatic
        public fun builder(): Builder = Builder()
    }

    /**
     * Builder for TrainingLoop.
     */
    public class Builder {
        private var model: Module<DType, Any?>? = null
        private var loss: Loss? = null
        private var optimizer: Optimizer? = null
        private var ctx: ExecutionContext? = null

        @Suppress("UNCHECKED_CAST")
        public fun model(model: Module<*, *>): Builder {
            this.model = model as Module<DType, Any?>
            return this
        }

        public fun loss(loss: Loss): Builder {
            this.loss = loss
            return this
        }

        public fun optimizer(optimizer: Optimizer): Builder {
            this.optimizer = optimizer
            return this
        }

        public fun context(ctx: ExecutionContext): Builder {
            this.ctx = ctx
            return this
        }

        public fun build(): TrainingLoop {
            return TrainingLoop(
                model = requireNotNull(model) { "model must be set" },
                loss = requireNotNull(loss) { "loss must be set" },
                optimizer = requireNotNull(optimizer) { "optimizer must be set" },
                ctx = requireNotNull(ctx) { "context must be set" }
            )
        }
    }
}
