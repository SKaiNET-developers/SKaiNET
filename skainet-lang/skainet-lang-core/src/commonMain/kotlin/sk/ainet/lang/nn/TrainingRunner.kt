package sk.ainet.lang.nn

import sk.ainet.context.ExecutionContext
import sk.ainet.context.TrainingExecutionContext
import sk.ainet.lang.nn.loss.Loss
import sk.ainet.lang.nn.optim.Optimizer
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType

/**
 * Perform a single training step: forward, backward, optimizer step, and zero grad.
 *
 * The step ends with [TrainingExecutionContext.endStep], so the context does not keep the step's
 * intermediate tensors alive and a loop over this function does not grow in memory.
 *
 * @param model The neural network module to train.
 * @param loss The loss function to minimize.
 * @param optimizer The optimizer used to update model parameters.
 * @param ctx The execution context, which must support recording (TrainingExecutionContext).
 * @param x Input tensor.
 * @param y Target tensor.
 * @return The computed loss value tensor.
 */
public fun <T : DType, V> trainStep(
    model: Module<T, V>,
    loss: Loss,
    optimizer: Optimizer,
    ctx: ExecutionContext,
    x: Tensor<T, V>,
    y: Tensor<out DType, *>,
): Tensor<T, V> = trainStepObserved(model, loss, optimizer, ctx, x, y, afterBackward = null, afterUpdate = null)

/**
 * [trainStep] with two moments to look at the model: [afterBackward], when the gradients of this step are on
 * the parameters and the update has not happened, and [afterUpdate], when it has and the gradients are still
 * there. After the step the gradients are cleared, so nothing outside the step can see them.
 */
internal fun <T : DType, V> trainStepObserved(
    model: Module<T, V>,
    loss: Loss,
    optimizer: Optimizer,
    ctx: ExecutionContext,
    x: Tensor<T, V>,
    y: Tensor<out DType, *>,
    afterBackward: (() -> Unit)?,
    afterUpdate: (() -> Unit)?,
): Tensor<T, V> {
    require(ctx is TrainingExecutionContext) { 
        "Training requires a TrainingExecutionContext to record gradients. " +
        "Create one from your CPU context with skainet-compile-dag: " +
        "cpu.forTraining() in Kotlin, RecordingExecutionContext.forTraining(cpu) in Java."
    }

    // 1. Record forward pass and compute loss
    ctx.startRecording()
    val lossValue = try {
        val preds = model.forward(x, ctx)
        loss.forward(preds, y, ctx)
    } finally {
        ctx.stopRecording()
    }

    // 2. Backward pass to populate grads
    @Suppress("UNCHECKED_CAST")
    ctx.backward(
        targets = listOf(lossValue as Tensor<*, *>), 
        sources = model.trainableParameters().map { it.value as Tensor<*, *> }
    )

    // 3. Optimizer step & zero grad
    afterBackward?.invoke()
    optimizer.step(ctx)
    afterUpdate?.invoke()
    optimizer.zeroGrad()

    // 4. Release what the context recorded for this step (#1527)
    ctx.endStep()

    return lossValue
}
