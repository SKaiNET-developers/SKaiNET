@file:JvmName("Training")

package sk.ainet.java

import sk.ainet.context.ExecutionContext
import sk.ainet.context.Phase
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext

/**
 * The execution context a model is trained in, for Java.
 *
 * A plain context, such as the one from `SKaiNET.context()`, computes and forgets how it got there. Training
 * needs a context that records the operations of a step, so that gradients can be computed from them.
 *
 * ```java
 * ExecutionContext ctx = Training.context(SKaiNET.context());
 *
 * TrainingLoop loop = TrainingLoop.builder()
 *     .model(model)
 *     .loss(Losses.mse())
 *     .optimizer(Optimizers.adam(0.001))
 *     .context(ctx)
 *     .build();
 * ```
 */
public object Training {

    /**
     * A context for training that computes with the operations of [base]. It is in the training phase, so
     * layers such as dropout and batch normalization behave as they do while training. Use [base] itself to
     * run the trained model.
     *
     * @param base the context that computes, for example `SKaiNET.context()`.
     */
    @JvmStatic
    public fun context(base: ExecutionContext): ExecutionContext = DefaultGraphExecutionContext(
        baseOps = base.ops,
        phase = Phase.TRAIN,
        tensorDataFactory = base.tensorDataFactory,
        createTapeFactory = { _ -> DefaultGradientTape() },
    ).also { it.random = base.random }
}
