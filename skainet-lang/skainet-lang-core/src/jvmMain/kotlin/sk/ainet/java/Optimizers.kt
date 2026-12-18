@file:JvmName("Optimizers")

package sk.ainet.java

import sk.ainet.lang.nn.optim.*

/**
 * Java-friendly factory for optimizers.
 *
 * Example usage from Java:
 * ```java
 * Optimizer opt = Optimizers.adam(0.001);
 * Optimizer sgd = Optimizers.sgd(0.01, 0.9);
 * ```
 */
public object Optimizers {

    /**
     * Creates an Adam optimizer.
     *
     * @param lr Learning rate (default: 0.001)
     * @param beta1 First moment decay rate (default: 0.9)
     * @param beta2 Second moment decay rate (default: 0.999)
     * @param epsilon Numerical stability constant (default: 1e-8)
     * @param weightDecay Weight decay coefficient (default: 0.0)
     */
    @JvmStatic
    @JvmOverloads
    public fun adam(
        lr: Double = 0.001,
        beta1: Double = 0.9,
        beta2: Double = 0.999,
        epsilon: Double = 1e-8,
        weightDecay: Double = 0.0
    ): Optimizer = AdamOptimizer(lr, beta1, beta2, epsilon, weightDecay)

    /**
     * Creates an AdamW optimizer (Adam with decoupled weight decay).
     *
     * @param lr Learning rate (default: 0.001)
     * @param beta1 First moment decay rate (default: 0.9)
     * @param beta2 Second moment decay rate (default: 0.999)
     * @param epsilon Numerical stability constant (default: 1e-8)
     * @param weightDecay Weight decay coefficient (default: 0.01)
     */
    @JvmStatic
    @JvmOverloads
    public fun adamw(
        lr: Double = 0.001,
        beta1: Double = 0.9,
        beta2: Double = 0.999,
        epsilon: Double = 1e-8,
        weightDecay: Double = 0.01
    ): Optimizer = AdamOptimizer(lr, beta1, beta2, epsilon, weightDecay, decoupledWeightDecay = true)

    /**
     * Creates an SGD optimizer with optional momentum.
     *
     * @param lr Learning rate
     * @param momentum Momentum factor (default: 0.0)
     * @param weightDecay Weight decay coefficient (default: 0.0)
     */
    @JvmStatic
    @JvmOverloads
    public fun sgd(
        lr: Double,
        momentum: Double = 0.0,
        weightDecay: Double = 0.0
    ): Optimizer = SgdOptimizer(lr, momentum, weightDecay)

    /**
     * Creates an RMSProp optimizer.
     *
     * @param lr Learning rate (default: 0.01)
     * @param alpha Smoothing constant of the running average of squared gradients (default: 0.99)
     * @param epsilon Numerical stability constant (default: 1e-8)
     * @param momentum Momentum factor (default: 0.0)
     * @param weightDecay Weight decay coefficient (default: 0.0)
     */
    @JvmStatic
    @JvmOverloads
    public fun rmsprop(
        lr: Double = 0.01,
        alpha: Double = 0.99,
        epsilon: Double = 1e-8,
        momentum: Double = 0.0,
        weightDecay: Double = 0.0
    ): Optimizer = RmsPropOptimizer(lr, alpha, epsilon, momentum, weightDecay)

    /**
     * Creates a LaProp optimizer: Adam with the gradient divided by the root of its second moment
     * before the momentum is taken (Ziyin, Wang and Ueda, 2020).
     *
     * @param lr Learning rate (default: 4e-4)
     * @param beta1 Decay of the momentum (default: 0.9)
     * @param beta2 Decay of the running average of squared gradients (default: 0.999)
     * @param epsilon Numerical stability constant (default: 1e-15)
     * @param weightDecay Weight decay coefficient (default: 0.0)
     * @param decoupledWeightDecay Apply the decay to the weights (true, default) or add it to the gradient
     */
    @JvmStatic
    @JvmOverloads
    public fun laprop(
        lr: Double = 4e-4,
        beta1: Double = 0.9,
        beta2: Double = 0.999,
        epsilon: Double = 1e-15,
        weightDecay: Double = 0.0,
        decoupledWeightDecay: Boolean = true
    ): Optimizer = LaPropOptimizer(lr, beta1, beta2, epsilon, weightDecay, decoupledWeightDecay)

    /**
     * Creates an AdaGrad optimizer.
     *
     * @param lr Learning rate (default: 0.01)
     * @param lrDecay Learning-rate decay per step (default: 0.0)
     * @param initialAccumulatorValue Starting value of the sum of squared gradients (default: 0.0)
     * @param epsilon Numerical stability constant (default: 1e-10)
     * @param weightDecay Weight decay coefficient (default: 0.0)
     */
    @JvmStatic
    @JvmOverloads
    public fun adagrad(
        lr: Double = 0.01,
        lrDecay: Double = 0.0,
        initialAccumulatorValue: Double = 0.0,
        epsilon: Double = 1e-10,
        weightDecay: Double = 0.0
    ): Optimizer = AdaGradOptimizer(lr, lrDecay, initialAccumulatorValue, epsilon, weightDecay)

    /**
     * Creates an AdaDelta optimizer.
     *
     * @param lr Scale of the step; 1.0 is the method as published (default: 1.0)
     * @param rho Decay of the running averages (default: 0.9)
     * @param epsilon Numerical stability constant (default: 1e-6)
     * @param weightDecay Weight decay coefficient (default: 0.0)
     */
    @JvmStatic
    @JvmOverloads
    public fun adadelta(
        lr: Double = 1.0,
        rho: Double = 0.9,
        epsilon: Double = 1e-6,
        weightDecay: Double = 0.0
    ): Optimizer = AdaDeltaOptimizer(lr, rho, epsilon, weightDecay)

    /**
     * Creates an Adamax optimizer.
     *
     * @param lr Learning rate (default: 0.002)
     * @param beta1 Decay of the running average of the gradient (default: 0.9)
     * @param beta2 Decay of the running maximum (default: 0.999)
     * @param epsilon Numerical stability constant (default: 1e-8)
     * @param weightDecay Weight decay coefficient (default: 0.0)
     */
    @JvmStatic
    @JvmOverloads
    public fun adamax(
        lr: Double = 0.002,
        beta1: Double = 0.9,
        beta2: Double = 0.999,
        epsilon: Double = 1e-8,
        weightDecay: Double = 0.0
    ): Optimizer = AdamaxOptimizer(lr, beta1, beta2, epsilon, weightDecay)

    /**
     * Creates an FTRL-Proximal optimizer. Its L1 term sets weights to exactly zero.
     *
     * @param lr Learning rate (default: 0.001)
     * @param learningRatePower How the learning rate of a weight falls with its accumulated squared
     * gradients; at most 0 (default: -0.5)
     * @param initialAccumulatorValue Starting value of the accumulated squared gradients (default: 0.1)
     * @param l1 L1 penalty (default: 0.0)
     * @param l2 L2 penalty (default: 0.0)
     * @param beta Added to the denominator (default: 0.0)
     */
    @JvmStatic
    @JvmOverloads
    public fun ftrl(
        lr: Double = 0.001,
        learningRatePower: Double = -0.5,
        initialAccumulatorValue: Double = 0.1,
        l1: Double = 0.0,
        l2: Double = 0.0,
        beta: Double = 0.0
    ): Optimizer = FtrlOptimizer(lr, learningRatePower, initialAccumulatorValue, l1, l2, beta)
}
