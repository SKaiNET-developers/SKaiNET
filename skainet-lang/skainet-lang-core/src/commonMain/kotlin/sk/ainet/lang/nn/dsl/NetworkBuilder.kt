package sk.ainet.lang.nn.dsl

import sk.ainet.lang.nn.topology.requireRoleNames
import sk.ainet.lang.nn.activations.Activation
import sk.ainet.lang.nn.AvgPool1d
import sk.ainet.lang.nn.AvgPool2d
import sk.ainet.lang.nn.GlobalAvgPool2d
import sk.ainet.lang.nn.GlobalMaxPool2d
import sk.ainet.lang.nn.MaxPool1d
import sk.ainet.lang.nn.MaxPool3d
import sk.ainet.lang.nn.AvgPool3d
import sk.ainet.lang.nn.GlobalAvgPool3d
import sk.ainet.lang.nn.GlobalMaxPool3d
import sk.ainet.lang.nn.layers.RepeatVector
import sk.ainet.lang.nn.Conv1d
import sk.ainet.lang.nn.Cropping2d
import sk.ainet.lang.nn.ZeroPadding2d
import sk.ainet.lang.nn.Conv2d
import sk.ainet.lang.nn.Conv3d
import sk.ainet.lang.nn.Flatten
import sk.ainet.lang.nn.Gru
import sk.ainet.lang.nn.Input
import sk.ainet.lang.nn.Linear
import sk.ainet.lang.nn.MaxPool2d
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.PrecisionBoundary
import sk.ainet.lang.nn.Upsample2d
import sk.ainet.lang.nn.normalization.BatchNormalization
import sk.ainet.lang.nn.normalization.GroupNormalization
import sk.ainet.lang.nn.normalization.LayerNormalization
import sk.ainet.lang.nn.topology.Sequential
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.ConvShapeUtils
import sk.ainet.lang.tensor.ops.UpsampleMode
import sk.ainet.lang.types.DType
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.DefinitionContext
import sk.ainet.lang.tensor.dsl.TensorCreationScope
import sk.ainet.lang.nn.activations.Softmax
import kotlin.random.Random
import kotlin.reflect.KClass

// DSL Marker to restrict the DSL to its intended scope
@DslMarker
public annotation class NetworkDsl

/**
 * Generic network builder function that creates a neural network with specified data type and value type.
 *
 * @param T The data type (DType) - must extend DType (e.g., FP32, FP16, Int8, Int32, Ternary, Int4)
 * @param V The value type - must match the DType's native type:
 *   - FP32 → Float
 *   - FP16 → Float (promoted)
 *   - Int32 → Int
 *   - Int8 → Byte
 *   - Int4 → Byte (promoted)
 *   - Ternary → Byte (special case)
 * @param content The DSL content block that defines the network structure
 * @return A Module<T, V> representing the complete neural network
 *
 * Example usage:
 * ```kotlin
 * val fpNetwork = network<FP32, Float> {
 *     input(784)
 *     dense(128) { weights { shape -> CpuTensorFP32.random(shape) } }
 *     dense(10) { weights { shape -> CpuTensorFP32.random(shape) } }
 * }
 *
 * val intNetwork = network<Int8, Byte> {
 *     input(28)
 *     dense(16) { weights { shape -> CpuTensorInt8.ones(shape) } }
 * }
 * ```
 */
@NetworkDsl
public inline fun <reified T : DType, V> sequential(
    content: NeuralNetworkDsl<T, V>.() -> Unit
): Module<T, V> =
    NeuralNetworkDslImpl<T, V>(DefinitionContext(), T::class)
        .apply(content)
        .create()

/**
 * Overload that wires both tensor factory and ops from an ExecutionContext.
 */
public inline fun <reified T : DType, V> sequential(
    executionContext: ExecutionContext,
    content: NeuralNetworkDsl<T, V>.() -> Unit
): Module<T, V> =
    NeuralNetworkDslImpl<T, V>(executionContext, T::class)
        .apply(content)
        .create()

/**
 * Builds a model whose initial weights follow from [seed]: the same seed and the same layers give
 * the same weights on every run and every platform. Without a seed, the model takes one from the
 * random source of its context, which differs on every run unless the context is seeded.
 */
@NetworkDsl
public inline fun <reified T : DType, V> sequential(
    seed: Long,
    content: NeuralNetworkDsl<T, V>.() -> Unit
): Module<T, V> =
    NeuralNetworkDslImpl<T, V>(DefinitionContext(), T::class)
        .seeded(seed)
        .apply(content)
        .create()

/**
 * Builds a model on [executionContext] whose initial weights follow from [seed]: the same seed and
 * the same layers give the same weights on every run and every platform.
 */
@NetworkDsl
public inline fun <reified T : DType, V> sequential(
    executionContext: ExecutionContext,
    seed: Long,
    content: NeuralNetworkDsl<T, V>.() -> Unit
): Module<T, V> =
    NeuralNetworkDslImpl<T, V>(executionContext, T::class)
        .seeded(seed)
        .apply(content)
        .create()

@NetworkDsl
public interface NetworkDslItem {
    public val executionContext: ExecutionContext
}

/**
 * Core DSL interface for building neural networks with generic tensor types.
 * This interface provides a fluent API for constructing neural network architectures
 * with support for different data types and precision levels.
 *
 * @param T The data type (DType) that determines the precision and storage format
 * @param V The value type that corresponds to the native Kotlin type for the DType
 *
 * Type constraints ensure compatibility between DType and value type:
 * - T must extend DType to ensure valid tensor operations
 * - V should match the native type expected by the DType implementation
 *
 * Performance considerations:
 * - FP32/Float: Best accuracy, higher memory usage
 * - FP16/Float: Reduced memory, slightly lower accuracy
 * - Int8/Byte: Minimal memory, quantized operations
 * - Int32/Int: Integer operations, specific use cases
 */
@NetworkDsl
public interface NeuralNetworkDsl<T : DType, V> : NetworkDslItem {
    /**
     * The source of random numbers for the layer called [name] in this block. It follows from the
     * seed of the model and the path of the layer, so it is the same on every run of a seeded model
     * and does not depend on the other layers. A layer of the DSL draws its initial weights from the
     * source of its own name; a layer you add as an extension should do the same:
     *
     * ```kotlin
     * val weights = tensor { shape(vocabulary, width) { randn(std = 0.02f, random = random(name)) } }
     * ```
     */
    public fun random(name: String): kotlin.random.Random = executionContext.random(name)

    /**
     * Creates an input layer that defines the entry point for data into the network.
     *
     * @param inputSize The number of input features/dimensions
     * @param id Optional identifier for the layer (auto-generated if empty)
     * @param requiresGrad Whether the input requires gradients (default: false)
     */
    public fun input(inputSize: Int, id: String = "", requiresGrad: Boolean = false)

    /**
     * Declares a multi-dimensional input shape (per-sample, batch dimension excluded).
     *
     * Required when downstream spatial layers (conv, pool, upsample) need to feed
     * a `flatten()` -> `dense()` chain — without this, the DSL cannot know the
     * flattened feature count ahead of time.
     *
     * Example: `input(intArrayOf(1, 28, 28))` declares one-channel 28x28 images.
     *
     * @param inputShape Per-sample shape (e.g. `[channels, height, width]`)
     * @param id Optional identifier for the layer
     * @param requiresGrad Whether the input requires gradients (default: false)
     */
    public fun input(inputShape: IntArray, id: String = "", requiresGrad: Boolean = false): Unit =
        input(inputShape.fold(1) { a, b -> a * b }, id, requiresGrad)

    /**
     * Creates a flatten layer that reshapes multidimensional tensors into 1D.
     * Useful for transitioning from convolutional to dense layers.
     *
     * @param id Optional identifier for the layer
     * @param content Configuration block for flatten-specific parameters
     */
    public fun flatten(id: String = "", content: FLATTEN<T, V>.() -> Unit = {})

    /**
     * Creates a dense (fully connected) layer with specified output dimension.
     *
     * @param outputDimension The number of neurons/output features
     * @param id Optional identifier for the layer
     * @param content Configuration block for weights, bias, and activation
     */
    public fun dense(outputDimension: Int, id: String = "", content: DENSE<T, V>.() -> Unit = {})

    /**
     * Creates a dense layer without specifying output dimension (must be set in content block).
     *
     * @param id Optional identifier for the layer
     * @param content Configuration block where output dimension, weights, and bias are set
     */
    public fun dense(id: String = "", content: DENSE<T, V>.() -> Unit = {})

    /**
     * Creates a single-layer unidirectional GRU. Input `[batch, seq, features]` ->
     * output `[batch, seq, hiddenSize]`. Input feature size is inferred from the
     * preceding layer's output dimension.
     *
     * @param hiddenSize size of the GRU hidden state
     * @param id Optional identifier for the layer
     * @param content Configuration block (e.g. `trainable`)
     */
    public fun gru(hiddenSize: Int, id: String = "", content: GRU<T, V>.() -> Unit = {})

    /**
     * Creates a dense layer whose weights and computation use [dtype] while the network stays
     * in its own dtype: the layer's input is cast to [dtype] and its output cast back
     * (SKEEP-008, #1433). The cast is `TensorOps.convert`, which is differentiable between
     * floating-point dtypes, so the layer trains: gradients cross the boundary and are
     * rounded to [dtype] on the way in, as the forward values are.
     *
     * @param outputDimension The number of neurons/output features
     * @param dtype The dtype the layer's weights and computation use (e.g. `FP16`, `BF16`)
     * @param id Optional identifier for the layer
     * @param content Configuration block for weights, bias, and activation, typed in [dtype]
     */
    public fun <TLayer : DType> dense(
        outputDimension: Int,
        dtype: TLayer,
        id: String = "",
        content: DENSE<TLayer, V>.() -> Unit = {},
    )

    /**
     * Applies an activation function as a separate layer.
     *
     * @param id Optional identifier for the activation layer
     * @param activation Function that transforms tensor values (e.g., ReLU, Sigmoid)
     */
    public fun activation(id: String = "", activation: context(ExecutionContext) (Tensor<T, V>) -> Tensor<T, V>)

    /**
     * Applies a Softmax activation as a separate layer.
     *
     * @param dim Dimension along which softmax will be computed. Supports negative indexing.
     * @param id Optional identifier for the layer
     */
    public fun softmax(dim: Int = -1, id: String = "")

    /**
     * Creates a batch normalization layer for training stability and performance.
     * Normalizes the input across the batch dimension.
     *
     * @param numFeatures Number of features (channels)
     * @param eps Small value added to the denominator for numerical stability
     * @param momentum Momentum for running statistics update during training
     * @param affine Whether to learn affine parameters (gamma and beta)
     * @param id Optional identifier for the layer
     */
    public fun batchNorm(
        numFeatures: Int,
        eps: Double = 1e-5,
        momentum: Double = 0.1,
        affine: Boolean = true,
        id: String = ""
    )

    /**
     * Creates a group normalization layer - alternative normalization approach.
     * Normalizes the input by dividing channels into groups and normalizing within each group.
     *
     * @param numGroups Number of groups to divide the channels into
     * @param numChannels Number of channels in the input
     * @param eps Small value added to the denominator for numerical stability
     * @param affine Whether to learn affine parameters (gamma and beta)
     * @param id Optional identifier for the layer
     */
    public fun groupNorm(
        numGroups: Int,
        numChannels: Int,
        eps: Double = 1e-5,
        affine: Boolean = true,
        id: String = ""
    )

    /**
     * Creates a layer normalization layer - used in attention mechanisms.
     * Normalizes the input across the last dimension(s).
     *
     * @param normalizedShape The shape of the normalization (typically the last dimension(s))
     * @param eps Small value added to the denominator for numerical stability
     * @param elementwiseAffine Whether to learn elementwise affine parameters (gamma and beta)
     * @param id Optional identifier for the layer
     */
    public fun layerNorm(
        normalizedShape: IntArray,
        eps: Double = 1e-5,
        elementwiseAffine: Boolean = true,
        id: String = ""
    )

    /**
     * Creates a 2D convolutional layer for processing spatial data like images.
     *
     * @param outChannels Number of output channels/filters
     * @param kernelSize Size of the convolving kernel (height, width)
     * @param stride Stride of the convolution (default: 1, 1)
     * @param padding Padding added to all sides of the input (default: 0, 0)
     * @param dilation Spacing between kernel elements (default: 1, 1)
     * @param groups Number of groups for grouped convolution (default: 1)
     * @param bias Whether to add a learnable bias (default: true)
     * @param id Optional identifier for the layer
     * @param content Configuration block for weights and bias initialization
     */
    public fun conv2d(
        outChannels: Int,
        kernelSize: Pair<Int, Int>,
        stride: Pair<Int, Int> = 1 to 1,
        padding: Pair<Int, Int> = 0 to 0,
        dilation: Pair<Int, Int> = 1 to 1,
        groups: Int = 1,
        bias: Boolean = true,
        id: String = "",
        content: CONV2D<T, V>.() -> Unit = {}
    )

    /**
     * Creates a 2D convolutional layer with all parameters configured inside the DSL block.
     * Example:
     * conv2d("conv1") {
     *     outChannels = 16
     *     kernelSize(5)
     *     stride(1)
     *     padding(2)
     * }
     */
    public fun conv2d(
        id: String = "",
        content: CONV2D<T, V>.() -> Unit
    )

    /**
     * Creates a 2D max pooling layer for downsampling feature maps.
     *
     * @param kernelSize Size of the pooling window (height, width)
     * @param stride Stride of the pooling operation (default: same as kernelSize)
     * @param padding Padding added to all sides of the input (default: 0, 0)
     * @param id Optional identifier for the layer
     */
    public fun maxPool2d(
        kernelSize: Pair<Int, Int>,
        stride: Pair<Int, Int> = kernelSize,
        padding: Pair<Int, Int> = 0 to 0,
        id: String = ""
    )

    /**
     * Creates a 2D max pooling layer with all parameters configured inside the DSL block.
     * Example:
     * maxPool2d("pool1") {
     *     kernelSize(2)
     *     stride(2)
     *     padding(0)
     * }
     */
    public fun maxPool2d(
        id: String = "",
        content: MAXPOOL2D<T, V>.() -> Unit
    )

    /**
     * Creates a 2D upsampling layer for increasing spatial resolution.
     *
     * @param scale Upsampling factors for height and width
     * @param mode Interpolation mode (nearest default)
     * @param alignCorners Alignment flag for bilinear mode (ignored for nearest)
     * @param id Optional identifier for the layer
     */
    public fun upsample2d(
        scale: Pair<Int, Int> = 2 to 2,
        mode: UpsampleMode = UpsampleMode.Nearest,
        alignCorners: Boolean = false,
        id: String = ""
    )

    /**
     * Creates a 2D upsampling layer with parameters configured in the DSL block.
     */
    public fun upsample2d(
        id: String = "",
        content: UPSAMPLE2D<T, V>.() -> Unit
    )

    /**
     * Creates a 1D convolutional layer for processing sequence data.
     *
     * @param outChannels Number of output channels/filters
     * @param kernelSize Size of the convolving kernel
     * @param stride Stride of the convolution (default: 1)
     * @param padding Padding added to both sides of the input (default: 0)
     * @param dilation Spacing between kernel elements (default: 1)
     * @param groups Number of groups for grouped convolution (default: 1)
     * @param bias Whether to add a learnable bias (default: true)
     * @param id Optional identifier for the layer
     * @param content Configuration block for weights and bias initialization
     */
    public fun conv1d(
        outChannels: Int,
        kernelSize: Int,
        stride: Int = 1,
        padding: Int = 0,
        dilation: Int = 1,
        groups: Int = 1,
        bias: Boolean = true,
        id: String = "",
        content: CONV1D<T, V>.() -> Unit = {}
    )

    /**
     * Creates a 3D convolutional layer for processing volumetric data.
     *
     * @param outChannels Number of output channels/filters
     * @param kernelSize Size of the convolving kernel (depth, height, width)
     * @param stride Stride of the convolution (default: 1, 1, 1)
     * @param padding Padding added to all sides of the input (default: 0, 0, 0)
     * @param dilation Spacing between kernel elements (default: 1, 1, 1)
     * @param groups Number of groups for grouped convolution (default: 1)
     * @param bias Whether to add a learnable bias (default: true)
     * @param id Optional identifier for the layer
     * @param content Configuration block for weights and bias initialization
     */
    public fun conv3d(
        outChannels: Int,
        kernelSize: Triple<Int, Int, Int>,
        stride: Triple<Int, Int, Int> = Triple(1, 1, 1),
        padding: Triple<Int, Int, Int> = Triple(0, 0, 0),
        dilation: Triple<Int, Int, Int> = Triple(1, 1, 1),
        groups: Int = 1,
        bias: Boolean = true,
        id: String = "",
        content: CONV3D<T, V>.() -> Unit = {}
    )

    /**
     * Creates a 2D average pooling layer for downsampling feature maps.
     *
     * @param kernelSize Size of the pooling window (height, width)
     * @param stride Stride of the pooling operation (default: same as kernelSize)
     * @param padding Padding added to all sides of the input (default: 0, 0)
     * @param countIncludePad Whether to include padding in the average calculation (default: true)
     * @param id Optional identifier for the layer
     */
    public fun avgPool2d(
        kernelSize: Pair<Int, Int>,
        stride: Pair<Int, Int> = kernelSize,
        padding: Pair<Int, Int> = 0 to 0,
        countIncludePad: Boolean = true,
        id: String = ""
    )

    /**
     * Global average pooling: the mean of every channel over height and width. The result is
     * `[N, C]`, so a dense layer can follow without `flatten`.
     *
     * @param keepDims `true` keeps the result as `[N, C, 1, 1]`
     * @param id Optional identifier for the layer
     */
    public fun globalAvgPool2d(keepDims: Boolean = false, id: String = "")

    /**
     * Global max pooling: the maximum of every channel over height and width. The result is
     * `[N, C]`, so a dense layer can follow without `flatten`.
     *
     * @param keepDims `true` keeps the result as `[N, C, 1, 1]`
     * @param id Optional identifier for the layer
     */
    public fun globalMaxPool2d(keepDims: Boolean = false, id: String = "")

    /**
     * Max pooling over the last dimension of `[N, C, L]`.
     *
     * @param kernelSize Size of the pooling window
     * @param stride Stride of the pooling operation (default: same as kernelSize)
     * @param padding Padding added to both ends (default: 0)
     * @param id Optional identifier for the layer
     */
    public fun maxPool1d(kernelSize: Int, stride: Int = kernelSize, padding: Int = 0, id: String = "")

    /**
     * Average pooling over the last dimension of `[N, C, L]`.
     *
     * @param kernelSize Size of the pooling window
     * @param stride Stride of the pooling operation (default: same as kernelSize)
     * @param padding Zero padding added to both ends (default: 0)
     * @param countIncludePad Whether padding counts in the divisor (default: true)
     * @param id Optional identifier for the layer
     */
    public fun avgPool1d(
        kernelSize: Int,
        stride: Int = kernelSize,
        padding: Int = 0,
        countIncludePad: Boolean = true,
        id: String = ""
    )

    /**
     * Max pooling over depth, height and width of `[N, C, D, H, W]`.
     *
     * @param kernelSize Size of the pooling window as (depth, height, width)
     * @param stride Stride of the pooling operation (default: same as kernelSize)
     * @param padding Padding added to both sides (default: none)
     * @param id Optional identifier for the layer
     */
    public fun maxPool3d(
        kernelSize: Triple<Int, Int, Int>,
        stride: Triple<Int, Int, Int> = kernelSize,
        padding: Triple<Int, Int, Int> = Triple(0, 0, 0),
        id: String = ""
    )

    /**
     * Average pooling over depth, height and width of `[N, C, D, H, W]`.
     *
     * @param kernelSize Size of the pooling window as (depth, height, width)
     * @param stride Stride of the pooling operation (default: same as kernelSize)
     * @param padding Zero padding added to both sides (default: none)
     * @param countIncludePad Whether padding counts in the divisor (default: true)
     * @param id Optional identifier for the layer
     */
    public fun avgPool3d(
        kernelSize: Triple<Int, Int, Int>,
        stride: Triple<Int, Int, Int> = kernelSize,
        padding: Triple<Int, Int, Int> = Triple(0, 0, 0),
        countIncludePad: Boolean = true,
        id: String = ""
    )

    /**
     * Global average pooling: the mean of every channel over depth, height and width. The result
     * is `[N, C]`, so a dense layer can follow without `flatten`.
     *
     * @param keepDims `true` keeps the result as `[N, C, 1, 1, 1]`
     * @param id Optional identifier for the layer
     */
    public fun globalAvgPool3d(keepDims: Boolean = false, id: String = "")

    /**
     * Global max pooling: the maximum of every channel over depth, height and width. The result
     * is `[N, C]`, so a dense layer can follow without `flatten`.
     *
     * @param keepDims `true` keeps the result as `[N, C, 1, 1, 1]`
     * @param id Optional identifier for the layer
     */
    public fun globalMaxPool3d(keepDims: Boolean = false, id: String = "")

    /**
     * Repeats a vector [n] times: `[N, F]` becomes `[N, n, F]`.
     *
     * @param n Number of repetitions
     * @param id Optional identifier for the layer
     */
    public fun repeatVector(n: Int, id: String = "")

    /**
     * Adds a border of zeros to the two spatial dimensions of `[N, C, H, W]`.
     *
     * @param left zeros added to the left
     * @param right zeros added to the right
     * @param top zeros added to the top
     * @param bottom zeros added to the bottom
     * @param id Optional identifier for the layer
     */
    public fun zeroPadding2d(left: Int, right: Int, top: Int, bottom: Int, id: String = "")

    /** Adds a border of [padding] zeros on every side. */
    public fun zeroPadding2d(padding: Int, id: String = ""): Unit =
        zeroPadding2d(padding, padding, padding, padding, id)

    /**
     * Removes rows and columns from the border of `[N, C, H, W]`.
     *
     * @param left columns removed from the left
     * @param right columns removed from the right
     * @param top rows removed from the top
     * @param bottom rows removed from the bottom
     * @param id Optional identifier for the layer
     */
    public fun cropping2d(left: Int, right: Int, top: Int, bottom: Int, id: String = "")

    /** Removes [cropping] rows and columns from every side. */
    public fun cropping2d(cropping: Int, id: String = ""): Unit =
        cropping2d(cropping, cropping, cropping, cropping, id)

    // LLM / Transformer layers (embedding, rmsNorm, multiHeadAttention, swiGluFFN,
    // residual, xielu) have been moved to skainet-transformers llm-core module.

    /**
     * Groups layers into a sequential block for better organization.
     *
     * The block is named after its position, `sequential-<position>`, as an unnamed layer is. Use [stage] for a
     * name that stays when layers are added before it.
     *
     * @param content DSL block containing the sequence of layers
     */
    public fun sequential(content: NeuralNetworkDsl<T, V>.() -> Unit)

    /**
     * Creates a named stage/block within the network for modular design.
     *
     * @param id Identifier for the stage, unique within the surrounding block
     * @param content DSL block containing the layers within this stage
     */
    public fun stage(id: String, content: NeuralNetworkDsl<T, V>.() -> Unit)

    /**
     * A [stage] with roles, which say what the stage is: `stage("block.0", roles = setOf("block")) { ... }`.
     * `select(".block")` then finds it, whatever its name. See [sk.ainet.lang.nn.topology.select].
     *
     * @param roles each written in ASCII letters, digits and `_`, not starting with a digit
     * @throws IllegalArgumentException if a role is not written that way
     */
    public fun stage(id: String, roles: Set<String>, content: NeuralNetworkDsl<T, V>.() -> Unit)

    /**
     * Creates a stage whose layers all use [dtype] while the network stays in its own dtype:
     * the stage's input is cast to [dtype] and its output cast back (SKEEP-008, #1433).
     * The cast is `TensorOps.convert`, which is differentiable between floating-point dtypes,
     * so the stage trains: gradients cross the boundary and are rounded to [dtype] on the way
     * in, as the forward values are.
     *
     * @param id Identifier for the stage
     * @param dtype The dtype all layers in this stage use (e.g. `FP16`, `BF16`)
     * @param content DSL block containing the stage's layers, typed in [dtype]
     */
    public fun <TStage : DType> stage(
        id: String,
        dtype: TStage,
        content: NeuralNetworkDsl<TStage, V>.() -> Unit,
    )

    /** A [stage] in its own [dtype] with roles; see the other overload with roles. */
    public fun <TStage : DType> stage(
        id: String,
        dtype: TStage,
        roles: Set<String>,
        content: NeuralNetworkDsl<TStage, V>.() -> Unit,
    )
}

public interface WandBTensorValueContext<T : DType, V> {
    public val executionContext: ExecutionContext
    public val weightsShape: Shape
    public val biasShape: Shape

    public fun weights(initBlock: WeightsScope<T, V>.(Shape) -> Tensor<T, V>)
    public fun bias(initBlock: BiasScope<T, V>.(Shape) -> Tensor<T, V>)
}

@NetworkDsl
public interface DENSE<T : DType, V> : NetworkDslItem, WandBTensorValueContext<T, V> {
    public var activation: context(ExecutionContext) (Tensor<T, V>) -> Tensor<T, V>
    public var units: Int
    public var trainable: Boolean
}

@NetworkDsl
public interface CONV2D<T : DType, V> : NetworkDslItem, WandBTensorValueContext<T, V> {
    public var inChannels: Int
    public var outChannels: Int
    public var kernelSize: Pair<Int, Int>
    public var stride: Pair<Int, Int>
    public var padding: Pair<Int, Int>
    public var dilation: Pair<Int, Int>
    public var groups: Int
    public var bias: Boolean
    public var trainable: Boolean

    // Helper setters to allow concise Int-based configuration in DSL blocks
    public fun kernelSize(size: Int)
    public fun stride(size: Int)
    public fun padding(size: Int)
}

@NetworkDsl
public interface MAXPOOL2D<T : DType, V> : NetworkDslItem {
    public var kernelSize: Pair<Int, Int>
    public var stride: Pair<Int, Int>
    public var padding: Pair<Int, Int>

    // Helper setters to allow concise Int-based configuration in DSL blocks
    public fun kernelSize(size: Int)
    public fun stride(size: Int)
    public fun padding(size: Int)
}

@NetworkDsl
public interface UPSAMPLE2D<T : DType, V> : NetworkDslItem {
    public var scale: Pair<Int, Int>
    public var mode: UpsampleMode
    public var alignCorners: Boolean

    // Helper setter to allow concise Int-based configuration in DSL blocks
    public fun scale(factor: Int)
}

@NetworkDsl
public interface CONV1D<T : DType, V> : NetworkDslItem, WandBTensorValueContext<T, V> {
    public var inChannels: Int
    public var outChannels: Int
    public var kernelSize: Int
    public var stride: Int
    public var padding: Int
    public var dilation: Int
    public var groups: Int
    public var bias: Boolean
    public var trainable: Boolean
}

@NetworkDsl
public interface CONV3D<T : DType, V> : NetworkDslItem, WandBTensorValueContext<T, V> {
    public var inChannels: Int
    public var outChannels: Int
    public var kernelSize: Triple<Int, Int, Int>
    public var stride: Triple<Int, Int, Int>
    public var padding: Triple<Int, Int, Int>
    public var dilation: Triple<Int, Int, Int>
    public var groups: Int
    public var bias: Boolean
    public var trainable: Boolean

    // Helper setters to allow concise Int-based configuration in DSL blocks
    public fun kernelSize(size: Int)
    public fun stride(size: Int)
    public fun padding(size: Int)
}

// ATTENTION interface moved to skainet-transformers llm-core TransformerDsl.kt

@NetworkDsl
public interface AVGPOOL2D<T : DType, V> : NetworkDslItem {
    public var kernelSize: Pair<Int, Int>
    public var stride: Pair<Int, Int>
    public var padding: Pair<Int, Int>
    public var countIncludePad: Boolean

    // Helper setters to allow concise Int-based configuration in DSL blocks
    public fun kernelSize(size: Int)
    public fun stride(size: Int)
    public fun padding(size: Int)
}

/**
 * Scope for weights initialization with implicit shape context.
 */
@NetworkDsl
public interface WeightsScope<T : DType, V> : TensorCreationScope<T, V>

/**
 * Scope for bias initialization with implicit shape context.
 */
@NetworkDsl
public interface BiasScope<T : DType, V> : TensorCreationScope<T, V>

/**
 * Implementation of WeightsScope for weights initialization.
 */
public class WeightsScopeImpl<T : DType, V>(
    override val executionContext: ExecutionContext,
    override val shape: Shape,
    override val dtype: KClass<T>
) : WeightsScope<T, V> {
    /** Seeded by the model; `null` when the scope is used outside a model builder. */
    internal var random: Random? = null

    override val defaultRandom: Random get() = random ?: executionContext.random
}

/**
 * Implementation of BiasScope for bias initialization.
 */
public class BiasScopeImpl<T : DType, V>(
    override val executionContext: ExecutionContext,
    override val shape: Shape,
    override val dtype: KClass<T>,
) : BiasScope<T, V> {
    /** Seeded by the model; `null` when the scope is used outside a model builder. */
    internal var random: Random? = null

    override val defaultRandom: Random get() = random ?: executionContext.random
}

/** The seed of a layer's bias: another stream than its weights, which use the layer's seed itself. */
internal fun biasSeed(layerSeed: Long): Long = layerSeed xor 0x62696173L

@NetworkDsl
public interface FLATTEN<T : DType, V> : NetworkDslItem {
    public var startDim: Int
    public var endDim: Int
}

public fun getDefaultName(id: String, s: String, size: Int): String {
    if (id.isNotEmpty()) return id
    return "$s-$size"
}

public class FlattenImpl<T : DType, V>(
    override val executionContext: ExecutionContext,
    override var startDim: Int = 1,
    override var endDim: Int = -1,
    private val id: String,
) : FLATTEN<T, V> {
    public fun create(): Module<T, V> {
        return Flatten(startDim, endDim, id)
    }
}

/** DSL config handle for a [Gru] layer. */
public interface GRU<T : DType, V> : NetworkDslItem {
    public var trainable: Boolean
}

public class GruImpl<T : DType, V>(
    override val executionContext: ExecutionContext,
    private val inputSize: Int,
    private val hiddenSize: Int,
    internal val id: String,
    private val kClass: KClass<T>,
) : GRU<T, V> {
    override var trainable: Boolean = true

    /** Seed of the initial weights, drawn from the model by the builder. */
    internal var seed: Long = Random.nextLong()

    public fun create(): Gru<T, V> {
        require(inputSize > 0) { "Gru inputSize must be > 0 (declare an input shape before gru)." }
        require(hiddenSize > 0) { "Gru hiddenSize must be > 0." }
        val g = 3 * hiddenSize
        return Gru(
            inputSize = inputSize,
            hiddenSize = hiddenSize,
            name = id,
            initWeightIh = defaultWeights(executionContext, Shape(inputSize, g), kClass, mixSeed(seed, 0)),
            initWeightHh = defaultWeights(executionContext, Shape(hiddenSize, g), kClass, mixSeed(seed, 1)),
            initBiasIh = executionContext.placeholder(Shape(g), kClass),
            initBiasHh = executionContext.placeholder(Shape(g), kClass),
            trainable = trainable,
        )
    }
}

private fun <T : DType, V> createLinear(
    executionContext: ExecutionContext,
    inFeatures: Int,
    outFeatures: Int,
    id: String,
    kClass: KClass<T>,
    myInitWeights: Tensor<T, V>? = null,
    myInitBias: Tensor<T, V>? = null,
    trainable: Boolean = true
): Linear<T, V> {
    return when {
        myInitWeights != null && myInitBias != null ->
            Linear(
                inFeatures = inFeatures,
                outFeatures = outFeatures,
                name = id,
                initWeights = myInitWeights,
                initBias = myInitBias,
                trainable = trainable
            )

        myInitWeights == null && myInitBias != null -> {

            val safeWeights = executionContext.tensorDataFactory.placeholder<T, V>(Shape(outFeatures, inFeatures), kClass)
            val initW = executionContext.fromData(safeWeights, kClass)

            Linear(
                inFeatures = inFeatures,
                outFeatures = outFeatures,
                name = id,
                initWeights = initW,
                initBias = myInitBias,
                trainable = trainable
            )
        }

        myInitWeights != null && myInitBias == null -> {
            val safeBias = executionContext.tensorDataFactory.placeholder<T, V>(Shape(outFeatures), kClass)
            val initB = executionContext.fromData(safeBias, kClass)

            Linear(
                inFeatures = inFeatures,
                outFeatures = outFeatures,
                name = id,
                initWeights = myInitWeights,
                initBias = initB,
                trainable = trainable
            )
        }

        else -> {
            val safeWeights = executionContext.tensorDataFactory.placeholder<T, V>(Shape(outFeatures, inFeatures), kClass)
            val safeBias = executionContext.tensorDataFactory.placeholder<T, V>(Shape(outFeatures), kClass)
            val initW = executionContext.fromData(safeWeights, kClass)
            val initB = executionContext.fromData(safeBias, kClass)

            Linear(
                inFeatures = inFeatures,
                outFeatures = outFeatures,
                name = id,
                initWeights = initW,
                initBias = initB,
                trainable = trainable
            )
        }
    }
}


public class DenseImpl<T : DType, V>(
    override val executionContext: ExecutionContext,
    private val inputDimension: Int,
    private var _outputDimension: Int,
    internal val id: String,
    private val kClass: KClass<T>,

    ) : DENSE<T, V> {

    private var weightsValue: Tensor<T, V>? = null
    private var biasValue: Tensor<T, V>? = null
    private var _activation: context(ExecutionContext) (Tensor<T, V>) -> Tensor<T, V> = { tensor -> tensor }
    override var trainable: Boolean = true

    /** Seed of the initial weights, drawn from the model by the builder. */
    internal var seed: Long = Random.nextLong()

    // Expose the output dimension
    public val outputDimension: Int
        get() = _outputDimension

    // Shape context for the DSL
    override val weightsShape: Shape
        get() = Shape(_outputDimension, inputDimension)

    override val biasShape: Shape
        get() = Shape(_outputDimension)

    private var activationSet: Boolean = false

    public fun create(): List<Module<T, V>> {
        // Without a weights block the layer starts with Glorot uniform weights; the bias stays zero.
        val weights = weightsValue ?: defaultWeights(executionContext, weightsShape, kClass, seed)
        val bias = biasValue

        val linear = createLinear(
            inFeatures = inputDimension,
            outFeatures = _outputDimension,
            id = id,
            kClass = kClass,
            myInitWeights = weights,
            myInitBias = bias,
            executionContext = executionContext,
            trainable = trainable
        )

        // Build module list: always the linear layer, and optionally the activation if set inside dense{}
        val modules = mutableListOf<Module<T, V>>()
        modules += linear
        if (activationSet) {
            modules += Activation(_activation, getDefaultName("$id-activation", "activation", 0))
        }
        return modules
    }

    override var activation: context(ExecutionContext) (Tensor<T, V>) -> Tensor<T, V>
        get() = _activation
        set(value) {
            _activation = value
            activationSet = true
        }

    override var units: Int
        get() = _outputDimension
        set(value) {
            _outputDimension = value
        }


    override fun weights(initBlock: WeightsScope<T, V>.(Shape) -> Tensor<T, V>) {
        val scope = WeightsScopeImpl<T, V>(executionContext, weightsShape, kClass)
        scope.random = Random(seed)
        weightsValue = scope.initBlock(weightsShape)
    }

    override fun bias(initBlock: BiasScope<T, V>.(Shape) -> Tensor<T, V>) {
        val scope = BiasScopeImpl<T, V>(executionContext, biasShape, kClass)
        scope.random = Random(biasSeed(seed))
        biasValue = scope.initBlock(biasShape)
    }
}

public class Conv2dImpl<T : DType, V>(
    override val executionContext: ExecutionContext,
    initialInChannels: Int,
    initialOutChannels: Int,
    initialKernelSize: Pair<Int, Int>,
    initialStride: Pair<Int, Int>,
    initialPadding: Pair<Int, Int>,
    initialDilation: Pair<Int, Int>,
    initialGroups: Int,
    initialBias: Boolean,
    internal val id: String,
    private val kClass: KClass<T>,

    ) : CONV2D<T, V> {

    // Helper setters implementation
    override fun kernelSize(size: Int) { this.kernelSize = size to size }
    override fun stride(size: Int) { this.stride = size to size }
    override fun padding(size: Int) { this.padding = size to size }

    /** Seed of the initial weights, drawn from the model by the builder. */
    internal var seed: Long = Random.nextLong()
    private var weightsValue: Tensor<T, V>? = null
    private var biasValue: Tensor<T, V>? = null

    // Override mutable properties from CONV2D interface
    override var inChannels: Int = initialInChannels
    override var outChannels: Int = initialOutChannels
    override var kernelSize: Pair<Int, Int> = initialKernelSize
    override var stride: Pair<Int, Int> = initialStride
    override var padding: Pair<Int, Int> = initialPadding
    override var dilation: Pair<Int, Int> = initialDilation
    override var groups: Int = initialGroups
    override var bias: Boolean = initialBias
    override var trainable: Boolean = true

    // Shape context for the DSL
    override val weightsShape: Shape
        get() = Shape(intArrayOf(outChannels, inChannels, kernelSize.first, kernelSize.second))

    override val biasShape: Shape
        get() = Shape(intArrayOf(outChannels))

    public fun create(): Conv2d<T, V> {
        // Validate required fields
        require(outChannels > 0) { "Conv2d outChannels must be > 0. Set it in the DSL block." }
        require(kernelSize.first > 0 && kernelSize.second > 0) { "Conv2d kernelSize must be > 0. Set it in the DSL block." }
        require(inChannels > 0) { "Conv2d inChannels must be > 0 (set explicitly if not inferred)." }

        // Create default tensors if not provided
        val weights = weightsValue ?: defaultWeights(executionContext, weightsShape, kClass, seed)

        val biasParam = if (bias) {
            biasValue ?: executionContext.placeholder(biasShape, kClass)
        } else null

        return Conv2d(
            inChannels = inChannels,
            outChannels = outChannels,
            kernelSize = kernelSize,
            stride = stride,
            padding = padding,
            dilation = dilation,
            groups = groups,
            bias = bias,
            name = getDefaultName(id, "Conv2d", 0),
            initWeights = weights,
            initBias = biasParam,
            trainable = trainable
        )
    }

    override fun weights(initBlock: WeightsScope<T, V>.(Shape) -> Tensor<T, V>) {
        val scope = WeightsScopeImpl<T, V>(executionContext, weightsShape, kClass)
        scope.random = Random(seed)
        weightsValue = scope.initBlock(weightsShape)
    }

    override fun bias(initBlock: BiasScope<T, V>.(Shape) -> Tensor<T, V>) {
        val scope = BiasScopeImpl<T, V>(executionContext, biasShape, kClass)
        scope.random = Random(biasSeed(seed))
        biasValue = scope.initBlock(biasShape)
    }
}

public class MaxPool2dImpl<T : DType, V>(
    override val executionContext: ExecutionContext,
    initialKernelSize: Pair<Int, Int>,
    initialStride: Pair<Int, Int>,
    initialPadding: Pair<Int, Int>,
    private val id: String,
) : MAXPOOL2D<T, V> {

    // Helper setters implementation
    override fun kernelSize(size: Int) { this.kernelSize = size to size }
    override fun stride(size: Int) { this.stride = size to size }
    override fun padding(size: Int) { this.padding = size to size }

    override var kernelSize: Pair<Int, Int> = initialKernelSize
    override var stride: Pair<Int, Int> = initialStride
    override var padding: Pair<Int, Int> = initialPadding

    public fun create(): MaxPool2d<T, V> {
        require(kernelSize.first > 0 && kernelSize.second > 0) { "MaxPool2d kernelSize must be > 0. Set it in the DSL block." }
        require(stride.first > 0 && stride.second > 0) { "MaxPool2d stride must be > 0. Set it in the DSL block." }
        require(padding.first >= 0 && padding.second >= 0) { "MaxPool2d padding must be >= 0. Set it in the DSL block." }

        return MaxPool2d(
            kernelSize = kernelSize,
            stride = stride,
            padding = padding,
            name = getDefaultName(id, "MaxPool2d", 0)
        )
    }
}

public class Upsample2dImpl<T : DType, V>(
    override val executionContext: ExecutionContext,
    initialScale: Pair<Int, Int>,
    initialMode: UpsampleMode,
    initialAlignCorners: Boolean,
    private val id: String,
) : UPSAMPLE2D<T, V> {

    override var scale: Pair<Int, Int> = initialScale
    override var mode: UpsampleMode = initialMode
    override var alignCorners: Boolean = initialAlignCorners

    override fun scale(factor: Int) {
        this.scale = factor to factor
    }

    public fun create(): Upsample2d<T, V> {
        require(scale.first > 0 && scale.second > 0) { "Upsample2d scale must be > 0. Set it in the DSL block." }
        return Upsample2d(
            scale = scale,
            mode = mode,
            alignCorners = alignCorners,
            name = getDefaultName(id, "Upsample2d", 0)
        )
    }
}

public class Conv1dImpl<T : DType, V>(
    override val executionContext: ExecutionContext,
    initialInChannels: Int,
    initialOutChannels: Int,
    initialKernelSize: Int,
    initialStride: Int,
    initialPadding: Int,
    initialDilation: Int,
    initialGroups: Int,
    initialBias: Boolean,
    internal val id: String,
    private val kClass: KClass<T>,
) : CONV1D<T, V> {

    /** Seed of the initial weights, drawn from the model by the builder. */
    internal var seed: Long = Random.nextLong()
    private var weightsValue: Tensor<T, V>? = null
    private var biasValue: Tensor<T, V>? = null

    override var inChannels: Int = initialInChannels
    override var outChannels: Int = initialOutChannels
    override var kernelSize: Int = initialKernelSize
    override var stride: Int = initialStride
    override var padding: Int = initialPadding
    override var dilation: Int = initialDilation
    override var groups: Int = initialGroups
    override var bias: Boolean = initialBias
    override var trainable: Boolean = true

    override val weightsShape: Shape
        get() = Shape(intArrayOf(outChannels, inChannels / groups, kernelSize))

    override val biasShape: Shape
        get() = Shape(intArrayOf(outChannels))

    public fun create(): Conv1d<T, V> {
        require(outChannels > 0) { "Conv1d outChannels must be > 0." }
        require(kernelSize > 0) { "Conv1d kernelSize must be > 0." }
        require(inChannels > 0) { "Conv1d inChannels must be > 0." }

        val weights = weightsValue ?: defaultWeights(executionContext, weightsShape, kClass, seed)
        val biasParam = if (bias) biasValue ?: executionContext.placeholder(biasShape, kClass) else null

        return Conv1d(
            inChannels = inChannels,
            outChannels = outChannels,
            kernelSize = kernelSize,
            stride = stride,
            padding = padding,
            dilation = dilation,
            groups = groups,
            bias = bias,
            name = getDefaultName(id, "Conv1d", 0),
            initWeights = weights,
            initBias = biasParam,
            trainable = trainable
        )
    }

    override fun weights(initBlock: WeightsScope<T, V>.(Shape) -> Tensor<T, V>) {
        val scope = WeightsScopeImpl<T, V>(executionContext, weightsShape, kClass)
        scope.random = Random(seed)
        weightsValue = scope.initBlock(weightsShape)
    }

    override fun bias(initBlock: BiasScope<T, V>.(Shape) -> Tensor<T, V>) {
        val scope = BiasScopeImpl<T, V>(executionContext, biasShape, kClass)
        scope.random = Random(biasSeed(seed))
        biasValue = scope.initBlock(biasShape)
    }
}

public class Conv3dImpl<T : DType, V>(
    override val executionContext: ExecutionContext,
    initialInChannels: Int,
    initialOutChannels: Int,
    initialKernelSize: Triple<Int, Int, Int>,
    initialStride: Triple<Int, Int, Int>,
    initialPadding: Triple<Int, Int, Int>,
    initialDilation: Triple<Int, Int, Int>,
    initialGroups: Int,
    initialBias: Boolean,
    internal val id: String,
    private val kClass: KClass<T>,
) : CONV3D<T, V> {

    override fun kernelSize(size: Int) { this.kernelSize = Triple(size, size, size) }
    override fun stride(size: Int) { this.stride = Triple(size, size, size) }
    override fun padding(size: Int) { this.padding = Triple(size, size, size) }

    /** Seed of the initial weights, drawn from the model by the builder. */
    internal var seed: Long = Random.nextLong()
    private var weightsValue: Tensor<T, V>? = null
    private var biasValue: Tensor<T, V>? = null

    override var inChannels: Int = initialInChannels
    override var outChannels: Int = initialOutChannels
    override var kernelSize: Triple<Int, Int, Int> = initialKernelSize
    override var stride: Triple<Int, Int, Int> = initialStride
    override var padding: Triple<Int, Int, Int> = initialPadding
    override var dilation: Triple<Int, Int, Int> = initialDilation
    override var groups: Int = initialGroups
    override var bias: Boolean = initialBias
    override var trainable: Boolean = true

    override val weightsShape: Shape
        get() = Shape(intArrayOf(outChannels, inChannels / groups, kernelSize.first, kernelSize.second, kernelSize.third))

    override val biasShape: Shape
        get() = Shape(intArrayOf(outChannels))

    public fun create(): Conv3d<T, V> {
        require(outChannels > 0) { "Conv3d outChannels must be > 0." }
        require(kernelSize.first > 0 && kernelSize.second > 0 && kernelSize.third > 0) { "Conv3d kernelSize must be > 0." }
        require(inChannels > 0) { "Conv3d inChannels must be > 0." }

        val weights = weightsValue ?: defaultWeights(executionContext, weightsShape, kClass, seed)
        val biasParam = if (bias) biasValue ?: executionContext.placeholder(biasShape, kClass) else null

        return Conv3d(
            inChannels = inChannels,
            outChannels = outChannels,
            kernelSize = kernelSize,
            stride = stride,
            padding = padding,
            dilation = dilation,
            groups = groups,
            bias = bias,
            name = getDefaultName(id, "Conv3d", 0),
            initWeights = weights,
            initBias = biasParam,
            trainable = trainable
        )
    }

    override fun weights(initBlock: WeightsScope<T, V>.(Shape) -> Tensor<T, V>) {
        val scope = WeightsScopeImpl<T, V>(executionContext, weightsShape, kClass)
        scope.random = Random(seed)
        weightsValue = scope.initBlock(weightsShape)
    }

    override fun bias(initBlock: BiasScope<T, V>.(Shape) -> Tensor<T, V>) {
        val scope = BiasScopeImpl<T, V>(executionContext, biasShape, kClass)
        scope.random = Random(biasSeed(seed))
        biasValue = scope.initBlock(biasShape)
    }
}

public class AvgPool2dImpl<T : DType, V>(
    override val executionContext: ExecutionContext,
    initialKernelSize: Pair<Int, Int>,
    initialStride: Pair<Int, Int>,
    initialPadding: Pair<Int, Int>,
    initialCountIncludePad: Boolean,
    private val id: String,
) : AVGPOOL2D<T, V> {

    override fun kernelSize(size: Int) { this.kernelSize = size to size }
    override fun stride(size: Int) { this.stride = size to size }
    override fun padding(size: Int) { this.padding = size to size }

    override var kernelSize: Pair<Int, Int> = initialKernelSize
    override var stride: Pair<Int, Int> = initialStride
    override var padding: Pair<Int, Int> = initialPadding
    override var countIncludePad: Boolean = initialCountIncludePad

    public fun create(): AvgPool2d<T, V> {
        require(kernelSize.first > 0 && kernelSize.second > 0) { "AvgPool2d kernelSize must be > 0." }
        require(stride.first > 0 && stride.second > 0) { "AvgPool2d stride must be > 0." }
        require(padding.first >= 0 && padding.second >= 0) { "AvgPool2d padding must be >= 0." }

        return AvgPool2d(
            kernelSize = kernelSize,
            stride = stride,
            padding = padding,
            countIncludePad = countIncludePad,
            name = getDefaultName(id, "AvgPool2d", 0)
        )
    }
}

// AttentionImpl moved to skainet-transformers llm-core TransformerDsl.kt

// Stage implementation
/**
 * Computes the flattened-feature dimension for `flatten(startDim, endDim)` given a
 * known per-sample shape (batch dimension excluded).
 *
 * Tensor shape is conceptually `[batch] + currentShape`. `startDim`/`endDim` follow
 * PyTorch semantics on that full tensor shape and may be negative. Returns `null`
 * when the span doesn't include any per-sample dimension (e.g. flatten only over
 * the batch axis), which leaves the dense feature dimension unchanged.
 */
/**
 * Per-sample shape produced by a `MaxPool2d`/`AvgPool2d` given the layer's kernel/stride/padding.
 * Returns `null` when the input shape is unknown or not rank-3 `(C, H, W)`.
 */
internal fun pool2dNextShape(
    currentShape: IntArray?,
    kernelSize: Pair<Int, Int>,
    stride: Pair<Int, Int>,
    padding: Pair<Int, Int>
): IntArray? {
    val shape = currentShape ?: return null
    if (shape.size != 3) return null
    val out = ConvShapeUtils.pool2dOutputShape(
        intArrayOf(1, shape[0], shape[1], shape[2]),
        kernelSize, stride, padding
    )
    return intArrayOf(out[1], out[2], out[3])
}

/**
 * Per-sample shape after padding (positive amounts) or cropping (negative amounts) of height
 * and width. Returns `null` when the input shape is unknown or not rank-3 `(C, H, W)`.
 */
internal fun resized2dNextShape(currentShape: IntArray?, height: Int, width: Int): IntArray? {
    val shape = currentShape ?: return null
    if (shape.size != 3) return null
    return intArrayOf(shape[0], shape[1] + height, shape[2] + width)
}

/**
 * Per-sample shape after global pooling: `(C)`, or `(C, 1, 1)` when the dimensions are kept.
 * Returns `null` when the input shape is unknown or not rank-3 `(C, H, W)`.
 */
internal fun globalPool2dNextShape(currentShape: IntArray?, keepDims: Boolean): IntArray? {
    val shape = currentShape ?: return null
    if (shape.size != 3) return null
    return if (keepDims) intArrayOf(shape[0], 1, 1) else intArrayOf(shape[0])
}

/**
 * Per-sample shape after 3D pooling. Returns `null` when the input shape is unknown or not
 * rank-4 `(C, D, H, W)`.
 */
internal fun pool3dNextShape(
    currentShape: IntArray?,
    kernelSize: Triple<Int, Int, Int>,
    stride: Triple<Int, Int, Int>,
    padding: Triple<Int, Int, Int>,
): IntArray? {
    val shape = currentShape ?: return null
    if (shape.size != 4) return null
    fun axis(size: Int, kernel: Int, step: Int, pad: Int) = (size + 2 * pad - kernel) / step + 1
    return intArrayOf(
        shape[0],
        axis(shape[1], kernelSize.first, stride.first, padding.first),
        axis(shape[2], kernelSize.second, stride.second, padding.second),
        axis(shape[3], kernelSize.third, stride.third, padding.third),
    )
}

/**
 * Per-sample shape after global 3D pooling. Returns `null` when the input shape is unknown or
 * not rank-4 `(C, D, H, W)`.
 */
internal fun globalPool3dNextShape(currentShape: IntArray?, keepDims: Boolean): IntArray? {
    val shape = currentShape ?: return null
    if (shape.size != 4) return null
    return if (keepDims) intArrayOf(shape[0], 1, 1, 1) else intArrayOf(shape[0])
}

/**
 * Per-sample shape after 1D pooling. Returns `null` when the input shape is unknown or not
 * rank-2 `(C, L)`.
 */
internal fun pool1dNextShape(currentShape: IntArray?, kernelSize: Int, stride: Int, padding: Int): IntArray? {
    val shape = currentShape ?: return null
    if (shape.size != 2) return null
    return intArrayOf(shape[0], (shape[1] + 2 * padding - kernelSize) / stride + 1)
}

/**
 * Per-sample shape produced by `Upsample2d` given the scale factors.
 * Returns `null` when the input shape is unknown or not rank-3 `(C, H, W)`.
 */
internal fun upsample2dNextShape(currentShape: IntArray?, scale: Pair<Int, Int>): IntArray? {
    val shape = currentShape ?: return null
    if (shape.size != 3) return null
    val out = ConvShapeUtils.upsample2dOutputShape(
        intArrayOf(1, shape[0], shape[1], shape[2]),
        scale
    )
    return intArrayOf(out[1], out[2], out[3])
}

/**
 * Per-sample shape produced by Conv1d given the layer's kernel/stride/padding/dilation.
 * Returns `null` when the input shape is unknown or not rank-2 `(C_in, L)`.
 */
internal fun Conv1dImpl<*, *>.nextShapeFor(currentShape: IntArray?): IntArray? {
    val shape = currentShape ?: return null
    if (shape.size != 2) return null
    val out = ConvShapeUtils.conv1dOutputShape(
        intArrayOf(1, shape[0], shape[1]),
        intArrayOf(outChannels, inChannels / groups, kernelSize),
        stride, padding, dilation
    )
    return intArrayOf(out[1], out[2])
}

/**
 * Per-sample shape produced by Conv2d given the layer's kernel/stride/padding/dilation.
 * Returns `null` when the input shape is unknown or not rank-3 `(C_in, H, W)`.
 */
internal fun Conv2dImpl<*, *>.nextShapeFor(currentShape: IntArray?): IntArray? {
    val shape = currentShape ?: return null
    if (shape.size != 3) return null
    val out = ConvShapeUtils.conv2dOutputShape(
        intArrayOf(1, shape[0], shape[1], shape[2]),
        intArrayOf(outChannels, inChannels / groups, kernelSize.first, kernelSize.second),
        stride, padding, dilation
    )
    return intArrayOf(out[1], out[2], out[3])
}

/**
 * Per-sample shape produced by Conv3d given the layer's kernel/stride/padding/dilation.
 * Returns `null` when the input shape is unknown or not rank-4 `(C_in, D, H, W)`.
 */
internal fun Conv3dImpl<*, *>.nextShapeFor(currentShape: IntArray?): IntArray? {
    val shape = currentShape ?: return null
    if (shape.size != 4) return null
    val out = ConvShapeUtils.conv3dOutputShape(
        intArrayOf(1, shape[0], shape[1], shape[2], shape[3]),
        intArrayOf(outChannels, inChannels / groups, kernelSize.first, kernelSize.second, kernelSize.third),
        stride, padding, dilation
    )
    return intArrayOf(out[1], out[2], out[3], out[4])
}

internal fun flattenedDimensionFor(currentShape: IntArray, startDim: Int, endDim: Int): Int? {
    val tensorRank = currentShape.size + 1
    val sd = if (startDim < 0) tensorRank + startDim else startDim
    val ed = if (endDim < 0) tensorRank + endDim else endDim
    require(sd in 0 until tensorRank && ed in 0 until tensorRank && sd <= ed) {
        "Invalid flatten range startDim=$startDim, endDim=$endDim for tensor rank $tensorRank"
    }
    val perSampleStart = (sd - 1).coerceAtLeast(0)
    val perSampleEndInclusive = ed - 1
    if (perSampleEndInclusive < 0 || perSampleStart > perSampleEndInclusive) return null
    var product = 1
    for (i in perSampleStart..perSampleEndInclusive) product *= currentShape[i]
    return product
}

public class StageImpl<T : DType, V>(
    override val executionContext: ExecutionContext,
    private val id: String,
    public val kClass: KClass<T>
) : NeuralNetworkDsl<T, V> {
    public val modules: MutableList<Module<T, V>> = mutableListOf<Module<T, V>>()
    public var lastDimension: Int = 0
    public var inputDimension: Int = 0
    /** Per-sample shape (batch excluded) tracked through spatial layers; `null` if unknown. */
    public var currentShape: IntArray? = null

    /** The seeds of the model this block belongs to; the enclosing builder passes its own. */
    internal var seeds: ParameterSeeds = ParameterSeeds { executionContext.random.nextLong() }

    /** The path of this block inside its model, ending in "."; empty for the model itself. */
    internal var path: String = ""

    override fun random(name: String): kotlin.random.Random = kotlin.random.Random(seeds.of(path + name))

    public fun create(): Module<T, V> {
        requireUniqueNames(id, modules)
        return Sequential(*modules.toTypedArray(), name = id)
    }

    override fun input(inputSize: Int, id: String, requiresGrad: Boolean) {
        lastDimension = inputSize
        currentShape = intArrayOf(inputSize)
        modules.add(Input(name = getDefaultName(id, "Input", modules.size), requiresGrad = requiresGrad))
    }

    override fun input(inputShape: IntArray, id: String, requiresGrad: Boolean) {
        require(inputShape.isNotEmpty()) { "input(inputShape) requires at least one dimension" }
        currentShape = inputShape.copyOf()
        lastDimension = inputShape.fold(1) { a, b -> a * b }
        modules.add(Input(name = getDefaultName(id, "Input", modules.size), requiresGrad = requiresGrad))
    }

    override fun flatten(id: String, content: FLATTEN<T, V>.() -> Unit) {
        val impl = FlattenImpl<T, V>(
            executionContext,
            id = getDefaultName(id, "flatten", modules.size)
        )
        impl.content()
        modules += impl.create()
        val shape = currentShape
        val inferred = if (shape != null) flattenedDimensionFor(shape, impl.startDim, impl.endDim) else null
        if (inferred != null) {
            lastDimension = inferred
            currentShape = intArrayOf(inferred)
        }
        // If we couldn't infer (no input shape declared), leave lastDimension untouched.
        // A subsequent dense() will surface the missing dimension as a clear error.
    }

    override fun dense(outputDimension: Int, id: String, content: DENSE<T, V>.() -> Unit) {
        val inputDimension = lastDimension
        lastDimension = outputDimension
        currentShape = intArrayOf(outputDimension)
        val impl = DenseImpl<T, V>(
            executionContext,
            inputDimension = inputDimension,
            _outputDimension = outputDimension,
            id = getDefaultName(id, "linear", modules.size),
            kClass = kClass,
        )
        impl.seed = seeds.of(path + impl.id)
        impl.content()
        // dense layer consists of linear module and activation function module (2 modules)
        modules += impl.create()
    }

    override fun dense(id: String, content: DENSE<T, V>.() -> Unit) {
        // This version of dense requires units to be specified in the content block
        val impl = DenseImpl<T, V>(
            executionContext,
            inputDimension = lastDimension,
            _outputDimension = 0, // Will be set in content block via units property
            id = getDefaultName(id, "linear", modules.size),
            kClass = kClass
        )
        impl.seed = seeds.of(path + impl.id)
        impl.content()
        // Update lastDimension based on the units set in the content block
        lastDimension = impl.outputDimension
        currentShape = intArrayOf(impl.outputDimension)
        // dense layer consists of linear module and activation function module (2 modules)
        modules += impl.create()
    }

    override fun gru(hiddenSize: Int, id: String, content: GRU<T, V>.() -> Unit) {
        val inputSize = lastDimension
        lastDimension = hiddenSize
        currentShape = intArrayOf(hiddenSize)
        val impl = GruImpl<T, V>(
            executionContext,
            inputSize = inputSize,
            hiddenSize = hiddenSize,
            id = getDefaultName(id, "gru", modules.size),
            kClass = kClass,
        )
        impl.seed = seeds.of(path + impl.id)
        impl.content()
        modules += impl.create()
    }

    override fun activation(id: String, activation: context(ExecutionContext) (Tensor<T, V>) -> Tensor<T, V>) {
        modules += Activation(activation, getDefaultName(id, "activation", modules.size))
    }

    override fun sequential(content: NeuralNetworkDsl<T, V>.() -> Unit) {
        val sequentialImpl = NeuralNetworkDslImpl<T, V>(executionContext, kClass)
        sequentialImpl.seeds = seeds
        sequentialImpl.path = path + getDefaultName("", "sequential", modules.size) + "."
        sequentialImpl.lastDimension = lastDimension
        sequentialImpl.currentShape = currentShape?.copyOf()
        sequentialImpl.content()
        lastDimension = sequentialImpl.lastDimension
        currentShape = sequentialImpl.currentShape?.copyOf()
        modules += sequentialImpl.create(getDefaultName("", "sequential", modules.size))
    }

    override fun stage(id: String, content: NeuralNetworkDsl<T, V>.() -> Unit): Unit = stage(id, emptySet(), content)

    override fun stage(id: String, roles: Set<String>, content: NeuralNetworkDsl<T, V>.() -> Unit) {
        requireRoleNames(roles, id)
        val stageImpl = StageImpl<T, V>(executionContext, id, kClass)
        stageImpl.seeds = seeds
        stageImpl.path = path + id + "."
        stageImpl.lastDimension = lastDimension
        stageImpl.currentShape = currentShape?.copyOf()
        stageImpl.content()
        lastDimension = stageImpl.lastDimension
        currentShape = stageImpl.currentShape?.copyOf()
        modules += stageImpl.create().also { (it as Sequential<T, V>).roles = roles.toSet() }
    }

    override fun <TLayer : DType> dense(
        outputDimension: Int,
        dtype: TLayer,
        id: String,
        content: DENSE<TLayer, V>.() -> Unit,
    ) {
        val inputDimension = lastDimension
        lastDimension = outputDimension
        currentShape = intArrayOf(outputDimension)
        val layerName = getDefaultName(id, "linear", modules.size)
        val impl = DenseImpl<TLayer, V>(
            executionContext,
            inputDimension = inputDimension,
            _outputDimension = outputDimension,
            id = layerName,
            kClass = dtype.witnessOf(),
        )
        impl.seed = seeds.of(path + impl.id)
        impl.content()
        val innerModules = impl.create()
        val inner = if (innerModules.size == 1) innerModules[0] else Sequential(*innerModules.toTypedArray(), name = layerName)
        modules += PrecisionBoundary(
            name = layerName,
            inner = inner,
            innerType = dtype,
            outerType = dtypeInstanceOf(kClass),
        )
    }

    override fun <TStage : DType> stage(
        id: String,
        dtype: TStage,
        content: NeuralNetworkDsl<TStage, V>.() -> Unit,
    ): Unit = stage(id, dtype, emptySet(), content)

    override fun <TStage : DType> stage(
        id: String,
        dtype: TStage,
        roles: Set<String>,
        content: NeuralNetworkDsl<TStage, V>.() -> Unit,
    ) {
        requireRoleNames(roles, id)
        val stageImpl = StageImpl<TStage, V>(executionContext, id, dtype.witnessOf())
        stageImpl.seeds = seeds
        stageImpl.path = path + id + "."
        stageImpl.lastDimension = lastDimension
        stageImpl.currentShape = currentShape?.copyOf()
        stageImpl.content()
        lastDimension = stageImpl.lastDimension
        currentShape = stageImpl.currentShape?.copyOf()
        modules += PrecisionBoundary(
            name = id,
            inner = stageImpl.create(),
            innerType = dtype,
            outerType = dtypeInstanceOf(kClass),
        ).also { it.roles = roles.toSet() }
    }

    override fun batchNorm(
        numFeatures: Int,
        eps: Double,
        momentum: Double,
        affine: Boolean,
        id: String
    ) {
        modules.add(
            BatchNormalization(
                numFeatures = numFeatures,
                eps = eps,
                momentum = momentum,
                affine = affine,
                name = getDefaultName(id, "BatchNorm", modules.size),
                dtype = kClass
            )
        )
    }

    override fun groupNorm(
        numGroups: Int,
        numChannels: Int,
        eps: Double,
        affine: Boolean,
        id: String
    ) {
        modules.add(
            GroupNormalization(
                numGroups = numGroups,
                numChannels = numChannels,
                eps = eps,
                affine = affine,
                name = getDefaultName(id, "GroupNorm", modules.size),
                dtype = kClass
            )
        )
    }

    override fun layerNorm(
        normalizedShape: IntArray,
        eps: Double,
        elementwiseAffine: Boolean,
        id: String
    ) {
        modules.add(
            LayerNormalization(
                normalizedShape = normalizedShape,
                eps = eps,
                elementwiseAffine = elementwiseAffine,
                name = getDefaultName(id, "LayerNorm", modules.size),
                dtype = kClass
            )
        )
    }

    override fun conv2d(
        outChannels: Int,
        kernelSize: Pair<Int, Int>,
        stride: Pair<Int, Int>,
        padding: Pair<Int, Int>,
        dilation: Pair<Int, Int>,
        groups: Int,
        bias: Boolean,
        id: String,
        content: CONV2D<T, V>.() -> Unit
    ) {
        // Create Conv2dImpl with default inChannels=1, can be modified via DSL
        val conv2dImpl = Conv2dImpl<T, V>(
            executionContext,
            initialInChannels = currentShape?.takeIf { it.size == 3 }?.get(0) ?: 1,
            initialOutChannels = outChannels,
            initialKernelSize = kernelSize,
            initialStride = stride,
            initialPadding = padding,
            initialDilation = dilation,
            initialGroups = groups,
            initialBias = bias,
            id = getDefaultName(id, "Conv2d", modules.size),
            kClass = kClass
        )
        conv2dImpl.seed = seeds.of(path + conv2dImpl.id)

        // Apply the content block to configure the layer
        conv2dImpl.content()

        // Create and add the Conv2d module
        modules.add(conv2dImpl.create())
        currentShape = conv2dImpl.nextShapeFor(currentShape)
    }

    override fun conv2d(
        id: String,
        content: CONV2D<T, V>.() -> Unit
    ) {
        val conv2dImpl = Conv2dImpl<T, V>(
            executionContext = executionContext,
            initialInChannels = currentShape?.takeIf { it.size == 3 }?.get(0) ?: 1,
            initialOutChannels = 1,
            initialKernelSize = 1 to 1,
            initialStride = 1 to 1,
            initialPadding = 0 to 0,
            initialDilation = 1 to 1,
            initialGroups = 1,
            initialBias = true,
            id = getDefaultName(id, "Conv2d", modules.size),
            kClass = kClass
        )
        conv2dImpl.seed = seeds.of(path + conv2dImpl.id)
        conv2dImpl.content()
        modules.add(conv2dImpl.create())
        currentShape = conv2dImpl.nextShapeFor(currentShape)
    }


    override fun maxPool2d(
        kernelSize: Pair<Int, Int>,
        stride: Pair<Int, Int>,
        padding: Pair<Int, Int>,
        id: String
    ) {
        modules += MaxPool2d(
            kernelSize = kernelSize,
            stride = stride,
            padding = padding,
            name = getDefaultName(id, "MaxPool2d", modules.size)
        )
        currentShape = pool2dNextShape(currentShape, kernelSize, stride, padding)
    }

    override fun maxPool2d(
        id: String,
        content: MAXPOOL2D<T, V>.() -> Unit
    ) {
        val impl = MaxPool2dImpl<T, V>(
            executionContext = executionContext,
            initialKernelSize = 1 to 1,
            initialStride = 1 to 1,
            initialPadding = 0 to 0,
            id = getDefaultName(id, "MaxPool2d", modules.size)
        )
        impl.content()
        modules += impl.create()
        currentShape = pool2dNextShape(currentShape, impl.kernelSize, impl.stride, impl.padding)
    }

    override fun upsample2d(
        scale: Pair<Int, Int>,
        mode: UpsampleMode,
        alignCorners: Boolean,
        id: String
    ) {
        modules += Upsample2d(
            scale = scale,
            mode = mode,
            alignCorners = alignCorners,
            name = getDefaultName(id, "Upsample2d", modules.size)
        )
        currentShape = upsample2dNextShape(currentShape, scale)
    }

    override fun upsample2d(id: String, content: UPSAMPLE2D<T, V>.() -> Unit) {
        val impl = Upsample2dImpl<T, V>(
            executionContext = executionContext,
            initialScale = 2 to 2,
            initialMode = UpsampleMode.Nearest,
            initialAlignCorners = false,
            id = getDefaultName(id, "Upsample2d", modules.size)
        )
        impl.content()
        modules += impl.create()
        currentShape = upsample2dNextShape(currentShape, impl.scale)
    }

    override fun conv1d(
        outChannels: Int,
        kernelSize: Int,
        stride: Int,
        padding: Int,
        dilation: Int,
        groups: Int,
        bias: Boolean,
        id: String,
        content: CONV1D<T, V>.() -> Unit
    ) {
        val conv1dImpl = Conv1dImpl<T, V>(
            executionContext = executionContext,
            initialInChannels = currentShape?.takeIf { it.size == 2 }?.get(0) ?: 1,
            initialOutChannels = outChannels,
            initialKernelSize = kernelSize,
            initialStride = stride,
            initialPadding = padding,
            initialDilation = dilation,
            initialGroups = groups,
            initialBias = bias,
            id = getDefaultName(id, "Conv1d", modules.size),
            kClass = kClass
        )
        conv1dImpl.seed = seeds.of(path + conv1dImpl.id)
        conv1dImpl.content()
        modules.add(conv1dImpl.create())
        currentShape = conv1dImpl.nextShapeFor(currentShape)
    }

    override fun conv3d(
        outChannels: Int,
        kernelSize: Triple<Int, Int, Int>,
        stride: Triple<Int, Int, Int>,
        padding: Triple<Int, Int, Int>,
        dilation: Triple<Int, Int, Int>,
        groups: Int,
        bias: Boolean,
        id: String,
        content: CONV3D<T, V>.() -> Unit
    ) {
        val conv3dImpl = Conv3dImpl<T, V>(
            executionContext = executionContext,
            initialInChannels = currentShape?.takeIf { it.size == 4 }?.get(0) ?: 1,
            initialOutChannels = outChannels,
            initialKernelSize = kernelSize,
            initialStride = stride,
            initialPadding = padding,
            initialDilation = dilation,
            initialGroups = groups,
            initialBias = bias,
            id = getDefaultName(id, "Conv3d", modules.size),
            kClass = kClass
        )
        conv3dImpl.seed = seeds.of(path + conv3dImpl.id)
        conv3dImpl.content()
        modules.add(conv3dImpl.create())
        currentShape = conv3dImpl.nextShapeFor(currentShape)
    }

    override fun avgPool2d(
        kernelSize: Pair<Int, Int>,
        stride: Pair<Int, Int>,
        padding: Pair<Int, Int>,
        countIncludePad: Boolean,
        id: String
    ) {
        modules += AvgPool2d(
            kernelSize = kernelSize,
            stride = stride,
            padding = padding,
            countIncludePad = countIncludePad,
            name = getDefaultName(id, "AvgPool2d", modules.size)
        )
        currentShape = pool2dNextShape(currentShape, kernelSize, stride, padding)
    }

    override fun zeroPadding2d(left: Int, right: Int, top: Int, bottom: Int, id: String) {
        modules += ZeroPadding2d(left, right, top, bottom, getDefaultName(id, "ZeroPadding2d", modules.size))
        currentShape = resized2dNextShape(currentShape, top + bottom, left + right)
    }

    override fun cropping2d(left: Int, right: Int, top: Int, bottom: Int, id: String) {
        modules += Cropping2d(left, right, top, bottom, getDefaultName(id, "Cropping2d", modules.size))
        currentShape = resized2dNextShape(currentShape, -(top + bottom), -(left + right))
    }

    override fun globalAvgPool2d(keepDims: Boolean, id: String) {
        modules += GlobalAvgPool2d(keepDims, getDefaultName(id, "GlobalAvgPool2d", modules.size))
        currentShape = globalPool2dNextShape(currentShape, keepDims)
        // A dense layer may follow without flatten: its input size is the channel count.
        currentShape?.singleOrNull()?.let { lastDimension = it }
    }

    override fun globalMaxPool2d(keepDims: Boolean, id: String) {
        modules += GlobalMaxPool2d(keepDims, getDefaultName(id, "GlobalMaxPool2d", modules.size))
        currentShape = globalPool2dNextShape(currentShape, keepDims)
        // A dense layer may follow without flatten: its input size is the channel count.
        currentShape?.singleOrNull()?.let { lastDimension = it }
    }

    override fun maxPool1d(kernelSize: Int, stride: Int, padding: Int, id: String) {
        modules += MaxPool1d(kernelSize, stride, padding, getDefaultName(id, "MaxPool1d", modules.size))
        currentShape = pool1dNextShape(currentShape, kernelSize, stride, padding)
    }

    override fun avgPool1d(kernelSize: Int, stride: Int, padding: Int, countIncludePad: Boolean, id: String) {
        modules += AvgPool1d(kernelSize, stride, padding, countIncludePad, getDefaultName(id, "AvgPool1d", modules.size))
        currentShape = pool1dNextShape(currentShape, kernelSize, stride, padding)
    }

    override fun maxPool3d(
        kernelSize: Triple<Int, Int, Int>,
        stride: Triple<Int, Int, Int>,
        padding: Triple<Int, Int, Int>,
        id: String,
    ) {
        modules += MaxPool3d(kernelSize, stride, padding, getDefaultName(id, "MaxPool3d", modules.size))
        currentShape = pool3dNextShape(currentShape, kernelSize, stride, padding)
    }

    override fun avgPool3d(
        kernelSize: Triple<Int, Int, Int>,
        stride: Triple<Int, Int, Int>,
        padding: Triple<Int, Int, Int>,
        countIncludePad: Boolean,
        id: String,
    ) {
        modules += AvgPool3d(kernelSize, stride, padding, countIncludePad, getDefaultName(id, "AvgPool3d", modules.size))
        currentShape = pool3dNextShape(currentShape, kernelSize, stride, padding)
    }

    override fun globalAvgPool3d(keepDims: Boolean, id: String) {
        modules += GlobalAvgPool3d(keepDims, getDefaultName(id, "GlobalAvgPool3d", modules.size))
        currentShape = globalPool3dNextShape(currentShape, keepDims)
        // A dense layer may follow without flatten: its input size is the channel count.
        currentShape?.singleOrNull()?.let { lastDimension = it }
    }

    override fun globalMaxPool3d(keepDims: Boolean, id: String) {
        modules += GlobalMaxPool3d(keepDims, getDefaultName(id, "GlobalMaxPool3d", modules.size))
        currentShape = globalPool3dNextShape(currentShape, keepDims)
        // A dense layer may follow without flatten: its input size is the channel count.
        currentShape?.singleOrNull()?.let { lastDimension = it }
    }

    override fun repeatVector(n: Int, id: String) {
        modules += RepeatVector(n, getDefaultName(id, "RepeatVector", modules.size))
        // [F] becomes [n, F]; the feature size, and so lastDimension, stays.
        currentShape = currentShape?.takeIf { it.size == 1 }?.let { intArrayOf(n, it[0]) }
    }

    override fun softmax(dim: Int, id: String) {
        modules += Softmax<T, V>(dim, getDefaultName(id, "Softmax", modules.size))
        // Softmax does not change feature dimension
    }

    // LLM / Transformer layer implementations moved to skainet-transformers llm-core TransformerDsl.kt
}

public class NeuralNetworkDslImpl<T : DType, V>(
    override val executionContext: ExecutionContext,
    public val kClass: KClass<T>
) : NeuralNetworkDsl<T, V> {

    public val modules: MutableList<Module<T, V>> = mutableListOf<Module<T, V>>()
    public var lastDimension: Int = 0
    /** Per-sample shape (batch excluded) tracked through spatial layers; `null` if unknown. */
    public var currentShape: IntArray? = null

    /** The seeds of the model; a nested block gets those of its enclosing builder. */
    internal var seeds: ParameterSeeds = ParameterSeeds { executionContext.random.nextLong() }

    /** The path of this block inside its model, ending in "."; empty for the model itself. */
    internal var path: String = ""

    override fun random(name: String): kotlin.random.Random = kotlin.random.Random(seeds.of(path + name))

    @PublishedApi
    internal fun seeded(seed: Long): NeuralNetworkDslImpl<T, V> {
        seeds = ParameterSeeds { seed }
        return this
    }

    public fun create(): Module<T, V> = create(ROOT_NAME)

    internal fun create(name: String): Module<T, V> {
        requireUniqueNames(name, modules)
        return Sequential(*modules.toTypedArray(), name = name)
    }

    override fun input(inputSize: Int, id: String, requiresGrad: Boolean) {
        lastDimension = inputSize
        currentShape = intArrayOf(inputSize)
        modules.add(Input(name = getDefaultName(id, "Input", modules.size), requiresGrad = requiresGrad))
    }

    override fun input(inputShape: IntArray, id: String, requiresGrad: Boolean) {
        require(inputShape.isNotEmpty()) { "input(inputShape) requires at least one dimension" }
        currentShape = inputShape.copyOf()
        lastDimension = inputShape.fold(1) { a, b -> a * b }
        modules.add(Input(name = getDefaultName(id, "Input", modules.size), requiresGrad = requiresGrad))
    }


    override fun flatten(id: String, content: FLATTEN<T, V>.() -> Unit) {
        val impl = FlattenImpl<T, V>(
            executionContext = executionContext,
            id = getDefaultName(id, "flatten", modules.size)
        )
        impl.content()
        modules += impl.create()
        val shape = currentShape
        val inferred = if (shape != null) flattenedDimensionFor(shape, impl.startDim, impl.endDim) else null
        if (inferred != null) {
            lastDimension = inferred
            currentShape = intArrayOf(inferred)
        }
        // If we couldn't infer (no input shape declared), leave lastDimension untouched.
        // A subsequent dense() will surface the missing dimension as a clear error.
    }

    override fun dense(outputDimension: Int, id: String, content: DENSE<T, V>.() -> Unit) {
        val inputDimension = lastDimension
        lastDimension = outputDimension
        currentShape = intArrayOf(outputDimension)
        val impl = DenseImpl<T, V>(
            executionContext = executionContext,
            inputDimension = inputDimension,
            _outputDimension = outputDimension,
            id = getDefaultName(id, "linear", modules.size),
            kClass = kClass
        )
        impl.seed = seeds.of(path + impl.id)
        impl.content()
        // dense layer consists of linear module and activation function module (2 modules)
        modules += impl.create()
    }

    override fun dense(id: String, content: DENSE<T, V>.() -> Unit) {
        // This version of dense requires units to be specified in the content block
        val impl = DenseImpl<T, V>(
            executionContext,
            inputDimension = lastDimension,
            _outputDimension = 0, // Will be set in content block via units property
            id = getDefaultName(id, "linear", modules.size),
            kClass = kClass,
        )
        impl.seed = seeds.of(path + impl.id)
        impl.content()
        // Update lastDimension based on the units set in the content block
        lastDimension = impl.outputDimension
        currentShape = intArrayOf(impl.outputDimension)
        // dense layer consists of linear module and activation function module (2 modules)
        modules += impl.create()
    }

    override fun gru(hiddenSize: Int, id: String, content: GRU<T, V>.() -> Unit) {
        val inputSize = lastDimension
        lastDimension = hiddenSize
        currentShape = intArrayOf(hiddenSize)
        val impl = GruImpl<T, V>(
            executionContext,
            inputSize = inputSize,
            hiddenSize = hiddenSize,
            id = getDefaultName(id, "gru", modules.size),
            kClass = kClass,
        )
        impl.seed = seeds.of(path + impl.id)
        impl.content()
        modules += impl.create()
    }

    override fun activation(id: String, activation: context(ExecutionContext) (Tensor<T, V>) -> Tensor<T, V>) {
        modules += Activation(activation, getDefaultName(id, "activation", modules.size))
    }

    override fun sequential(content: NeuralNetworkDsl<T, V>.() -> Unit) {
        val sequentialImpl = NeuralNetworkDslImpl<T, V>(executionContext, kClass)
        sequentialImpl.seeds = seeds
        sequentialImpl.path = path + getDefaultName("", "sequential", modules.size) + "."
        sequentialImpl.lastDimension = lastDimension
        sequentialImpl.currentShape = currentShape?.copyOf()
        sequentialImpl.content()
        lastDimension = sequentialImpl.lastDimension
        currentShape = sequentialImpl.currentShape?.copyOf()
        modules += sequentialImpl.create(getDefaultName("", "sequential", modules.size))
    }

    override fun stage(id: String, content: NeuralNetworkDsl<T, V>.() -> Unit): Unit = stage(id, emptySet(), content)

    override fun stage(id: String, roles: Set<String>, content: NeuralNetworkDsl<T, V>.() -> Unit) {
        requireRoleNames(roles, id)
        val stageImpl = StageImpl<T, V>(executionContext, id, kClass)
        stageImpl.seeds = seeds
        stageImpl.path = path + id + "."
        stageImpl.lastDimension = lastDimension
        stageImpl.currentShape = currentShape?.copyOf()
        stageImpl.content()
        lastDimension = stageImpl.lastDimension
        currentShape = stageImpl.currentShape?.copyOf()
        modules += stageImpl.create().also { (it as Sequential<T, V>).roles = roles.toSet() }
    }

    override fun <TLayer : DType> dense(
        outputDimension: Int,
        dtype: TLayer,
        id: String,
        content: DENSE<TLayer, V>.() -> Unit,
    ) {
        val inputDimension = lastDimension
        lastDimension = outputDimension
        currentShape = intArrayOf(outputDimension)
        val layerName = getDefaultName(id, "linear", modules.size)
        val impl = DenseImpl<TLayer, V>(
            executionContext,
            inputDimension = inputDimension,
            _outputDimension = outputDimension,
            id = layerName,
            kClass = dtype.witnessOf(),
        )
        impl.seed = seeds.of(path + impl.id)
        impl.content()
        val innerModules = impl.create()
        val inner = if (innerModules.size == 1) innerModules[0] else Sequential(*innerModules.toTypedArray(), name = layerName)
        modules += PrecisionBoundary(
            name = layerName,
            inner = inner,
            innerType = dtype,
            outerType = dtypeInstanceOf(kClass),
        )
    }

    override fun <TStage : DType> stage(
        id: String,
        dtype: TStage,
        content: NeuralNetworkDsl<TStage, V>.() -> Unit,
    ): Unit = stage(id, dtype, emptySet(), content)

    override fun <TStage : DType> stage(
        id: String,
        dtype: TStage,
        roles: Set<String>,
        content: NeuralNetworkDsl<TStage, V>.() -> Unit,
    ) {
        requireRoleNames(roles, id)
        val stageImpl = StageImpl<TStage, V>(executionContext, id, dtype.witnessOf())
        stageImpl.seeds = seeds
        stageImpl.path = path + id + "."
        stageImpl.lastDimension = lastDimension
        stageImpl.currentShape = currentShape?.copyOf()
        stageImpl.content()
        lastDimension = stageImpl.lastDimension
        currentShape = stageImpl.currentShape?.copyOf()
        modules += PrecisionBoundary(
            name = id,
            inner = stageImpl.create(),
            innerType = dtype,
            outerType = dtypeInstanceOf(kClass),
        ).also { it.roles = roles.toSet() }
    }

    override fun batchNorm(
        numFeatures: Int,
        eps: Double,
        momentum: Double,
        affine: Boolean,
        id: String
    ) {
        modules.add(
            BatchNormalization(
                numFeatures = numFeatures,
                eps = eps,
                momentum = momentum,
                affine = affine,
                name = getDefaultName(id, "BatchNorm", modules.size),
                dtype = kClass
            )
        )
    }

    override fun groupNorm(
        numGroups: Int,
        numChannels: Int,
        eps: Double,
        affine: Boolean,
        id: String
    ) {
        modules.add(
            GroupNormalization(
                numGroups = numGroups,
                numChannels = numChannels,
                eps = eps,
                affine = affine,
                name = getDefaultName(id, "GroupNorm", modules.size),
                dtype = kClass
            )
        )
    }

    override fun layerNorm(
        normalizedShape: IntArray,
        eps: Double,
        elementwiseAffine: Boolean,
        id: String
    ) {
        modules.add(
            LayerNormalization(
                normalizedShape = normalizedShape,
                eps = eps,
                elementwiseAffine = elementwiseAffine,
                name = getDefaultName(id, "LayerNorm", modules.size),
                dtype = kClass
            )
        )
    }

    override fun conv2d(
        outChannels: Int,
        kernelSize: Pair<Int, Int>,
        stride: Pair<Int, Int>,
        padding: Pair<Int, Int>,
        dilation: Pair<Int, Int>,
        groups: Int,
        bias: Boolean,
        id: String,
        content: CONV2D<T, V>.() -> Unit
    ) {
        // Create Conv2dImpl with default inChannels=1, can be modified via DSL
        val conv2dImpl = Conv2dImpl<T, V>(
            executionContext = executionContext,
            initialInChannels = currentShape?.takeIf { it.size == 3 }?.get(0) ?: 1,
            initialOutChannels = outChannels,
            initialKernelSize = kernelSize,
            initialStride = stride,
            initialPadding = padding,
            initialDilation = dilation,
            initialGroups = groups,
            initialBias = bias,
            id = getDefaultName(id, "Conv2d", modules.size),
            kClass = kClass
        )
        conv2dImpl.seed = seeds.of(path + conv2dImpl.id)

        // Apply the content block to configure the layer
        conv2dImpl.content()

        // Create and add the Conv2d module
        modules.add(conv2dImpl.create())
        currentShape = conv2dImpl.nextShapeFor(currentShape)
    }

    override fun conv2d(
        id: String,
        content: CONV2D<T, V>.() -> Unit
    ) {
        val conv2dImpl = Conv2dImpl<T, V>(
            executionContext = executionContext,
            initialInChannels = currentShape?.takeIf { it.size == 3 }?.get(0) ?: 1,
            initialOutChannels = 1,
            initialKernelSize = 1 to 1,
            initialStride = 1 to 1,
            initialPadding = 0 to 0,
            initialDilation = 1 to 1,
            initialGroups = 1,
            initialBias = true,
            id = getDefaultName(id, "Conv2d", modules.size),
            kClass = kClass
        )
        conv2dImpl.seed = seeds.of(path + conv2dImpl.id)
        conv2dImpl.content()
        modules.add(conv2dImpl.create())
        currentShape = conv2dImpl.nextShapeFor(currentShape)
    }

    override fun maxPool2d(
        kernelSize: Pair<Int, Int>,
        stride: Pair<Int, Int>,
        padding: Pair<Int, Int>,
        id: String
    ) {
        modules += MaxPool2d(
            kernelSize = kernelSize,
            stride = stride,
            padding = padding,
            name = getDefaultName(id, "MaxPool2d", modules.size)
        )
        currentShape = pool2dNextShape(currentShape, kernelSize, stride, padding)
    }

    override fun maxPool2d(
        id: String,
        content: MAXPOOL2D<T, V>.() -> Unit
    ) {
        val impl = MaxPool2dImpl<T, V>(
            executionContext = executionContext,
            initialKernelSize = 1 to 1,
            initialStride = 1 to 1,
            initialPadding = 0 to 0,
            id = getDefaultName(id, "MaxPool2d", modules.size)
        )
        impl.content()
        modules.add(impl.create())
        currentShape = pool2dNextShape(currentShape, impl.kernelSize, impl.stride, impl.padding)
    }

    override fun upsample2d(
        scale: Pair<Int, Int>,
        mode: UpsampleMode,
        alignCorners: Boolean,
        id: String
    ) {
        modules += Upsample2d(
            scale = scale,
            mode = mode,
            alignCorners = alignCorners,
            name = getDefaultName(id, "Upsample2d", modules.size)
        )
        currentShape = upsample2dNextShape(currentShape, scale)
    }

    override fun upsample2d(
        id: String,
        content: UPSAMPLE2D<T, V>.() -> Unit
    ) {
        val impl = Upsample2dImpl<T, V>(
            executionContext = executionContext,
            initialScale = 2 to 2,
            initialMode = UpsampleMode.Nearest,
            initialAlignCorners = false,
            id = getDefaultName(id, "Upsample2d", modules.size)
        )
        impl.content()
        modules.add(impl.create())
        currentShape = upsample2dNextShape(currentShape, impl.scale)
    }

    override fun conv1d(
        outChannels: Int,
        kernelSize: Int,
        stride: Int,
        padding: Int,
        dilation: Int,
        groups: Int,
        bias: Boolean,
        id: String,
        content: CONV1D<T, V>.() -> Unit
    ) {
        val conv1dImpl = Conv1dImpl<T, V>(
            executionContext = executionContext,
            initialInChannels = currentShape?.takeIf { it.size == 2 }?.get(0) ?: 1,
            initialOutChannels = outChannels,
            initialKernelSize = kernelSize,
            initialStride = stride,
            initialPadding = padding,
            initialDilation = dilation,
            initialGroups = groups,
            initialBias = bias,
            id = getDefaultName(id, "Conv1d", modules.size),
            kClass = kClass
        )
        conv1dImpl.seed = seeds.of(path + conv1dImpl.id)
        conv1dImpl.content()
        modules.add(conv1dImpl.create())
        currentShape = conv1dImpl.nextShapeFor(currentShape)
    }

    override fun conv3d(
        outChannels: Int,
        kernelSize: Triple<Int, Int, Int>,
        stride: Triple<Int, Int, Int>,
        padding: Triple<Int, Int, Int>,
        dilation: Triple<Int, Int, Int>,
        groups: Int,
        bias: Boolean,
        id: String,
        content: CONV3D<T, V>.() -> Unit
    ) {
        val conv3dImpl = Conv3dImpl<T, V>(
            executionContext = executionContext,
            initialInChannels = currentShape?.takeIf { it.size == 4 }?.get(0) ?: 1,
            initialOutChannels = outChannels,
            initialKernelSize = kernelSize,
            initialStride = stride,
            initialPadding = padding,
            initialDilation = dilation,
            initialGroups = groups,
            initialBias = bias,
            id = getDefaultName(id, "Conv3d", modules.size),
            kClass = kClass
        )
        conv3dImpl.seed = seeds.of(path + conv3dImpl.id)
        conv3dImpl.content()
        modules.add(conv3dImpl.create())
        currentShape = conv3dImpl.nextShapeFor(currentShape)
    }

    override fun avgPool2d(
        kernelSize: Pair<Int, Int>,
        stride: Pair<Int, Int>,
        padding: Pair<Int, Int>,
        countIncludePad: Boolean,
        id: String
    ) {
        modules += AvgPool2d(
            kernelSize = kernelSize,
            stride = stride,
            padding = padding,
            countIncludePad = countIncludePad,
            name = getDefaultName(id, "AvgPool2d", modules.size)
        )
        currentShape = pool2dNextShape(currentShape, kernelSize, stride, padding)
    }

    override fun zeroPadding2d(left: Int, right: Int, top: Int, bottom: Int, id: String) {
        modules += ZeroPadding2d(left, right, top, bottom, getDefaultName(id, "ZeroPadding2d", modules.size))
        currentShape = resized2dNextShape(currentShape, top + bottom, left + right)
    }

    override fun cropping2d(left: Int, right: Int, top: Int, bottom: Int, id: String) {
        modules += Cropping2d(left, right, top, bottom, getDefaultName(id, "Cropping2d", modules.size))
        currentShape = resized2dNextShape(currentShape, -(top + bottom), -(left + right))
    }

    override fun globalAvgPool2d(keepDims: Boolean, id: String) {
        modules += GlobalAvgPool2d(keepDims, getDefaultName(id, "GlobalAvgPool2d", modules.size))
        currentShape = globalPool2dNextShape(currentShape, keepDims)
        // A dense layer may follow without flatten: its input size is the channel count.
        currentShape?.singleOrNull()?.let { lastDimension = it }
    }

    override fun globalMaxPool2d(keepDims: Boolean, id: String) {
        modules += GlobalMaxPool2d(keepDims, getDefaultName(id, "GlobalMaxPool2d", modules.size))
        currentShape = globalPool2dNextShape(currentShape, keepDims)
        // A dense layer may follow without flatten: its input size is the channel count.
        currentShape?.singleOrNull()?.let { lastDimension = it }
    }

    override fun maxPool1d(kernelSize: Int, stride: Int, padding: Int, id: String) {
        modules += MaxPool1d(kernelSize, stride, padding, getDefaultName(id, "MaxPool1d", modules.size))
        currentShape = pool1dNextShape(currentShape, kernelSize, stride, padding)
    }

    override fun avgPool1d(kernelSize: Int, stride: Int, padding: Int, countIncludePad: Boolean, id: String) {
        modules += AvgPool1d(kernelSize, stride, padding, countIncludePad, getDefaultName(id, "AvgPool1d", modules.size))
        currentShape = pool1dNextShape(currentShape, kernelSize, stride, padding)
    }

    override fun maxPool3d(
        kernelSize: Triple<Int, Int, Int>,
        stride: Triple<Int, Int, Int>,
        padding: Triple<Int, Int, Int>,
        id: String,
    ) {
        modules += MaxPool3d(kernelSize, stride, padding, getDefaultName(id, "MaxPool3d", modules.size))
        currentShape = pool3dNextShape(currentShape, kernelSize, stride, padding)
    }

    override fun avgPool3d(
        kernelSize: Triple<Int, Int, Int>,
        stride: Triple<Int, Int, Int>,
        padding: Triple<Int, Int, Int>,
        countIncludePad: Boolean,
        id: String,
    ) {
        modules += AvgPool3d(kernelSize, stride, padding, countIncludePad, getDefaultName(id, "AvgPool3d", modules.size))
        currentShape = pool3dNextShape(currentShape, kernelSize, stride, padding)
    }

    override fun globalAvgPool3d(keepDims: Boolean, id: String) {
        modules += GlobalAvgPool3d(keepDims, getDefaultName(id, "GlobalAvgPool3d", modules.size))
        currentShape = globalPool3dNextShape(currentShape, keepDims)
        // A dense layer may follow without flatten: its input size is the channel count.
        currentShape?.singleOrNull()?.let { lastDimension = it }
    }

    override fun globalMaxPool3d(keepDims: Boolean, id: String) {
        modules += GlobalMaxPool3d(keepDims, getDefaultName(id, "GlobalMaxPool3d", modules.size))
        currentShape = globalPool3dNextShape(currentShape, keepDims)
        // A dense layer may follow without flatten: its input size is the channel count.
        currentShape?.singleOrNull()?.let { lastDimension = it }
    }

    override fun repeatVector(n: Int, id: String) {
        modules += RepeatVector(n, getDefaultName(id, "RepeatVector", modules.size))
        // [F] becomes [n, F]; the feature size, and so lastDimension, stays.
        currentShape = currentShape?.takeIf { it.size == 1 }?.let { intArrayOf(n, it[0]) }
    }

    override fun softmax(dim: Int, id: String) {
        modules += Softmax<T, V>(dim, getDefaultName(id, "Softmax", modules.size))
        // Softmax does not change feature dimension
    }

    // LLM / Transformer layer implementations moved to skainet-transformers llm-core TransformerDsl.kt
}


/** The [KClass] witness of a dtype instance, typed to the instance's own type (dtypes are objects). */
@Suppress("UNCHECKED_CAST")
private fun <T : DType> T.witnessOf(): KClass<T> = this::class as KClass<T>

/** The dtype object whose witness is [kClass]: the DSL impls hold the witness, [PrecisionBoundary] needs the instance. */
@Suppress("UNCHECKED_CAST")
private fun <T : DType> dtypeInstanceOf(kClass: KClass<T>): T = DType.fromWitness(kClass) as T

/** The name of the outermost block. Weight name resolvers rely on it (`MLP/blk.0/attn`). */
private const val ROOT_NAME = "MLP"

/**
 * A layer is found by its name within its block, so two layers must not share one: the weights of one would be
 * lost or end up in the other. The same module used twice is one layer.
 */
private fun requireUniqueNames(block: String, modules: List<Module<*, *>>) {
    val repeated = modules.withIndex()
        .filter { it.value.name.isNotEmpty() }
        .groupBy { it.value.name }
        .filterValues { group -> group.any { it.value !== group.first().value } }
    require(repeated.isEmpty()) {
        repeated.entries.joinToString(
            separator = "\n",
            prefix = "Layer names must be unique within a block. In block '$block':\n",
            postfix = "\nGive each of these layers its own id.",
        ) { (name, group) -> "- '$name' is used at positions ${group.joinToString { it.index.toString() }}" }
    }
}

@NetworkDsl
public class NetworkBuilder<T : DType, V> {
    private val modules = mutableListOf<Module<T, V>>()

    public fun add(vararg modules: Module<T, V>): NetworkBuilder<T, V> {
        this.modules += modules.toList()
        return this
    }

    public fun build(): Module<T, V> = Sequential(*modules.toTypedArray(), name = ROOT_NAME)
}
