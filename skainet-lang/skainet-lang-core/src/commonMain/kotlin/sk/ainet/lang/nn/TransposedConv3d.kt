package sk.ainet.lang.nn

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.ModuleParameters
import sk.ainet.lang.nn.topology.bias
import sk.ainet.lang.nn.topology.weights
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.convTranspose3d
import sk.ainet.lang.types.DType

/**
 * 3D transposed convolution over `[N, C_in, D, H, W]`: it makes a volume larger, as the decoder of
 * an autoencoder or a segmentation network over volumes does.
 *
 * The weight is laid out `[C_in, C_out / groups, kD, kH, kW]`, as in PyTorch `ConvTranspose3d`. Every
 * triple is (depth, height, width).
 *
 * The layer is composed from `conv3d` and has no kernel of its own, so it runs on every backend and
 * trains without a gradient rule of its own. It computes more than a dedicated kernel would.
 *
 * @param outputPadding added to one side of the output; less than the stride of its axis
 * @param initWeights initial weight of shape `[inChannels, outChannels / groups, kD, kH, kW]`
 * @param initBias initial bias of shape `[outChannels]`, or `null`
 */
public class TransposedConv3d<T : DType, V>(
    public val inChannels: Int,
    public val outChannels: Int,
    public val kernelSize: Triple<Int, Int, Int>,
    public val stride: Triple<Int, Int, Int> = Triple(1, 1, 1),
    public val padding: Triple<Int, Int, Int> = Triple(0, 0, 0),
    public val outputPadding: Triple<Int, Int, Int> = Triple(0, 0, 0),
    public val dilation: Triple<Int, Int, Int> = Triple(1, 1, 1),
    public val groups: Int = 1,
    public val bias: Boolean = true,
    override val name: String = "TransposedConv3d",
    initWeights: Tensor<T, V>,
    initBias: Tensor<T, V>? = null,
    public val trainable: Boolean = true,
) : Module<T, V>(), ModuleParameters<T, V> {

    init {
        require(inChannels > 0) { "inChannels must be positive" }
        require(outChannels > 0) { "outChannels must be positive" }
        require(kernelSize.toList().all { it > 0 }) { "kernelSize must be positive" }
        require(stride.toList().all { it > 0 }) { "stride must be positive" }
        require(padding.toList().all { it >= 0 }) { "padding must be non-negative" }
        require(outputPadding.toList().all { it >= 0 }) { "outputPadding must be non-negative" }
        require(outputPadding.toList().zip(stride.toList()).all { (extra, step) -> extra < step }) {
            "outputPadding must be less than stride"
        }
        require(dilation.toList().all { it > 0 }) { "dilation must be positive" }
        require(groups > 0) { "groups must be positive" }
        require(inChannels % groups == 0) { "inChannels must be divisible by groups" }
        require(outChannels % groups == 0) { "outChannels must be divisible by groups" }
    }

    override val params: List<ModuleParameter<T, V>> = buildList {
        add(ModuleParameter.WeightParameter("$name.weight", initWeights, trainable))
        if (bias && initBias != null) {
            add(ModuleParameter.BiasParameter("$name.bias", initBias, trainable))
        }
    }

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.convTranspose3d(
                weight = params.weights().value,
                bias = if (bias) params.bias().value else null,
                stride = stride,
                padding = padding,
                outputPadding = outputPadding,
                dilation = dilation,
                groups = groups,
            )
        }

    /** The output size as (depth, height, width) for an input of [inputSize]. */
    public fun outputSize(inputSize: Triple<Int, Int, Int>): Triple<Int, Int, Int> {
        fun axis(size: Int, step: Int, pad: Int, extra: Int, spread: Int, kernel: Int) =
            (size - 1) * step - 2 * pad + spread * (kernel - 1) + extra + 1
        return Triple(
            axis(inputSize.first, stride.first, padding.first, outputPadding.first, dilation.first, kernelSize.first),
            axis(inputSize.second, stride.second, padding.second, outputPadding.second, dilation.second, kernelSize.second),
            axis(inputSize.third, stride.third, padding.third, outputPadding.third, dilation.third, kernelSize.third),
        )
    }
}
