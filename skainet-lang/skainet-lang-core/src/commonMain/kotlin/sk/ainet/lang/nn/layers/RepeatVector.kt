package sk.ainet.lang.nn.layers

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType

/**
 * Repeats a vector [n] times: `[N, F]` becomes `[N, n, F]`.
 *
 * It turns one vector per sample into a sequence, such as the code of an encoder as the input of
 * every step of a recurrent decoder.
 *
 * @param n number of repetitions
 * @param name name of the module
 */
public class RepeatVector<T : DType, V>(
    public val n: Int,
    override val name: String = "RepeatVector",
) : Module<T, V>() {

    init {
        require(n > 0) { "RepeatVector($name): n must be positive, was $n" }
    }

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            require(input.shape.rank == 2) { "RepeatVector($name) needs [N, F], found ${input.shape}" }
            val step = input.ops.unsqueeze(input, 1)
            if (n == 1) step else input.ops.concat(List(n) { step }, 1)
        }
}
