package sk.ainet.lang.nn.dsl

import sk.ainet.lang.tensor.hardSigmoid
import sk.ainet.lang.tensor.hardSwish
import sk.ainet.lang.tensor.mish
import sk.ainet.lang.tensor.relu6
import sk.ainet.lang.tensor.selu
import sk.ainet.lang.tensor.softplus
import sk.ainet.lang.types.DType

// Network DSL entries for the activations that are composed from operations. The entries for
// activations that are operations themselves (relu, gelu, ...) are generated from TensorOps.

/** ReLU6: `min(max(x, 0), 6)`. */
@NetworkDsl
public fun <T : DType, V> NeuralNetworkDsl<T, V>.relu6(id: String = "") {
    activation(id) { it.relu6() }
}

/** Hard sigmoid: `relu6(x + 3) / 6`. */
@NetworkDsl
public fun <T : DType, V> NeuralNetworkDsl<T, V>.hardSigmoid(id: String = "") {
    activation(id) { it.hardSigmoid() }
}

/** Hard swish: `x * relu6(x + 3) / 6`. */
@NetworkDsl
public fun <T : DType, V> NeuralNetworkDsl<T, V>.hardSwish(id: String = "") {
    activation(id) { it.hardSwish() }
}

/** Mish: `x * tanh(softplus(x))`. */
@NetworkDsl
public fun <T : DType, V> NeuralNetworkDsl<T, V>.mish(id: String = "") {
    activation(id) { it.mish() }
}

/** SELU: `scale * elu(x, alpha)` with the self-normalizing constants. */
@NetworkDsl
public fun <T : DType, V> NeuralNetworkDsl<T, V>.selu(id: String = "") {
    activation(id) { it.selu() }
}

/** Softplus: `log(1 + exp(beta * x)) / beta`. */
@NetworkDsl
public fun <T : DType, V> NeuralNetworkDsl<T, V>.softplus(beta: Float = 1.0f, id: String = "") {
    activation(id) { it.softplus(beta) }
}
