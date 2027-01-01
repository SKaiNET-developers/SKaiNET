package sk.ainet.lang.ops

/**
 * Declares one compute kernel of a backend: a routine outside Kotlin that does the arithmetic of
 * one or more operators, such as a GPU shader function, a SIMD routine in C, or a function of a
 * platform library.
 *
 * A kernel is not Kotlin source, so a symbol processor cannot see it. This annotation is where a
 * backend states what the kernel is. It is repeatable: a backend usually lists all kernels of one
 * source file on one catalog object.
 *
 * ```kotlin
 * @Kernel(
 *     name = "add_f32", source = "elementwise.metal",
 *     computes = "out[i] = a[i] + b[i]",
 *     grid = "one thread per element",
 *     dtypes = ["FP32"], variants = ["add_f16"],
 * )
 * internal object ElementwiseKernels
 * ```
 *
 * `KernelDocProcessor` collects the declarations into `kernels.json`, together with the functions
 * that name them in [UsesKernel]. With the processor option `skainet.kernels.manifest` it also
 * compares the declared names with the kernels that exist in the sources, and fails the build
 * when the two differ.
 *
 * @param name Name of the kernel as the backend looks it up. Unique within a module.
 * @param source File or library that defines the kernel.
 * @param computes What the kernel computes, as a formula or one sentence.
 * @param grid What one unit of parallel work covers, e.g. `"one thread per output element"`.
 *   Empty for a kernel that is not data-parallel.
 * @param dtypes Element types the kernel accepts.
 * @param variants Further kernels generated from this definition under other names, such as the
 *   half-precision twin of a single-precision kernel. They count as declared.
 * @param note Anything else a reader needs: limits, numerical behaviour, why it exists.
 */
@Target(AnnotationTarget.CLASS, AnnotationTarget.FILE, AnnotationTarget.FUNCTION)
@Retention(AnnotationRetention.SOURCE)
@Repeatable
public annotation class Kernel(
    val name: String,
    val source: String = "",
    val computes: String = "",
    val grid: String = "",
    val dtypes: Array<String> = [],
    val variants: Array<String> = [],
    val note: String = "",
)

/**
 * Names the kernels a function dispatches to: on a backend's override of a `TensorOps` function,
 * the kernels that compute the operator there.
 *
 * ```kotlin
 * @UsesKernel("add_f32", "add_broadcast_f32", otherwise = "host loop for integer tensors")
 * override fun <T : DType, V> add(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>
 * ```
 *
 * Every name must be declared with [Kernel] (as a name or a variant) in the same module;
 * `KernelDocProcessor` reports an unknown name as an error. A function that computes without a
 * kernel of the backend carries the annotation with no names and says in [otherwise] what runs.
 *
 * @param kernels Names of the kernels, in the order the function prefers them.
 * @param otherwise What runs when no kernel applies: a library routine, a copy without
 *   arithmetic, the host. Empty when a kernel always applies.
 * @param note When which kernel is chosen, or another remark for the generated reference.
 */
@Target(AnnotationTarget.FUNCTION)
@Retention(AnnotationRetention.SOURCE)
public annotation class UsesKernel(
    vararg val kernels: String,
    val otherwise: String = "",
    val note: String = "",
)
