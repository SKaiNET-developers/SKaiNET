package sk.ainet

/**
 * Marks API that is public and not yet settled: it may change or disappear in any release, also inside
 * a beta or stable line, without a deprecation first.
 *
 * Using it gives a compiler warning until the code says that it knows:
 *
 * ```kotlin
 * @OptIn(ExperimentalSkainetApi::class)
 * fun report(model: Module<FP32, Float>) = model.describe(Shape(1, 28, 28), ctx, FP32::class)
 * ```
 *
 * or for a whole module, in its build file: `compilerOptions.optIn.add("sk.ainet.ExperimentalSkainetApi")`.
 *
 * See the page "Stability levels and project status" of the documentation.
 */
@RequiresOptIn(
    message = "This SKaiNET API is experimental: it may change or be removed in any release, without a deprecation.",
    level = RequiresOptIn.Level.WARNING,
)
@Retention(AnnotationRetention.BINARY)
@Target(
    AnnotationTarget.CLASS,
    AnnotationTarget.FUNCTION,
    AnnotationTarget.PROPERTY,
    AnnotationTarget.TYPEALIAS,
    AnnotationTarget.CONSTRUCTOR,
)
@MustBeDocumented
public annotation class ExperimentalSkainetApi

/**
 * Marks API that is public because the modules of SKaiNET share it: storage, memory planning, tracing and
 * scratch buffers. Backends, the compiler and the model loaders are built on it.
 *
 * It is not part of the promise of a beta or stable release. An application normally has no reason to
 * call it. A library on top of SKaiNET that does, such as a backend or a loader of its own, opts in for
 * the whole module and accepts that it may have to follow a change:
 *
 * ```kotlin
 * kotlin { compilerOptions { optIn.add("sk.ainet.InternalSkainetApi") } }
 * ```
 *
 * See the page "Stability levels and project status" of the documentation.
 */
@RequiresOptIn(
    message = "This is API that the modules of SKaiNET share. It is not covered by the compatibility promise and may change in any release.",
    level = RequiresOptIn.Level.WARNING,
)
@Retention(AnnotationRetention.BINARY)
@Target(
    AnnotationTarget.CLASS,
    AnnotationTarget.FUNCTION,
    AnnotationTarget.PROPERTY,
    AnnotationTarget.TYPEALIAS,
    AnnotationTarget.CONSTRUCTOR,
)
@MustBeDocumented
public annotation class InternalSkainetApi
