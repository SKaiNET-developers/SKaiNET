package sk.ainet.index.turbovec

internal actual fun platformScanKernel(): ScanKernel = JvmScanKernels.selected

/**
 * Chooses the scan kernel of this JVM once.
 *
 * The SIMD kernel needs the incubator module of the Vector API, which a JVM loads only when
 * started with `--add-modules jdk.incubator.vector`, and a CPU with vectors of at least 256
 * bits. Without either, or with the system property `skainet.index.vector.enabled=false`, the
 * scalar kernel is used. The results are the same.
 */
internal object JvmScanKernels {
    /** Set to `false` to use the scalar kernel even where the SIMD kernel would run. */
    const val ENABLED_PROPERTY: String = "skainet.index.vector.enabled"

    val selected: ScanKernel by lazy { vectorOrNull() ?: ScalarScanKernel }

    /** The SIMD kernel, or null where it cannot run. Ignores [ENABLED_PROPERTY] when [force]. */
    fun vectorOrNull(force: Boolean = false): ScanKernel? {
        if (!force && System.getProperty(ENABLED_PROPERTY) == "false") return null
        return try {
            // Touching the kernel class links against the Vector API; that fails here, and
            // nowhere else, when the module is absent.
            Class.forName("jdk.incubator.vector.ByteVector")
            if (VectorScanKernel.isSupported()) VectorScanKernel else null
        } catch (e: ClassNotFoundException) {
            null
        } catch (e: LinkageError) {
            null
        }
    }
}
