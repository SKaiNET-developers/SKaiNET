package sk.ainet.data.cifar10

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * iOS implementation of the CIFAR-10 loader: the archive is downloaded through Ktor or read from
 * a local path, and gzip and tar are decoded in common code. The batch files are kept under the cache directory.
 */
public class CIFAR10LoaderIos(config: CIFAR10LoaderConfig) : CIFAR10LoaderCommon(config) {

    private val batches = CommonCifar10Batches(config)

    override suspend fun downloadAndExtractBatch(batchFilename: String): ByteArray =
        withContext(Dispatchers.Default) { batches.batch(batchFilename) }

    public companion object {
        public fun create(): CIFAR10LoaderIos = CIFAR10LoaderIos(CIFAR10LoaderConfig())
        public fun create(cacheDir: String): CIFAR10LoaderIos = CIFAR10LoaderIos(CIFAR10LoaderConfig(cacheDir = cacheDir))
        public fun create(config: CIFAR10LoaderConfig): CIFAR10LoaderIos = CIFAR10LoaderIos(config)
    }
}
