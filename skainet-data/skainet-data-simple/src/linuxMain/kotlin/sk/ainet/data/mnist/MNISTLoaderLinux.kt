package sk.ainet.data.mnist

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import sk.ainet.data.common.CommonDatasetSourceReader
import sk.ainet.data.common.DatasetLimits

/**
 * Linux implementation of the MNIST loader: the files are downloaded through Ktor or read from
 * a local path, kept under the cache directory, and gzip is decoded by the inflater in common code.
 *
 * @property config The configuration for the MNIST loader.
 */
public class MNISTLoaderLinux(config: MNISTLoaderConfig) : MNISTLoaderCommon(config) {

    private val sources = CommonDatasetSourceReader(config.cacheDir, config.useCache, config.huggingFaceTokenProvider)

    /**
     * Downloads and caches a file.
     *
     * @param url The URL or local path to read.
     * @param filename The name of the file; the cache names files after their URL.
     * @return The bytes of the decompressed file.
     */
    override suspend fun downloadAndCacheFile(url: String, filename: String): ByteArray =
        withContext(Dispatchers.Default) { sources.readGzipDecoded(url, DatasetLimits.IDX_FILE_BYTES) }

    public companion object {
        public fun create(): MNISTLoaderLinux = MNISTLoaderLinux(MNISTLoaderConfig())
        public fun create(cacheDir: String): MNISTLoaderLinux = MNISTLoaderLinux(MNISTLoaderConfig(cacheDir = cacheDir))
        public fun create(config: MNISTLoaderConfig): MNISTLoaderLinux = MNISTLoaderLinux(config)
    }
}
