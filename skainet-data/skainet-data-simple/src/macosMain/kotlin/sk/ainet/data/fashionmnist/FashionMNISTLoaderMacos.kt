package sk.ainet.data.fashionmnist

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import sk.ainet.data.common.CommonDatasetSourceReader
import sk.ainet.data.common.DatasetLimits

/**
 * Macos implementation of the Fashion-MNIST loader: the files are downloaded through Ktor or read from
 * a local path, kept under the cache directory, and gzip is decoded by the inflater in common code.
 *
 * @property config The configuration for the Fashion-MNIST loader.
 */
public class FashionMNISTLoaderMacos(config: FashionMNISTLoaderConfig) : FashionMNISTLoaderCommon(config) {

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
        public fun create(): FashionMNISTLoaderMacos = FashionMNISTLoaderMacos(FashionMNISTLoaderConfig())
        public fun create(cacheDir: String): FashionMNISTLoaderMacos = FashionMNISTLoaderMacos(FashionMNISTLoaderConfig(cacheDir = cacheDir))
        public fun create(config: FashionMNISTLoaderConfig): FashionMNISTLoaderMacos = FashionMNISTLoaderMacos(config)
    }
}
