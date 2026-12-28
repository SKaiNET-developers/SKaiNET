package sk.ainet.data.mnist

import io.ktor.client.HttpClient
import io.ktor.client.engine.js.Js
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import sk.ainet.data.common.BrowserDownload
import sk.ainet.data.common.DatasetDownload
import sk.ainet.data.common.DatasetLimits
import sk.ainet.data.common.Gzip

/**
 * WASM JS implementation of the MNIST loader.
 *
 * @property config The configuration for the MNIST loader.
 */
public class MNISTLoaderWasmJs(config: MNISTLoaderConfig) : MNISTLoaderCommon(config) {

    /**
     * Downloads and caches a file.
     *
     * @param url The URL to download from.
     * @param filename The name of the file to save.
     * @return The bytes of the decompressed file.
     */
    override suspend fun downloadAndCacheFile(url: String, filename: String): ByteArray =
        withContext(Dispatchers.Default) {
            // In WASM JS, we don't have file system access, so we can't cache files
            // We'll just download the file every time
            println("Downloading file: $url")
            val data = downloadFile(url)

            // The browser has no synchronous inflater that Kotlin/Wasm can call; the common one decodes.
            return@withContext Gzip.decodeIfGzip(data, DatasetLimits.IDX_FILE_BYTES)
        }

    /**
     * Downloads a file from a URL.
     *
     * @param url The URL to download from.
     * @return The bytes of the file.
     */
    private suspend fun downloadFile(url: String): ByteArray {
        val client = HttpClient(Js) {
            // No plugins needed for basic functionality
        }

        try {
            return BrowserDownload.explained(url) { DatasetDownload.get(client, url, DatasetLimits.IDX_FILE_BYTES) }
        } finally {
            client.close()
        }
    }

    public companion object {
        /**
         * Creates a new instance of MNISTLoaderWasmJs with the default configuration.
         *
         * @return A new instance of MNISTLoaderWasmJs.
         */
        public fun create(): MNISTLoaderWasmJs {
            return MNISTLoaderWasmJs(MNISTLoaderConfig())
        }

        /**
         * Creates a new instance of MNISTLoaderWasmJs with a custom cache directory.
         *
         * @param cacheDir The directory to use for caching.
         * @return A new instance of MNISTLoaderWasmJs.
         */
        public fun create(cacheDir: String): MNISTLoaderWasmJs {
            return MNISTLoaderWasmJs(MNISTLoaderConfig(cacheDir = cacheDir))
        }

        /**
         * Creates a new instance of MNISTLoaderWasmJs with a custom configuration.
         *
         * @param config The configuration to use.
         * @return A new instance of MNISTLoaderWasmJs.
         */
        public fun create(config: MNISTLoaderConfig): MNISTLoaderWasmJs {
            return MNISTLoaderWasmJs(config)
        }
    }
}
