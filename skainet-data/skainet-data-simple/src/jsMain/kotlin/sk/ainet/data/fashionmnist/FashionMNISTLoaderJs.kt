package sk.ainet.data.fashionmnist

import io.ktor.client.HttpClient
import io.ktor.client.engine.js.Js
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import sk.ainet.data.common.BrowserDownload
import sk.ainet.data.common.DatasetDownload
import sk.ainet.data.common.DatasetLimits
import sk.ainet.data.common.Gzip

/**
 * JS (browser) implementation of the Fashion-MNIST loader. gzip is decoded by the inflater in common
 * code. A browser has no files, so every load downloads again.
 */
public class FashionMNISTLoaderJs(config: FashionMNISTLoaderConfig) : FashionMNISTLoaderCommon(config) {

    override suspend fun downloadAndCacheFile(url: String, filename: String): ByteArray =
        withContext(Dispatchers.Default) {
            println("[FashionMNIST][JS] Downloading file: $url")
            Gzip.decodeIfGzip(downloadFile(url), DatasetLimits.IDX_FILE_BYTES)
        }

    private suspend fun downloadFile(url: String): ByteArray {
        val client = HttpClient(Js) {}
        try {
            return BrowserDownload.explained(url) { DatasetDownload.get(client, url, DatasetLimits.IDX_FILE_BYTES) }
        } finally {
            client.close()
        }
    }

    public companion object {
        public fun create(): FashionMNISTLoaderJs = FashionMNISTLoaderJs(FashionMNISTLoaderConfig())
        public fun create(cacheDir: String): FashionMNISTLoaderJs = FashionMNISTLoaderJs(FashionMNISTLoaderConfig(cacheDir = cacheDir))
        public fun create(config: FashionMNISTLoaderConfig): FashionMNISTLoaderJs = FashionMNISTLoaderJs(config)
    }
}
