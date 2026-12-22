package sk.ainet.data.mnist

import io.ktor.client.HttpClient
import io.ktor.client.call.body
import io.ktor.client.engine.js.Js
import io.ktor.client.request.get
import io.ktor.client.statement.HttpResponse
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import sk.ainet.data.common.Gzip

/**
 * JS (browser) implementation of the MNIST loader. gzip is decoded by the inflater in common
 * code. A browser has no files, so every load downloads again.
 */
public class MNISTLoaderJs(config: MNISTLoaderConfig) : MNISTLoaderCommon(config) {

    override suspend fun downloadAndCacheFile(url: String, filename: String): ByteArray =
        withContext(Dispatchers.Default) {
            println("[MNIST][JS] Downloading file: $url")
            Gzip.decodeIfGzip(downloadFile(url))
        }

    private suspend fun downloadFile(url: String): ByteArray {
        val client = HttpClient(Js) {}
        try {
            val httpResponse: HttpResponse = client.get(url)
            return httpResponse.body()
        } finally {
            client.close()
        }
    }

    public companion object {
        public fun create(): MNISTLoaderJs = MNISTLoaderJs(MNISTLoaderConfig())
        public fun create(cacheDir: String): MNISTLoaderJs = MNISTLoaderJs(MNISTLoaderConfig(cacheDir = cacheDir))
        public fun create(config: MNISTLoaderConfig): MNISTLoaderJs = MNISTLoaderJs(config)
    }
}
