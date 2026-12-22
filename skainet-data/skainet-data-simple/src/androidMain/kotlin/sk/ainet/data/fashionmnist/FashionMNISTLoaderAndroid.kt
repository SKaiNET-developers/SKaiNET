package sk.ainet.data.fashionmnist

import io.ktor.client.HttpClient
import io.ktor.client.engine.android.Android
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import sk.ainet.data.common.DatasetArchiveFormatException
import sk.ainet.data.common.DatasetDownload
import sk.ainet.data.common.DatasetLimits
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.util.zip.GZIPInputStream

/**
 * Android implementation of the Fashion-MNIST loader.
 *
 * @property config The configuration for the Fashion-MNIST loader.
 */
public class FashionMNISTLoaderAndroid(config: FashionMNISTLoaderConfig) : FashionMNISTLoaderCommon(config) {

    /**
     * Downloads and caches a file.
     *
     * @param url The URL to download from.
     * @param filename The name of the file to save.
     * @return The bytes of the decompressed file.
     */
    override suspend fun downloadAndCacheFile(url: String, filename: String): ByteArray = withContext(Dispatchers.IO) {
        val cacheDir = File(config.cacheDir)
        if (!cacheDir.exists()) {
            cacheDir.mkdirs()
        }

        val gzipFile = File(cacheDir, filename)
        val decompressedFile = File(cacheDir, filename.removeSuffix(".gz"))

        // Check if the decompressed file already exists in cache
        if (config.useCache && decompressedFile.exists()) {
            println("Using cached file: ${decompressedFile.path}")
            return@withContext decompressedFile.readBytes()
        }

        // Check if the gzip file already exists in cache
        if (!gzipFile.exists() || !config.useCache) {
            println("Downloading Fashion-MNIST file: $url")
            downloadFile(url, gzipFile.path)
        } else {
            println("Using cached gzip file: ${gzipFile.path}")
        }

        // Decompress the gzip file
        println("Decompressing file: ${gzipFile.path}")
        decompressGzipFile(gzipFile.path, decompressedFile.path)

        return@withContext decompressedFile.readBytes()
    }

    /**
     * Downloads a file from a URL.
     *
     * @param url The URL to download from.
     * @param outputPath The path to save the file to.
     */
    private suspend fun downloadFile(url: String, outputPath: String) {
        val client = HttpClient(Android) {
            // No plugins needed for basic functionality
        }

        try {
            val file = File(outputPath)

            val responseBody = DatasetDownload.get(client, url, DatasetLimits.IDX_FILE_BYTES)
            file.writeBytes(responseBody)

            println("File saved to ${file.path}")
        } finally {
            client.close()
        }
    }

    /**
     * Decompresses a gzip file.
     *
     * @param gzipFilePath The path to the gzip file.
     * @param outputFilePath The path to save the decompressed file to.
     */
    private fun decompressGzipFile(gzipFilePath: String, outputFilePath: String) {
        val limit = DatasetLimits.IDX_FILE_BYTES
        val output = File(outputFilePath)
        try {
            GZIPInputStream(FileInputStream(gzipFilePath)).use { gzipInputStream ->
                FileOutputStream(output).use { outputStream ->
                    val buffer = ByteArray(8192)
                    var total = 0L
                    while (true) {
                        val len = gzipInputStream.read(buffer)
                        if (len < 0) break
                        total += len
                        if (total > limit) throw DatasetArchiveFormatException("gzip: the output is longer than the limit of $limit bytes")
                        outputStream.write(buffer, 0, len)
                    }
                }
            }
        } catch (e: Exception) {
            // A partly written file must not be found as a cached one by the next load.
            output.delete()
            throw if (e is IOException) DatasetArchiveFormatException("gzip: ${e.message}") else e
        }
    }

    public companion object {
        /**
         * Creates a new instance of FashionMNISTLoaderAndroid with the default configuration.
         *
         * @return A new instance of FashionMNISTLoaderAndroid.
         */
        public fun create(): FashionMNISTLoaderAndroid {
            return FashionMNISTLoaderAndroid(FashionMNISTLoaderConfig())
        }

        /**
         * Creates a new instance of FashionMNISTLoaderAndroid with a custom cache directory.
         *
         * @param cacheDir The directory to use for caching.
         * @return A new instance of FashionMNISTLoaderAndroid.
         */
        public fun create(cacheDir: String): FashionMNISTLoaderAndroid {
            return FashionMNISTLoaderAndroid(FashionMNISTLoaderConfig(cacheDir = cacheDir))
        }

        /**
         * Creates a new instance of FashionMNISTLoaderAndroid with a custom configuration.
         *
         * @param config The configuration to use.
         * @return A new instance of FashionMNISTLoaderAndroid.
         */
        public fun create(config: FashionMNISTLoaderConfig): FashionMNISTLoaderAndroid {
            return FashionMNISTLoaderAndroid(config)
        }
    }
}
