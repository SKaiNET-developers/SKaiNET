package sk.ainet.data.cifar10

import io.ktor.client.HttpClient
import io.ktor.client.engine.android.Android
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import sk.ainet.data.common.DatasetArchiveFormatException
import sk.ainet.data.common.DatasetDownload
import sk.ainet.data.common.DatasetLimits
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.util.zip.GZIPInputStream

/**
 * Android implementation of the CIFAR-10 loader.
 *
 * Downloads the CIFAR-10 binary archive, extracts batch files, and caches them locally.
 *
 * @property config The configuration for the CIFAR-10 loader.
 */
public class CIFAR10LoaderAndroid(config: CIFAR10LoaderConfig) : CIFAR10LoaderCommon(config) {

    /**
     * Downloads the CIFAR-10 archive and extracts the specified batch file.
     *
     * @param batchFilename The name of the batch file to extract.
     * @return The bytes of the extracted batch file.
     */
    override suspend fun downloadAndExtractBatch(batchFilename: String): ByteArray = withContext(Dispatchers.IO) {
        val cacheDir = File(config.cacheDir)
        if (!cacheDir.exists()) {
            cacheDir.mkdirs()
        }

        val extractedDir = File(cacheDir, "cifar-10-batches-bin")
        val batchFile = File(extractedDir, batchFilename)

        // Check if the batch file already exists in cache
        if (config.useCache && batchFile.exists()) {
            println("Using cached file: ${batchFile.path}")
            return@withContext batchFile.readBytes()
        }

        // Check if we need to download and extract the archive
        if (!extractedDir.exists() || !config.useCache) {
            val archiveFile = File(cacheDir, CIFAR10Constants.ARCHIVE_FILENAME)

            // Download if not cached
            if (!archiveFile.exists() || !config.useCache) {
                println("Downloading CIFAR-10 archive: ${CIFAR10Constants.DOWNLOAD_URL}")
                downloadFile(CIFAR10Constants.DOWNLOAD_URL, archiveFile.path)
            } else {
                println("Using cached archive: ${archiveFile.path}")
            }

            // Extract the archive
            println("Extracting CIFAR-10 archive...")
            extractTarGz(archiveFile.path, cacheDir.path)
        }

        if (!batchFile.exists()) {
            throw IllegalStateException("Batch file not found after extraction: ${batchFile.path}")
        }

        return@withContext batchFile.readBytes()
    }

    private suspend fun downloadFile(url: String, outputPath: String) {
        val client = HttpClient(Android) {
            // No plugins needed for basic functionality
        }

        try {
            val file = File(outputPath)
            val responseBody = DatasetDownload.get(client, url, DatasetLimits.CIFAR10_DOWNLOAD_BYTES)
            file.writeBytes(responseBody)

            println("File saved to ${file.path} (${responseBody.size} bytes)")
        } finally {
            client.close()
        }
    }

    /**
     * Writes the batch files of the `.tar.gz` archive into `cifar-10-batches-bin` under [outputDir], each
     * under its file name. The names come from a fixed list, never from the archive, so nothing is written
     * outside the directory.
     */
    private fun extractTarGz(archivePath: String, outputDir: String) {
        val limit = Cifar10Archive.MAX_ARCHIVE_BYTES
        val tarBytes = try {
            GZIPInputStream(FileInputStream(archivePath)).use { gzipIn ->
                // Read in pieces and counted: InputStream.readNBytes needs Android 13.
                val decoded = ByteArrayOutputStream()
                val buffer = ByteArray(64 * 1024)
                while (true) {
                    val len = gzipIn.read(buffer)
                    if (len < 0) break
                    if (decoded.size() + len.toLong() > limit) {
                        throw DatasetArchiveFormatException("gzip: the output is longer than the limit of $limit bytes")
                    }
                    decoded.write(buffer, 0, len)
                }
                decoded.toByteArray()
            }
        } catch (e: IOException) {
            throw DatasetArchiveFormatException("gzip: ${e.message}")
        }

        val batches = Cifar10Archive.batchEntries(tarBytes)
        val extractedDir = File(outputDir, "cifar-10-batches-bin")
        extractedDir.mkdirs()
        for (entry in batches) {
            val outputFile = File(extractedDir, Cifar10Archive.fileName(entry))
            FileOutputStream(outputFile).use { it.write(entry.bytes()) }
            println("Extracted: ${outputFile.path}")
        }
    }

    public companion object {
        public fun create(): CIFAR10LoaderAndroid = CIFAR10LoaderAndroid(CIFAR10LoaderConfig())
        public fun create(cacheDir: String): CIFAR10LoaderAndroid = CIFAR10LoaderAndroid(CIFAR10LoaderConfig(cacheDir = cacheDir))
        public fun create(config: CIFAR10LoaderConfig): CIFAR10LoaderAndroid = CIFAR10LoaderAndroid(config)
    }
}
