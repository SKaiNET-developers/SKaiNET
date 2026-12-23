package sk.ainet.data.cifar10

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import sk.ainet.data.common.DatasetLimits
import sk.ainet.data.common.JvmDatasetSourceReader
import sk.ainet.data.common.gunzip
import java.io.File
import java.io.FileOutputStream

/**
 * JVM implementation of the CIFAR-10 loader.
 *
 * Downloads the CIFAR-10 binary archive, extracts batch files, and caches them locally.
 *
 * @property config The configuration for the CIFAR-10 loader.
 */
public class CIFAR10LoaderJvm(config: CIFAR10LoaderConfig) : CIFAR10LoaderCommon(config) {
    private val sources = JvmDatasetSourceReader(
        cacheDir = config.cacheDir,
        useCache = config.useCache,
        huggingFaceTokenProvider = config.huggingFaceTokenProvider,
        useEnvironmentHuggingFaceToken = config.useEnvironmentHuggingFaceToken,
        maxDownloadBytes = DatasetLimits.CIFAR10_DOWNLOAD_BYTES
    )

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

        // Check if we need to resolve and extract the archive
        if (!extractedDir.exists() || !config.useCache) {
            println("Extracting CIFAR-10 archive...")
            extractBatches(sources.read(config.archiveUri), extractedDir)
        }

        if (!batchFile.exists()) {
            throw IllegalStateException("Batch file not found after extraction: ${batchFile.path}")
        }

        return@withContext batchFile.readBytes()
    }

    /**
     * Writes the batch files of the `.tar.gz` archive into [extractedDir], each under its file name. The
     * names come from a fixed list, never from the archive, so nothing is written outside the directory.
     */
    private fun extractBatches(archiveBytes: ByteArray, extractedDir: File) {
        val batches = Cifar10Archive.batchEntries(archiveBytes.gunzip(Cifar10Archive.MAX_ARCHIVE_BYTES))
        extractedDir.mkdirs()
        for (entry in batches) {
            val outputFile = File(extractedDir, Cifar10Archive.fileName(entry))
            FileOutputStream(outputFile).use { it.write(entry.bytes()) }
            println("Extracted: ${outputFile.path}")
        }
    }

    public companion object {
        /**
         * Creates a new instance of CIFAR10LoaderJvm with the default configuration.
         *
         * @return A new instance of CIFAR10LoaderJvm.
         */
        public fun create(): CIFAR10LoaderJvm {
            return CIFAR10LoaderJvm(CIFAR10LoaderConfig())
        }

        /**
         * Creates a new instance of CIFAR10LoaderJvm with a custom cache directory.
         *
         * @param cacheDir The directory to use for caching.
         * @return A new instance of CIFAR10LoaderJvm.
         */
        public fun create(cacheDir: String): CIFAR10LoaderJvm {
            return CIFAR10LoaderJvm(CIFAR10LoaderConfig(cacheDir = cacheDir))
        }

        /**
         * Creates a new instance of CIFAR10LoaderJvm with a custom configuration.
         *
         * @param config The configuration to use.
         * @return A new instance of CIFAR10LoaderJvm.
         */
        public fun create(config: CIFAR10LoaderConfig): CIFAR10LoaderJvm {
            return CIFAR10LoaderJvm(config)
        }
    }
}
