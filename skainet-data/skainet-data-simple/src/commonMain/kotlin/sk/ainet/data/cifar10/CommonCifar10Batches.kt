package sk.ainet.data.cifar10

import kotlinx.io.files.Path
import sk.ainet.data.common.CommonDatasetSourceReader
import sk.ainet.data.common.DatasetFiles
import sk.ainet.data.common.Gzip
import sk.ainet.data.common.Tar

/**
 * The batch files of the CIFAR-10 archive for the targets without `java.util.zip`: the archive is
 * read through [CommonDatasetSourceReader], decoded with the common gzip and tar readers, and its
 * batch files are kept under `<cacheDir>/cifar-10-batches-bin` when the target has files. Where it
 * has none, the decoded archive stays in memory for the life of the loader.
 */
internal class CommonCifar10Batches(private val config: CIFAR10LoaderConfig) {

    private val sources = CommonDatasetSourceReader(config.cacheDir, config.useCache, config.huggingFaceTokenProvider)
    private var entries: List<Tar.TarEntry>? = null

    suspend fun batch(batchFilename: String): ByteArray {
        val cached = Path(config.cacheDir, EXTRACTED_DIR, batchFilename)
        if (config.useCache) DatasetFiles.readOrNull(cached)?.let { return it }

        val archive = entries ?: Tar.entries(Gzip.decode(sources.read(config.archiveUri), MAX_ARCHIVE_BYTES)).also { decoded ->
            val batches = decoded.filter { it.name.endsWith(".bin") }
            val allWritten = config.useCache && batches.isNotEmpty() && batches.all {
                DatasetFiles.write(Path(config.cacheDir, EXTRACTED_DIR, it.name.substringAfterLast('/')), it.bytes())
            }
            // With the batch files on disk the next call reads them there, and the archive can go.
            if (!allWritten) entries = decoded
        }
        val entry = archive.firstOrNull { it.name.substringAfterLast('/') == batchFilename }
            ?: throw IllegalStateException("Batch file not found in the CIFAR-10 archive: $batchFilename")
        return entry.bytes()
    }

    private companion object {
        const val EXTRACTED_DIR = "cifar-10-batches-bin"

        /** The binary archive unpacks to about 184 MB; 512 MiB leaves room and still stops a bomb. */
        const val MAX_ARCHIVE_BYTES = 512L shl 20
    }
}
