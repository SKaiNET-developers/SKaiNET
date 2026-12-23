package sk.ainet.data.cifar10

import kotlinx.io.files.Path
import sk.ainet.data.common.CommonDatasetSourceReader
import sk.ainet.data.common.DatasetArchiveFormatException
import sk.ainet.data.common.DatasetFiles
import sk.ainet.data.common.DatasetLimits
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

        val archive = entries ?: batchEntries().also { batches ->
            val allWritten = config.useCache && batches.isNotEmpty() && batches.all {
                DatasetFiles.write(Path(config.cacheDir, EXTRACTED_DIR, it.name.substringAfterLast('/')), it.bytes())
            }
            // With the batch files on disk the next call reads them there, and the archive can go.
            if (!allWritten) entries = batches
        }
        val entry = archive.firstOrNull { it.name.substringAfterLast('/') == batchFilename }
            ?: throw IllegalStateException("Batch file not found in the CIFAR-10 archive: $batchFilename")
        return entry.bytes()
    }

    private suspend fun batchEntries(): List<Tar.TarEntry> = Cifar10Archive.batchEntries(
        Gzip.decode(sources.read(config.archiveUri, DatasetLimits.CIFAR10_DOWNLOAD_BYTES), Cifar10Archive.MAX_ARCHIVE_BYTES)
    )

    private companion object {
        const val EXTRACTED_DIR = "cifar-10-batches-bin"
    }
}

/** What every target takes from a CIFAR-10 archive, after it has decoded the gzip around it. */
internal object Cifar10Archive {
    /** The binary archive unpacks to about 184 MB; 512 MiB leaves room and still stops a bomb. */
    const val MAX_ARCHIVE_BYTES: Long = 512L shl 20

    val BATCH_FILES: Set<String> = setOf(
        CIFAR10Constants.DATA_BATCH_1_FILENAME, CIFAR10Constants.DATA_BATCH_2_FILENAME, CIFAR10Constants.DATA_BATCH_3_FILENAME,
        CIFAR10Constants.DATA_BATCH_4_FILENAME, CIFAR10Constants.DATA_BATCH_5_FILENAME, CIFAR10Constants.TEST_BATCH_FILENAME,
    )

    /** The last path segment of an entry: the name its bytes are kept under. */
    fun fileName(entry: Tar.TarEntry): String = entry.name.substringAfterLast('/')

    /**
     * The entries of the tar archive that are batch files of CIFAR-10. Nothing else from the archive is kept
     * or written, a name that leaves the archive is refused by [Tar.entries], and a batch file that is there
     * twice (in two directories) is refused: files are kept by their last path segment, so one would take
     * the place of the other.
     */
    fun batchEntries(tar: ByteArray): List<Tar.TarEntry> {
        val batches = Tar.entries(tar).filter { fileName(it) in BATCH_FILES }
        val seen = HashSet<String>()
        for (entry in batches) {
            if (!seen.add(fileName(entry))) {
                throw DatasetArchiveFormatException("tar: the CIFAR-10 archive holds ${fileName(entry)} more than once")
            }
        }
        return batches
    }
}
