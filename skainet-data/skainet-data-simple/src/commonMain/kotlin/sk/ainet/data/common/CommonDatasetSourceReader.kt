package sk.ainet.data.common

import io.ktor.client.HttpClient
import io.ktor.client.request.header
import io.ktor.client.request.prepareGet
import io.ktor.client.statement.bodyAsChannel
import io.ktor.http.contentLength
import io.ktor.http.isSuccess
import io.ktor.utils.io.readRemaining
import kotlinx.io.buffered
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem
import kotlinx.io.readByteArray
import kotlinx.io.write

/**
 * Reads the bytes behind a dataset URI on the targets that have no resolver of their own
 * (Kotlin/Native, and the browser for what the browser cannot decode): `http://` and `https://`
 * through the Ktor engine of the target, a local path or `file://` through kotlinx-io.
 *
 * Downloads are kept under `<cacheDir>/sources` when [useCache] is set and the target has files;
 * where it has none (a browser) the bytes are downloaded each time.
 */
internal class CommonDatasetSourceReader(
    private val cacheDir: String,
    private val useCache: Boolean,
    private val huggingFaceTokenProvider: DatasetHuggingFaceTokenProvider? = null,
) {
    /** The bytes behind [uri]. A download of more than [maxBytes] is refused; a local file is read as it is. */
    suspend fun read(uri: String, maxBytes: Long = DatasetLimits.DEFAULT_BYTES): ByteArray {
        val scheme = uri.substringBefore("://", missingDelimiterValue = "")
        return when (scheme.lowercase()) {
            "http", "https" -> {
                val cached = Path(cacheDir, "sources", cacheName(uri))
                if (useCache) DatasetFiles.readOrNull(cached)?.let { return it }
                download(uri, maxBytes).also { if (useCache) DatasetFiles.write(cached, it) }
            }
            "file" -> DatasetFiles.read(Path(uri.removePrefix("file://")))
            "" -> DatasetFiles.read(Path(uri))
            else -> throw IllegalArgumentException(
                "dataset URI scheme '$scheme' is not supported on this target; use http(s) or a local file: $uri"
            )
        }
    }

    /** The bytes behind [uri], decoded when they are gzip. [maxBytes] limits the download and the decoded size. */
    suspend fun readGzipDecoded(uri: String, maxBytes: Long = DatasetLimits.DEFAULT_BYTES): ByteArray =
        Gzip.decodeIfGzip(read(uri, maxBytes), maxBytes)

    private suspend fun download(uri: String, maxBytes: Long): ByteArray {
        val client = HttpClient()
        try {
            val token = huggingFaceTokenProvider?.token()?.takeIf { it.isNotBlank() && isHuggingFace(uri) }
            return DatasetDownload.get(client, uri, maxBytes, token)
        } finally {
            client.close()
        }
    }

    private fun isHuggingFace(uri: String): Boolean {
        val host = uri.substringAfter("://").substringBefore('/').substringBefore(':').lowercase()
        return host == "huggingface.co" || host.endsWith(".huggingface.co")
    }

    companion object {
        /** A file name for [uri]: its last path segment, made unique by a hash of the whole URI. */
        fun cacheName(uri: String): String {
            val last = uri.substringBefore('?').substringBefore('#').trimEnd('/').substringAfterLast('/')
            val safe = last.filter { it.isLetterOrDigit() || it == '.' || it == '-' || it == '_' }.trimStart('.').take(80)
            val hash = Crc32.of(uri.encodeToByteArray()).toString(16).padStart(8, '0')
            return if (safe.isEmpty()) hash else "$hash-$safe"
        }
    }
}

/** Size limits for what the dataset loaders download and decode. */
internal object DatasetLimits {
    /** Without a limit of the dataset: 1 GiB. */
    const val DEFAULT_BYTES: Long = 1L shl 30

    /** One MNIST or Fashion-MNIST file, compressed or not. The largest holds 47 MB. */
    const val IDX_FILE_BYTES: Long = 64L shl 20

    /** The CIFAR-10 archive as downloaded: 170 MB. */
    const val CIFAR10_DOWNLOAD_BYTES: Long = 256L shl 20
}

/** An HTTP GET whose body is read as it arrives and refused beyond a limit, so that it is never held whole first. */
internal object DatasetDownload {
    suspend fun get(client: HttpClient, uri: String, maxBytes: Long, bearerToken: String? = null): ByteArray =
        get(client, uri, maxBytes, if (bearerToken != null) mapOf("Authorization" to "Bearer $bearerToken") else emptyMap())

    suspend fun get(client: HttpClient, uri: String, maxBytes: Long, headers: Map<String, String>): ByteArray {
        require(maxBytes in 0 until Int.MAX_VALUE) { "maxBytes must be between 0 and ${Int.MAX_VALUE - 1}, got $maxBytes" }
        return client.prepareGet(uri) { headers.forEach { (name, value) -> header(name, value) } }.execute { response ->
            check(response.status.isSuccess()) { "download of $uri failed: HTTP ${response.status.value}" }
            val declared = response.contentLength()
            if (declared != null && declared > maxBytes) tooLarge(uri, maxBytes)
            // One byte more than allowed is asked for: getting it means the body is too long.
            val bytes = response.bodyAsChannel().readRemaining(maxBytes + 1).readByteArray()
            if (bytes.size > maxBytes) tooLarge(uri, maxBytes)
            bytes
        }
    }

    private fun tooLarge(uri: String, maxBytes: Long): Nothing =
        throw IllegalStateException("download of $uri is larger than the limit of $maxBytes bytes")
}

/** File access for the dataset cache. A target without files answers as if nothing were cached. */
internal object DatasetFiles {

    fun read(path: Path): ByteArray = SystemFileSystem.source(path).buffered().use { it.readByteArray() }

    fun readOrNull(path: Path): ByteArray? = try {
        if (SystemFileSystem.exists(path)) read(path) else null
    } catch (_: Exception) {
        null
    }

    /** Writes through a temporary file, so that a cached file is whole or absent. False when the target cannot. */
    fun write(path: Path, bytes: ByteArray): Boolean = try {
        path.parent?.let { SystemFileSystem.createDirectories(it) }
        val temporary = Path(path.parent ?: Path("."), "${path.name}.part")
        SystemFileSystem.sink(temporary).buffered().use { it.write(bytes) }
        SystemFileSystem.atomicMove(temporary, path)
        true
    } catch (_: Exception) {
        false
    }
}
