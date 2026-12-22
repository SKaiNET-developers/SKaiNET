package sk.ainet.data.common

import io.ktor.client.HttpClient
import io.ktor.client.call.body
import io.ktor.client.request.get
import io.ktor.client.request.header
import io.ktor.http.isSuccess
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
    suspend fun read(uri: String): ByteArray {
        val scheme = uri.substringBefore("://", missingDelimiterValue = "")
        return when (scheme.lowercase()) {
            "http", "https" -> {
                val cached = Path(cacheDir, "sources", cacheName(uri))
                if (useCache) DatasetFiles.readOrNull(cached)?.let { return it }
                download(uri).also { if (useCache) DatasetFiles.write(cached, it) }
            }
            "file" -> DatasetFiles.read(Path(uri.removePrefix("file://")))
            "" -> DatasetFiles.read(Path(uri))
            else -> throw IllegalArgumentException(
                "dataset URI scheme '$scheme' is not supported on this target; use http(s) or a local file: $uri"
            )
        }
    }

    /** The bytes behind [uri], decoded when they are gzip. */
    suspend fun readGzipDecoded(uri: String, maxOutputBytes: Long = Gzip.DEFAULT_MAX_OUTPUT_BYTES): ByteArray =
        Gzip.decodeIfGzip(read(uri), maxOutputBytes)

    private suspend fun download(uri: String): ByteArray {
        val client = HttpClient()
        try {
            val token = huggingFaceTokenProvider?.token()?.takeIf { it.isNotBlank() && isHuggingFace(uri) }
            val response = client.get(uri) { if (token != null) header("Authorization", "Bearer $token") }
            check(response.status.isSuccess()) { "download of $uri failed: HTTP ${response.status.value}" }
            return response.body()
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
