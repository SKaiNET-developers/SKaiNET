package sk.ainet.data.common

import io.ktor.client.HttpClient
import io.ktor.client.engine.cio.CIO
import io.ktor.client.plugins.HttpTimeout
import sk.ainet.data.source.CachePolicy
import sk.ainet.data.source.DataSourceAuthToken
import sk.ainet.data.source.DataSourceRemoteContent
import sk.ainet.data.source.DataSourceRequest
import sk.ainet.data.source.JvmDataSourceResolver
import sk.ainet.data.source.RemoteDataSourceFetcher
import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.util.zip.GZIPInputStream

/**
 * Reads the bytes behind a dataset URI on the JVM through the resolver of `skainet-data-source`, which
 * keeps downloads under `<cacheDir>/sources`. A download of more than [maxDownloadBytes] is refused.
 */
internal class JvmDatasetSourceReader(
    cacheDir: String,
    useCache: Boolean,
    private val huggingFaceTokenProvider: DatasetHuggingFaceTokenProvider? = null,
    useEnvironmentHuggingFaceToken: Boolean = false,
    maxDownloadBytes: Long = DatasetLimits.DEFAULT_BYTES,
) {
    private val resolver = JvmDataSourceResolver(
        cacheDir = File(cacheDir, "sources"),
        fetcher = LimitedFetcher(maxDownloadBytes),
        useEnvironmentHuggingFaceToken = useEnvironmentHuggingFaceToken
    )
    private val cachePolicy = if (useCache) CachePolicy.Use else CachePolicy.Refresh

    suspend fun read(uri: String): ByteArray {
        val artifact = resolver.resolve(
            DataSourceRequest(
                uri = uri,
                cachePolicy = cachePolicy,
                huggingFaceToken = DataSourceAuthToken.fromOrNull(huggingFaceTokenProvider?.token())
            )
        )
        return artifact.readBytes()
    }

    /** The bytes behind [uri], decoded when they are gzip; more than [maxBytes] decoded bytes are refused. */
    suspend fun readGzipDecoded(uri: String, maxBytes: Long = DatasetLimits.DEFAULT_BYTES): ByteArray =
        read(uri).gunzipIfNeeded(maxBytes)
}

/**
 * Downloads with a limit. The fetcher of `skainet-data-source` has none; this one reads the body as it
 * arrives and gives up beyond [maxBytes].
 */
private class LimitedFetcher(private val maxBytes: Long) : RemoteDataSourceFetcher {
    override suspend fun fetch(uri: String, headers: Map<String, String>): DataSourceRemoteContent {
        val client = HttpClient(CIO) {
            install(HttpTimeout) {
                requestTimeoutMillis = 600_000
                connectTimeoutMillis = 60_000
                socketTimeoutMillis = 600_000
            }
        }
        try {
            return DataSourceRemoteContent.fromBytes(DatasetDownload.get(client, uri, maxBytes, headers))
        } finally {
            client.close()
        }
    }
}

/** Decodes gzip with `java.util.zip`. More than [maxBytes] decoded bytes, and a stream that is not gzip, are refused. */
internal fun ByteArray.gunzip(maxBytes: Long = DatasetLimits.DEFAULT_BYTES): ByteArray =
    try {
        GZIPInputStream(ByteArrayInputStream(this)).use { it.readAtMost(maxBytes) }
    } catch (e: IOException) {
        throw DatasetArchiveFormatException("gzip: ${e.message}")
    }

internal fun ByteArray.gunzipIfNeeded(maxBytes: Long = DatasetLimits.DEFAULT_BYTES): ByteArray {
    return if (isGzip()) gunzip(maxBytes) else this
}

/** Reads the stream to its end, and refuses it when it holds more than [maxBytes]. */
internal fun InputStream.readAtMost(maxBytes: Long): ByteArray {
    require(maxBytes in 0 until Int.MAX_VALUE) { "maxBytes must be between 0 and ${Int.MAX_VALUE - 1}, got $maxBytes" }
    // One byte more than allowed is asked for: getting it means the stream is too long.
    val bytes = readNBytes((maxBytes + 1).toInt())
    if (bytes.size > maxBytes) throw DatasetArchiveFormatException("gzip: the output is longer than the limit of $maxBytes bytes")
    return bytes
}

private fun ByteArray.isGzip(): Boolean {
    return size >= 2 && this[0] == 0x1f.toByte() && this[1] == 0x8b.toByte()
}
