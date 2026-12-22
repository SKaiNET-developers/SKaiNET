package sk.ainet.data.common

import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.runBlocking
import java.net.InetSocketAddress
import kotlin.io.path.createTempDirectory
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/** The download limit of [CommonDatasetSourceReader] against a server on this machine. */
class DatasetDownloadLimitTest {

    private lateinit var server: HttpServer
    private val body = ByteArray(200_000) { (it % 251).toByte() }
    private var endlessBytesSent = 0L

    @BeforeTest
    fun start() {
        server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        // With the length in the header.
        server.createContext("/sized") { exchange ->
            exchange.sendResponseHeaders(200, body.size.toLong())
            exchange.responseBody.use { it.write(body) }
        }
        // Chunked, without a length.
        server.createContext("/chunked") { exchange ->
            exchange.sendResponseHeaders(200, 0)
            exchange.responseBody.use { it.write(body) }
        }
        // A body that does not end until the client goes away.
        server.createContext("/endless") { exchange ->
            exchange.sendResponseHeaders(200, 0)
            val chunk = ByteArray(64 * 1024)
            try {
                exchange.responseBody.use { out ->
                    while (endlessBytesSent < 512L * 1024 * 1024) {
                        out.write(chunk)
                        endlessBytesSent += chunk.size
                    }
                }
            } catch (_: java.io.IOException) {
                // the client closed the connection, as it should
            }
        }
        server.createContext("/missing") { exchange ->
            exchange.sendResponseHeaders(404, -1)
            exchange.close()
        }
        server.start()
    }

    @AfterTest
    fun stop() = server.stop(0)

    private fun url(path: String) = "http://127.0.0.1:${server.address.port}$path"

    private fun reader() = CommonDatasetSourceReader(createTempDirectory("skainet-download").toString(), useCache = false)

    @Test
    fun a_body_within_the_limit_is_read_whole() = runBlocking {
        for (path in listOf("/sized", "/chunked")) {
            assertContentEquals(body, reader().read(url(path), maxBytes = body.size.toLong()), path)
            assertContentEquals(body, reader().read(url(path)), path)
        }
    }

    @Test
    fun a_body_longer_than_the_limit_is_refused_with_and_without_a_declared_length() = runBlocking {
        for (path in listOf("/sized", "/chunked")) {
            val error = assertFailsWith<IllegalStateException>(path) { reader().read(url(path), maxBytes = body.size - 1L) }
            assertTrue(error.message!!.contains("larger than the limit of ${body.size - 1} bytes"), error.message)
        }
    }

    @Test
    fun a_body_without_end_is_given_up_at_the_limit() = runBlocking {
        val limit = 1L shl 20
        assertFailsWith<IllegalStateException> { reader().read(url("/endless"), maxBytes = limit) }
        // The server offers 512 MiB; the client must have left long before that.
        assertTrue(endlessBytesSent < 64L * 1024 * 1024, "the server had sent $endlessBytesSent bytes")
    }

    @Test
    fun a_failed_request_is_reported() = runBlocking {
        val error = assertFailsWith<IllegalStateException> { reader().read(url("/missing")) }
        assertEquals(true, error.message?.contains("HTTP 404"))
    }

    private fun jvmReader(maxDownloadBytes: Long) =
        JvmDatasetSourceReader(createTempDirectory("skainet-download").toString(), useCache = false, maxDownloadBytes = maxDownloadBytes)

    private fun messages(error: Throwable): String = generateSequence(error) { it.cause }.joinToString(" / ") { it.message.orEmpty() }

    @Test
    fun the_jvm_reader_reads_a_body_within_its_limit() = runBlocking {
        for (path in listOf("/sized", "/chunked")) {
            assertContentEquals(body, jvmReader(body.size.toLong()).read(url(path)), path)
        }
    }

    @Test
    fun the_jvm_reader_refuses_a_body_longer_than_its_limit() = runBlocking {
        for (path in listOf("/sized", "/chunked")) {
            val error = assertFailsWith<Exception>(path) { jvmReader(body.size - 1L).read(url(path)) }
            assertTrue(messages(error).contains("larger than the limit of ${body.size - 1} bytes"), messages(error))
        }
    }

    @Test
    fun the_jvm_reader_gives_up_a_body_without_end_at_its_limit() = runBlocking {
        val error = assertFailsWith<Exception> { jvmReader(1L shl 20).read(url("/endless")) }
        assertTrue(messages(error).contains("larger than the limit"), messages(error))
        assertTrue(endlessBytesSent < 64L * 1024 * 1024, "the server had sent $endlessBytesSent bytes")
    }
}
