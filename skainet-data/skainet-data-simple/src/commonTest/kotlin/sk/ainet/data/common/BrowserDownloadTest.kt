package sk.ainet.data.common

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertSame
import kotlin.test.assertTrue

/** A failed download in a browser names the address and the usual cause (#1842). */
class BrowserDownloadTest {

    @Test
    fun a_download_that_works_returns_its_result() = runTest {
        assertEquals(3, BrowserDownload.explained("https://example.org/a.gz") { 3 })
    }

    @Test
    fun a_failure_names_the_address_the_cause_and_the_way_out() = runTest {
        val cause = RuntimeException("Failed to fetch")
        val failure = assertFailsWith<IllegalStateException> {
            BrowserDownload.explained<Int>("https://example.org/a.gz") { throw cause }
        }
        assertSame(cause, failure.cause)
        val message = failure.message.orEmpty()
        assertTrue("https://example.org/a.gz" in message, message)
        assertTrue("Failed to fetch" in message, message)
        assertTrue("Access-Control-Allow-Origin" in message, message)
        assertTrue("config" in message, message)
    }

    @Test
    fun a_cancellation_is_passed_on_as_it_is() = runTest {
        val cancellation = CancellationException("stopped")
        val thrown = assertFailsWith<CancellationException> {
            BrowserDownload.explained<Int>("https://example.org/a.gz") { throw cancellation }
        }
        assertSame(cancellation, thrown)
    }
}
