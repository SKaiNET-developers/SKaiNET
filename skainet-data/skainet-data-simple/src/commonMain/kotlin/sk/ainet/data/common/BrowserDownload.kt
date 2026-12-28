package sk.ainet.data.common

import kotlinx.coroutines.CancellationException

/**
 * A download in a browser. A page may only read an answer from another origin when that server
 * allows it, and when it does not, `fetch` fails with no more than "Failed to fetch". This adds
 * the address and the usual cause to such a failure (#1842).
 */
internal object BrowserDownload {

    suspend fun <R> explained(url: String, download: suspend () -> R): R = try {
        download()
    } catch (e: CancellationException) {
        throw e
    } catch (e: Throwable) {
        throw IllegalStateException(message(url, e), e)
    }

    fun message(url: String, cause: Throwable): String =
        "The browser could not download $url: ${cause.message ?: cause::class.simpleName}. " +
            "A page may only read a file from another origin when that server sends an " +
            "Access-Control-Allow-Origin header, and it cannot read an http: address from an https: page. " +
            "The default addresses of MNIST and Fashion-MNIST do not send that header. " +
            "Serve the files with your page, or from a host that allows your origin, " +
            "and pass their addresses in the loader's config."
}
