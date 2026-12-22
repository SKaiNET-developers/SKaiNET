package sk.ainet.data.common

import java.io.ByteArrayOutputStream
import java.util.zip.Deflater
import java.util.zip.GZIPOutputStream
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertTrue

/**
 * The common inflater against zlib, which the JVM has as `java.util.zip`: what zlib compresses, in
 * every level and strategy, must come back unchanged; and a stream with random damage must end in
 * the right bytes or in [DatasetArchiveFormatException], never in another exception and never hang.
 */
class InflaterAgainstZlibTest {

    private val random = Random(1769)

    private fun inputs(): List<ByteArray> = listOf(
        ByteArray(0),
        ByteArray(1) { 42 },
        random.nextBytes(70_000),                                              // does not compress: stored blocks
        ByteArray(300_000) { (it / 1000).toByte() },                           // long runs
        ByteArray(200_000) { if (random.nextInt(10) == 0) random.nextInt().toByte() else (it % 7).toByte() },
        ByteArray(150_000) { "the quick brown fox "[it % 20].code.toByte() },  // text with far matches
        ByteArray(28 * 28 * 64) { if (random.nextInt(5) == 0) random.nextInt(256).toByte() else 0 }, // like MNIST: mostly zero
    )

    private fun deflate(data: ByteArray, level: Int, strategy: Int): ByteArray {
        val deflater = Deflater(level, true).apply { setStrategy(strategy); setInput(data); finish() }
        val out = ByteArrayOutputStream()
        val buffer = ByteArray(8192)
        while (!deflater.finished()) out.write(buffer, 0, deflater.deflate(buffer))
        deflater.end()
        return out.toByteArray()
    }

    private fun gzip(data: ByteArray): ByteArray = ByteArrayOutputStream().also { GZIPOutputStream(it).use { g -> g.write(data) } }.toByteArray()

    @Test
    fun what_zlib_compresses_comes_back_unchanged() {
        for (data in inputs()) {
            for (level in 0..9) {
                for (strategy in listOf(Deflater.DEFAULT_STRATEGY, Deflater.FILTERED, Deflater.HUFFMAN_ONLY)) {
                    val stream = deflate(data, level, strategy)
                    val result = Inflater.inflate(stream, maxOutputBytes = data.size.toLong())
                    assertContentEquals(data, result.toByteArray(), "level $level, strategy $strategy, ${data.size} bytes")
                    assertTrue(result.nextOffset == stream.size)
                }
            }
        }
    }

    @Test
    fun a_damaged_gzip_stream_is_refused_or_decodes_to_the_right_bytes() {
        var refused = 0
        for (data in inputs().drop(1)) {
            val stream = gzip(data)
            repeat(600) {
                val damaged = stream.copyOf()
                repeat(random.nextInt(1, 4)) { damaged[random.nextInt(damaged.size)] = random.nextInt().toByte() }
                try {
                    // Only damage in header bytes that carry no meaning (time, OS) can pass the CRC.
                    assertContentEquals(data, Gzip.decode(damaged, maxOutputBytes = 4L * data.size + 1024))
                } catch (_: DatasetArchiveFormatException) {
                    refused++
                }
            }
        }
        assertTrue(refused > 3000, "most damage has to be noticed, was $refused of 3600")
    }

    @Test
    fun random_bytes_and_damaged_raw_streams_end_without_any_other_exception() {
        // No CRC here, so the result may be anything; the claim is that the decoder returns or
        // refuses, within the output limit, for every input.
        repeat(20_000) {
            val noise = random.nextBytes(random.nextInt(1, 64))
            try {
                assertTrue(Inflater.inflate(noise, maxOutputBytes = 1 shl 16).size <= 1 shl 16)
            } catch (_: DatasetArchiveFormatException) {
            }
        }
        val stream = deflate(inputs()[5], 9, Deflater.DEFAULT_STRATEGY)
        repeat(3_000) {
            val damaged = stream.copyOf(random.nextInt(1, stream.size + 1))
            damaged[random.nextInt(damaged.size)] = random.nextInt().toByte()
            try {
                assertTrue(Inflater.inflate(damaged, maxOutputBytes = 1 shl 20).size <= 1 shl 20)
            } catch (_: DatasetArchiveFormatException) {
            }
        }
    }

    @Test
    fun a_damaged_tar_is_refused_or_read_without_any_other_exception() {
        val tar = Gzip.decode(ArchiveFixtures.bytes(ArchiveFixtures.TAR_PAX))
        repeat(5_000) {
            val damaged = tar.copyOf(if (random.nextBoolean()) tar.size else random.nextInt(tar.size))
            if (damaged.isNotEmpty()) repeat(random.nextInt(1, 4)) { damaged[random.nextInt(damaged.size)] = random.nextInt().toByte() }
            try {
                Tar.entries(damaged).forEach { it.bytes() }
            } catch (_: DatasetArchiveFormatException) {
            }
        }
    }
}
