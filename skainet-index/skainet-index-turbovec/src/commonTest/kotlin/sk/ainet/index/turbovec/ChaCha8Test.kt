package sk.ainet.index.turbovec

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

/**
 * Pins the word stream against `rand_chacha` 0.3.1 `ChaCha8Rng`.
 *
 * Expected values were printed by a Rust program using `rand_chacha = "=0.3.1"` (the version
 * turbovec 1.1.2 pins), except [zeroKeyMatchesThePublishedKeystream], which is independent of it.
 */
class ChaCha8Test {

    private fun rotationSeed(): ByteArray = intArrayOf(
        164, 143, 161, 123, 88, 50, 61, 10, 234, 184, 161, 204, 105, 1, 20, 184, 43, 140, 200,
        117, 24, 180, 247, 84, 141, 68, 110, 161, 228, 223, 32, 242,
    ).let { b -> ByteArray(b.size) { b[it].toByte() } }

    private fun ChaCha8.words(n: Int): List<UInt> = List(n) { nextInt().toUInt() }
    private fun ChaCha8.longs(n: Int): List<ULong> = List(n) { nextLong().toULong() }
    private fun ChaCha8.skip(n: Int) = repeat(n) { nextInt() }

    @Test
    fun zeroKeyMatchesThePublishedKeystream() {
        // ChaCha8, 256-bit zero key, zero nonce: keystream starts 3e 00 ef 2f 89 5f 40 d6 ...
        val rng = ChaCha8(ByteArray(32))
        assertEquals(listOf(0x2fef003eu, 0xd6405f89u, 0xe8b85b7fu, 0xa1a5091fu), rng.words(4))
    }

    @Test
    fun firstWords() {
        assertEquals(
            listOf(
                962419617u, 2928721845u, 628724104u, 4081401798u,
                3317060492u, 1836168968u, 1477863250u, 2694492921u,
            ),
            ChaCha8(rotationSeed()).words(8),
        )
    }

    @Test
    fun wordsAcrossTheFourBlockBufferOfTheReference() {
        // rand_chacha refills its buffer after 64 words; words 60..67 cross that point.
        val rng = ChaCha8(rotationSeed()).apply { skip(60) }
        assertEquals(
            listOf(
                2201985815u, 2895904328u, 3708109879u, 428816906u,
                1229441815u, 870314140u, 3669642220u, 941481546u,
            ),
            rng.words(8),
        )
    }

    @Test
    fun longsAreTwoWordsLowHalfFirst() {
        assertEquals(
            listOf(
                12578764544318200737uL, 17529487244874322312uL,
                7886285670807131020uL, 11572758976476374866uL,
            ),
            ChaCha8(rotationSeed()).longs(4),
        )
    }

    @Test
    fun longThatStraddlesARefillJoinsBothSides() {
        // After 63 words the next long takes word 63 and word 64: the case where the reference
        // joins the last word of one buffer with the first word of the next.
        val rng = ChaCha8(rotationSeed()).apply { skip(63) }
        assertEquals(
            listOf(5280412388188699146uL, 15760993323791151260uL, 840250394660429386uL),
            rng.longs(3),
        )
    }

    @Test
    fun farIntoTheStream() {
        // Word 100000 is in block 6250. A rotation of the largest dim draws 98304 words.
        val rng = ChaCha8(rotationSeed()).apply { skip(100_000) }
        assertEquals(listOf(4201447807u, 1868511108u, 1090370049u, 110397246u), rng.words(4))
    }

    @Test
    fun rejectsASeedOfTheWrongLength() {
        assertFailsWith<IllegalArgumentException> { ChaCha8(ByteArray(16)) }
    }
}
