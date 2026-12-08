package sk.ainet.index.turbovec

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * Saving and loading in the turbovec file format, version 8, and parity with turbovec 1.1.2
 * (upstream commit c3b043b).
 *
 * Three kinds of reference values:
 *
 * - *upstream*: the `file` column of `tests/encode_fingerprint.rs`, frozen by the upstream
 *   project: the hash of `to_bytes()` of eight indexes of 2000 vectors;
 * - *generated snapshots*: length and hash of `to_bytes()` of small indexes, printed by a Rust
 *   program calling the crate;
 * - *generated sync files*: two files that the crate's incremental `sync` wrote, embedded here
 *   without their zero bytes, and the hash of what the crate loads from them.
 *
 * The generated values come from one x86_64 Linux machine without AVX-512, where the reference
 * writes unit layout 0. The hash is 64-bit FNV-1a, as upstream uses.
 */
class Tv8FormatTest {

    private fun lcgVectors(n: Int, dim: Int, seed: ULong): FloatArray {
        var state = seed or 1uL
        return FloatArray(n * dim) {
            state = state * 6364136223846793005uL + 1442695040888963407uL
            ((state shr 32).toLong().toDouble() / 2147483648.0 - 1.0).toFloat()
        }
    }

    private fun cellSeed(dim: Int, bits: Int): ULong = 0x7B00000uL xor (dim.toULong() shl 8) xor bits.toULong()

    private fun idOf(i: Int): Long = (i.toULong() * 0x9E3779B97F4A7C15uL + 17uL).toLong()

    private fun fnv1a(bytes: ByteArray): ULong {
        var h = 0xcbf29ce484222325uL
        for (b in bytes) {
            h = h xor (b.toULong() and 0xFFuL)
            h *= 0x00000100000001b3uL
        }
        return h
    }

    // ---- checksum --------------------------------------------------------------------------

    @Test
    fun crc32cOfTheStandardCheckString() {
        val check = "123456789".encodeToByteArray()
        assertEquals(0xE3069283.toInt(), Crc32c.plain(check))
        assertEquals(0xE3069283.toInt(), Crc32c.checksum(check))
        assertEquals(0, Crc32c.plain(ByteArray(0)))
    }

    @Test
    fun checksumSplitsInThreeFromTheThreshold() {
        val data = ByteArray(5000) { (it * 31 + 7).toByte() }
        assertEquals(Crc32c.plain(data, 0, 4095), Crc32c.checksum(data, 0, 4095))
        for (len in intArrayOf(4096, 4097, 4098, 5000)) {
            val third = len / 3
            val want = Crc32c.combine(
                Crc32c.plain(data, 0, third), Crc32c.plain(data, third, 2 * third), Crc32c.plain(data, 2 * third, len),
            )
            assertEquals(want, Crc32c.checksum(data, 0, len), "len $len")
            assertNotEquals(Crc32c.plain(data, 0, len), Crc32c.checksum(data, 0, len), "len $len")
        }
    }

    @Test
    fun streamedChecksumEqualsTheBufferChecksum() {
        val data = ByteArray(9000) { (it * 131 + 3).toByte() }
        for (len in intArrayOf(0, 1, 100, 4095, 4096, 4097, 8999, 9000)) {
            for (piece in intArrayOf(1, 7, 1365, 5000)) {
                val s = Crc32cStream(len.toLong())
                var p = 0
                while (p < len) {
                    val q = minOf(len, p + piece)
                    s.push(data, p, q)
                    p = q
                }
                assertEquals(Crc32c.checksum(data, 0, len), s.finish(), "len $len piece $piece")
            }
        }
    }

    // ---- snapshots against the reference -----------------------------------------------------

    @Test
    fun snapshotsMatchTheUpstreamFileFingerprints() {
        // (dim, bits, file) of tests/encode_fingerprint.rs: calibrate with and add 2000 LCG rows.
        val golden = listOf(
            Triple(200, 2, 0x19522e0b53ba5defuL),
            Triple(600, 3, 0xe18138d99f087abcuL),
            Triple(768, 4, 0x844df5b7eae8b1dauL),
            Triple(1000, 4, 0xff791c04b22111abuL),
            Triple(1024, 3, 0x0577f764f55e418auL),
            Triple(1536, 2, 0x0924ac32bf36d5b9uL),
            Triple(1536, 4, 0x97c7d2ef5dbf80beuL),
            Triple(3072, 4, 0x616c9e6c26bc761fuL),
        )
        for ((dim, bits, file) in golden) {
            val vectors = lcgVectors(2000, dim, cellSeed(dim, bits))
            val index = TurboQuantIndex(dim, bits)
            index.calibrate(vectors)
            index.add(vectors)
            assertEquals(file, fnv1a(index.toBytes()), "dim=$dim bits=$bits")
        }
    }

    private class Snap(
        val kind: Int, val dim: Int, val bits: Int, val n: Int, val calibrated: Boolean, val length: Int, val hash: ULong,
    )

    private val snaps = listOf(
        Snap(0, 8, 2, 0, false, 33280, 0x4b8c0d5b1544c29auL),
        Snap(0, 8, 2, 5, false, 33280, 0xde7ab8e53d5d93c8uL),
        Snap(0, 16, 3, 32, true, 46484, 0x16f8663dbc07d619uL),
        Snap(0, 64, 4, 70, true, 99492, 0xf68941a72a7a865cuL),
        Snap(0, 200, 2, 64, false, 138016, 0x90dd9077fdb7f581uL),
        Snap(1, 8, 2, 0, false, 50160, 0xd6af884dc4350423uL),
        Snap(1, 16, 3, 33, true, 63620, 0x8dd4e34899ad9a7fuL),
        Snap(1, 64, 4, 100, true, 118292, 0xb43a51c46346f1c6uL),
        Snap(1, 128, 2, 31, false, 113460, 0xf625ae610c4645eduL),
        Snap(1, 32, 4, 96, false, 82484, 0x20a88437c835b786uL),
    )

    /** The fixture of the generator: `max(n, 40)` rows, calibration from all of them, `n` added. */
    private fun snapBytes(s: Snap): ByteArray {
        val v = lcgVectors(maxOf(s.n, 40), s.dim, cellSeed(s.dim, s.bits))
        val rows = v.copyOf(s.n * s.dim)
        return if (s.kind == 0) {
            val index = TurboQuantIndex(s.dim, s.bits)
            if (s.calibrated) index.calibrate(v)
            index.add(rows)
            index.toBytes()
        } else {
            val index = IdMapIndex(s.dim, s.bits)
            if (s.calibrated) index.calibrate(v)
            index.add(rows, LongArray(s.n) { idOf(it) })
            index.toBytes()
        }
    }

    @Test
    fun snapshotsMatchRust() {
        for (s in snaps) {
            val tag = "kind=${s.kind} dim=${s.dim} bits=${s.bits} n=${s.n}"
            val bytes = snapBytes(s)
            assertEquals(s.length, bytes.size, tag)
            assertEquals(s.hash, fnv1a(bytes), tag)
        }
    }

    // ---- round trip --------------------------------------------------------------------------

    @Test
    fun aLoadedIndexEqualsTheSavedOne() {
        for (s in snaps.filter { it.kind == 0 }) {
            val tag = "dim=${s.dim} bits=${s.bits} n=${s.n}"
            val v = lcgVectors(maxOf(s.n, 40), s.dim, cellSeed(s.dim, s.bits))
            val index = TurboQuantIndex(s.dim, s.bits)
            if (s.calibrated) index.calibrate(v)
            index.add(v.copyOf(s.n * s.dim))

            val bytes = index.toBytes()
            val loaded = TurboQuantIndex.fromBytes(bytes)
            assertEquals(s.dim, loaded.dim, tag)
            assertEquals(s.bits, loaded.bitWidth, tag)
            assertEquals(s.n, loaded.size, tag)
            assertEquals(s.calibrated, loaded.isCalibrated, tag)
            assertContentEquals(index.packedCodes(), loaded.packedCodes(), tag)
            assertContentEquals(index.rowScales(), loaded.rowScales(), tag)
            assertContentEquals(index.calibrationOrNull()?.shift, loaded.calibrationOrNull()?.shift, tag)
            assertContentEquals(index.calibrationOrNull()?.scale, loaded.calibrationOrNull()?.scale, tag)
            assertContentEquals(bytes, loaded.toBytes(), tag)

            val q = v.copyOf(2 * s.dim)
            assertContentEquals(index.search(q, 10).indices, loaded.search(q, 10).indices, tag)
            assertContentEquals(index.search(q, 10).scores, loaded.search(q, 10).scores, tag)

            // Adding to a loaded index is the same as never having saved.
            val more = v.copyOfRange(3 * s.dim, 9 * s.dim)
            index.add(more)
            loaded.add(more)
            assertContentEquals(index.toBytes(), loaded.toBytes(), "after add $tag")
            if (s.n > 0) {
                index.swapRemove(0)
                loaded.swapRemove(0)
                assertContentEquals(index.toBytes(), loaded.toBytes(), "after remove $tag")
            }
        }
    }

    @Test
    fun aLoadedIdMapKeepsItsIds() {
        for (s in snaps.filter { it.kind == 1 }) {
            val tag = "dim=${s.dim} bits=${s.bits} n=${s.n}"
            val bytes = snapBytes(s)
            val loaded = IdMapIndex.fromBytes(bytes)
            assertEquals(s.n, loaded.size, tag)
            assertEquals(s.calibrated, loaded.isCalibrated, tag)
            assertContentEquals(LongArray(s.n) { idOf(it) }, loaded.ids(), tag)
            assertContentEquals(bytes, loaded.toBytes(), tag)
            if (s.n > 2) {
                val v = lcgVectors(maxOf(s.n, 40), s.dim, cellSeed(s.dim, s.bits))
                assertEquals(idOf(2), loaded.search(v.copyOfRange(2 * s.dim, 3 * s.dim), 1).id(0, 0), tag)
                // The id table works: remove, reject a duplicate, add.
                assertTrue(loaded.remove(idOf(1)), tag)
                assertFalse(idOf(1) in loaded, tag)
                assertFailsWith<IllegalArgumentException> { loaded.add(v.copyOf(s.dim), longArrayOf(idOf(0))) }
                loaded.add(v.copyOf(s.dim), longArrayOf(idOf(1)))
                assertEquals(s.n, loaded.size, tag)
            }
        }
    }

    @Test
    fun aCalibrationThatChangesNothingIsStoredAsNone() {
        val dim = 16
        val v = lcgVectors(5, dim, 3uL)
        val index = TurboQuantIndex(dim, 2)
        index.add(v)
        val identity = Calibration(FloatArray(dim), FloatArray(dim) { 1.0f })
        val bytes = Tv8.write(
            Tv8.KIND_INDEX, dim, 2, 5, index.packedCodes(), index.rowScales(), null, identity, index.codebook(),
        )
        assertContentEquals(index.toBytes(), bytes)
        assertNull(TurboQuantIndex.fromBytes(bytes).calibrationOrNull())
    }

    // ---- the second unit layout -----------------------------------------------------------

    @Test
    fun thePlanesLayoutLoadsToTheSameIndex() {
        for ((dim, bits, n) in listOf(Triple(32, 2, 70), Triple(64, 4, 101), Triple(96, 2, 64))) {
            val tag = "dim=$dim bits=$bits n=$n"
            val v = lcgVectors(n, dim, cellSeed(dim, bits))
            val index = IdMapIndex(dim, bits)
            index.calibrate(v)
            index.add(v, LongArray(n) { idOf(it) })

            val planes = index.image(Tv8.LAYOUT_PLANES)
            val plain = index.toBytes()
            assertEquals(plain.size, planes.size, tag)
            assertFalse(plain.contentEquals(planes), tag)
            assertContentEquals(plain, IdMapIndex.fromBytes(planes).toBytes(), tag)
        }
        // Verified once against the reference: the crate loads these bytes (kind 1, dim 64, 4 bits,
        // 101 rows, calibrated) and writes back the layout-0 image of the same index.
        val v = lcgVectors(101, 64, cellSeed(64, 4))
        val index = IdMapIndex(64, 4)
        index.calibrate(v)
        index.add(v, LongArray(101) { idOf(it) })
        assertEquals(PLANES_64x4, fnv1a(index.image(Tv8.LAYOUT_PLANES)))

        // No such layout at 3 bits, or when dim is not a multiple of 32.
        val odd = TurboQuantIndex(24, 2)
        assertFailsWith<IllegalArgumentException> { odd.image(Tv8.KIND_INDEX, null, Tv8.LAYOUT_PLANES) }
        val three = TurboQuantIndex(32, 3)
        assertFailsWith<IllegalArgumentException> { three.image(Tv8.KIND_INDEX, null, Tv8.LAYOUT_PLANES) }
        val bytes = three.toBytes()
        bytes[7] = 1
        assertFailsWith<IndexFormatException> { TurboQuantIndex.fromBytes(bytes) }
    }

    // ---- files written by the reference's sync ------------------------------------------------

    private class Sparse(val length: Int, val runs: List<Pair<Int, String>>) {
        fun bytes(): ByteArray {
            val out = ByteArray(length)
            for ((at, hex) in runs) {
                for (i in 0 until hex.length / 2) out[at + i] = hex.substring(2 * i, 2 * i + 2).toInt(16).toByte()
            }
            return out
        }
    }

    // IdMapIndex, dim 8, 3 bits, calibrated from rows 0..69 of the LCG fixture; id of row i is idOf(i).
    // Generation 0: rows 0..69. Then remove rows 3 and 40, add rows 70..74, sync:
    private val fileA = Sparse(55500, listOf(
        0 to "5456380001030100080000000b9519c21b33f65e000400005b040cbf3c44b0be789d2bbe00000000789d2b3e3c44b03e",
        48 to "5b040c3f376028bffe50dfbe793781befc97a9bdfc97a93d7937813efe50df3e3760283f080000003063c5bd6018c23c",
        96 to "00b971bbc06f2c3c40675bbcc01e363d6815be3d000a1ebc8999793fc1157f3f560e6f3f1261863f52c68b3f15817e3f",
        144 to "69ab6e3fcc56763f46bea2fd",
        164 to "460000000000000035715443f7ffc03f51059fd25f6ede8d512517548ab8d13f6681e95119e8152c2642036375d2d43f",
        212 to "7bfd33d1d2614dca10331631a73b763f90797e508cdb846817212363d948eb3fa5f5c8cf4555bc0613222420afc7f23f",
        260 to "ba71134fffcef3a4",
        284 to "8ab2288cf33b7785",
        27316 to "0100000000000000490000000000000035715443f7ffc03f51059fd25f6ede8d512517548ab8d13f6681e95119e8152c",
        27364 to "2642036375d2d43f7bfd33d1d2614dca10331631a73b763f90797e508cdb84686543177472d2c43fcfed5dceb8482b43",
        27412 to "73534413fda5e43fe469a84d72c262e126411572645de43ff9e5f2cc2b3c9a7f263312476a9a05400e623d4ce5b5d11d",
        27460 to "24436470b17bc63f23de87cb9e2f09bc0200000000000000010313222420afc7f23fba71134fffcef3a4010000000108",
        27508 to "17212363d948eb3fa5f5c8cf4555bc06000000000200000002000000adcf14c57eab698b",
        54476 to "174336342451205213557531170212364645251364374514303366124313165534367327744554142453544065513557",
        54524 to "542032314013743454546515474672415121120424743241123323535521402653364145146322502237643255406443",
        54572 to "41134213035156545757314734525165663106714331475650455515301443037eb6933fd9f2e93f8d96d63fdbb19f3f",
        54620 to "ad19bc3fd56da93feb65e53f366eef3f4db5bc3ff74a0140f71f02407a4cdf3f3faae93f17a7eb3f4c58be3fdc96cc3f",
        54668 to "c2b0d83f24f1cb3f4ed5b43fa944ff3f27d4fd3f37a2c33fcba9c33ff499ef3f70fcc93f40880a402013b83fef32e63f",
        54716 to "106ed33f2dd5c23f3afae43f49a4f83f1100000000000000267c4a7fb979379e3bf894fe72f36e3c5074df7d2c6da6da",
        54764 to "65f029fde5e6dd787a6c747c9f6015178fe8befb58da4cb5a464097b12548453b9e053facbcdbbf1ce5c9e798547f38f",
        54812 to "e3d8e8f83ec12a2ef8543378f83a62cc0dd17df7b1b4996a224dc8766b2ed10837c912f624a808a74c455d75de214045",
        54860 to "61c1a7f4979b77e3763df2735115af818bb93cf30a8fe61fa0358772c4081ebeb5b1d1f17d82555cca2d1c7137fc8cfa",
        54908 to "dfa966f0f075c498f425b16faaeffb3609a2fbee636933d51e1e466e1de36a73339a90edd65ca2114816db6c90d6d9af",
        54956 to "5d9225ec4950114e720e706b03ca48ec878abaeabc43808a9c06056a76bdb72813375225242575351530272450326104",
        55004 to "143543432334542115113316451664013256621417575254441174312357522530665104635750220452105602423613",
        55052 to "515456457351540252534413537436436124445233013425450134565745576621433667635642730536523741553447",
        55100 to "41200565176530262141721332603523cd56c93f7215094012a4bb3f3ca50440f8fcdb3f17b0f53f7569e93fe90be83f",
        55148 to "9297f63f5c71cd3fac54ff3f27feae3fbf22953f1d20c93f618fe13f91c19a3f9e32de3f6a3ce13f09a1f73f54e2d03f",
        55196 to "3945a23fdfc2563faa249d3f8362014079f49d3fc4a9a73f3891e53f6e27923f44f1c43f7a08d03f2152c03fdaa4c23f",
        55244 to "b1824fe92f37efc6c6fe9968e9b02665db7ae4e7a22a5e03f0f62e675ca495a1057379e6151ecd3f1aefc365cf9704de",
        55292 to "2f6b0ee588113c7c44e75864428b731a5963a3e3fb04abb86edfed62b57ee256835b38e26ef819f598d7826128725193",
        55340 to "ad53cde0e1eb8831c2cf17609b65c0cfd74b62df54dff76decc7ac5e0e592f0c0144f7ddc7d266aa16c0415d814c9e48",
        55388 to "2b3c8cdc3ac6d5e640b8d65bf43f0d85553421dbadb944236ab06b5a67337cc17f2cb6d920adb35f94a80059da26ebfd",
        55436 to "a9244bd893a0229cbea095574d1a5a3ad31ce0d6069491d8e8982a56c00dc976fd1475d5798700151291bf54330138b3",
        55484 to "270d0ad4ec7a6f513c895453a6f4a6ef",
    ))

    // Then remove row 10, add rows 75..104, sync:
    private val fileB = Sparse(56012, listOf(
        0 to "5456380001030100080000000b9519c21b33f65e000400005b040cbf3c44b0be789d2bbe00000000789d2b3e3c44b03e",
        48 to "5b040c3f376028bffe50dfbe793781befc97a9bdfc97a93d7937813efe50df3e3760283f080000003063c5bd6018c23c",
        96 to "00b971bbc06f2c3c40675bbcc01e363d6815be3d000a1ebc8999793fc1157f3f560e6f3f1261863f52c68b3f15817e3f",
        144 to "69ab6e3fcc56763f46bea2fd020000000000000066000000000000003657361554bdbc3f30fccd39bc12742f53561647",
        192 to "c169ce3f457818b9758cabcd55572033f372a33f5af462382f06e36b241653507e81d63f6f70adb7e87f1a0a44521774",
        240 to "6adc993f84ecf736a2f951a835725252bc51e33f996842b65b7389460100000000000000020313222420afc7f23fba71",
        288 to "134fffcef3a40a24436470b17bc63f23de87cb9e2f09bc0100000001000000020000000300000038a0dffa30950814",
        27316 to "0100000000000000490000000000000035715443f7ffc03f51059fd25f6ede8d512517548ab8d13f6681e95119e8152c",
        27364 to "2642036375d2d43f7bfd33d1d2614dca10331631a73b763f90797e508cdb84686543177472d2c43fcfed5dceb8482b43",
        27412 to "73534413fda5e43fe469a84d72c262e126411572645de43ff9e5f2cc2b3c9a7f263312476a9a05400e623d4ce5b5d11d",
        27460 to "24436470b17bc63f23de87cb9e2f09bc0200000000000000010313222420afc7f23fba71134fffcef3a4010000000108",
        27508 to "17212363d948eb3fa5f5c8cf4555bc06000000000200000002000000adcf14c57eab698b",
        54476 to "174336342451205213557531170212364645251364374514303366124313165534367327744554142453544065513557",
        54524 to "542032314013743454546515474672415121120424743241123323535521402653364145146322502237643255406443",
        54572 to "41134213035156545757314734525165663106714331475650455515301443037eb6933fd9f2e93f8d96d63fdbb19f3f",
        54620 to "ad19bc3fd56da93feb65e53f366eef3f4db5bc3ff74a0140f71f02407a4cdf3f3faae93f17a7eb3f4c58be3fdc96cc3f",
        54668 to "c2b0d83f24f1cb3f4ed5b43fa944ff3f27d4fd3f37a2c33fcba9c33ff499ef3f70fcc93f40880a402013b83fef32e63f",
        54716 to "106ed33f2dd5c23f3afae43f49a4f83f1100000000000000267c4a7fb979379e3bf894fe72f36e3c5074df7d2c6da6da",
        54764 to "65f029fde5e6dd787a6c747c9f6015178fe8befb58da4cb5a464097b12548453b9e053facbcdbbf1ce5c9e798547f38f",
        54812 to "e3d8e8f83ec12a2ef8543378f83a62cc0dd17df7b1b4996a224dc8766b2ed10837c912f624a808a74c455d75de214045",
        54860 to "61c1a7f4979b77e3763df2735115af818bb93cf30a8fe61fa0358772c4081ebeb5b1d1f17d82555cca2d1c7137fc8cfa",
        54908 to "dfa966f0f075c498f425b16faaeffb3609a2fbee636933d51e1e466e1de36a73339a90edd65ca2114816db6c90d6d9af",
        54956 to "5d9225ec4950114e720e706b03ca48ec878abaeabc43808a9c06056a76bdb72813375225242575351730272450326104",
        55004 to "143543432334542115113316451664013256621417575254211174312357522530665104635750220452105602423613",
        55052 to "515456457351540223534413537436436124445233013425450134565745576621433667635642736336523741553447",
        55100 to "41200565176530262141721332603523cd56c93f7215094012a4bb3f3ca50440f8fcdb3f17b0f53f7569e93fe90be83f",
        55148 to "d948eb3f5c71cd3fac54ff3f27feae3fbf22953f1d20c93f618fe13f91c19a3f9e32de3f6a3ce13f09a1f73f54e2d03f",
        55196 to "3945a23fdfc2563faa249d3f8362014079f49d3fc4a9a73f3891e53f6e27923f44f1c43f7a08d03f2152c03fdaa4c23f",
        55244 to "b1824fe92f37efc6c6fe9968e9b02665db7ae4e7a22a5e03f0f62e675ca495a1057379e6151ecd3f1aefc365cf9704de",
        55292 to "2f6b0ee588113c7c44e75864428b731aa5f5c8cf4555bc066edfed62b57ee256835b38e26ef819f598d7826128725193",
        55340 to "ad53cde0e1eb8831c2cf17609b65c0cfd74b62df54dff76decc7ac5e0e592f0c0144f7ddc7d266aa16c0415d814c9e48",
        55388 to "2b3c8cdc3ac6d5e640b8d65bf43f0d85553421dbadb944236ab06b5a67337cc17f2cb6d920adb35f94a80059da26ebfd",
        55436 to "a9244bd893a0229cbea095574d1a5a3ad31ce0d6069491d8e8982a56c00dc976fd1475d5798700151291bf54330138b3",
        55484 to "270d0ad4ec7a6f513c895453a6f4a6ef3551261065732626335501430546310313372533643453355773274235120263",
        55532 to "712542334353413320443346244362252675744626563022424265472732422354170316174415127303140333676635",
        55580 to "303544632275623440321242427216314354633174137247633251335014746656522676146561104552465014644147",
        55628 to "f7ffc03f8ab8d13f75d2d43fa73b763f72d2c43ffda5e43f645de43f6a9a05405608d13fc22c23407e3cf33f6f0ae63f",
        55676 to "82749f3ffd6e983f431ee83fc52ef83f46e1d23fb40fe53f6552b03f6047a93fca26923f0b60cd3fb10dc23fed4bbc3f",
        55724 to "2848c63fdffec23f2830d13f1fdee43f508d03401f9cce3ff755f23f8c14c23f51059fd25f6ede8d6681e95119e8152c",
        55772 to "7bfd33d1d2614dca90797e508cdb8468cfed5dceb8482b43e469a84d72c262e1f9e5f2cc2b3c9a7f0e623d4ce5b5d11d",
        55820 to "385ad24a58a9405a4dd61cca112378f862526749cb9caf9677ceb1c88416e7348c4afc473e901ed3a1c646c7f7095671",
        55868 to "b6429146b1838d0fcbbedbc56afdc4ade03a26452477fc4bf5b670c4ddf033ea0a33bb43976a6b881faf05c350e4a226",
        55916 to "342b50420a5edac449a79ac1c3d711635e23e5407d514901739f2fc036cb809f881b7a3ff044b83d9d97c4bea9beefdb",
        55964 to "b2130f3e6338277ac78f59bd1cb25e18dc0ba43cd62b96b6f187eebb8fa5cd540604393b491f05f31b8083ba02993c91",
    ))

    // What the crate loads from each, as length and hash of to_bytes(), and its size.
    private val generation0 = Triple(55500, 70, 0x807a9944617807ebuL)
    private val generation1 = Triple(55500, 73, 0x97844d4618b58772uL)
    private val generation2 = Triple(56012, 102, 0x9a5ae8e23d1d0035uL)

    private fun assertLoadsAs(want: Triple<Int, Int, ULong>, file: ByteArray, tag: String): IdMapIndex {
        val index = IdMapIndex.fromBytes(file)
        assertEquals(want.second, index.size, tag)
        val snapshot = index.toBytes()
        assertEquals(want.first, snapshot.size, tag)
        assertEquals(want.third, fnv1a(snapshot), tag)
        return index
    }

    @Test
    fun readsFilesWrittenByTheReferenceSync() {
        val a = assertLoadsAs(generation1, fileA.bytes(), "file A")
        assertFalse(idOf(3) in a)
        assertFalse(idOf(40) in a)
        assertTrue(idOf(74) in a)

        val b = assertLoadsAs(generation2, fileB.bytes(), "file B")
        assertFalse(idOf(10) in b)
        assertTrue(idOf(104) in b)
        // The loaded index is the one the same calls build here.
        val v = lcgVectors(105, 8, cellSeed(8, 3))
        val own = IdMapIndex(8, 3)
        own.calibrate(v.copyOf(70 * 8))
        own.add(v.copyOf(70 * 8), LongArray(70) { idOf(it) })
        own.remove(idOf(3)); own.remove(idOf(40))
        own.add(v.copyOfRange(70 * 8, 75 * 8), LongArray(5) { idOf(70 + it) })
        own.remove(idOf(10))
        own.add(v.copyOfRange(75 * 8, 105 * 8), LongArray(30) { idOf(75 + it) })
        assertContentEquals(own.toBytes(), b.toBytes())
    }

    @Test
    fun anIncompleteCommitFallsBackToTheOneBefore() {
        val geo = Tv8Geometry(Tv8.KIND_ID_MAP, 8, 3, Tv8.LAYOUT_BYTE_GROUPS, calibrated = true)
        assertEquals(156, geo.superblockLength)
        assertEquals(27160L, geo.headerLength)
        assertEquals(512L, geo.unitLength)

        // The newest header is damaged: the other slot holds the commit before it.
        val a = fileA.bytes()
        a[(geo.headerAt(1) + 9).toInt()] = (a[(geo.headerAt(1) + 9).toInt()].toInt() xor 1).toByte()
        assertLoadsAs(generation0, a, "file A, header 1 damaged")

        // A unit the newest commit wrote is damaged: the commit does not count.
        val b = fileB.bytes()
        b[(geo.unitAt(2) + 5).toInt()] = (b[(geo.unitAt(2) + 5).toInt()].toInt() xor 1).toByte()
        assertLoadsAs(generation1, b, "file B, unit 2 damaged")

        val none = fileB.bytes()
        none[(geo.headerAt(0) + 3).toInt()] = 1
        none[(geo.headerAt(1) + 3).toInt()] = 1
        assertFailsWith<IndexFormatException> { IdMapIndex.fromBytes(none) }
    }

    // ---- rejected input ----------------------------------------------------------------------

    private fun small(kind: Int): ByteArray = snapBytes(snaps.first { it.kind == kind && it.n == (if (kind == 0) 5 else 33) })

    /** Recomputes the checksum of the generation-0 header of a snapshot after an edit. */
    private fun resealHeader(bytes: ByteArray, geo: Tv8Geometry, count: Int) {
        val at = geo.headerAt(0).toInt()
        val end = at + 16 + (count % 32) * geo.tailRow + 20
        putIntLe(bytes, end, Crc32c.checksum(bytes, at, end))
    }

    @Test
    fun rejectsWhatIsNotAnImage() {
        assertFailsWith<IndexFormatException> { TurboQuantIndex.fromBytes(ByteArray(0)) }
        assertFailsWith<IndexFormatException> { TurboQuantIndex.fromBytes(ByteArray(100_000)) }
        val good = small(0)
        TurboQuantIndex.fromBytes(good)

        assertFailsWith<IndexFormatException> { TurboQuantIndex.fromBytes(good.copyOf(good.size - 1)) }
        assertFailsWith<IndexFormatException> { TurboQuantIndex.fromBytes(good.copyOf(20)) }
        // A longer buffer is fine: the reference ignores what follows the last unit as well.
        TurboQuantIndex.fromBytes(good.copyOf(good.size + 10))

        fun edited(at: Int, value: Int): ByteArray = good.copyOf().also { it[at] = value.toByte() }
        assertFailsWith<IndexFormatException> { TurboQuantIndex.fromBytes(edited(2, '7'.code)) } // version 7
        assertFailsWith<IndexFormatException> { TurboQuantIndex.fromBytes(edited(4, 2)) }        // revision
        assertFailsWith<IndexFormatException> { TurboQuantIndex.fromBytes(edited(5, 5)) }        // bit width
        assertFailsWith<IndexFormatException> { TurboQuantIndex.fromBytes(edited(7, 2)) }        // layout
        assertFailsWith<IndexFormatException> { TurboQuantIndex.fromBytes(edited(8, 0)) }        // dim 0
        assertFailsWith<IndexFormatException> { TurboQuantIndex.fromBytes(edited(8, 12)) }       // dim 12
        assertFailsWith<IndexFormatException> { TurboQuantIndex.fromBytes(edited(13, 1)) }       // nonce: checksum
        assertFailsWith<IndexFormatException> { TurboQuantIndex.fromBytes(edited(20, 1)) }       // capacity
        assertFailsWith<IndexFormatException> { TurboQuantIndex.fromBytes(edited(25, 1)) }       // codebook
    }

    @Test
    fun eachKindRefusesTheOther() {
        val plain = small(0)
        val withIds = small(1)
        val e1 = assertFailsWith<IndexFormatException> { IdMapIndex.fromBytes(plain) }
        assertTrue("TurboQuantIndex.fromBytes" in e1.message!!)
        val e2 = assertFailsWith<IndexFormatException> { TurboQuantIndex.fromBytes(withIds) }
        assertTrue("IdMapIndex.fromBytes" in e2.message!!)
    }

    @Test
    fun rejectsValuesAnIndexCannotHold() {
        // kind 1, dim 16, 3 bits, 33 rows, calibrated: one unit and one tail row.
        val good = small(1)
        val geo = Tv8Geometry(Tv8.KIND_ID_MAP, 16, 3, Tv8.LAYOUT_BYTE_GROUPS, calibrated = true)
        val tail = geo.headerAt(0).toInt() + 16

        // A NaN scale in the tail row, with a valid checksum.
        val nan = good.copyOf()
        putIntLe(nan, tail + geo.rowBytes, Float.NaN.toRawBits())
        resealHeader(nan, geo, 33)
        assertFailsWith<IndexFormatException> { IdMapIndex.fromBytes(nan) }

        // A negative scale in the unit (units carry no checksum).
        val negative = good.copyOf()
        putIntLe(negative, geo.unitAt(0).toInt() + 32 * geo.rowBytes + 4 * 7, (-1.0f).toRawBits())
        assertFailsWith<IndexFormatException> { IdMapIndex.fromBytes(negative) }

        // The id of the tail row made equal to the id of row 0.
        val twice = good.copyOf()
        putLongLe(twice, tail + geo.rowBytes + 4, idOf(0))
        resealHeader(twice, geo, 33)
        val e = assertFailsWith<IndexFormatException> { IdMapIndex.fromBytes(twice) }
        assertTrue("more than once" in e.message!!)

        // A calibration scale of zero, with a valid superblock checksum.
        val zero = good.copyOf()
        val scaleAt = 24 + 15 * 4 + 4 + 16 * 4
        putIntLe(zero, scaleAt + 4 * 3, 0)
        putIntLe(zero, geo.superblockLength - 4, Crc32c.checksum(zero, 0, geo.superblockLength - 4))
        assertFailsWith<IndexFormatException> { IdMapIndex.fromBytes(zero) }

        // The untouched image still loads, and so does one resealed without a change.
        val same = good.copyOf()
        resealHeader(same, geo, 33)
        assertContentEquals(good, same)
        IdMapIndex.fromBytes(same)
    }

    private companion object {
        const val PLANES_64x4: ULong = 0xde41a31c273745ffuL
    }
}
