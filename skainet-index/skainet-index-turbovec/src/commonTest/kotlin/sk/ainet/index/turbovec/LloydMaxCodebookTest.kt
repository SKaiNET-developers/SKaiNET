package sk.ainet.index.turbovec

import kotlin.math.abs
import kotlin.math.ln
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * Parity of the codebook with turbovec 1.1.2 (upstream commit c3b043b, statrs =0.17.1).
 *
 * The hash is FNV-1a 64 over the little-endian bytes of the 32-bit values, the hash of
 * `tests/codebook_determinism.rs`. *Upstream golden* cells are the six constants of that file,
 * which upstream's CI found identical on Linux, macOS and Windows. *Generated* cells were
 * printed by a Rust program calling the same crate on one Linux machine.
 */
class LloydMaxCodebookTest {

    private class Cell(val dim: Int, val bits: Int, val boundaries: ULong, val centroids: ULong)

    private fun fnv1a(values: FloatArray): ULong {
        var h = 0xcbf29ce484222325uL
        for (v in values) {
            val bits = v.toRawBits()
            for (shift in intArrayOf(0, 8, 16, 24)) {
                h = h xor ((bits ushr shift) and 0xFF).toULong()
                h *= 0x00000100000001b3uL
            }
        }
        return h
    }

    private fun check(cells: List<Cell>) {
        for (cell in cells) {
            val book = LloydMaxCodebook.solve(cell.bits, cell.dim)
            assertEquals(cell.centroids, fnv1a(book.centroids), "centroids dim=${cell.dim} bits=${cell.bits}")
            assertEquals(cell.boundaries, fnv1a(book.boundaries), "boundaries dim=${cell.dim} bits=${cell.bits}")
        }
    }

    @Test
    fun upstreamGoldenCells() = check(
        listOf(
            Cell(200, 2, 0x4fb0378dc1d86d75uL, 0xd43ff8712da19915uL),
            Cell(768, 4, 0x27273d875c560161uL, 0x09704dad5b65a00duL),
            Cell(1024, 3, 0xd9eeefae66c34fd1uL, 0xfcf5342e5aefb105uL),
            Cell(1536, 2, 0xb1a97993603c7dcduL, 0x1348c9ae60bbdc3duL),
            Cell(1536, 4, 0x05f7a92f87aba9a1uL, 0x84f2c25cecbf6761uL),
            Cell(3072, 4, 0x9a1b3dca8251faaduL, 0x6a56a1738e12e62duL),
        ),
    )

    /**
     * Dims up to 160 have a Beta shape of at most 80 and take the gamma-function branch of the
     * density, which no upstream golden cell reaches. 160 and 168 are the two sides of it.
     */
    @Test
    fun generatedCellsOfTheSmallShapeBranch() = check(
        listOf(
            Cell(8, 2, 0xb51a652c109b3175uL, 0x80bd3bc3730ef965uL),
            Cell(8, 3, 0x4864330b4fc0fc65uL, 0xcbb49abbdb974389uL),
            Cell(8, 4, 0xa64554760957dd0duL, 0x709dfb12fdead2c1uL),
            Cell(16, 2, 0x4c7cf985dc26332duL, 0xf62133c6ffc95575uL),
            Cell(16, 3, 0x087fd4aa84b0d10duL, 0x67b72a70c2854ad1uL),
            Cell(16, 4, 0x3efefa3d81a5fdd9uL, 0x8cc14e7a4d118fd9uL),
            Cell(64, 2, 0x7b4afbd3385fc9c1uL, 0x8a2c7ccc7c8cbd71uL),
            Cell(64, 3, 0x8c6b19ee2d0649f1uL, 0xa4d5a3953e15a04duL),
            Cell(64, 4, 0xbd8feef018080cdduL, 0x7d4c45cdc57a0785uL),
            Cell(128, 2, 0x0b93e7a2b0d876a1uL, 0xa37c605fe8acd601uL),
            Cell(128, 3, 0x647b27da43dbe461uL, 0x3856db110855e225uL),
            Cell(128, 4, 0x8fb87dc6768afe19uL, 0xd74197c1c7f95b91uL),
            Cell(160, 2, 0xf01c4dd72d95ebd5uL, 0x0a2c9f058c8456a5uL),
            Cell(160, 3, 0xc6d64682955f9b5duL, 0xd978ea500575f3d1uL),
            Cell(160, 4, 0xffed017fc214c071uL, 0xdb9050c314b0f651uL),
        ),
    )

    @Test
    fun generatedCellsOfTheLargeShapeBranch() = check(
        listOf(
            Cell(168, 2, 0x083c72450eee2161uL, 0xb7f08de3fb674d59uL),
            Cell(168, 3, 0xb32612880914dc31uL, 0x940682b737fc246duL),
            Cell(168, 4, 0xd0024b562b8b6f6duL, 0x0651d043f8322941uL),
            Cell(200, 3, 0xc8e71347b8d59451uL, 0x0d992c141816c235uL),
            Cell(200, 4, 0xceaa37467e03b0e1uL, 0xe70e4edc3cbea5b5uL),
            Cell(384, 2, 0x75ecd18b95b2c8c1uL, 0x25edd3564e2fd68duL),
            Cell(384, 3, 0xaa6d51147cdf02d9uL, 0xabb3417dc0894d1duL),
            Cell(384, 4, 0x00f390f5a1f09749uL, 0x8beb75541180c041uL),
            Cell(768, 2, 0x34b9f1023839bc09uL, 0x5b5e95f5f6227faduL),
            Cell(768, 3, 0xf58e4d4196d1d061uL, 0xf96271e2886062e9uL),
            Cell(1000, 2, 0xafd5d786beceba69uL, 0x0475dcd1ca207551uL),
            Cell(1000, 3, 0x9cfb4af764f8b3a5uL, 0x5267744f4c3ff10duL),
            Cell(1000, 4, 0xdc246fa18e79015duL, 0xa632bd47c9e9628duL),
            Cell(1024, 2, 0x21036060d30b212duL, 0xa430e705856b7011uL),
            Cell(1024, 4, 0x439458c4a57033f5uL, 0xa2b14c65e57972e5uL),
            Cell(1536, 3, 0xaa8bec56e1d2a421uL, 0xfe15b4eb53e986f5uL),
            Cell(3072, 2, 0xb7cb22ec7abf06dduL, 0x8cbbb02757a501f9uL),
            Cell(3072, 3, 0xf744cee8b592cd55uL, 0x4589285280fa9b8duL),
            Cell(16384, 2, 0x7d417f2409aa33f1uL, 0xa39a43756357f105uL),
            Cell(16384, 3, 0x7b66c3493013d261uL, 0x32fdd1bf716b82bduL),
            Cell(16384, 4, 0xa84d1fd523a57e05uL, 0x56c3d947378499c5uL),
        ),
    )

    @Test
    fun rawCentroidBitsOfTwoCells() {
        // Readable on failure, where a hash is not.
        assertEquals(
            listOf(3204529200u, 3189880405u, 1042396757u, 1057045552u),
            LloydMaxCodebook.solve(2, 8).centroids.map { it.toRawBits().toUInt() },
        )
        assertEquals(
            listOf(
                3180239237u, 3176663025u, 3173579630u, 3171104492u, 3167019053u, 3163109474u,
                3156355348u, 3143016295u, 995532647u, 1008871700u, 1015625826u, 1019535405u,
                1023620844u, 1026095982u, 1029179377u, 1032755589u,
            ),
            LloydMaxCodebook.solve(4, 1536).centroids.map { it.toRawBits().toUInt() },
        )
    }

    @Test
    fun boundariesAreFloatMidpointsAndBothListsAscend() {
        for (bits in 2..4) for (dim in listOf(8, 128, 200, 768, 1000)) {
            val book = LloydMaxCodebook.solve(bits, dim)
            assertEquals(1 shl bits, book.centroids.size)
            assertEquals((1 shl bits) - 1, book.boundaries.size)
            for (i in book.boundaries.indices) {
                val mid = FloatArray(1).also { it[0] = (book.centroids[i] + book.centroids[i + 1]) * 0.5f }[0]
                assertEquals(mid.toRawBits(), book.boundaries[i].toRawBits(), "bits=$bits dim=$dim boundary $i")
            }
            for (i in 1 until book.centroids.size) assertTrue(book.centroids[i - 1] < book.centroids[i])
            for (i in 1 until book.boundaries.size) assertTrue(book.boundaries[i - 1] < book.boundaries[i])
        }
    }

    @Test
    fun centroidsAreSymmetricAboutZero() {
        // The distribution is symmetric. The solver does not enforce it, so this holds only to
        // rounding in general; for these cells it holds exactly in 32 bits.
        for (bits in 2..4) for (dim in listOf(8, 1536)) {
            val c = LloydMaxCodebook.solve(bits, dim).centroids
            for (i in c.indices) assertEquals(c[i], -c[c.size - 1 - i], "bits=$bits dim=$dim centroid $i")
        }
    }

    @Test
    fun specialFunctionsAgreeWithKnownValues() {
        // ln Γ(n) = ln (n-1)!
        assertTrue(abs(SymmetricBeta.lnGamma(5.0) - ln(24.0)) < 1e-13)
        assertTrue(abs(SymmetricBeta.gamma(5.0) - 24.0) < 1e-11)
        assertTrue(abs(SymmetricBeta.gamma(0.5) * SymmetricBeta.gamma(0.5) - kotlin.math.PI) < 1e-13)
        for (a in listOf(3.5, 79.5, 99.5, 1535.5)) {
            val beta = SymmetricBeta(a)
            assertEquals(0.0, beta.cdf(0.0))
            assertEquals(1.0, beta.cdf(1.0))
            assertTrue(abs(beta.cdf(0.5) - 0.5) < 1e-12, "median a=$a: ${beta.cdf(0.5)}")
            assertTrue(abs(beta.cdf(0.45) + beta.cdf(0.55) - 1.0) < 1e-12, "symmetry a=$a")
            assertEquals(0.0, beta.pdf(0.0))
            assertEquals(0.0, beta.pdf(1.0))
        }
        // Beta(2, 2) has the closed form I_x = 3x^2 - 2x^3.
        assertTrue(abs(SymmetricBeta(2.0).cdf(0.3) - (3 * 0.09 - 2 * 0.027)) < 1e-13)
        assertTrue(abs(SymmetricBeta(2.0).pdf(0.3) - 6 * 0.3 * 0.7) < 1e-13)
    }

    @Test
    fun rejectsShapesOutsideTheFormat() {
        assertFailsWith<IllegalArgumentException> { LloydMaxCodebook.solve(1, 64) }
        assertFailsWith<IllegalArgumentException> { LloydMaxCodebook.solve(5, 64) }
        assertFailsWith<IllegalArgumentException> { LloydMaxCodebook.solve(4, 12) }
        assertFailsWith<IllegalArgumentException> { LloydMaxCodebook.solve(4, 0) }
    }
}
