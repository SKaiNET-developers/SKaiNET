package sk.ainet.index.turbovec

import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * Bit-exact parity of the rotation with turbovec 1.1.2 (upstream commit c3b043b).
 *
 * Two kinds of expected values:
 * - *upstream golden*: constants copied from the Rust test suite
 *   (`tests/rotation_determinism.rs`, `src/rotation.rs`), frozen there as format invariants;
 * - *generated*: fingerprints printed by a Rust program calling the same crate, to cover
 *   dimensions and the encoder entry point that upstream has no constants for.
 */
class BlockHadamardRotationTest {

    private fun rotateBits(dim: Int, input: FloatArray): List<UInt> {
        val row = input.copyOf()
        BlockHadamardRotation(dim).apply(row)
        return row.map { it.toRawBits().toUInt() }
    }

    /** `acc.rotate_left(1) ^ bits` over all elements, the fingerprint the Rust tests use. */
    private fun fold(values: FloatArray): UInt =
        values.fold(0) { acc, v -> acc.rotateLeft(1) xor v.toRawBits() }.toUInt()

    /** The xorshift input of the Rust test `apply_scaled_into_is_bit_identical_...`. */
    private class XorShift(dim: Int) {
        private var state: ULong = 0x517C_C1B7_2722_0A95uL xor dim.toULong()
        fun next(): Float {
            state = state xor (state shl 13)
            state = state xor (state shr 7)
            state = state xor (state shl 17)
            return ((state shr 33).toLong().toDouble() / 2147483648.0 - 1.0).toFloat()
        }
        fun row(dim: Int): FloatArray = FloatArray(dim) { next() }
    }

    // ---- upstream golden -------------------------------------------------------------------

    @Test
    fun upstreamGoldenDim8() {
        val input = FloatArray(8) { it.toFloat() - 3.5f }
        assertEquals(
            listOf(
                1071644673u, 3224371200u, 1048575995u, 1061158910u,
                1074790400u, 1083703296u, 3214934014u, 1067450369u,
            ),
            rotateBits(8, input),
        )
    }

    @Test
    fun upstreamGoldenDim24() {
        val input = FloatArray(24) { (it * 7 % 11).toFloat() - 5.0f }
        assertEquals(
            listOf(
                1081081856u, 1088421887u, 3204448256u, 1076887552u, 3221225472u, 3224371200u,
                1061158914u, 1084227583u, 1052770317u, 1063256064u, 1072693248u, 1052770303u,
                3237216256u, 3225944064u, 1063256063u, 3206545409u, 3229089792u, 3221749760u,
                1085014015u, 1040187401u, 3225944064u, 3222798336u, 1040187401u, 1072693248u,
            ),
            rotateBits(24, input),
        )
    }

    @Test
    fun upstreamGoldenDim64() {
        val input = FloatArray(64) { (it * 13 % 29).toFloat() - 14.0f }
        assertEquals(
            listOf(
                1077149696u, 3246260224u, 1063256064u, 1096482816u, 1076625408u, 3232497664u,
                1081081856u, 3244621824u, 1089994752u, 1093337088u, 1096220672u, 3229876224u,
                3204448256u, 1075052544u, 1092812800u, 3246391296u, 1086062592u, 1086193664u,
                1095172096u, 1095761920u, 3225419776u, 3238592512u, 3207593984u, 3230138368u,
                1071120384u, 1088159744u, 3200253952u, 3240820736u, 3209691136u, 3223322624u,
                1093533696u, 1091764224u, 3232759808u, 1078722560u, 3233677312u, 3225419776u,
                1068498944u, 3179282432u, 1074528256u, 3235905536u, 3243048960u, 3252027392u,
                3233021952u, 1091239936u, 3221487616u, 3236691968u, 1087111168u, 3224109056u,
                1088552960u, 1094189056u, 3210739712u, 1088028672u, 1085669376u, 3222274048u,
                3240361984u, 3225157632u, 3242328064u, 1096482816u, 3226206208u, 1063256064u,
                3234070528u, 3243704320u, 3234201600u, 1083703296u,
            ),
            rotateBits(64, input),
        )
    }

    @Test
    fun upstreamGoldenDim128() {
        // Input e_0; fingerprint is the fold and the first four lanes.
        val row = FloatArray(128).also { it[0] = 1.0f }
        BlockHadamardRotation(128).apply(row)
        assertEquals(
            listOf(186507913u, 1033895935u, 3175088127u, 1027604479u, 3162505217u),
            listOf(fold(row)) + row.take(4).map { it.toRawBits().toUInt() },
        )
    }

    // ---- generated from the Rust crate -----------------------------------------------------

    /** dim, fold(apply), bits of lanes 0, 1, dim/2, dim-1, fold(applyScaledInto with 0.8125). */
    private class Generated(
        val dim: Int, val fold: UInt, val lane0: UInt, val lane1: UInt, val laneMid: UInt,
        val laneLast: UInt, val foldScaled: UInt,
    )

    private val generated = listOf(
        Generated(8, 3712353433u, 3199561545u, 3206606280u, 3215047737u, 1050422061u, 3434333420u),
        Generated(24, 2504297914u, 3198764165u, 1066237247u, 1041100734u, 3198516800u, 3091366434u),
        Generated(64, 1383324659u, 3207244866u, 1046813982u, 1027545240u, 3203291257u, 1788573105u),
        Generated(128, 2277077696u, 1051195613u, 3197207242u, 1049616946u, 3207562674u, 3292477791u),
        Generated(200, 4120786300u, 3212641935u, 1055395177u, 1057093773u, 3204019368u, 3801153927u),
        Generated(768, 3691155988u, 1068217305u, 1067573126u, 3174734952u, 1036619728u, 2396943276u),
        Generated(1000, 4101643835u, 1052149923u, 3207468563u, 1042925723u, 1020745137u, 3393589618u),
        Generated(1024, 3027074196u, 3195575786u, 1049319109u, 3208982524u, 1059434994u, 1631846872u),
        Generated(1536, 2734373012u, 1045415695u, 1065167777u, 3194058301u, 3181441985u, 2225828912u),
        Generated(3072, 1686458015u, 1061486144u, 3206621960u, 1056288516u, 3167505268u, 224864666u),
        Generated(16384, 1827707184u, 3182961504u, 3191507052u, 1064694998u, 1059576166u, 3999163988u),
    )

    @Test
    fun applyMatchesRustOnEveryBlockSizeRegime() {
        for (g in generated) {
            val row = XorShift(g.dim).row(g.dim)
            BlockHadamardRotation(g.dim).apply(row)
            val got = listOf(
                fold(row), row[0].toRawBits().toUInt(), row[1].toRawBits().toUInt(),
                row[g.dim / 2].toRawBits().toUInt(), row[g.dim - 1].toRawBits().toUInt(),
            )
            assertEquals(listOf(g.fold, g.lane0, g.lane1, g.laneMid, g.laneLast), got, "dim=${g.dim}")
        }
    }

    @Test
    fun applyScaledIntoMatchesRust() {
        for (g in generated) {
            val src = XorShift(g.dim).row(g.dim)
            val dst = FloatArray(g.dim) { Float.NaN }
            val scratch = FloatArray(g.dim) { Float.NaN }
            BlockHadamardRotation(g.dim).applyScaledInto(src, 0.8125f, dst, scratch)
            assertEquals(g.foldScaled, fold(dst), "dim=${g.dim}")
        }
    }

    // ---- properties ------------------------------------------------------------------------

    @Test
    fun applyScaledIntoIsBitIdenticalToApplyOfTheScaledRow() {
        for (dim in listOf(8, 24, 64, 128, 200, 768, 1000, 1024, 1536, 3072)) {
            val rot = BlockHadamardRotation(dim)
            val gen = XorShift(dim)
            repeat(3) { trial ->
                val src = gen.row(dim)
                val scratchRow = FloatArray(dim)
                for (i in 0 until dim) scratchRow[i] = src[i] * src[i]
                val norm = sqrt(scratchRow.sum())
                // 0.0 is the scale the encoder uses for a zero-norm row, and the input that
                // would expose a signed-zero difference.
                for (inv in floatArrayOf(1.0f, 1.0f / norm, 0.0f, 0.8125f, -1.0f)) {
                    val expect = FloatArray(dim)
                    for (i in 0 until dim) expect[i] = src[i] * inv
                    rot.apply(expect)

                    val before = src.copyOf()
                    val dst = FloatArray(dim) { Float.NaN }
                    val scratch = FloatArray(dim) { Float.NaN }
                    rot.applyScaledInto(src, inv, dst, scratch)

                    assertContentEquals(
                        expect.map { it.toRawBits() }, dst.map { it.toRawBits() },
                        "dim=$dim trial=$trial inv=$inv",
                    )
                    assertContentEquals(before, src, "dim=$dim: applyScaledInto changed src")
                }
            }
        }
    }

    @Test
    fun preservesNorm() {
        for (dim in listOf(8, 200, 768, 1000, 1536)) {
            val row = XorShift(dim).row(dim)
            val before = sqrt(row.sumOf { it.toDouble() * it })
            BlockHadamardRotation(dim).apply(row)
            val after = sqrt(row.sumOf { it.toDouble() * it })
            assertTrue(abs(before - after) / before < 1e-4, "norm changed at dim=$dim: $before -> $after")
        }
    }

    @Test
    fun scratchContentHasNoEffect() {
        val dim = 200
        val rot = BlockHadamardRotation(dim)
        val a = XorShift(dim).row(dim)
        val b = a.copyOf()
        rot.apply(a, FloatArray(dim))
        rot.apply(b, FloatArray(dim) { Float.NaN })
        assertContentEquals(a.map { it.toRawBits() }, b.map { it.toRawBits() })
    }

    @Test
    fun blockIsTheLargestPowerOfTwoDivisor() {
        val expected = mapOf(8 to 8, 200 to 8, 768 to 256, 1000 to 8, 1536 to 512, 3072 to 1024, 1024 to 1024)
        for ((dim, block) in expected) assertEquals(block, BlockHadamardRotation(dim).block, "dim=$dim")
    }

    @Test
    fun rejectsDimensionsTheFormatCannotRepresent() {
        for (dim in listOf(0, -8, 12, 100, BlockHadamardRotation.MAX_DIM + 8)) {
            assertFailsWith<IllegalArgumentException>("dim=$dim") { BlockHadamardRotation(dim) }
        }
        val rot = BlockHadamardRotation(16)
        assertFailsWith<IllegalArgumentException> { rot.apply(FloatArray(8)) }
        assertFailsWith<IllegalArgumentException> { rot.apply(FloatArray(16), FloatArray(8)) }
    }
}
