package sk.ainet.index.turbovec

import sk.ainet.context.DefaultDataExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * Removal, masked search and the id-addressed index, and their parity with turbovec 1.1.2
 * (upstream commit c3b043b).
 *
 * The expected values of [searchMatchesRust] are *generated*, as in [TurboQuantIndexTest]: a
 * Rust program ran the same sequence of adds, removals and searches on `IdMapIndex` of the
 * crate on one x86_64 Linux machine with AVX2 and without AVX-512. Ids must be equal; scores
 * must agree within `1e-5 * max(1, |score|)`.
 */
class IdMapIndexTest {

    private fun lcgVectors(n: Int, dim: Int, seed: ULong): FloatArray {
        var state = seed or 1uL
        return FloatArray(n * dim) {
            state = state * 6364136223846793005uL + 1442695040888963407uL
            ((state shr 32).toLong().toDouble() / 2147483648.0 - 1.0).toFloat()
        }
    }

    private fun cellSeed(dim: Int, bits: Int): ULong = 0x7B00000uL xor (dim.toULong() shl 8) xor bits.toULong()

    /** Query `i` is `2 * row(7 i mod n) + 0.25 * noise`: near a stored row, not unit length. */
    private fun queries(vectors: FloatArray, n: Int, dim: Int, bits: Int, nq: Int): FloatArray {
        val noise = lcgVectors(nq, dim, cellSeed(dim, bits) xor 0xABCDEFuL)
        return FloatArray(nq * dim) { j ->
            val i = j / dim
            val d = j % dim
            f32(f32(2.0f * vectors[(7 * i % n) * dim + d]) + f32(0.25f * noise[j]))
        }
    }

    /** The id of original row `i`: spread over all 64 bits, so about half are negative. */
    private fun idOf(i: Int): Long = (i.toULong() * 0x9E3779B97F4A7C15uL + 17uL).toLong()

    private fun rows(vectors: FloatArray, dim: Int, from: Int, until: Int): FloatArray =
        vectors.copyOfRange(from * dim, until * dim)

    // ---- generated from the Rust crate -----------------------------------------------------

    private class IdCase(
        val dim: Int, val bits: Int, val n: Int, val extra: Int, val calibrated: Boolean, val nq: Int, val k: Int,
        val sizeAfter: Int,
        val ids: LongArray, val scoreBits: UIntArray,
        val allowlistSize: Int, val allowlistK: Int,
        val allowlistIds: LongArray, val allowlistScoreBits: UIntArray,
    )

    private val cases = listOf(
        IdCase(64, 4, 300, 20, true, 3, 10, 259,
            // all
            longArrayOf(
                4390091853066659672L, -2263275648882690636L, 8652082552264178741L,
                9137439170440507849L, -3719345503411677960L, -4747347317373848160L,
                -6467977770470697721L, -3533955771933025390L, 3212106595755651203L,
                1513358432138499325L, -3869328946760516229L, -5982621152294368613L,
                4447380430676171656L, -8859354573222528960L, 1063408102091984518L,
                6538790346730326357L, -4469262720155869305L, 485356618176329125L,
                4597363874025009925L, -2355970514622016921L, -6410689192861185737L,
                1756036741226663879L, 2726749977579322095L, -9216610037529717482L,
                -3833922658630701928L, 5082720492201339033L, 7774064181650846810L,
                -3626650637672351675L, -5289992513159689252L, 7924047624999685079L),
            uintArrayOf(
                1100935669u, 1096151001u, 1095125320u, 1094891874u, 1094499929u, 1093973839u,
                1093627948u, 1093449798u, 1093264274u, 1092530297u, 1099483749u, 1096240838u,
                1095969874u, 1094545554u, 1094366908u, 1094296904u, 1093540474u, 1093368539u,
                1093365988u, 1093186350u, 1109047002u, 1093722610u, 1092738720u, 1092606608u,
                1092401885u, 1092211069u, 1091945715u, 1091914915u, 1091900174u, 1091816759u),
            87, 10,
            // allowlist
            longArrayOf(
                9137439170440507849L, -3533955771933025390L, 1513358432138499325L,
                -8859354573222528960L, -8074031068348523314L, 2576766534230483826L,
                -2020597339794526082L, -449950330046514790L, -3198582597105534551L,
                -5439975956508527521L, -3869328946760516229L, -8859354573222528960L,
                1063408102091984518L, 4597363874025009925L, -2355970514622016921L,
                2184104781793481003L, 2298681937012504971L, 1513358432138499325L,
                2969428286667486649L, 8016742490739011364L, 7959453913129499380L,
                -842612082483517613L, -2413259092231528905L, 3362090039104489472L,
                6503384058600512056L, -1963308762185014098L, 8352115665566502203L,
                -3084005441886510583L, -507238907656026774L, 670746349654981695L),
            uintArrayOf(
                1094891874u, 1093449798u, 1092530297u, 1092379423u, 1091889208u, 1089888577u,
                1089813585u, 1089518131u, 1088102977u, 1087871708u, 1099483749u, 1094545554u,
                1094366908u, 1093365988u, 1093186350u, 1093095819u, 1091977904u, 1091501578u,
                1091146170u, 1089639084u, 1091784280u, 1091582015u, 1090370935u, 1088892524u,
                1088699958u, 1087461605u, 1087051685u, 1086980626u, 1086851550u, 1086323336u),
        ),
        IdCase(200, 2, 150, 10, false, 3, 8, 129,
            // all
            longArrayOf(
                -6467977770470697721L, -57288577609511967L, -7981336202609197029L,
                7924047624999685079L, -7046029254386353114L, 3419378616714001456L,
                8016742490739011364L, 8409404243176014187L, -692628639134679344L,
                2784038555188834079L, -4654652451634521875L, 6353400615251673787L,
                4690058739764336210L, 8409404243176014187L, -5532670822247853806L,
                -1570647009748011275L, -6410689192861185737L, -3626650637672351675L,
                -7103317831995865098L, 6260705749512347502L, -1177985257311008452L,
                7774064181650846810L, 8802065995613017010L, -299966886697676521L),
            uintArrayOf(
                1103240739u, 1101027069u, 1100849137u, 1100688818u, 1099239306u, 1099162444u,
                1098942054u, 1098260875u, 1102828374u, 1102810047u, 1101689372u, 1101265607u,
                1101010608u, 1099143538u, 1099020782u, 1098199784u, 1123108243u, 1101097431u,
                1101044196u, 1100813624u, 1100174615u, 1099933306u, 1099839390u, 1099235121u),
            44, 8,
            // allowlist
            longArrayOf(
                -57288577609511967L, 3419378616714001456L, 8016742490739011364L,
                8409404243176014187L, -5439975956508527521L, -4654652451634521875L,
                -6168010883773021183L, 5325398801289503587L, -4654652451634521875L,
                8409404243176014187L, -1570647009748011275L, 2298681937012504971L,
                1513358432138499325L, 5325398801289503587L, 8802065995613017010L,
                -5439975956508527521L, -1177985257311008452L, 8802065995613017010L,
                1120696679701496502L, 4932737048852500764L, 4990025626462012748L,
                -2355970514622016921L, -4654652451634521875L, 6503384058600512056L),
            uintArrayOf(
                1101027069u, 1099162444u, 1098942054u, 1098260875u, 1098078961u, 1096305806u,
                1090945601u, 1090942654u, 1101689372u, 1099143538u, 1098199784u, 1097027342u,
                1092293392u, 1092212034u, 1091738133u, 1090837061u, 1100174615u, 1099839390u,
                1098424286u, 1098125616u, 1096439264u, 1095382983u, 1095102872u, 1093271298u),
        ),
        IdCase(16, 3, 40, 5, true, 2, 60, 36,
            // all
            longArrayOf(
                2934021998537672348L, -7046029254386353114L, -6410689192861185737L,
                6260705749512347502L, -2691343689449507760L, 3326683750974675171L,
                4597363874025009925L, -1028001813962170183L, -3719345503411677960L,
                3569362060062839725L, 8952049438961855279L, -785323504874005629L,
                -7831352759260358760L, 1906020184575502148L, 242678309088164571L,
                -1420663566399173006L, -6803350945298188560L, -5140009069810850983L,
                -2056003627924340383L, 635340061525167394L, -5382687378899015537L,
                -3084005441886510583L, 2298681937012504971L, 8316709377436687902L,
                5625365687987180125L, -8074031068348523314L, -8466692820785526137L,
                1270680123050334771L, 8709371129873690725L, 7288707563474517702L,
                4990025626462012748L, 6653367501949350325L, 1663341875487337594L,
                -4747347317373848160L, 3962023812499842548L, -392661752437002806L,
                3962023812499842548L, -4747347317373848160L, -6410689192861185737L,
                -1028001813962170183L, -8466692820785526137L, -1420663566399173006L,
                -785323504874005629L, -7831352759260358760L, -392661752437002806L,
                8316709377436687902L, 5625365687987180125L, 4990025626462012748L,
                6653367501949350325L, 1906020184575502148L, -5140009069810850983L,
                8709371129873690725L, 242678309088164571L, 8952049438961855279L,
                -3719345503411677960L, -5382687378899015537L, 3569362060062839725L,
                7288707563474517702L, 635340061525167394L, -2056003627924340383L,
                2934021998537672348L, 4597363874025009925L, 6260705749512347502L,
                -3084005441886510583L, -6803350945298188560L, 1663341875487337594L,
                2298681937012504971L, -7046029254386353114L, 3326683750974675171L,
                1270680123050334771L, -8074031068348523314L, -2691343689449507760L),
            uintArrayOf(
                1087531497u, 1083509868u, 1082820190u, 1080223419u, 1079750687u, 1077150008u,
                1075352367u, 1074449807u, 1071499842u, 1070609911u, 1068712716u, 1066124828u,
                1064859517u, 1061406528u, 1060700303u, 1053744970u, 1051577792u, 3174363307u,
                3191305087u, 3197355610u, 3197655953u, 3204122107u, 3204491660u, 3206839860u,
                3210632119u, 3220074348u, 3226697279u, 3227784541u, 3228306250u, 3228962797u,
                3230107274u, 3230927621u, 3232578246u, 3234213935u, 3235087110u, 3238414376u,
                1079878885u, 1078672392u, 1075212486u, 1074823491u, 1074663900u, 1073086085u,
                1071444704u, 1071307624u, 1068674363u, 1066071740u, 1065903286u, 1064269575u,
                1063406475u, 1062804749u, 1060453954u, 1059933422u, 1058486169u, 1018342010u,
                3196078436u, 3205691458u, 3213578873u, 3214111105u, 3214257618u, 3215321166u,
                3216412107u, 3218746694u, 3219295690u, 3220495480u, 3220565455u, 3222547309u,
                3225803972u, 3227385882u, 3227458356u, 3229808561u, 3230401149u, 3230757809u),
            13, 12,
            // allowlist
            longArrayOf(
                -2691343689449507760L, 4597363874025009925L, -785323504874005629L,
                1906020184575502148L, -5382687378899015537L, -3084005441886510583L,
                2298681937012504971L, -8074031068348523314L, -8466692820785526137L,
                7288707563474517702L, 4990025626462012748L, -392661752437002806L,
                -8466692820785526137L, -785323504874005629L, -392661752437002806L,
                4990025626462012748L, 1906020184575502148L, -5382687378899015537L,
                7288707563474517702L, 4597363874025009925L, -3084005441886510583L,
                2298681937012504971L, -8074031068348523314L, -2691343689449507760L),
            uintArrayOf(
                1079750687u, 1075352367u, 1066124828u, 1061406528u, 3197655953u, 3204122107u,
                3204491660u, 3220074348u, 3226697279u, 3228962797u, 3230107274u, 3238414376u,
                1074663900u, 1071444704u, 1068674363u, 1064269575u, 1062804749u, 3205691458u,
                3214111105u, 3218746694u, 3220495480u, 3225803972u, 3230401149u, 3230757809u),
        ),
    )

    /** Row `i` of the first `n` survives the removals of the scenario. */
    private fun survives(i: Int): Boolean = i % 5 != 2 && i != 0

    /**
     * The scenario of the generator: add `n` rows, remove the rows with `i % 5 == 2` in
     * ascending order and then row 0, add `extra` more rows.
     */
    private fun scenario(c: IdCase): Pair<IdMapIndex, FloatArray> {
        val all = lcgVectors(c.n + c.extra, c.dim, cellSeed(c.dim, c.bits))
        val index = IdMapIndex(c.dim, c.bits)
        if (c.calibrated) index.calibrate(rows(all, c.dim, 0, c.n))
        index.add(rows(all, c.dim, 0, c.n), LongArray(c.n) { idOf(it) })
        for (i in 0 until c.n) if (i % 5 == 2) assertTrue(index.remove(idOf(i)))
        assertTrue(index.remove(idOf(0)))
        index.add(rows(all, c.dim, c.n, c.n + c.extra), LongArray(c.extra) { idOf(c.n + it) })
        return index to all
    }

    private fun assertScores(want: UIntArray, got: FloatArray, tag: String) {
        assertEquals(want.size, got.size, tag)
        for (i in want.indices) {
            val w = Float.fromBits(want[i].toInt())
            assertTrue(abs(got[i] - w) <= 1e-5f * maxOf(1.0f, abs(w)), "score $i $tag: got ${got[i]}, want $w")
        }
    }

    @Test
    fun searchMatchesRust() {
        for (c in cases) {
            val tag = "dim=${c.dim} bits=${c.bits} n=${c.n}"
            val (index, all) = scenario(c)
            assertEquals(c.sizeAfter, index.size, tag)
            val q = queries(all, c.n, c.dim, c.bits, c.nq)

            val got = index.search(q, c.k)
            assertEquals(c.ids.size / c.nq, got.k, tag)
            assertContentEquals(c.ids, got.ids, "ids $tag")
            assertScores(c.scoreBits, got.scores, tag)

            // Surviving rows with i % 3 == 0, the first one listed twice.
            val allow = (0 until c.n + c.extra).filter { it % 3 == 0 && (it >= c.n || survives(it)) }
                .map { idOf(it) }.toMutableList()
            allow.add(allow[0])
            assertEquals(c.allowlistSize, allow.size, tag)
            val restricted = index.search(q, c.k, allow.toLongArray())
            assertEquals(c.allowlistK, restricted.k, "allowlist $tag")
            assertContentEquals(c.allowlistIds, restricted.ids, "allowlist ids $tag")
            assertScores(c.allowlistScoreBits, restricted.scores, "allowlist $tag")
        }
    }

    // ---- TurboQuantIndex: swapRemove and mask ------------------------------------------------

    @Test
    fun swapRemoveMovesTheLastVectorIntoTheGap() {
        val dim = 64
        val n = 20
        val vectors = lcgVectors(n, dim, 11uL)
        val index = TurboQuantIndex(dim, 3)
        index.add(vectors)

        assertEquals(n - 1, index.swapRemove(4))
        assertEquals(n - 1, index.size)
        // The same as an index built in the new order: rows 0..3, row 19, rows 5..18.
        val reordered = rows(vectors, dim, 0, 4) + rows(vectors, dim, n - 1, n) + rows(vectors, dim, 5, n - 1)
        val expected = TurboQuantIndex(dim, 3)
        expected.add(reordered)
        assertContentEquals(expected.packedCodes(), index.packedCodes())
        assertContentEquals(expected.rowScales(), index.rowScales())
        val q = rows(vectors, dim, 7, 9)
        assertContentEquals(expected.search(q, n).indices, index.search(q, n).indices)
        assertContentEquals(expected.search(q, n).scores, index.search(q, n).scores)

        // Removing the last vector moves nothing.
        assertEquals(n - 2, index.swapRemove(n - 2))
        assertEquals(n - 2, index.size)
        assertFailsWith<IndexOutOfBoundsException> { index.swapRemove(n - 2) }
        assertFailsWith<IndexOutOfBoundsException> { index.swapRemove(-1) }
        assertFailsWith<IndexOutOfBoundsException> { TurboQuantIndex(dim, 3).swapRemove(0) }
    }

    @Test
    fun addAfterSwapRemoveReusesTheFreedSpace() {
        val dim = 32
        val vectors = lcgVectors(12, dim, 5uL)
        val index = TurboQuantIndex(dim, 4)
        index.add(rows(vectors, dim, 0, 10))
        index.swapRemove(0)
        index.swapRemove(3)
        index.add(rows(vectors, dim, 10, 12))
        // Order now: 9, 1, 2, 8, 4, 5, 6, 7, 10, 11.
        val order = intArrayOf(9, 1, 2, 8, 4, 5, 6, 7, 10, 11)
        val expected = TurboQuantIndex(dim, 4)
        for (r in order) expected.add(rows(vectors, dim, r, r + 1))
        assertContentEquals(expected.packedCodes(), index.packedCodes())
        assertContentEquals(expected.rowScales(), index.rowScales())
    }

    @Test
    fun maskedSearchIsTheFullSearchWithoutTheMaskedRows() {
        val dim = 128
        val n = 150
        val vectors = lcgVectors(n, dim, 3uL)
        val index = TurboQuantIndex(dim, 2)
        index.add(vectors)
        val q = queries(vectors, n, dim, 2, 3)
        val mask = BooleanArray(n) { it % 7 == 1 || it in 64..66 || it == n - 1 }
        val allowed = mask.count { it }
        val full = index.search(q, n)

        for (k in intArrayOf(1, 5, allowed, allowed + 10)) {
            val got = index.search(q, k, mask)
            val kk = minOf(k, allowed)
            assertEquals(kk, got.k)
            for (qi in 0 until 3) {
                val keep = (0 until n).filter { mask[full.index(qi, it)] }.take(kk)
                assertContentEquals(keep.map { full.index(qi, it) }, (0 until kk).map { got.index(qi, it) })
                assertContentEquals(keep.map { full.score(qi, it) }, (0 until kk).map { got.score(qi, it) })
            }
        }

        assertEquals(0, index.search(q, 5, BooleanArray(n)).k)
        assertContentEquals(full.indices, index.search(q, n, BooleanArray(n) { true }).indices)
        assertFailsWith<IllegalArgumentException> { index.search(q, 5, BooleanArray(n - 1)) }
        assertFailsWith<IllegalArgumentException> { index.search(q, 5, BooleanArray(n + 1)) }
        assertEquals(0, TurboQuantIndex(dim, 2).search(q, 5, BooleanArray(0)).k)
    }

    // ---- IdMapIndex --------------------------------------------------------------------------

    @Test
    fun everySurvivorIsFoundUnderItsOwnId() {
        val c = cases[0]
        val (index, all) = scenario(c)
        val live = (0 until c.n + c.extra).filter { it >= c.n || survives(it) }
        assertEquals(live.size, index.size)
        assertEquals(live.map { idOf(it) }.toSet(), index.ids().toSet())
        for (i in 0 until c.n + c.extra) assertEquals(i in live, idOf(i) in index, "row $i")
        for (i in live) {
            val got = index.search(rows(all, c.dim, i, i + 1), 1)
            assertEquals(idOf(i), got.id(0, 0), "row $i")
        }
    }

    @Test
    fun removalLeavesTheScoresOfTheOthersUnchanged() {
        val dim = 64
        val n = 60
        val vectors = lcgVectors(n, dim, 21uL)
        val before = IdMapIndex(dim, 4)
        before.add(vectors, LongArray(n) { idOf(it) })
        val q = queries(vectors, n, dim, 4, 2)
        val full = before.search(q, n)
        val scoreOf = Array(2) { qi -> (0 until n).associate { full.id(qi, it) to full.score(qi, it).toRawBits() } }

        val removed = setOf(0, 13, 14, 30, 59, 58)
        for (i in removed) assertTrue(before.remove(idOf(i)))
        val after = before.search(q, n)
        assertEquals(n - removed.size, after.k)
        for (qi in 0 until 2) {
            val seen = HashSet<Long>()
            for (rank in 0 until after.k) {
                val id = after.id(qi, rank)
                assertTrue(seen.add(id), "id $id twice")
                assertFalse(removed.any { idOf(it) == id }, "removed id $id returned")
                assertEquals(scoreOf[qi][id], after.score(qi, rank).toRawBits(), "score of id $id")
                if (rank > 0) assertTrue(after.score(qi, rank - 1) >= after.score(qi, rank))
            }
        }
    }

    @Test
    fun removeReportsWhetherTheIdWasPresent() {
        val dim = 16
        val vectors = lcgVectors(4, dim, 9uL)
        val index = IdMapIndex(dim, 2)
        index.add(vectors, longArrayOf(10L, -1L, Long.MIN_VALUE, Long.MAX_VALUE))
        assertFalse(index.remove(11L))
        assertTrue(index.remove(-1L))
        assertFalse(index.remove(-1L))
        assertEquals(3, index.size)
        assertFalse(-1L in index)

        // A removed id can be used again.
        index.add(rows(vectors, dim, 1, 2), longArrayOf(-1L))
        assertTrue(-1L in index)
        assertEquals(-1L, index.search(rows(vectors, dim, 1, 2), 1).id(0, 0))

        for (id in index.ids()) assertTrue(index.remove(id))
        assertEquals(0, index.size)
        assertEquals(0, index.ids().size)
        val empty = index.search(rows(vectors, dim, 0, 2), 3)
        assertEquals(2, empty.queryCount)
        assertEquals(0, empty.k)
    }

    @Test
    fun allowlistRestrictsAndCapsTheResult() {
        val dim = 64
        val n = 80
        val vectors = lcgVectors(n, dim, 33uL)
        val index = IdMapIndex(dim, 3)
        index.add(vectors, LongArray(n) { idOf(it) })
        val q = queries(vectors, n, dim, 3, 2)
        val full = index.search(q, n)

        val allow = longArrayOf(idOf(3), idOf(70), idOf(3), idOf(41), idOf(70))
        val got = index.search(q, 10, allow)
        assertEquals(3, got.k)
        for (qi in 0 until 2) {
            val want = (0 until n).filter { full.id(qi, it) in allow }
            assertContentEquals(want.map { full.id(qi, it) }, (0 until 3).map { got.id(qi, it) })
            assertContentEquals(want.map { full.score(qi, it) }, (0 until 3).map { got.score(qi, it) })
        }
        assertEquals(2, index.search(q, 2, allow).k)

        assertFailsWith<IllegalArgumentException> { index.search(q, 5, LongArray(0)) }
        assertFailsWith<IllegalArgumentException> { index.search(q, 5, longArrayOf(idOf(3), 123456L)) }
        assertTrue(index.remove(idOf(41)))
        assertFailsWith<IllegalArgumentException> { index.search(q, 5, allow) }
    }

    @Test
    fun aRejectedAddChangesNothing() {
        val dim = 16
        val vectors = lcgVectors(6, dim, 77uL)
        val index = IdMapIndex(dim, 4)
        index.add(rows(vectors, dim, 0, 3), longArrayOf(1L, 2L, 3L))
        val codes = index.index().packedCodes()

        fun rejected(v: FloatArray, ids: LongArray) {
            assertFailsWith<IllegalArgumentException> { index.add(v, ids) }
            assertEquals(3, index.size)
            assertContentEquals(longArrayOf(1L, 2L, 3L), index.ids())
            assertContentEquals(codes, index.index().packedCodes())
        }
        val three = rows(vectors, dim, 3, 6)
        rejected(three, longArrayOf(4L, 5L))            // one id short
        rejected(three, longArrayOf(4L, 5L, 2L))        // already present
        rejected(three, longArrayOf(4L, 5L, 4L))        // twice in the call
        rejected(three.copyOf(three.size - 1), longArrayOf(4L, 5L, 6L))
        val bad = three.copyOf()
        bad[20] = Float.NaN
        rejected(bad, longArrayOf(4L, 5L, 6L))          // the ids are fine, the vectors are not
        assertFalse(4L in index)

        index.add(three, longArrayOf(4L, 5L, 6L))
        assertEquals(6, index.size)
        index.add(FloatArray(0), LongArray(0))
        assertEquals(6, index.size)
    }

    @Test
    fun tensorOverloadsAgreeWithArrays() {
        val dim = 32
        val n = 30
        val vectors = lcgVectors(n, dim, 55uL)
        val ids = LongArray(n) { idOf(it) }
        val ctx = DefaultDataExecutionContext()
        val q = queries(vectors, n, dim, 4, 2)

        val plain = IdMapIndex(dim, 4)
        plain.calibrate(vectors)
        plain.add(vectors, ids)
        val viaTensors = IdMapIndex(dim, 4)
        val t = ctx.fromFloatArray<FP32, Float>(Shape(intArrayOf(n, dim)), FP32::class, vectors)
        viaTensors.calibrate(t)
        viaTensors.add(t, ids)
        assertTrue(viaTensors.isCalibrated)

        val want = plain.search(q, 5, longArrayOf(ids[1], ids[2], ids[9]))
        val qt = ctx.fromFloatArray<FP32, Float>(Shape(intArrayOf(2, dim)), FP32::class, q)
        val got = viaTensors.search(qt, 5, longArrayOf(ids[1], ids[2], ids[9]))
        assertContentEquals(want.ids, got.ids)
        assertContentEquals(want.scores, got.scores)
        assertContentEquals(want.scores, got.scoresTensor(ctx).data.copyToFloatArray())
        assertContentEquals(intArrayOf(2, 3), got.scoresTensor(ctx).data.shape.dimensions)

        val wrong = ctx.fromFloatArray<FP32, Float>(Shape(intArrayOf(n * dim)), FP32::class, vectors)
        assertFailsWith<IllegalArgumentException> { viaTensors.add(wrong, ids) }
        assertFailsWith<IllegalArgumentException> { got.id(0, 3) }
        assertFailsWith<IllegalArgumentException> { got.score(2, 0) }
    }
}
