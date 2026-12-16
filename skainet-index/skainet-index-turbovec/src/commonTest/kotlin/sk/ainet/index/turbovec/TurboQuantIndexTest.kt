package sk.ainet.index.turbovec

import sk.ainet.context.DefaultDataExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * The public index, and parity of its search with turbovec 1.1.2 (upstream commit c3b043b).
 *
 * Upstream has no frozen constants for search results, so the expected values here are
 * *generated*: printed by a Rust program calling the crate on one x86_64 Linux machine with
 * AVX2 and without AVX-512, which selects the reference's classic table scan. Indices must be
 * equal; scores must agree within `1e-5 * max(1, |score|)`, because the reference's float
 * epilogue is fused there and cannot be reproduced bit for bit in common Kotlin.
 */
class TurboQuantIndexTest {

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

    private fun filled(dim: Int, bits: Int, n: Int, calibrated: Boolean): Pair<TurboQuantIndex, FloatArray> {
        val vectors = lcgVectors(n, dim, cellSeed(dim, bits))
        val index = TurboQuantIndex(dim, bits)
        if (calibrated) index.calibrate(vectors)
        index.add(vectors)
        return index to vectors
    }

    // ---- generated from the Rust crate -----------------------------------------------------

    private class Case(
        val dim: Int, val bits: Int, val n: Int, val calibrated: Boolean, val nq: Int, val k: Int,
        val effectiveK: Int, val indices: IntArray, val scoreBits: UIntArray,
    )

    private val cases = listOf(
        Case(8, 2, 100, false, 3, 5, 5,
        intArrayOf(42, 48, 61, 21, 68, 7, 51, 89, 41, 98, 14, 94, 13, 57, 24),
            uintArrayOf(
                1080062239u, 1079206870u, 1078844425u, 1077393439u, 1077276844u, 1083093494u, 1080831166u,
                1078252114u, 1078049925u, 1077901047u, 1082276378u, 1078274398u, 1077268609u, 1077184019u,
                1076827960u)),
        Case(64, 4, 300, true, 4, 10, 10,
            intArrayOf(
                0, 235, 215, 148, 17, 216, 11, 267, 19, 158, 7, 66, 226, 91, 197, 51, 225, 286, 68, 36, 14, 267,
                152, 94, 107, 230, 232, 299, 104, 101, 21, 166, 16, 55, 173, 212, 248, 266, 286, 58),
            uintArrayOf(
                1109695715u, 1100935669u, 1096151001u, 1095125320u, 1094960345u, 1094891874u, 1094499929u,
                1094163867u, 1093973839u, 1093627948u, 1110210179u, 1099483749u, 1096240838u, 1095969874u,
                1095071815u, 1094545554u, 1094366908u, 1093540474u, 1093368539u, 1093365988u, 1109047002u,
                1096603110u, 1095446559u, 1093722610u, 1092904548u, 1092738720u, 1092610782u, 1092401885u,
                1092211069u, 1091945715u, 1108395094u, 1096208540u, 1094726301u, 1094685006u, 1094455091u,
                1093915557u, 1092496747u, 1092372156u, 1092097692u, 1091993878u)),
        Case(200, 2, 500, true, 4, 10, 10,
            intArrayOf(
                0, 279, 437, 127, 158, 224, 46, 468, 256, 144, 7, 259, 404, 420, 217, 423, 309, 426, 249, 282, 14,
                303, 52, 306, 163, 253, 62, 76, 145, 101, 21, 380, 19, 185, 46, 157, 290, 462, 13, 477),
            uintArrayOf(
                1124157983u, 1108160485u, 1106117447u, 1105593865u, 1104183559u, 1102287652u, 1102187929u,
                1102052337u, 1101845809u, 1101673646u, 1125524427u, 1108062157u, 1107846732u, 1107642967u,
                1106337604u, 1105758814u, 1105720032u, 1105634768u, 1104572029u, 1104211036u, 1123103658u,
                1104262911u, 1102576688u, 1102449137u, 1102026130u, 1101461118u, 1100784974u, 1100731277u,
                1100587857u, 1100520354u, 1123236196u, 1107182851u, 1103292599u, 1103290666u, 1103275246u,
                1103001980u, 1102500406u, 1102062294u, 1101859798u, 1101764013u)),
        Case(1024, 3, 200, false, 3, 8, 8,
            intArrayOf(
                0, 174, 25, 62, 189, 73, 89, 142, 7, 136, 157, 145, 117, 168, 116, 34, 14, 85, 20, 116, 57, 173,
                186, 65),
            uintArrayOf(
                1143716414u, 1112061865u, 1111587788u, 1110554988u, 1110119700u, 1110024147u, 1109531548u,
                1109158639u, 1144026708u, 1112284627u, 1111902819u, 1111812734u, 1111179908u, 1110560901u,
                1110468803u, 1110336466u, 1143871324u, 1116025082u, 1113452950u, 1113194863u, 1113028294u,
                1112574475u, 1110879873u, 1110116446u)),
        Case(768, 4, 400, true, 3, 10, 10,
            intArrayOf(
                0, 51, 294, 114, 101, 28, 192, 40, 121, 178, 7, 58, 375, 48, 377, 349, 301, 147, 94, 363, 14, 379,
                328, 371, 196, 185, 19, 132, 200, 157),
            uintArrayOf(
                1141060672u, 1113158086u, 1112143171u, 1110893133u, 1110482632u, 1110400682u, 1109595151u,
                1109047610u, 1108723887u, 1108646563u, 1141297166u, 1114483900u, 1114127726u, 1113816804u,
                1112490277u, 1112341125u, 1111043095u, 1110997484u, 1110261566u, 1110140888u, 1141080641u,
                1115555509u, 1115433416u, 1114357562u, 1113799823u, 1111661954u, 1110604951u, 1109849096u,
                1109737465u, 1109570199u)),
        Case(16, 3, 40, true, 2, 40, 40,
            intArrayOf(
                0, 37, 31, 1, 14, 3, 10, 27, 36, 8, 11, 38, 39, 34, 29, 35, 16, 13, 6, 24, 18, 25, 28, 12, 9, 17, 2,
                32, 30, 26, 4, 33, 7, 15, 20, 5, 19, 22, 23, 21, 7, 17, 23, 22, 19, 14, 8, 30, 29, 21, 25, 28, 15,
                20, 39, 4, 32, 34, 38, 11, 2, 6, 37, 12, 33, 13, 16, 31, 36, 24, 35, 5, 18, 1, 10, 27, 26, 9, 3, 0),
            uintArrayOf(
                1097011333u, 1089427210u, 1087531497u, 1083509868u, 1082820190u, 1079750687u, 1077150008u,
                1075429940u, 1075352367u, 1074449807u, 1071499842u, 1068712716u, 1061406528u, 1060700303u,
                1053744970u, 1051577792u, 3191305087u, 3197355610u, 3197655953u, 3204122107u, 3204491660u,
                3206839860u, 3210632119u, 3215218685u, 3220074348u, 3224049955u, 3224252864u, 3224778321u,
                3226697279u, 3227784541u, 3228306250u, 3228962797u, 3229918300u, 3230107274u, 3230927621u,
                3232578246u, 3234213935u, 3234856931u, 3235087110u, 3238414376u, 1090761688u, 1084033172u,
                1079878885u, 1079396862u, 1078672392u, 1075212486u, 1074823491u, 1074663900u, 1073086085u,
                1068674363u, 1066071740u, 1065903286u, 1064269575u, 1063406475u, 1062804749u, 1059933422u,
                1059162118u, 1058486169u, 1018342010u, 3196078436u, 3198555839u, 3205691458u, 3206499152u,
                3212260843u, 3214111105u, 3214257618u, 3215321166u, 3216412107u, 3218746694u, 3220495480u,
                3220565455u, 3222547309u, 3225803972u, 3227385882u, 3227458356u, 3229440974u, 3229808561u,
                3230401149u, 3230757809u, 3230862847u)),
        Case(128, 2, 33, false, 2, 50, 33,
            intArrayOf(
                0, 4, 32, 23, 2, 3, 21, 31, 29, 7, 13, 9, 5, 8, 15, 19, 6, 17, 30, 16, 25, 22, 26, 28, 12, 27, 20,
                10, 1, 14, 18, 24, 11, 7, 22, 9, 19, 23, 11, 4, 20, 10, 0, 30, 12, 16, 6, 5, 13, 29, 18, 8, 26, 31,
                21, 28, 17, 14, 25, 1, 27, 2, 3, 15, 32, 24),
            uintArrayOf(
                1118603842u, 1100433456u, 1096965911u, 1092394298u, 1091280152u, 1089871664u, 1089164100u,
                1088989249u, 1084686371u, 1083039618u, 1082493562u, 1074661806u, 1074156759u, 1074012352u,
                1069984259u, 1061987216u, 3155904397u, 3216665732u, 3222153492u, 3224085611u, 3225911297u,
                3228749510u, 3234875184u, 3235934274u, 3236105673u, 3238318872u, 3238583882u, 3239654783u,
                3240227881u, 3240406529u, 3241392129u, 3243218434u, 3243853361u, 1119815102u, 1101532980u,
                1099631501u, 1093922076u, 1093678281u, 1092879575u, 1092651812u, 1091512450u, 1090649232u,
                1087540262u, 1081640923u, 1072624971u, 1057488348u, 1020027186u, 1019674398u, 3205811639u,
                3206545058u, 3218651526u, 3228943752u, 3229015240u, 3229099425u, 3230105590u, 3232262019u,
                3232316523u, 3232472132u, 3233077705u, 3233168185u, 3233337730u, 3235695336u, 3239822369u,
                3242175093u, 3244312898u, 3244834764u)),
    )

    @Test
    fun searchMatchesRust() {
        var compared = 0
        var bitEqual = 0
        for (c in cases) {
            val (index, vectors) = filled(c.dim, c.bits, c.n, c.calibrated)
            val got = index.search(queries(vectors, c.n, c.dim, c.bits, c.nq), c.k)
            val tag = "dim=${c.dim} bits=${c.bits} n=${c.n} calibrated=${c.calibrated}"
            assertEquals(c.nq, got.queryCount, tag)
            assertEquals(c.effectiveK, got.k, tag)
            assertContentEquals(c.indices, got.indices, "indices $tag")
            for (i in c.scoreBits.indices) {
                val want = Float.fromBits(c.scoreBits[i].toInt())
                val diff = abs(got.scores[i] - want)
                assertTrue(diff <= 1e-5f * maxOf(1.0f, abs(want)), "score $i $tag: got ${got.scores[i]}, want $want")
                compared++
                if (got.scores[i].toRawBits() == want.toRawBits()) bitEqual++
            }
        }
        println("searchMatchesRust: $bitEqual of $compared scores are bit-identical to the reference")
    }

    // ---- behaviour -------------------------------------------------------------------------

    @Test
    fun aStoredVectorFindsItself() {
        val (index, vectors) = filled(128, 4, 400, calibrated = false)
        val nq = 50
        val result = index.search(vectors.copyOf(nq * 128), 1)
        var hits = 0
        for (q in 0 until nq) if (result.index(q, 0) == q) hits++
        assertTrue(hits >= 49, "top-1 was the query itself for $hits of $nq")
    }

    @Test
    fun scoresApproximateTheInnerProduct() {
        val dim = 256
        val (index, vectors) = filled(dim, 4, 300, calibrated = false)
        val q = lcgVectors(5, dim, 77uL)
        val result = index.search(q, 300)
        var worst = 0.0
        for (qi in 0 until 5) for (rank in 0 until 300) {
            val v = result.index(qi, rank)
            var exact = 0.0
            var qq = 0.0
            var vv = 0.0
            for (d in 0 until dim) {
                exact += q[qi * dim + d].toDouble() * vectors[v * dim + d]
                qq += q[qi * dim + d].toDouble() * q[qi * dim + d]
                vv += vectors[v * dim + d].toDouble() * vectors[v * dim + d]
            }
            // The error of a score scales with the two lengths, not with the score itself.
            worst = maxOf(worst, abs(result.score(qi, rank) - exact) / kotlin.math.sqrt(qq * vv))
        }
        assertTrue(worst < 0.05, "largest error relative to |q| |v| was $worst")
    }

    @Test
    fun recallAgainstExactSearch() {
        val dim = 128
        val n = 600
        val k = 10
        val (index, vectors) = filled(dim, 4, n, calibrated = true)
        val nq = 20
        val q = lcgVectors(nq, dim, 4242uL)
        val result = index.search(q, k)
        var found = 0
        for (qi in 0 until nq) {
            val exact = (0 until n).sortedByDescending { v ->
                var s = 0.0
                for (d in 0 until dim) s += q[qi * dim + d].toDouble() * vectors[v * dim + d]
                s
            }.take(k).toSet()
            for (rank in 0 until k) if (result.index(qi, rank) in exact) found++
        }
        val recall = found.toDouble() / (nq * k)
        // Uniform random data in 128 dimensions is the hard case; the Rust runtime measured
        // about 0.8 on comparable data in the cartridge spike.
        assertTrue(recall > 0.6, "recall@$k = $recall")
    }

    @Test
    fun resultsAreSortedAndTiesGoToTheLowerIndex() {
        val dim = 64
        val base = lcgVectors(3, dim, 9uL)
        // Rows 0, 2, 4 are the same vector, and so are 1, 3, 5.
        val vectors = FloatArray(6 * dim) { base[(it / dim % 2) * dim + it % dim] }
        val index = TurboQuantIndex(dim, 4)
        index.add(vectors)
        val result = index.search(base.copyOfRange(0, dim), 6)
        assertContentEquals(intArrayOf(0, 2, 4, 1, 3, 5), result.indices)
        assertEquals(result.score(0, 0), result.score(0, 2))
        for (rank in 1 until 6) assertTrue(result.score(0, rank - 1) >= result.score(0, rank))
    }

    @Test
    fun kIsCappedByTheIndexSize() {
        val (index, vectors) = filled(16, 2, 5, calibrated = false)
        val q = vectors.copyOf(32)
        assertEquals(5, index.search(q, 100).k)
        assertEquals(10, index.search(q, 100).indices.size)
        val none = index.search(q, 0)
        assertEquals(0, none.k)
        assertEquals(2, none.queryCount)
        assertEquals(0, none.scores.size)

        val empty = TurboQuantIndex(16, 2).search(q, 3)
        assertEquals(0, empty.k)
        assertEquals(0, TurboQuantIndex(16, 2).size)
    }

    @Test
    fun addingInBatchesStoresTheSameCodes() {
        val (dim, bits, n) = Triple(200, 3, 60)
        val vectors = lcgVectors(n, dim, 31uL)
        val whole = TurboQuantIndex(dim, bits).also { it.calibrate(vectors); it.add(vectors) }
        val parts = TurboQuantIndex(dim, bits).also {
            it.calibrate(vectors)
            it.add(vectors.copyOfRange(0, 7 * dim))
            it.add(FloatArray(0))
            it.add(vectors.copyOfRange(7 * dim, n * dim))
        }
        assertEquals(n, parts.size)
        assertContentEquals(whole.packedCodes(), parts.packedCodes())
        assertContentEquals(whole.rowScales().map { it.toRawBits() }, parts.rowScales().map { it.toRawBits() })
        val q = lcgVectors(3, dim, 32uL)
        assertContentEquals(whole.search(q, 10).indices, parts.search(q, 10).indices)
    }

    @Test
    fun theIndexStoresWhatTheEncoderProduces() {
        val (dim, bits, n) = Triple(64, 3, 300)
        val vectors = lcgVectors(n, dim, cellSeed(dim, bits))
        val index = TurboQuantIndex(dim, bits).also { it.calibrate(vectors); it.add(vectors) }
        assertTrue(index.isCalibrated)
        val encoder = Encoder(dim, bits)
        val packed = ByteArray(n * encoder.bytesPerRow)
        val scales = FloatArray(n)
        encoder.encode(vectors, n, encoder.fitCalibration(vectors, n), packed, 0, scales, 0)
        assertContentEquals(packed, index.packedCodes())
        assertContentEquals(scales.map { it.toRawBits() }, index.rowScales().map { it.toRawBits() })
    }

    @Test
    fun aZeroVectorIsStoredAndRanksLast() {
        val dim = 32
        val vectors = lcgVectors(4, dim, 3uL)
        for (d in 0 until dim) vectors[dim + d] = 0.0f
        val index = TurboQuantIndex(dim, 4)
        index.add(vectors)
        val q = FloatArray(dim) { vectors[it] }
        val result = index.search(q, 4)
        assertEquals(0, result.index(0, 0))
        assertEquals(0.0f, result.scores[result.indices.indexOf(1)])
    }

    @Test
    fun tensorOverloadsAgreeWithArrays() {
        val ctx = DefaultDataExecutionContext()
        val (dim, n) = 64 to 50
        val vectors = lcgVectors(n, dim, 8uL)
        val q = lcgVectors(3, dim, 18uL)
        val fromArrays = TurboQuantIndex(dim, 4).also { it.calibrate(vectors); it.add(vectors) }
        val vectorTensor: Tensor<FP32, Float> = ctx.fromFloatArray(Shape(intArrayOf(n, dim)), FP32::class, vectors)
        val queryTensor: Tensor<FP32, Float> = ctx.fromFloatArray(Shape(intArrayOf(3, dim)), FP32::class, q)
        val fromTensors = TurboQuantIndex(dim, 4).also { it.calibrate(vectorTensor); it.add(vectorTensor) }

        val a = fromArrays.search(q, 5)
        val b = fromTensors.search(queryTensor, 5)
        assertContentEquals(a.indices, b.indices)
        assertContentEquals(a.scores, b.scores)

        val scores = b.scoresTensor(ctx)
        val indices = b.indicesTensor(ctx)
        assertContentEquals(intArrayOf(3, 5), scores.data.shape.dimensions)
        assertContentEquals(intArrayOf(3, 5), indices.data.shape.dimensions)
        assertEquals(b.score(2, 4), scores.data[2, 4])
        assertEquals(b.index(2, 4), indices.data[2, 4])

        val wrongShape: Tensor<FP32, Float> = ctx.fromFloatArray(Shape(intArrayOf(dim, 3)), FP32::class, q)
        assertFailsWith<IllegalArgumentException> { fromTensors.search(wrongShape, 5) }
    }

    @Test
    fun rejectsInvalidInputAndLeavesTheIndexUnchanged() {
        assertFailsWith<IllegalArgumentException> { TurboQuantIndex(12, 4) }
        assertFailsWith<IllegalArgumentException> { TurboQuantIndex(0, 4) }
        assertFailsWith<IllegalArgumentException> { TurboQuantIndex(16, 1) }
        assertFailsWith<IllegalArgumentException> { TurboQuantIndex(16, 5) }
        assertFailsWith<IllegalArgumentException> { TurboQuantIndex(16392, 4) }

        val index = TurboQuantIndex(16, 4)
        val good = lcgVectors(3, 16, 1uL)
        index.add(good)
        assertFailsWith<IllegalArgumentException> { index.add(FloatArray(17)) }
        for (bad in listOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 1e17f, -1e17f)) {
            val rows = good.copyOf().also { it[20] = bad }
            val e = assertFailsWith<IllegalArgumentException> { index.add(rows) }
            assertTrue("row 1, coordinate 4" in e.message!!, e.message)
            assertFailsWith<IllegalArgumentException> { index.search(rows, 1) }
        }
        assertEquals(3, index.size)
        assertFailsWith<IllegalArgumentException> { index.search(good, -1) }
        assertFailsWith<IllegalStateException> { index.calibrate(good) }
        assertFailsWith<IllegalArgumentException> { TurboQuantIndex(16, 4).calibrate(good.copyOf(16)) }
        val result = index.search(good, 2)
        assertFailsWith<IllegalArgumentException> { result.score(3, 0) }
        assertFailsWith<IllegalArgumentException> { result.index(0, 2) }
    }

    // ---- parts -----------------------------------------------------------------------------

    @Test
    fun topKKeepsTheBestInOrder() {
        var state = 12345uL
        val n = 500
        val scores = FloatArray(n) {
            state = state * 6364136223846793005uL + 1442695040888963407uL
            // Few distinct values, so ties are common.
            ((state shr 60).toInt()).toFloat()
        }
        for (k in listOf(1, 2, 7, 64, 500)) {
            val top = TopK(k)
            for (i in 0 until n) top.offer(scores[i], i)
            val outScores = FloatArray(k)
            val outIndices = IntArray(k)
            assertEquals(k, top.drainSorted(outScores, outIndices, 0))
            val expected = (0 until n).sortedWith(compareByDescending<Int> { scores[it] }.thenBy { it }).take(k)
            assertContentEquals(expected.toIntArray(), outIndices, "k=$k")
            assertContentEquals(expected.map { scores[it] }.toFloatArray(), outScores, "k=$k")
        }
    }

    @Test
    fun scanSkipsRowsOutsideTheAllowlist() {
        val (dim, bits, n) = Triple(64, 4, 130)
        val vectors = lcgVectors(n, dim, 55uL)
        val encoder = Encoder(dim, bits)
        val layout = ByteCodeLayout(dim, bits)
        val packed = ByteArray(n * encoder.bytesPerRow)
        val scales = FloatArray(n)
        encoder.encode(vectors, n, null, packed, 0, scales, 0)
        val codes = ByteArray(n * layout.byteGroups)
        for (i in 0 until n) layout.fromBitPlanes(packed, i * encoder.bytesPerRow, codes, i * layout.byteGroups)

        val query = lcgVectors(1, dim, 56uL)
        encoder.rotation.apply(query)
        val tables = QueryTables.build(query, encoder.codebook.centroids, bits, dim)

        fun run(allowed: LongArray?, k: Int): Pair<FloatArray, IntArray> {
            val top = TopK(k)
            Scan.scan(tables, tables.bias, codes, layout.byteGroups, scales, n, allowed, top)
            val s = FloatArray(k)
            val i = IntArray(k)
            val count = top.drainSorted(s, i, 0)
            return s.copyOf(count) to i.copyOf(count)
        }

        // Allow every third row, across all three words of the bitset.
        val allowed = LongArray(3)
        for (v in 0 until n step 3) allowed[v ushr 6] = allowed[v ushr 6] or (1L shl (v and 63))
        val (allScores, allIndices) = run(null, n)
        val (scores, indices) = run(allowed, n)
        val expected = allIndices.indices.filter { allIndices[it] % 3 == 0 }
        assertContentEquals(expected.map { allIndices[it] }.toIntArray(), indices)
        assertContentEquals(expected.map { allScores[it] }.toFloatArray(), scores)
    }

    @Test
    fun byteCodeLayoutPutsTheFirstCoordinatesInTheHighNibble() {
        // One row of dim 8 with codes 0..7 (3 bits) or 0..3 repeated (2 bits), as bit planes.
        fun planes(codes: IntArray, bits: Int): ByteArray = ByteArray(bits) { p ->
            var byte = 0
            for (k in 0 until 8) byte = byte or (((codes[k] ushr p) and 1) shl (7 - k))
            byte.toByte()
        }
        val out3 = ByteArray(4)
        ByteCodeLayout(8, 3).fromBitPlanes(planes(intArrayOf(0, 1, 2, 3, 4, 5, 6, 7), 3), 0, out3, 0)
        assertContentEquals(byteArrayOf(0x01, 0x23, 0x45, 0x67), out3)

        val out4 = ByteArray(4)
        ByteCodeLayout(8, 4).fromBitPlanes(planes(intArrayOf(15, 0, 9, 6, 1, 2, 3, 4), 4), 0, out4, 0)
        assertContentEquals(byteArrayOf(0xF0.toByte(), 0x96.toByte(), 0x12, 0x34), out4)

        // 2 bits: four codes a byte, first code in the top two bits.
        val out2 = ByteArray(2)
        ByteCodeLayout(8, 2).fromBitPlanes(planes(intArrayOf(3, 0, 1, 2, 0, 1, 2, 3), 2), 0, out2, 0)
        assertContentEquals(byteArrayOf(0xC6.toByte(), 0x1B), out2)
    }
}
