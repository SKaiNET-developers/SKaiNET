package sk.ainet.docs.samples

import sk.ainet.context.DirectCpuExecutionContext
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** Runs the samples of the vector index pages and asserts the results those pages state. */
class VectorIndexSampleTest {
    private val vectors = VectorIndexSample.embeddings(VectorIndexSample.COUNT, seed = 42)
    private val query = VectorIndexSample.queryNear(vectors, row = 123)

    @Test
    fun build_and_search_find_the_nearby_row() {
        val index = VectorIndexSample.build(vectors)
        assertEquals(1000, index.size)

        val result = VectorIndexSample.search(index, query)
        assertEquals(5, result.k)
        assertEquals(123, result.index(0, 0))
        assertTrue(result.score(0, 0) > 0.95f, "score of the best hit: ${result.score(0, 0)}")
        assertTrue(result.score(0, 1) < 0.6f, "score of the second hit: ${result.score(0, 1)}")
    }

    @Test
    fun two_queries_in_one_call() {
        val index = VectorIndexSample.build(vectors)
        val result = VectorIndexSample.searchTwo(index, query, VectorIndexSample.queryNear(vectors, row = 7))
        assertEquals(123, result.index(0, 0))
        assertEquals(7, result.index(1, 0))
    }

    @Test
    fun calibrated_two_bit_index_still_finds_the_row() {
        val index = VectorIndexSample.buildCalibrated(vectors)
        assertTrue(index.isCalibrated)
        assertEquals(123, index.search(query, 1).index(0, 0))
    }

    @Test
    fun mask_limits_the_candidates() {
        val index = VectorIndexSample.build(vectors)
        val inside = VectorIndexSample.searchFirstHalf(index, query)
        assertEquals(123, inside.index(0, 0))
        val outside = VectorIndexSample.searchFirstHalf(index, VectorIndexSample.queryNear(vectors, row = 900))
        assertTrue(outside.indices.all { it < 500 })
    }

    @Test
    fun ids_allowlist_and_removal() {
        val index = VectorIndexSample.buildWithIds(vectors)
        assertEquals(10_123L, VectorIndexSample.searchIds(index, query).id(0, 0))

        val among = VectorIndexSample.searchAmong(index, query, longArrayOf(10_001L, 10_002L, 10_003L))
        assertEquals(3, among.k)
        assertTrue(among.ids.all { it in 10_001L..10_003L })

        VectorIndexSample.replaceDocument(index, 10_123L, VectorIndexSample.queryNear(vectors, row = 5, seed = 3))
        assertEquals(1000, index.size)
        assertTrue(10_123L in index)
        assertFalse(VectorIndexSample.searchIds(index, query).id(0, 0) == 10_123L)
    }

    @Test
    fun bytes_round_trip() {
        val index = VectorIndexSample.buildWithIds(vectors)
        val loaded = VectorIndexSample.saveAndLoad(index)
        assertEquals(index.size, loaded.size)
        val a = index.search(query, 5)
        val b = loaded.search(query, 5)
        assertEquals(a.ids.toList(), b.ids.toList())
        assertEquals(a.scores.toList(), b.scores.toList())
    }

    @Test
    fun tensors_in_and_out() {
        val ctx = DirectCpuExecutionContext.create()
        val scores = VectorIndexSample.withTensors(ctx, vectors, query)
        assertEquals(listOf(1, 5), scores.shape.dimensions.toList())
    }

    @Test
    fun recall_by_bit_width() {
        // The numbers the how-to page quotes: mean recall@10 over 50 queries, random unit vectors.
        val queries = (0 until 50).map { VectorIndexSample.embeddings(1, seed = 1000 + it) }
        fun mean(bits: Int): Float {
            val index = sk.ainet.index.turbovec.TurboQuantIndex(VectorIndexSample.DIM, bits).also { it.add(vectors) }
            return queries.map { VectorIndexSample.recall(index, vectors, it, 10) }.average().toFloat()
        }
        val r2 = mean(2); val r3 = mean(3); val r4 = mean(4)
        // how-to/vector-index.adoc quotes 0.65, 0.81 and 0.90.
        assertEquals(0.65f, r2, 0.01f)
        assertEquals(0.81f, r3, 0.01f)
        assertEquals(0.90f, r4, 0.01f)
    }
}
