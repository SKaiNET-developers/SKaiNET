package sk.ainet.docs.samples

// tag::imports[]
import sk.ainet.context.ExecutionContext
import sk.ainet.index.turbovec.IdMapIndex
import sk.ainet.index.turbovec.IdSearchResult
import sk.ainet.index.turbovec.SearchResult
import sk.ainet.index.turbovec.TurboQuantIndex
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import kotlin.math.sqrt
import kotlin.random.Random
// end::imports[]

/**
 * The quantized vector index of `skainet-index-turbovec`. Every tagged region is included verbatim
 * into `tutorials/vector-index-getting-started.adoc` and `how-to/vector-index.adoc`;
 * `VectorIndexSampleTest` runs it.
 */
object VectorIndexSample {

    // tag::data[]
    const val DIM: Int = 64
    const val COUNT: Int = 1000

    /** Stand-in for an embedding model: [count] rows of [DIM] values, row-major, each of length 1. */
    fun embeddings(count: Int, seed: Int): FloatArray {
        val random = Random(seed)
        val rows = FloatArray(count * DIM) { random.nextFloat() * 2f - 1f }
        for (row in 0 until count) normalize(rows, row * DIM)
        return rows
    }

    /** Scales the [DIM] values from [offset] on to length 1, so that inner product is cosine similarity. */
    fun normalize(values: FloatArray, offset: Int = 0) {
        var sum = 0f
        for (i in offset until offset + DIM) sum += values[i] * values[i]
        val norm = sqrt(sum)
        for (i in offset until offset + DIM) values[i] /= norm
    }
    // end::data[]

    /** A query near stored row [row]: that row with a little noise, normalized again. */
    fun queryNear(vectors: FloatArray, row: Int, seed: Int = 7): FloatArray {
        val random = Random(seed)
        val query = FloatArray(DIM) { vectors[row * DIM + it] + (random.nextFloat() - 0.5f) * 0.05f }
        normalize(query)
        return query
    }

    // tag::build[]
    fun build(vectors: FloatArray): TurboQuantIndex {
        val index = TurboQuantIndex(dim = DIM, bitWidth = 4)   // 4 bits per coordinate
        index.add(vectors)                                      // row i gets position i
        return index
    }
    // end::build[]

    // tag::search[]
    fun search(index: TurboQuantIndex, query: FloatArray): SearchResult {
        val result = index.search(query, k = 5)

        // Best first. index(query, rank) is the position of a stored row, score(...) its score.
        for (rank in 0 until result.k) {
            println("${result.index(0, rank)}  ${result.score(0, rank)}")
        }
        return result
    }
    // end::search[]

    // tag::batch[]
    /** Two queries in one call: the buffer holds them one after the other. */
    fun searchTwo(index: TurboQuantIndex, first: FloatArray, second: FloatArray): SearchResult {
        val result = index.search(first + second, k = 3)
        check(result.queryCount == 2)
        val bestOfSecond = result.index(query = 1, rank = 0)
        check(bestOfSecond >= 0)
        return result
    }
    // end::batch[]

    // tag::calibrate[]
    fun buildCalibrated(vectors: FloatArray): TurboQuantIndex {
        val index = TurboQuantIndex(dim = DIM, bitWidth = 2)

        // A random sample of the data, about a thousand rows. Before the first add.
        val sampleRows = minOf(1000, vectors.size / DIM)
        val picks = (0 until vectors.size / DIM).shuffled(Random(1)).take(sampleRows)
        val sample = FloatArray(sampleRows * DIM)
        picks.forEachIndexed { i, row -> vectors.copyInto(sample, i * DIM, row * DIM, (row + 1) * DIM) }

        index.calibrate(sample)
        index.add(vectors)
        return index
    }
    // end::calibrate[]

    // tag::mask[]
    /** Searches the first half of the index only. */
    fun searchFirstHalf(index: TurboQuantIndex, query: FloatArray): SearchResult {
        val mask = BooleanArray(index.size) { position -> position < index.size / 2 }
        return index.search(query, k = 5, mask = mask)
    }
    // end::mask[]

    // tag::ids[]
    fun buildWithIds(vectors: FloatArray): IdMapIndex {
        val index = IdMapIndex(dim = DIM, bitWidth = 4)
        // Any Long is an id. Here: row i is document 10_000 + i.
        val ids = LongArray(vectors.size / DIM) { 10_000L + it }
        index.add(vectors, ids)
        return index
    }

    fun searchIds(index: IdMapIndex, query: FloatArray): IdSearchResult {
        val result = index.search(query, k = 5)
        println("best: document ${result.id(0, 0)}, score ${result.score(0, 0)}")
        return result
    }
    // end::ids[]

    // tag::allowlist[]
    /** Only the listed documents are candidates. */
    fun searchAmong(index: IdMapIndex, query: FloatArray, documents: LongArray): IdSearchResult =
        index.search(query, k = 3, allowlist = documents)
    // end::allowlist[]

    // tag::remove[]
    fun replaceDocument(index: IdMapIndex, id: Long, newVector: FloatArray) {
        index.remove(id)                         // false if the id was not stored
        index.add(newVector, longArrayOf(id))    // the id is free again
    }
    // end::remove[]

    // tag::bytes[]
    fun saveAndLoad(index: IdMapIndex): IdMapIndex {
        val image: ByteArray = index.toBytes()   // write these bytes wherever you keep files
        return IdMapIndex.fromBytes(image)       // throws IndexFormatException for a damaged image
    }
    // end::bytes[]

    // tag::tensors[]
    fun withTensors(ctx: ExecutionContext, vectors: FloatArray, query: FloatArray): Tensor<FP32, Float> {
        val rows: Tensor<FP32, Float> = ctx.fromFloatArray(Shape(vectors.size / DIM, DIM), FP32::class, vectors)
        val queries: Tensor<FP32, Float> = ctx.fromFloatArray(Shape(1, DIM), FP32::class, query)

        val index = TurboQuantIndex(DIM, 4)
        index.add(rows)                               // shape [rows, dim]
        val result = index.search(queries, k = 5)     // shape [queries, dim]

        // Results are arrays; a tensor is made on request, in the context you pass.
        return result.scoresTensor(ctx)               // shape [queries, k]
    }
    // end::tensors[]

    // tag::recall[]
    /** Share of the exact top [k] that the index also returns, for one query. */
    fun recall(index: TurboQuantIndex, vectors: FloatArray, query: FloatArray, k: Int): Float {
        val count = vectors.size / DIM
        val exact = (0 until count)
            .sortedByDescending { row -> (0 until DIM).sumOf { (vectors[row * DIM + it] * query[it]).toDouble() } }
            .take(k)
            .toSet()
        val found = index.search(query, k).indices.toSet()
        return exact.intersect(found).size.toFloat() / k
    }
    // end::recall[]
}
