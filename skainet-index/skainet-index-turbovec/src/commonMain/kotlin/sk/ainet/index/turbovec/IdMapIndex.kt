package sk.ainet.index.turbovec

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32

/**
 * A [TurboQuantIndex] whose vectors are addressed by caller-chosen identifiers.
 *
 * Each vector is added with a 64-bit id. The id stays valid until the vector is removed, no
 * matter what else is added or removed; searches return ids, and a search can be restricted to
 * a list of ids. Any `Long` value is a valid id, negative ones included.
 *
 * A port of `IdMapIndex` of turbovec 1.1.2. Removal moves the last stored vector
 * into the freed position, so it costs the same for any index size.
 *
 * The id table costs one boxed map entry per vector on top of the stored codes.
 *
 * Not safe for concurrent use while it is being changed.
 *
 * [toBytes] and [fromBytes] save and restore the index in the file format of the reference.
 *
 * @property dim number of coordinates of a vector: a positive multiple of 8, at most 16384
 * @property bitWidth bits per stored coordinate: 2, 3 or 4
 * @constructor an empty index
 * @throws IllegalArgumentException if [dim] or [bitWidth] is outside those ranges
 */
public class IdMapIndex private constructor(private val inner: TurboQuantIndex) {

    public constructor(dim: Int, bitWidth: Int) : this(TurboQuantIndex(dim, bitWidth))

    public val dim: Int get() = inner.dim
    public val bitWidth: Int get() = inner.bitWidth

    /** `slotToId[i]` is the id of the vector at position `i` of [inner]. */
    private var slotToId = LongArray(0)
    private val idToSlot = HashMap<Long, Int>()

    /** Number of stored vectors. */
    public val size: Int get() = inner.size

    /** Whether [calibrate] has been called. */
    public val isCalibrated: Boolean get() = inner.isCalibrated

    /** See [TurboQuantIndex.calibrate]. The index must be empty. */
    public fun calibrate(sample: FloatArray) {
        inner.calibrate(sample)
    }

    /** [calibrate] with a tensor of shape `[rows, dim]`. */
    public fun calibrate(sample: Tensor<FP32, Float>) {
        inner.calibrate(sample)
    }

    /**
     * Stores the rows of [vectors] (row-major); row `i` gets the id `ids[i]`.
     *
     * The whole call is checked before anything is stored: if it throws, the index is
     * unchanged.
     *
     * @throws IllegalArgumentException if [ids] does not have one entry per row, if an id is
     *   already in the index or occurs twice in [ids], or for a buffer of the wrong size or
     *   with invalid values
     */
    public fun add(vectors: FloatArray, ids: LongArray) {
        require(vectors.size % dim == 0) { "vectors has ${vectors.size} values, not a multiple of dim $dim" }
        val rows = vectors.size / dim
        require(ids.size == rows) { "got ${ids.size} ids for $rows vectors" }
        if (rows == 0) return

        val seen = HashSet<Long>(rows)
        for (id in ids) {
            require(!idToSlot.containsKey(id)) { "id $id is already in the index" }
            require(seen.add(id)) { "id $id occurs more than once in this call" }
        }

        // The vectors first: if they are rejected, the id tables are untouched.
        val base = inner.size
        inner.add(vectors)

        if (slotToId.size < base + rows) slotToId = slotToId.copyOf(maxOf(base + rows, slotToId.size * 2))
        for (i in 0 until rows) {
            slotToId[base + i] = ids[i]
            idToSlot[ids[i]] = base + i
        }
    }

    /** [add] with a tensor of shape `[rows, dim]`. */
    public fun add(vectors: Tensor<FP32, Float>, ids: LongArray) {
        add(inner.rowsOf(vectors, "vectors"), ids)
    }

    /**
     * Removes the vector with the given [id].
     *
     * @return true if the id was in the index
     */
    public fun remove(id: Long): Boolean {
        val slot = idToSlot[id] ?: return false
        val last = inner.swapRemove(slot)
        idToSlot.remove(id)
        if (slot != last) {
            // The vector that was last now sits at the freed position.
            val moved = slotToId[last]
            slotToId[slot] = moved
            idToSlot[moved] = slot
        }
        return true
    }

    /** Whether a vector with the given [id] is stored. */
    public operator fun contains(id: Long): Boolean = idToSlot.containsKey(id)

    /**
     * The ids of the stored vectors, as a new array. The order is the internal storage order,
     * which removal changes: treat it as unordered.
     */
    public fun ids(): LongArray = slotToId.copyOf(inner.size)

    /**
     * Finds, for each row of [queries] (row-major, a whole number of rows), the [k] stored
     * vectors with the highest score, see [TurboQuantIndex.search].
     *
     * With an [allowlist], only vectors whose id is listed are considered. Ids listed twice
     * count once.
     *
     * The result holds `min(k, size)` entries per query, or `min(k, number of distinct listed
     * ids)` with an allowlist. Vectors with equal scores are ordered by their internal
     * position, which is not the order of their ids.
     *
     * @throws IllegalArgumentException if [k] is negative, if [allowlist] is empty or lists an
     *   id that is not in the index, or for a buffer of the wrong size or with invalid values
     */
    public fun search(queries: FloatArray, k: Int, allowlist: LongArray? = null): IdSearchResult {
        var allowed: LongArray? = null
        var allowedCount = inner.size
        if (allowlist != null) {
            require(allowlist.isNotEmpty()) { "allowlist is empty" }
            allowed = LongArray((inner.size + 63) ushr 6)
            allowedCount = 0
            for (id in allowlist) {
                val slot = idToSlot[id] ?: throw IllegalArgumentException("allowlist id $id is not in the index")
                val bit = 1L shl (slot and 63)
                if (allowed[slot ushr 6] and bit == 0L) {
                    allowed[slot ushr 6] = allowed[slot ushr 6] or bit
                    allowedCount++
                }
            }
        }
        val found = inner.searchAllowed(queries, k, allowed, allowedCount)
        val ids = LongArray(found.indices.size) { slotToId[found.indices[it]] }
        return IdSearchResult(found.queryCount, found.k, found.scores, ids)
    }

    /** [search] with a tensor of shape `[queries, dim]`. */
    public fun search(queries: Tensor<FP32, Float>, k: Int, allowlist: LongArray? = null): IdSearchResult =
        search(inner.rowsOf(queries, "queries"), k, allowlist)

    /**
     * The index with its ids as bytes, in the snapshot form of the turbovec file format
     * (version 8). See [TurboQuantIndex.toBytes]; the Rust counterpart is
     * `IdMapIndex::from_bytes`.
     *
     * @throws IllegalStateException if the image would exceed the size of one array
     */
    public fun toBytes(): ByteArray = image(Tv8.LAYOUT_BYTE_GROUPS)

    internal fun image(layout: Int): ByteArray = inner.image(Tv8.KIND_ID_MAP, slotToId.copyOf(inner.size), layout)

    // Read access for tests.
    internal fun index(): TurboQuantIndex = inner

    public companion object {
        /**
         * Restores an index from [bytes]: an image written by [toBytes], or the content of a
         * file that the Rust library turbovec wrote for an `IdMapIndex` in its format version
         * 8. See [TurboQuantIndex.fromBytes] for what is checked.
         *
         * @throws IndexFormatException if [bytes] is not a valid image of an `IdMapIndex`, or
         *   if it holds an id twice
         */
        public fun fromBytes(bytes: ByteArray): IdMapIndex {
            val (inner, image) = TurboQuantIndex.load(bytes, Tv8.KIND_ID_MAP)
            val result = IdMapIndex(inner)
            val ids = image.ids ?: throw IndexFormatException("the image holds no ids")
            result.slotToId = ids
            for (slot in ids.indices) {
                if (result.idToSlot.put(ids[slot], slot) != null) {
                    throw IndexFormatException("the image holds the id ${ids[slot]} more than once")
                }
            }
            return result
        }
    }
}

/**
 * The result of [IdMapIndex.search]: [k] entries for each of [queryCount] queries, best first.
 *
 * @property queryCount number of queries
 * @property k entries per query: the requested `k`, or the number of searchable vectors if
 *   that is smaller
 * @property scores row-major `[queryCount, k]`; an approximation of `<query, vector>`
 * @property ids row-major `[queryCount, k]`; the id of each vector
 */
public class IdSearchResult internal constructor(
    public val queryCount: Int,
    public val k: Int,
    public val scores: FloatArray,
    public val ids: LongArray,
) {
    /** Score of the entry at [rank] (0 is best) for query [query]. */
    public fun score(query: Int, rank: Int): Float = scores[offset(query, rank)]

    /** Id of the stored vector at [rank] (0 is best) for query [query]. */
    public fun id(query: Int, rank: Int): Long = ids[offset(query, rank)]

    /** The scores as a tensor of shape `[queryCount, k]`, created in [context]. */
    public fun scoresTensor(context: ExecutionContext): Tensor<FP32, Float> =
        context.fromFloatArray(Shape(intArrayOf(queryCount, k)), FP32::class, scores)

    private fun offset(query: Int, rank: Int): Int {
        require(query in 0 until queryCount) { "query $query is outside 0 until $queryCount" }
        require(rank in 0 until k) { "rank $rank is outside 0 until $k" }
        return query * k + rank
    }
}
