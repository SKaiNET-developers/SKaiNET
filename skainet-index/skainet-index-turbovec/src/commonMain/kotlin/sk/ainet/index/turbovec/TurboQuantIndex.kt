package sk.ainet.index.turbovec

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import kotlin.math.abs

/**
 * A vector index that stores each vector in [bitWidth] bits per coordinate and finds the
 * stored vectors with the largest inner product with a query.
 *
 * A Kotlin port of the Rust library turbovec 1.1.2. Vectors are normalized, rotated by a
 * fixed transform, and each coordinate is quantized against a codebook. The codes of a vector
 * take `dim * bitWidth / 8` bytes; the index keeps them a second time in the form the search
 * reads, so a stored vector needs about `dim` bytes of memory at 4 bits and `dim / 2` at 2.
 * For the same input the stored codes are bit-identical to those of the reference.
 *
 * A search compares the query with every stored vector. The score approximates the inner
 * product `<query, vector>`: it is not normalized, so for cosine similarity pass unit-length
 * queries and store unit-length vectors. The approximation error falls with [bitWidth].
 *
 * Rows are identified by their position: the first row added has index 0. [swapRemove]
 * changes the position of one row; [IdMapIndex] gives rows identifiers that do not change.
 *
 * On a JVM the search is about five times faster when the JVM is started with
 * `--add-modules jdk.incubator.vector` and the CPU has 256-bit vectors. The results are the
 * same either way.
 *
 * [toBytes] and [fromBytes] save and restore the index in the file format of the reference.
 *
 * Input values must be finite and smaller than `1e16` in magnitude. A vector with a norm of
 * `1e-10` or less is stored, scores 0 against every query and ranks last.
 *
 * Not safe for concurrent use while it is being changed. Searches of an index that is not
 * being changed do not share mutable state.
 *
 * @property dim number of coordinates of a vector: a positive multiple of 8, at most 16384
 * @property bitWidth bits per stored coordinate: 2, 3 or 4
 * @constructor an empty index
 * @throws IllegalArgumentException if [dim] or [bitWidth] is outside those ranges
 */
public class TurboQuantIndex internal constructor(
    public val dim: Int,
    public val bitWidth: Int,
    private val kernel: ScanKernel,
) {
    public constructor(dim: Int, bitWidth: Int) : this(dim, bitWidth, platformScanKernel())

    private val encoder: Encoder
    private val layout: ByteCodeLayout
    private val codes: CodeCache
    private val codeRow: ByteArray

    private var calibration: Calibration? = null
    private var packed = ByteArray(0)
    private var scales = FloatArray(0)

    /** Number of stored vectors. */
    public var size: Int = 0
        private set

    init {
        require(bitWidth in 2..4) { "bitWidth must be 2, 3 or 4, got $bitWidth" }
        require(dim > 0 && dim % 8 == 0) { "dim must be a positive multiple of 8, got $dim" }
        require(dim <= BlockHadamardRotation.MAX_DIM) { "dim $dim exceeds ${BlockHadamardRotation.MAX_DIM}" }
        encoder = Encoder(dim, bitWidth)
        layout = ByteCodeLayout(dim, bitWidth)
        codes = CodeCache(layout.byteGroups, kernel.blocked)
        codeRow = ByteArray(layout.byteGroups)
    }

    /** Derives the search form of row [row] from its bit planes. */
    private fun cacheRow(row: Int) {
        layout.fromBitPlanes(packed, row * encoder.bytesPerRow, codeRow, 0)
        codes.put(row, codeRow, 0)
    }

    /** Whether [calibrate] has been called. */
    public val isCalibrated: Boolean get() = calibration != null

    /**
     * Fits a per-coordinate correction from [sample] (row-major, a whole number of rows, at
     * least two) that every later [add] and [search] applies.
     *
     * Calibration improves recall when the coordinates of the data do not follow the
     * distribution the codebook assumes. About a thousand rows drawn at random from the data
     * are enough. A sorted or clustered sample gives a bad fit.
     *
     * The index must be empty: re-encoding stored vectors under a new calibration is not
     * implemented.
     *
     * @throws IllegalArgumentException for a sample of the wrong size or with invalid values
     * @throws IllegalStateException if the index already holds vectors
     */
    public fun calibrate(sample: FloatArray) {
        check(size == 0) { "calibrate needs an empty index; this one holds $size vectors" }
        val rows = rowCount(sample, "sample")
        require(rows >= Encoder.MIN_CALIBRATION_ROWS) {
            "a calibration needs at least ${Encoder.MIN_CALIBRATION_ROWS} rows, got $rows"
        }
        validate(sample, "sample")
        calibration = encoder.fitCalibration(sample, rows)
    }

    /** [calibrate] with a tensor of shape `[rows, dim]`. */
    public fun calibrate(sample: Tensor<FP32, Float>) {
        calibrate(rowsOf(sample, "sample"))
    }

    /**
     * Stores the rows of [vectors] (row-major, a whole number of rows). They get the indices
     * `size until size + rows`, in order.
     *
     * @throws IllegalArgumentException for a buffer of the wrong size or with invalid values;
     *   the index is unchanged in that case
     */
    public fun add(vectors: FloatArray) {
        val rows = rowCount(vectors, "vectors")
        if (rows == 0) return
        validate(vectors, "vectors")
        val newSize = size + rows
        require(newSize >= 0 && newSize.toLong() * encoder.bytesPerRow <= Int.MAX_VALUE) {
            "the index cannot hold $size + $rows vectors of this shape in one array"
        }
        packed = grown(packed, newSize * encoder.bytesPerRow)
        codes.ensure(newSize)
        if (scales.size < newSize) scales = scales.copyOf(maxOf(newSize, scales.size * 2))

        encoder.encode(vectors, rows, calibration, packed, size * encoder.bytesPerRow, scales, size)
        for (i in size until newSize) cacheRow(i)
        size = newSize
    }

    /** [add] with a tensor of shape `[rows, dim]`. */
    public fun add(vectors: Tensor<FP32, Float>) {
        add(rowsOf(vectors, "vectors"))
    }

    /**
     * Finds, for each row of [queries] (row-major, a whole number of rows), the [k] stored
     * vectors with the highest score.
     *
     * The result holds `min(k, size)` entries per query, best first. Vectors with equal scores
     * are ordered by index, lowest first.
     *
     * @throws IllegalArgumentException if [k] is negative, or for a buffer of the wrong size
     *   or with invalid values
     */
    public fun search(queries: FloatArray, k: Int): SearchResult = searchAllowed(queries, k, null, size)

    /**
     * [search] restricted to the vectors whose entry in [mask] is true.
     *
     * The result holds `min(k, number of true entries)` entries per query.
     *
     * A mask names positions, and [swapRemove] moves a vector to a new position, so build the
     * mask after the last change to the index. The length check does not detect a stale mask.
     *
     * @throws IllegalArgumentException as [search], or if [mask] does not have [size] entries
     */
    public fun search(queries: FloatArray, k: Int, mask: BooleanArray): SearchResult {
        require(mask.size == size) { "mask has ${mask.size} entries, the index holds $size vectors" }
        val allowed = LongArray((size + 63) ushr 6)
        var count = 0
        for (i in 0 until size) {
            if (mask[i]) {
                allowed[i ushr 6] = allowed[i ushr 6] or (1L shl (i and 63))
                count++
            }
        }
        return searchAllowed(queries, k, allowed, count)
    }

    /** [search] with a tensor of shape `[queries, dim]`. */
    public fun search(queries: Tensor<FP32, Float>, k: Int): SearchResult =
        search(rowsOf(queries, "queries"), k)

    /** Masked [search] with a tensor of shape `[queries, dim]`. */
    public fun search(queries: Tensor<FP32, Float>, k: Int, mask: BooleanArray): SearchResult =
        search(rowsOf(queries, "queries"), k, mask)

    /**
     * Removes the vector at [index] by moving the last vector into its place.
     *
     * Order is not kept: the vector that had index `size - 1` now has [index], and every other
     * vector keeps its index. Use [IdMapIndex] for identifiers that survive removal.
     *
     * @return the previous index of the vector that moved, `size - 1` before the call; equal
     *   to [index] when the last vector was removed
     * @throws IndexOutOfBoundsException if [index] is outside `0 until size`
     */
    public fun swapRemove(index: Int): Int {
        if (index !in 0 until size) throw IndexOutOfBoundsException("index $index is outside 0 until $size")
        val last = size - 1
        if (index != last) {
            val rowBytes = encoder.bytesPerRow
            packed.copyInto(packed, index * rowBytes, last * rowBytes, (last + 1) * rowBytes)
            codes.move(last, index)
            scales[index] = scales[last]
        }
        size = last
        return last
    }

    /**
     * The search behind every public overload. [allowed] is a bitset over positions (bit
     * `i % 64` of word `i / 64`) with [allowedCount] bits set, or null for all [size] vectors.
     */
    internal fun searchAllowed(queries: FloatArray, k: Int, allowed: LongArray?, allowedCount: Int): SearchResult {
        require(k >= 0) { "k must not be negative, got $k" }
        val queryCount = rowCount(queries, "queries")
        validate(queries, "queries")
        val effectiveK = minOf(k, size, allowedCount)
        val scores = FloatArray(queryCount * effectiveK)
        val indices = IntArray(queryCount * effectiveK)
        if (effectiveK == 0) return SearchResult(queryCount, effectiveK, scores, indices)

        val cal = calibration
        val row = FloatArray(dim)
        val scratch = FloatArray(dim)
        val top = TopK(effectiveK)
        for (qi in 0 until queryCount) {
            queries.copyInto(row, 0, qi * dim, (qi + 1) * dim)
            // The query is rotated as it is: its length stays in the score.
            encoder.rotation.apply(row, scratch)

            // The stored coordinates were shifted and scaled before quantization; the query
            // takes the inverse scale, and the shift becomes a constant added to every score.
            var correction = 0.0f
            if (cal != null) {
                var acc = 0.0
                for (d in 0 until dim) {
                    acc -= row[d].toDouble() * cal.shift[d].toDouble()
                    row[d] = row[d] / cal.scale[d]
                }
                correction = f32(acc.toFloat())
            }
            val tables = QueryTables.build(row, encoder.codebook.centroids, bitWidth, dim)
            val bias = f32(tables.bias + correction)
            kernel.scan(tables, bias, codes.bytes, layout.byteGroups, scales, size, allowed, top)
            top.drainSorted(scores, indices, qi * effectiveK)
        }
        return SearchResult(queryCount, effectiveK, scores, indices)
    }

    /** Checks the shape `[rows, dim]` of [tensor] and returns its values row-major. */
    internal fun rowsOf(tensor: Tensor<FP32, Float>, what: String): FloatArray {
        val dims = tensor.data.shape.dimensions
        require(dims.size == 2 && dims[1] == dim) {
            "$what must have shape [rows, $dim], got ${dims.joinToString(prefix = "[", postfix = "]")}"
        }
        return tensor.data.copyToFloatArray()
    }

    private fun rowCount(values: FloatArray, what: String): Int {
        require(values.size % dim == 0) { "$what has ${values.size} values, not a multiple of dim $dim" }
        return values.size / dim
    }

    private fun validate(values: FloatArray, what: String) {
        for (i in values.indices) {
            val x = values[i]
            // Written so that NaN fails the test.
            if (!(abs(x) < MAX_INPUT_MAGNITUDE)) {
                throw IllegalArgumentException(
                    "$what row ${i / dim}, coordinate ${i % dim} is $x; values must be finite and below 1e16 in magnitude",
                )
            }
        }
    }

    private fun grown(array: ByteArray, needed: Int): ByteArray =
        if (array.size >= needed) array else array.copyOf(maxOf(needed, minOf(array.size.toLong() * 2, Int.MAX_VALUE.toLong()).toInt()))

    /**
     * The index as bytes, in the snapshot form of the turbovec file format (version 8).
     *
     * [fromBytes] restores an equal index. The Rust library turbovec 1.1.2 loads these bytes
     * with `TurboQuantIndex::from_bytes`, or `load` if they are written to a file. For the same
     * vectors the bytes are identical to what the reference's `to_bytes` produces, except
     * where the reference chooses its second unit layout: on CPUs with AVX-512 VNNI or ARM
     * dot-product, for a 2-bit or 4-bit index of 32768 or more vectors.
     *
     * The image has a fixed part of about `2 * 1024 * dim * bitWidth / 8` bytes whatever the
     * number of vectors.
     *
     * @throws IllegalStateException if the image would exceed the size of one array
     */
    public fun toBytes(): ByteArray = image(Tv8.KIND_INDEX, null)

    internal fun image(kind: Int, ids: LongArray?, layout: Int = Tv8.LAYOUT_BYTE_GROUPS): ByteArray =
        Tv8.write(kind, dim, bitWidth, size, packed, scales, ids, calibration, encoder.codebook, layout)

    /** Replaces the content of this empty index with that of [image]. */
    internal fun restore(image: Tv8Image) {
        check(size == 0) { "restore needs an empty index" }
        calibration = image.calibration
        packed = image.packed
        scales = image.scales
        codes.ensure(image.count)
        for (i in 0 until image.count) cacheRow(i)
        size = image.count
    }

    // Read access for tests and for the persistence layer.
    internal fun packedCodes(): ByteArray = packed.copyOf(size * encoder.bytesPerRow)
    internal fun rowScales(): FloatArray = scales.copyOf(size)
    internal fun calibrationOrNull(): Calibration? = calibration
    internal fun codebook(): Codebook = encoder.codebook

    public companion object {
        private val MAX_INPUT_MAGNITUDE: Float = f32(1e16f)

        /**
         * Restores an index from [bytes]: an image written by [toBytes], or the content of a
         * file that the Rust library turbovec wrote for a `TurboQuantIndex` in its format
         * version 8, by `write` or by `sync`.
         *
         * The image is checked before anything is used: its checksums, its sizes, and that
         * every stored number is one an index can hold. If the last `sync` to a file did not
         * finish, the state of the sync before it is loaded, as the reference does.
         *
         * Not supported: older format versions, and the image of an index that never got a
         * dimension.
         *
         * @throws IndexFormatException if [bytes] is not a valid image of a `TurboQuantIndex`
         */
        public fun fromBytes(bytes: ByteArray): TurboQuantIndex = load(bytes, Tv8.KIND_INDEX).first

        internal fun load(
            bytes: ByteArray,
            kind: Int,
            kernel: ScanKernel = platformScanKernel(),
        ): Pair<TurboQuantIndex, Tv8Image> {
            val geometry = Tv8.readGeometry(bytes, kind)
            val index = TurboQuantIndex(geometry.dim, geometry.bitWidth, kernel)
            val image = Tv8.read(bytes, geometry, index.codebook())
            index.restore(image)
            return index to image
        }
    }
}

/**
 * The result of [TurboQuantIndex.search]: [k] entries for each of [queryCount] queries, best
 * first.
 *
 * @property queryCount number of queries
 * @property k entries per query: the requested `k`, or the index size if that is smaller
 * @property scores row-major `[queryCount, k]`; an approximation of `<query, vector>`
 * @property indices row-major `[queryCount, k]`; the position of each vector in the index
 */
public class SearchResult internal constructor(
    public val queryCount: Int,
    public val k: Int,
    public val scores: FloatArray,
    public val indices: IntArray,
) {
    /** Score of the entry at [rank] (0 is best) for query [query]. */
    public fun score(query: Int, rank: Int): Float = scores[offset(query, rank)]

    /** Index of the stored vector at [rank] (0 is best) for query [query]. */
    public fun index(query: Int, rank: Int): Int = indices[offset(query, rank)]

    /** The scores as a tensor of shape `[queryCount, k]`, created in [context]. */
    public fun scoresTensor(context: ExecutionContext): Tensor<FP32, Float> =
        context.fromFloatArray(Shape(intArrayOf(queryCount, k)), FP32::class, scores)

    /** The indices as a tensor of shape `[queryCount, k]`, created in [context]. */
    public fun indicesTensor(context: ExecutionContext): Tensor<Int32, Int> =
        context.fromIntArray(Shape(intArrayOf(queryCount, k)), Int32::class, indices)

    private fun offset(query: Int, rank: Int): Int {
        require(query in 0 until queryCount) { "query $query is outside 0 until $queryCount" }
        require(rank in 0 until k) { "rank $rank is outside 0 until $k" }
        return query * k + rank
    }
}
