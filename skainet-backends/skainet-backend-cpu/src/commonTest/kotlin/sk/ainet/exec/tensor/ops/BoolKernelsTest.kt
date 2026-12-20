package sk.ainet.exec.tensor.ops

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.toBooleanArray
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32

/**
 * The kernels behind the comparisons, the logic operations and `where` (#1705), on whatever
 * platform the test runs: every result is compared with one computed an element at a time, for
 * lengths on both sides of every vector width and for shapes that broadcast in every way.
 */
class BoolKernelsTest {
    private val ctx = DirectCpuExecutionContext.create()
    private val ops = ctx.ops

    /** Lengths around 4, 8, 16, 32 and 64, the widths a vector kernel steps by, and some odd ones. */
    private val lengths = listOf(1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 63, 64, 65, 100, 257)

    private val special = floatArrayOf(0f, -0f, 1f, -1f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.MIN_VALUE)

    /** Whole numbers from -2 to 2, so that equal pairs are common, with the special values mixed in. */
    private fun values(count: Int, random: Random): FloatArray = FloatArray(count) {
        if (random.nextInt(4) == 0) special[random.nextInt(special.size)] else random.nextInt(-2, 3).toFloat()
    }

    private fun floats(shape: Shape, values: FloatArray): Tensor<FP32, Float> = ctx.fromFloatArray(shape, FP32::class, values)

    private fun ints(shape: Shape, values: IntArray): Tensor<Int32, Int> = ctx.fromIntArray(shape, Int32::class, values)

    /** The shape two shapes broadcast to; the pairs of this test all do. */
    private fun broadcastShapes(a: Shape, b: Shape): Shape {
        val rank = maxOf(a.rank, b.rank)
        return Shape(*IntArray(rank) { d ->
            val x = if (d < rank - a.rank) 1 else a.dimensions[d - (rank - a.rank)]
            val y = if (d < rank - b.rank) 1 else b.dimensions[d - (rank - b.rank)]
            if (x == 1) y else x
        })
    }

    private fun bools(shape: Shape, random: Random): Tensor<Bool, Boolean> =
        ctx.fromBooleanArray(shape, BooleanArray(shape.volume) { random.nextBoolean() })

    private val comparisons = Comparison.entries

    private fun holds(c: Comparison, x: Float, y: Float): Boolean = when (c) {
        Comparison.GREATER -> x > y
        Comparison.GREATER_EQUAL -> x >= y
        Comparison.LESS -> x < y
        Comparison.LESS_EQUAL -> x <= y
        Comparison.EQUAL -> x == y
        Comparison.NOT_EQUAL -> x != y
    }

    private fun <A : sk.ainet.lang.types.DType, V> compare(c: Comparison, a: Tensor<A, V>, b: Tensor<A, V>): Tensor<Bool, Boolean> = when (c) {
        Comparison.GREATER -> ops.greater(a, b)
        Comparison.GREATER_EQUAL -> ops.greaterEqual(a, b)
        Comparison.LESS -> ops.less(a, b)
        Comparison.LESS_EQUAL -> ops.lessEqual(a, b)
        Comparison.EQUAL -> ops.equal(a, b)
        Comparison.NOT_EQUAL -> ops.notEqual(a, b)
    }

    /** The row-major position in a tensor of [shape] of the element that broadcasts to [index] of [out]. */
    private fun position(shape: Shape, out: Shape, index: IntArray): Int {
        val lead = out.rank - shape.rank
        var position = 0
        for (d in 0 until shape.rank) {
            val extent = shape.dimensions[d]
            position = position * extent + if (extent == 1) 0 else index[d + lead]
        }
        return position
    }

    /** Calls [body] with every index of [shape] in row-major order, and its row-major position. */
    private fun forEachIndex(shape: Shape, body: (flat: Int, index: IntArray) -> Unit) {
        val dims = shape.dimensions
        val index = IntArray(dims.size)
        for (flat in 0 until shape.volume) {
            body(flat, index)
            var d = dims.size - 1
            while (d >= 0) {
                index[d]++
                if (index[d] < dims[d]) break
                index[d] = 0
                d--
            }
        }
    }

    @Test
    fun a_comparison_of_two_rows_matches_element_by_element_at_every_length() {
        val random = Random(1705)
        for (n in lengths) {
            val x = values(n, random)
            val y = values(n, random)
            for (c in comparisons) {
                val expected = BooleanArray(n) { holds(c, x[it], y[it]) }
                assertContentEquals(expected, compare(c, floats(Shape(n), x), floats(Shape(n), y)).toBooleanArray(), "$c, $n elements")
            }
        }
    }

    @Test
    fun a_comparison_with_one_value_matches_on_either_side() {
        val random = Random(1706)
        for (n in lengths) {
            val x = values(n, random)
            for (value in special + 0.5f) {
                val one = floats(Shape(1), floatArrayOf(value))
                for (c in comparisons) {
                    assertContentEquals(
                        BooleanArray(n) { holds(c, x[it], value) },
                        compare(c, floats(Shape(n), x), one).toBooleanArray(),
                        "$c, $n elements against $value",
                    )
                    assertContentEquals(
                        BooleanArray(n) { holds(c, value, x[it]) },
                        compare(c, one, floats(Shape(n), x)).toBooleanArray(),
                        "$c, $value against $n elements",
                    )
                }
            }
        }
    }

    private val shapePairs = listOf(
        Shape(3, 1, 4) to Shape(2, 1),
        Shape(2, 3, 9) to Shape(9),
        Shape(9) to Shape(2, 3, 9),
        Shape(5, 1) to Shape(1, 17),
        Shape(1, 17) to Shape(5, 1),
        Shape(2, 1, 3, 1) to Shape(4, 1, 5),
        Shape(4, 6) to Shape(4, 1),
        Shape(4, 6) to Shape(1, 6),
        Shape(2, 3, 1, 1) to Shape(2, 3, 1, 1),
        Shape(1, 1, 12) to Shape(3, 1, 1),
        Shape(3, 4, 5) to Shape(1),
        Shape() to Shape(2, 9),
    )

    @Test
    fun comparisons_broadcast_like_an_element_by_element_loop() {
        val random = Random(1707)
        for ((sa, sb) in shapePairs) {
            val x = values(sa.volume, random)
            val y = values(sb.volume, random)
            val out = broadcastShapes(sa, sb)
            for (c in comparisons) {
                val expected = BooleanArray(out.volume)
                forEachIndex(out) { flat, index -> expected[flat] = holds(c, x[position(sa, out, index)], y[position(sb, out, index)]) }
                val result = compare(c, floats(sa, x), floats(sb, y))
                assertEquals(out, result.shape, "$c of $sa and $sb")
                assertContentEquals(expected, result.toBooleanArray(), "$c of $sa and $sb")
            }
        }
    }

    @Test
    fun integer_comparisons_match_at_every_length_and_broadcast() {
        val random = Random(1708)
        for ((sa, sb) in shapePairs + lengths.map { Shape(it) to Shape(it) } + lengths.map { Shape(it) to Shape(1) }) {
            val x = IntArray(sa.volume) { random.nextInt(-2, 3) }
            val y = IntArray(sb.volume) { random.nextInt(-2, 3) }
            val out = broadcastShapes(sa, sb)
            for (c in comparisons) {
                val expected = BooleanArray(out.volume)
                forEachIndex(out) { flat, index ->
                    expected[flat] = holds(c, x[position(sa, out, index)].toFloat(), y[position(sb, out, index)].toFloat())
                }
                val result = compare(c, ints(sa, x), ints(sb, y))
                assertContentEquals(expected, result.toBooleanArray(), "$c of $sa and $sb")
            }
        }
    }

    @Test
    fun integers_too_large_for_a_float_are_still_told_apart() {
        val a = ints(Shape(2), intArrayOf(16_777_217, Int.MAX_VALUE))
        val b = ints(Shape(2), intArrayOf(16_777_216, Int.MAX_VALUE - 1))

        assertContentEquals(booleanArrayOf(true, true), ops.greater(a, b).toBooleanArray())
        assertContentEquals(booleanArrayOf(false, false), ops.equal(a, b).toBooleanArray())
    }

    @Test
    fun logic_matches_at_every_length_and_broadcasts() {
        val random = Random(1709)
        for ((sa, sb) in shapePairs + lengths.map { Shape(it) to Shape(it) } + lengths.map { Shape(it) to Shape(1) }) {
            val p = bools(sa, random)
            val q = bools(sb, random)
            val x = p.toBooleanArray()
            val y = q.toBooleanArray()
            val out = broadcastShapes(sa, sb)
            val and = BooleanArray(out.volume)
            val or = BooleanArray(out.volume)
            val xor = BooleanArray(out.volume)
            forEachIndex(out) { flat, index ->
                val l = x[position(sa, out, index)]
                val r = y[position(sb, out, index)]
                and[flat] = l && r
                or[flat] = l || r
                xor[flat] = l != r
            }
            assertContentEquals(and, ops.logicalAnd(p, q).toBooleanArray(), "and of $sa and $sb")
            assertContentEquals(or, ops.logicalOr(p, q).toBooleanArray(), "or of $sa and $sb")
            assertContentEquals(xor, ops.logicalXor(p, q).toBooleanArray(), "xor of $sa and $sb")
            assertContentEquals(BooleanArray(x.size) { !x[it] }, ops.logicalNot(p).toBooleanArray(), "not of $sa")
        }
    }

    @Test
    fun a_true_byte_that_is_not_one_counts_as_true_and_the_result_holds_only_ones() {
        // Wrapped bytes are taken as they are; only 0 is false.
        val raw = ByteArray(40) { (it % 5 - 1).toByte() }
        val p = ops.logicalNot(ops.logicalNot(ops.notEqual(floats(Shape(40), FloatArray(40) { raw[it].toFloat() }), floats(Shape(1), floatArrayOf(0f)))))
        assertContentEquals(BooleanArray(40) { raw[it].toInt() != 0 }, p.toBooleanArray())

        val out = ByteArray(40)
        BoolKernels.copy(raw, 0, out, 0, 40)
        assertContentEquals(ByteArray(40) { if (raw[it].toInt() != 0) 1 else 0 }, out)
        BoolKernels.logic(Logic.XOR, raw, 0, ByteArray(40), 0, out, 0, 40)
        assertContentEquals(ByteArray(40) { if (raw[it].toInt() != 0) 1 else 0 }, out)
        BoolKernels.not(raw, 0, out, 0, 40)
        assertContentEquals(ByteArray(40) { if (raw[it].toInt() != 0) 0 else 1 }, out)
    }

    private val shapeTriples = listOf(
        Triple(Shape(2, 1, 1), Shape(1, 3, 1), Shape(1, 1, 9)),
        Triple(Shape(9), Shape(2, 3, 9), Shape(1)),
        Triple(Shape(2, 3, 9), Shape(1), Shape(9)),
        Triple(Shape(3, 1), Shape(3, 17), Shape(3, 17)),
        Triple(Shape(3, 17), Shape(3, 1), Shape(1, 17)),
        Triple(Shape(1), Shape(4, 5), Shape(5)),
        Triple(Shape(4, 5), Shape(), Shape()),
    )

    @Test
    fun where_matches_at_every_length_and_broadcasts_every_operand() {
        val random = Random(1710)
        val triples = shapeTriples +
            lengths.map { Triple(Shape(it), Shape(it), Shape(it)) } +
            lengths.map { Triple(Shape(it), Shape(it), Shape(1)) } +
            lengths.map { Triple(Shape(it), Shape(1), Shape(it)) } +
            lengths.map { Triple(Shape(it), Shape(1), Shape(1)) }
        for ((sc, sa, sb) in triples) {
            val condition = bools(sc, random)
            val chosen = condition.toBooleanArray()
            val x = values(sa.volume, random)
            val y = values(sb.volume, random)
            val out = broadcastShapes(sc, broadcastShapes(sa, sb))
            val expected = FloatArray(out.volume)
            forEachIndex(out) { flat, index ->
                expected[flat] = if (chosen[position(sc, out, index)]) x[position(sa, out, index)] else y[position(sb, out, index)]
            }
            val result = ops.where(condition, floats(sa, x), floats(sb, y))
            assertEquals(out, result.shape, "where of $sc, $sa and $sb")
            // Bits, not values: NaN and the sign of zero are copied as they are.
            assertContentEquals(
                expected.map { it.toRawBits() },
                result.data.copyToFloatArray().map { it.toRawBits() },
                "where of $sc, $sa and $sb",
            )

            val ix = IntArray(sa.volume) { random.nextInt() }
            val iy = IntArray(sb.volume) { random.nextInt() }
            val expectedInts = IntArray(out.volume)
            forEachIndex(out) { flat, index ->
                expectedInts[flat] = if (chosen[position(sc, out, index)]) ix[position(sa, out, index)] else iy[position(sb, out, index)]
            }
            val ints = ops.where(condition, ints(sa, ix), ints(sb, iy))
            assertEquals(Int32::class, ints.dtype)
            val actualInts = IntArray(out.volume)
            forEachIndex(out) { flat, index -> actualInts[flat] = ints.data.get(*index) }
            assertContentEquals(expectedInts, actualInts, "integer where of $sc, $sa and $sb")
        }
    }

    @Test
    fun the_scalar_kernels_read_and_write_at_an_offset() {
        val random = Random(1711)
        val n = 37
        val a = values(n + 9, random)
        val b = values(n + 5, random)
        for (c in comparisons) {
            val out = ByteArray(n + 7) { 7 }
            BoolKernels.compareFloats(c, a, 9, b, 5, out, 3, n)
            assertContentEquals(ByteArray(n + 7) { if (it < 3 || it >= 3 + n) 7 else if (holds(c, a[9 + it - 3], b[5 + it - 3])) 1 else 0 }, out, "$c")
            out.fill(7)
            BoolKernels.compareFloatsWithValue(c, a, 9, 1f, out, 3, n)
            assertContentEquals(ByteArray(n + 7) { if (it < 3 || it >= 3 + n) 7 else if (holds(c, a[9 + it - 3], 1f)) 1 else 0 }, out, "$c with a value")
        }
    }

    @Test
    fun runs_are_the_longest_tails_no_operand_changes_in() {
        // Equal shapes: one run.
        BroadcastRuns(Shape(2, 3, 4), Shape(2, 3, 4), Shape(2, 3, 4)).let {
            assertEquals(24, it.length)
            assertEquals(1, it.count)
            assertEquals(listOf(1, 1), listOf(it.step(0), it.step(1)))
        }
        // One value: one run.
        BroadcastRuns(Shape(2, 3, 4), Shape(2, 3, 4), Shape(1)).let {
            assertEquals(24, it.length)
            assertEquals(listOf(1, 0), listOf(it.step(0), it.step(1)))
        }
        // A row against a grid: one run per row of the grid, the row starting at 0 each time.
        BroadcastRuns(Shape(3, 4), Shape(3, 4), Shape(4)).let {
            assertEquals(4, it.length)
            assertEquals(3, it.count)
            assertEquals(listOf(1, 1), listOf(it.step(0), it.step(1)))
            assertEquals(listOf(0, 4, 8), (0 until 3).map { r -> it.start(0, r) })
            assertEquals(listOf(0, 0, 0), (0 until 3).map { r -> it.start(1, r) })
        }
        // A column against a grid: a run per row, one value of the column each.
        BroadcastRuns(Shape(3, 4), Shape(3, 4), Shape(3, 1)).let {
            assertEquals(4, it.length)
            assertEquals(3, it.count)
            assertEquals(listOf(1, 0), listOf(it.step(0), it.step(1)))
            assertEquals(listOf(0, 4, 8), (0 until 3).map { r -> it.start(0, r) })
            assertEquals(listOf(0, 1, 2), (0 until 3).map { r -> it.start(1, r) })
        }
        // [3, 1, 4] against [2, 1]: six runs of four.
        BroadcastRuns(Shape(3, 2, 4), Shape(3, 1, 4), Shape(2, 1)).let {
            assertEquals(4, it.length)
            assertEquals(6, it.count)
            assertEquals(listOf(0, 0, 4, 4, 8, 8), (0 until 6).map { r -> it.start(0, r) })
            assertEquals(listOf(0, 1, 0, 1, 0, 1), (0 until 6).map { r -> it.start(1, r) })
        }
        // Trailing dimensions of one element do not cut a run short.
        BroadcastRuns(Shape(5, 7, 1, 1), Shape(5, 7, 1, 1), Shape(7, 1, 1)).let {
            assertEquals(7, it.length)
            assertEquals(5, it.count)
            assertEquals(listOf(1, 1), listOf(it.step(0), it.step(1)))
        }
        // Nothing to do for a result without elements.
        assertEquals(0, BroadcastRuns(Shape(2, 0, 3), Shape(2, 0, 3), Shape(3)).count)
    }
}
