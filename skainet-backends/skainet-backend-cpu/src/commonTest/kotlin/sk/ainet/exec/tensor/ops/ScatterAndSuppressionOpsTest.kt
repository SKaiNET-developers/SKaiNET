package sk.ainet.exec.tensor.ops

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.gatherNd
import sk.ainet.lang.tensor.ops.ScatterReduction
import sk.ainet.lang.tensor.scatterNd
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.lang.types.Int64

/**
 * `scatterNd` and `nonMaxSuppression`: values worked out by hand, results against a plain
 * loop, and what each of them refuses.
 */
class ScatterAndSuppressionOpsTest {
    private val ctx = CpuExecutionContext()
    private val ops = ctx.ops

    private fun floats(shape: Shape, vararg values: Float): Tensor<FP32, Float> = ctx.fromFloatArray(shape, FP32::class, values)
    private fun longs(shape: Shape, vararg values: Long): Tensor<Int64, Long> = ctx.fromLongArray(shape, values)

    // ---- scatterNd ----

    @Test
    fun scatter_nd_writes_elements_rows_and_leaves_its_input_alone() {
        context(ctx) {
            val x = floats(Shape(2, 3), 1f, 2f, 3f, 4f, 5f, 6f)
            val elements = x.scatterNd(longs(Shape(2, 2), 0, 2, 1, 0), floats(Shape(2), 30f, 40f))
            assertContentEquals(floatArrayOf(1f, 2f, 30f, 40f, 5f, 6f), elements.data.copyToFloatArray())
            assertEquals(Shape(2, 3), elements.shape)
            // A row of one position names a whole row of the matrix.
            val rows = x.scatterNd(longs(Shape(1, 1), 1), floats(Shape(1, 3), 7f, 8f, 9f))
            assertContentEquals(floatArrayOf(1f, 2f, 3f, 7f, 8f, 9f), rows.data.copyToFloatArray())
            assertContentEquals(floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f), x.data.copyToFloatArray())
        }
    }

    @Test
    fun scatter_nd_combines_with_a_reduction_and_takes_every_update_of_an_element() {
        val x = floats(Shape(4), 1f, 2f, 3f, 4f)
        val twice = longs(Shape(3, 1), 1, 1, 3)
        val updates = floats(Shape(3), 10f, 5f, -1f)
        fun with(reduction: ScatterReduction) = context(ctx) { x.scatterNd(twice, updates, reduction).data.copyToFloatArray() }
        assertContentEquals(floatArrayOf(1f, 17f, 3f, 3f), with(ScatterReduction.ADD))
        assertContentEquals(floatArrayOf(1f, 100f, 3f, -4f), with(ScatterReduction.MULTIPLY))
        assertContentEquals(floatArrayOf(1f, 10f, 3f, 4f), with(ScatterReduction.MAX))
        assertContentEquals(floatArrayOf(1f, 2f, 3f, -1f), with(ScatterReduction.MIN))
        // Without one, the update of the last row stays.
        assertContentEquals(floatArrayOf(1f, 5f, 3f, -1f), with(ScatterReduction.NONE))
    }

    @Test
    fun scatter_nd_keeps_every_bit_of_an_integer() {
        context(ctx) {
            val big = (1L shl 53) + 1
            val x = longs(Shape(2, 2), big, big + 1, big + 2, big + 3)
            val written = x.scatterNd(longs(Shape(1, 2), 1, 0), longs(Shape(1), -big))
            assertContentEquals(longArrayOf(big, big + 1, -big, big + 3), written.toLongArray())
            val added = x.scatterNd(longs(Shape(2, 2), 0, 0, 0, 0), longs(Shape(2), 1, 1), ScatterReduction.ADD)
            assertContentEquals(longArrayOf(big + 2, big + 1, big + 2, big + 3), added.toLongArray())

            val ints = ctx.fromIntArray<Int32, Int>(Shape(3), Int32::class, intArrayOf(1, 2, 3))
            val updates = ctx.fromIntArray<Int32, Int>(Shape(2), Int32::class, intArrayOf(9, -9))
            val result = ints.scatterNd(longs(Shape(2, 1), 2, 0), updates, ScatterReduction.MAX)
            assertEquals(Int32::class, result.dtype)
            assertContentEquals(floatArrayOf(1f, 2f, 9f), result.data.copyToFloatArray())
        }
    }

    @Test
    fun scatter_nd_is_the_other_direction_of_gather_nd() {
        context(ctx) {
            val random = Random(7)
            val shape = Shape(5, 6, 7)
            val x = ctx.fromFloatArray<FP32, Float>(shape, FP32::class, FloatArray(shape.volume) { random.nextFloat() })
            // 12 different rows of the first two axes, so no slice is written twice.
            val picked = (0 until 30).shuffled(random).take(12)
            val rows = ctx.fromLongArray(Shape(3, 4, 2), LongArray(24) { if (it % 2 == 0) picked[it / 2] / 6L else picked[it / 2] % 6L })
            val updates = ctx.fromFloatArray<FP32, Float>(Shape(3, 4, 7), FP32::class, FloatArray(84) { random.nextFloat() + 5f })
            val written = x.scatterNd(rows, updates)
            assertContentEquals(updates.data.copyToFloatArray(), written.gatherNd(rows).data.copyToFloatArray())
            // Every other element is the one of the input.
            val before = x.data.copyToFloatArray()
            val after = written.data.copyToFloatArray()
            val touched = picked.flatMap { p -> (0 until 7).map { p * 7 + it } }.toSet()
            for (i in before.indices) if (i !in touched) assertEquals(before[i], after[i], "element $i")
        }
    }

    @Test
    fun scatter_nd_refuses_what_does_not_fit() {
        context(ctx) {
            val x = floats(Shape(2, 3), 1f, 2f, 3f, 4f, 5f, 6f)
            assertFailsWith<IndexOutOfBoundsException> { x.scatterNd(longs(Shape(1, 2), 0, 3), floats(Shape(1), 0f)) }
            assertFailsWith<IndexOutOfBoundsException> { x.scatterNd(longs(Shape(1, 2), -1, 0), floats(Shape(1), 0f)) }
            val shape = assertFailsWith<IllegalArgumentException> { x.scatterNd(longs(Shape(1, 1), 0), floats(Shape(1), 0f)) }
            assertTrue("[1, 3]" in shape.message!!, shape.message)
            assertFailsWith<IllegalArgumentException> { x.scatterNd(longs(Shape(1, 3), 0, 0, 0), floats(Shape(1), 0f)) }
            val floatIndices = assertFailsWith<IllegalArgumentException> {
                x.scatterNd(floats(Shape(1, 2), 0f, 0f), floats(Shape(1), 0f))
            }
            assertTrue("Int64 or Int32" in floatIndices.message!!, floatIndices.message)
        }
    }

    // ---- nonMaxSuppression ----

    /** Six boxes [y1, x1, y2, x2]: three almost the same, two almost the same, one alone. */
    private val six = floatArrayOf(
        0f, 0f, 1f, 1f, 0f, 0.1f, 1f, 1.1f, 0f, -0.1f, 1f, 0.9f,
        0f, 10f, 1f, 11f, 0f, 10.1f, 1f, 11.1f, 0f, 100f, 1f, 101f,
    )
    private val sixScores = floatArrayOf(0.9f, 0.75f, 0.6f, 0.95f, 0.5f, 0.3f)

    private fun suppress(
        boxes: FloatArray, scores: FloatArray, classes: Int = 1, batches: Int = 1, max: Int, iou: Float = 0.5f,
        score: Float = Float.NEGATIVE_INFINITY, centers: Boolean = false,
    ): Tensor<Int64, Long> {
        val count = boxes.size / 4 / batches
        return ops.nonMaxSuppression(
            floats(Shape(batches, count, 4), *boxes), floats(Shape(batches, classes, count), *scores), max, iou, score, centers,
        )
    }

    @Test
    fun suppression_keeps_the_best_box_of_each_group() {
        val kept = suppress(six, sixScores, max = 3)
        assertEquals(Shape(3, 3), kept.shape)
        assertEquals(Int64::class, kept.dtype)
        assertContentEquals(longArrayOf(0, 0, 3, 0, 0, 0, 0, 0, 5), kept.toLongArray())
        // At most two; a score threshold; and corners given the other way round.
        assertContentEquals(longArrayOf(0, 0, 3, 0, 0, 0), suppress(six, sixScores, max = 2).toLongArray())
        assertContentEquals(longArrayOf(0, 0, 3, 0, 0, 0), suppress(six, sixScores, max = 6, score = 0.4f).toLongArray())
        val flipped = FloatArray(24) { six[it / 4 * 4 + (it % 4 + 2) % 4] }
        assertContentEquals(kept.toLongArray(), suppress(flipped, sixScores, max = 3).toLongArray())
        // With an overlap threshold of 1 no box is dropped: all six, by score.
        assertContentEquals(
            longArrayOf(3, 0, 1, 2, 4, 5),
            suppress(six, sixScores, max = 6, iou = 1f).toLongArray().filterIndexed { i, _ -> i % 3 == 2 }.toLongArray(),
        )
    }

    @Test
    fun suppression_reads_centres_and_handles_classes_and_batches_on_their_own() {
        val centers = floatArrayOf(
            0.5f, 0.5f, 1f, 1f, 0.5f, 0.6f, 1f, 1f, 0.5f, 0.4f, 1f, 1f,
            0.5f, 10.5f, 1f, 1f, 0.5f, 10.6f, 1f, 1f, 0.5f, 100.5f, 1f, 1f,
        )
        assertContentEquals(
            longArrayOf(0, 0, 3, 0, 0, 0, 0, 0, 5), suppress(centers, sixScores, max = 3, centers = true).toLongArray(),
        )
        // Two classes: the second has the scores the other way round.
        val twoClasses = suppress(six, sixScores + sixScores.reversedArray(), classes = 2, max = 2)
        assertContentEquals(longArrayOf(0, 0, 3, 0, 0, 0, 0, 1, 2, 0, 1, 5), twoClasses.toLongArray())
        // Two batches: the second holds the boxes in the opposite order.
        val reversedBoxes = FloatArray(24) { six[(5 - it / 4) * 4 + it % 4] }
        val twoBatches = suppress(six + reversedBoxes, sixScores + sixScores, batches = 2, max = 1)
        assertContentEquals(longArrayOf(0, 0, 3, 1, 0, 3), twoBatches.toLongArray())
    }

    @Test
    fun suppression_agrees_with_a_plain_loop_on_random_boxes() {
        val random = Random(11)
        val count = 300
        val boxes = FloatArray(count * 4)
        for (i in 0 until count) {
            val y = random.nextFloat() * 20
            val x = random.nextFloat() * 20
            boxes[i * 4] = y
            boxes[i * 4 + 1] = x
            boxes[i * 4 + 2] = y + random.nextFloat() * 4 + 0.5f
            boxes[i * 4 + 3] = x + random.nextFloat() * 4 + 0.5f
        }
        // Scores with repeats, so that the order between equal scores is checked too.
        val scores = FloatArray(count) { random.nextInt(50) / 50f }
        for ((iou, score, max) in listOf(Triple(0.3f, 0.1f, 300), Triple(0.6f, 0.5f, 20), Triple(0f, -1f, 300))) {
            val expected = mutableListOf<Int>()
            val order = (0 until count).filter { scores[it] > score }.sortedWith(compareBy({ -scores[it] }, { it }))
            for (i in order) {
                if (expected.size == max) break
                val free = expected.none { k ->
                    val top = maxOf(boxes[i * 4], boxes[k * 4])
                    val left = maxOf(boxes[i * 4 + 1], boxes[k * 4 + 1])
                    val bottom = minOf(boxes[i * 4 + 2], boxes[k * 4 + 2])
                    val right = minOf(boxes[i * 4 + 3], boxes[k * 4 + 3])
                    if (bottom <= top || right <= left) {
                        false
                    } else {
                        val a = (boxes[i * 4 + 2] - boxes[i * 4]) * (boxes[i * 4 + 3] - boxes[i * 4 + 1])
                        val b = (boxes[k * 4 + 2] - boxes[k * 4]) * (boxes[k * 4 + 3] - boxes[k * 4 + 1])
                        val both = (bottom - top) * (right - left)
                        both / (a + b - both) > iou
                    }
                }
                if (free) expected += i
            }
            val kept = suppress(boxes, scores, max = max, iou = iou, score = score).toLongArray()
            assertEquals(expected.map { it.toLong() }, kept.filterIndexed { i, _ -> i % 3 == 2 }, "iou $iou, score $score")
            assertTrue(expected.size in 1..count)
        }
    }

    @Test
    fun suppression_gives_no_row_when_nothing_is_kept_and_refuses_wrong_shapes() {
        assertEquals(Shape(0, 3), suppress(six, sixScores, max = 0).shape)
        assertEquals(Shape(0, 3), suppress(six, sixScores, max = 3, score = 2f).shape)
        // A box without an area overlaps nothing, and a score that is not a number is no score.
        val flat = floatArrayOf(0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
        assertContentEquals(longArrayOf(0, 0, 0, 0, 0, 1), suppress(flat, floatArrayOf(0.9f, 0.8f), max = 2).toLongArray())
        assertContentEquals(
            longArrayOf(0, 0, 1), suppress(flat, floatArrayOf(Float.NaN, 0.8f), max = 2, score = 0f).toLongArray(),
        )
        val boxes = assertFailsWith<IllegalArgumentException> {
            ops.nonMaxSuppression(floats(Shape(1, 2, 2), 0f, 0f, 1f, 1f), floats(Shape(1, 1, 2), 1f, 1f), 1)
        }
        assertTrue("[batches, boxes, 4]" in boxes.message!!, boxes.message)
        assertFailsWith<IllegalArgumentException> {
            ops.nonMaxSuppression(floats(Shape(1, 1, 4), 0f, 0f, 1f, 1f), floats(Shape(1, 1, 2), 1f, 1f), 1)
        }
        assertFailsWith<IllegalArgumentException> { suppress(six, sixScores, max = 3, iou = 1.5f) }
    }
}
