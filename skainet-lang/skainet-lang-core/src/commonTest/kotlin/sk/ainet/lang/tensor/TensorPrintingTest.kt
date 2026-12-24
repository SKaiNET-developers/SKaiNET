package sk.ainet.lang.tensor

import sk.ainet.context.DataOnlyExecutionContext
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** What `println(tensor)` shows. The text is the same on every platform: no platform number formatting is used. */
class TensorPrintingTest {
    private val ctx = DataOnlyExecutionContext()

    private fun floats(shape: Shape, vararg v: Float) = ctx.fromFloatArray<FP32, Float>(shape, FP32::class, v)

    @Test
    fun a_matrix_prints_in_aligned_columns() {
        assertEquals(
            "Tensor<FP32>(2 x 3)\n" +
                "[[ 1.5000, -2.0000,  3.2500],\n" +
                " [ 0.0000,  0.1235, 10.0000]]",
            floats(Shape(2, 3), 1.5f, -2f, 3.25f, 0f, 0.12346f, 10f).toString(),
        )
    }

    @Test
    fun whole_numbers_print_without_decimals() {
        assertEquals("Tensor<FP32>(3)\n[1., 2., 3.]", floats(Shape(3), 1f, 2f, 3f).toString())
    }

    @Test
    fun very_small_and_very_large_values_print_in_scientific_notation() {
        assertEquals("[1.0000e-07, 3.5000e+09]", floats(Shape(2), 1e-7f, 3.5e9f).pretty(TensorPrintOptions(header = false)))
    }

    @Test
    fun integers_print_as_integers() {
        val t = ctx.fromIntArray<Int32, Int>(Shape(2, 2), Int32::class, intArrayOf(1, -20, 300, 4))
        assertEquals("Tensor<Int32>(2 x 2)\n[[  1, -20],\n [300,   4]]", t.toString())
    }

    @Test
    fun a_large_tensor_shows_its_edges_only() {
        val text = floats(Shape(40, 50), *FloatArray(2000) { it.toFloat() }).toString()
        val lines = text.lines()
        assertEquals("Tensor<FP32>(40 x 50)", lines[0])
        assertEquals(8, lines.size, text)
        assertEquals("[[   0.,    1.,    2., ...,   47.,   48.,   49.],", lines[1])
        assertEquals(" ...,", lines[4])
        assertEquals(" [1950., 1951., 1952., ..., 1997., 1998., 1999.]]", lines[7])
    }

    @Test
    fun rank_three_separates_matrices_with_an_empty_line() {
        assertEquals(
            "[[[ 0.,  1.,  2.],\n  [ 3.,  4.,  5.]],\n\n [[ 6.,  7.,  8.],\n  [ 9., 10., 11.]]]",
            floats(Shape(2, 2, 3), *FloatArray(12) { it.toFloat() }).pretty(TensorPrintOptions(header = false)),
        )
    }

    @Test
    fun a_scalar_prints_its_value() {
        assertEquals("Tensor<FP32>(scalar)\n3.1416", floats(Shape(), 3.14159f).toString())
    }

    @Test
    fun not_a_number_and_infinity_print_by_name() {
        assertEquals(
            "[ nan,  inf, -inf,   1.]",
            floats(Shape(4), Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 1f).pretty(TensorPrintOptions(header = false)),
        )
    }

    @Test
    fun precision_and_edge_items_can_be_set() {
        val options = TensorPrintOptions(precision = 2, threshold = 5, edgeItems = 1, header = false)
        assertEquals("[0.33, ..., 3.33]", floats(Shape(10), *FloatArray(10) { (it + 1) / 3f }).pretty(options))
    }

    @Test
    fun a_long_row_wraps_at_the_line_width() {
        val text = floats(Shape(30), *FloatArray(30) { it.toFloat() }).pretty(TensorPrintOptions(lineWidth = 40, header = false))
        assertTrue(text.lines().size > 1 && text.lines().all { it.length <= 40 }, text)
    }

    @Test
    fun the_header_says_that_a_tensor_requires_a_gradient() {
        val t = floats(Shape(1), 1f).withRequiresGrad()
        assertEquals("Tensor<FP32>(1) requiresGrad\n[1.]", t.toString())
    }

    @Test
    fun a_slice_prints_like_a_tensor() {
        val row = floats(Shape(2, 2), 1f, 2f, 3f, 4f).sliceView { segment { at(1) }; segment { all() } }
        assertTrue(row.toString().endsWith("[3., 4.]"), row.toString())
    }
}
