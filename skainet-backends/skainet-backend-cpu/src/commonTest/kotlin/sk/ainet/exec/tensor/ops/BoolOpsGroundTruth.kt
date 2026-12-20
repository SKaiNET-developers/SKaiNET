// Exported from the fixtures of skainet-ground-truth TS-024. Do not edit by hand:
// change the suite there, generate the fixtures and run
// ./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:exportGroundTruthFixtures
package sk.ainet.exec.tensor.ops

/**
 * The cases of ground truth suite TS-024 as Kotlin, for a test that cannot read the
 * GGUF fixtures: they are generated in Docker and read on the JVM only.
 * Tensor data is row-major. `ints`, `numbers` and `strings` hold the case's `op.*` values;
 * a value that is not there has the default of the reference.
 */
internal object BoolOpsGroundTruth {
    class Tensor(val shape: IntArray, val data: FloatArray)

    class Case(
        val name: String,
        val description: String,
        val operation: String,
        val inputs: List<Tensor>,
        val result: Tensor,
        val ints: Map<String, IntArray>,
        val numbers: Map<String, Double>,
        val strings: Map<String, String>,
    ) {
        /** A whole number, or `null` when the case does not set it. */
        fun int(name: String): Int? = ints[name]?.single()

        /** A `[height, width]` value, or `null` when the case does not set it. */
        fun pair(name: String): Pair<Int, Int>? = ints[name]?.let { it[0] to it[1] }
    }

    val cases: List<Case> = listOf(case0(), case1(), case2(), case3(), case4(), case5(), case6(), case7(), case8(), case9(), case10(), case11(), case12(), case13(), case14(), case15(), case16(), case17(), case18(), case19(), case20(), case21(), case22(), case23(), case24(), case25())

    fun case(name: String): Case = cases.single { it.name == name }

    private fun case0() = Case(
        name = "equal_fixed",
        description = "Equal, fixed pairs with zeros, infinities and NaN",
        operation = "equal",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(12),
                data = floatArrayOf(
                    -2.0f, 0.5f, 0.0f, 3.0f, Float.NaN, 1.0f, Float.NEGATIVE_INFINITY, -7.5f,
                    Float.POSITIVE_INFINITY, Float.NaN, Float.POSITIVE_INFINITY, 1.4E-45f,
                ),
            ),
            Tensor(
                shape = intArrayOf(12),
                data = floatArrayOf(
                    -2.0f, 0.25f, -0.0f, 4.0f, 1.0f, Float.NaN, -1.0f, -7.5f,
                    Float.POSITIVE_INFINITY, Float.NaN, Float.NEGATIVE_INFINITY, 0.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(12),
            data = floatArrayOf(
                1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f,
                1.0f, 0.0f, 0.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case1() = Case(
        name = "greater_equal_fixed",
        description = "Greater than or equal, fixed pairs with zeros, infinities and NaN",
        operation = "greater_equal",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(12),
                data = floatArrayOf(
                    -2.0f, 0.5f, 0.0f, 3.0f, Float.NaN, 1.0f, Float.NEGATIVE_INFINITY, -7.5f,
                    Float.POSITIVE_INFINITY, Float.NaN, Float.POSITIVE_INFINITY, 1.4E-45f,
                ),
            ),
            Tensor(
                shape = intArrayOf(12),
                data = floatArrayOf(
                    -2.0f, 0.25f, -0.0f, 4.0f, 1.0f, Float.NaN, -1.0f, -7.5f,
                    Float.POSITIVE_INFINITY, Float.NaN, Float.NEGATIVE_INFINITY, 0.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(12),
            data = floatArrayOf(
                1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f,
                1.0f, 0.0f, 1.0f, 1.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case2() = Case(
        name = "greater_fixed",
        description = "Greater than, fixed pairs with zeros, infinities and NaN",
        operation = "greater",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(12),
                data = floatArrayOf(
                    -2.0f, 0.5f, 0.0f, 3.0f, Float.NaN, 1.0f, Float.NEGATIVE_INFINITY, -7.5f,
                    Float.POSITIVE_INFINITY, Float.NaN, Float.POSITIVE_INFINITY, 1.4E-45f,
                ),
            ),
            Tensor(
                shape = intArrayOf(12),
                data = floatArrayOf(
                    -2.0f, 0.25f, -0.0f, 4.0f, 1.0f, Float.NaN, -1.0f, -7.5f,
                    Float.POSITIVE_INFINITY, Float.NaN, Float.NEGATIVE_INFINITY, 0.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(12),
            data = floatArrayOf(
                0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 1.0f, 1.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case3() = Case(
        name = "less_equal_fixed",
        description = "Less than or equal, fixed pairs with zeros, infinities and NaN",
        operation = "less_equal",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(12),
                data = floatArrayOf(
                    -2.0f, 0.5f, 0.0f, 3.0f, Float.NaN, 1.0f, Float.NEGATIVE_INFINITY, -7.5f,
                    Float.POSITIVE_INFINITY, Float.NaN, Float.POSITIVE_INFINITY, 1.4E-45f,
                ),
            ),
            Tensor(
                shape = intArrayOf(12),
                data = floatArrayOf(
                    -2.0f, 0.25f, -0.0f, 4.0f, 1.0f, Float.NaN, -1.0f, -7.5f,
                    Float.POSITIVE_INFINITY, Float.NaN, Float.NEGATIVE_INFINITY, 0.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(12),
            data = floatArrayOf(
                1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f,
                1.0f, 0.0f, 0.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case4() = Case(
        name = "less_fixed",
        description = "Less than, fixed pairs with zeros, infinities and NaN",
        operation = "less",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(12),
                data = floatArrayOf(
                    -2.0f, 0.5f, 0.0f, 3.0f, Float.NaN, 1.0f, Float.NEGATIVE_INFINITY, -7.5f,
                    Float.POSITIVE_INFINITY, Float.NaN, Float.POSITIVE_INFINITY, 1.4E-45f,
                ),
            ),
            Tensor(
                shape = intArrayOf(12),
                data = floatArrayOf(
                    -2.0f, 0.25f, -0.0f, 4.0f, 1.0f, Float.NaN, -1.0f, -7.5f,
                    Float.POSITIVE_INFINITY, Float.NaN, Float.NEGATIVE_INFINITY, 0.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(12),
            data = floatArrayOf(
                0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case5() = Case(
        name = "not_equal_fixed",
        description = "Not equal, fixed pairs with zeros, infinities and NaN",
        operation = "not_equal",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(12),
                data = floatArrayOf(
                    -2.0f, 0.5f, 0.0f, 3.0f, Float.NaN, 1.0f, Float.NEGATIVE_INFINITY, -7.5f,
                    Float.POSITIVE_INFINITY, Float.NaN, Float.POSITIVE_INFINITY, 1.4E-45f,
                ),
            ),
            Tensor(
                shape = intArrayOf(12),
                data = floatArrayOf(
                    -2.0f, 0.25f, -0.0f, 4.0f, 1.0f, Float.NaN, -1.0f, -7.5f,
                    Float.POSITIVE_INFINITY, Float.NaN, Float.NEGATIVE_INFINITY, 0.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(12),
            data = floatArrayOf(
                0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f,
                0.0f, 1.0f, 1.0f, 1.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case6() = Case(
        name = "equal_broadcast",
        description = "Equal, [3, 1, 4] against [2, 1]",
        operation = "equal",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(3, 1, 4),
                data = floatArrayOf(
                    0.0f, -1.0f, 0.0f, 1.0f, -2.0f, 1.0f, 1.0f, 1.0f,
                    0.0f, 2.0f, -1.0f, -2.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(2, 1),
                data = floatArrayOf(
                    -2.0f, 0.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(3, 2, 4),
            data = floatArrayOf(
                0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f,
                1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case7() = Case(
        name = "greater_broadcast",
        description = "Greater than, [3, 1, 4] against [2, 1]",
        operation = "greater",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(3, 1, 4),
                data = floatArrayOf(
                    0.0f, -2.0f, 2.0f, 0.0f, -2.0f, -2.0f, 0.0f, -1.0f,
                    -2.0f, 2.0f, 1.0f, -1.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(2, 1),
                data = floatArrayOf(
                    0.0f, 2.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(3, 2, 4),
            data = floatArrayOf(
                0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case8() = Case(
        name = "greater_equal_broadcast",
        description = "Greater than or equal, [3, 1, 4] against [2, 1]",
        operation = "greater_equal",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(3, 1, 4),
                data = floatArrayOf(
                    2.0f, 0.0f, -1.0f, 1.0f, -2.0f, 1.0f, -1.0f, -2.0f,
                    1.0f, 1.0f, 2.0f, 0.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(2, 1),
                data = floatArrayOf(
                    -2.0f, 1.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(3, 2, 4),
            data = floatArrayOf(
                1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f,
                1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f,
                1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case9() = Case(
        name = "greater_one_value",
        description = "Greater than, [2, 3] against one value",
        operation = "greater",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(2, 3),
                data = floatArrayOf(
                    -1.0f, -2.0f, -1.0f, 2.0f, 1.0f, -2.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(1),
                data = floatArrayOf(
                    0.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(2, 3),
            data = floatArrayOf(
                0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case10() = Case(
        name = "less_broadcast",
        description = "Less than, [3, 1, 4] against [2, 1]",
        operation = "less",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(3, 1, 4),
                data = floatArrayOf(
                    2.0f, 2.0f, 1.0f, 1.0f, -2.0f, 2.0f, -1.0f, 0.0f,
                    0.0f, -1.0f, 1.0f, 0.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(2, 1),
                data = floatArrayOf(
                    0.0f, -2.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(3, 2, 4),
            data = floatArrayOf(
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case11() = Case(
        name = "less_equal_broadcast",
        description = "Less than or equal, [3, 1, 4] against [2, 1]",
        operation = "less_equal",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(3, 1, 4),
                data = floatArrayOf(
                    0.0f, 2.0f, 0.0f, 1.0f, 2.0f, 0.0f, -1.0f, -2.0f,
                    0.0f, 0.0f, 0.0f, -1.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(2, 1),
                data = floatArrayOf(
                    -2.0f, -2.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(3, 2, 4),
            data = floatArrayOf(
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f,
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case12() = Case(
        name = "less_one_value_first",
        description = "Less than, one value against [2, 3]",
        operation = "less",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(1),
                data = floatArrayOf(
                    0.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(2, 3),
                data = floatArrayOf(
                    -2.0f, 1.0f, -2.0f, 0.0f, -2.0f, -1.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(2, 3),
            data = floatArrayOf(
                0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case13() = Case(
        name = "not_equal_broadcast",
        description = "Not equal, [3, 1, 4] against [2, 1]",
        operation = "not_equal",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(3, 1, 4),
                data = floatArrayOf(
                    2.0f, -1.0f, -2.0f, -2.0f, 1.0f, -1.0f, -1.0f, 2.0f,
                    -2.0f, 0.0f, 0.0f, -2.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(2, 1),
                data = floatArrayOf(
                    2.0f, -2.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(3, 2, 4),
            data = floatArrayOf(
                0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f,
                1.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case14() = Case(
        name = "logical_and_broadcast",
        description = "Logical and, [2, 1] against [1, 3]",
        operation = "logical_and",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(2, 1),
                data = floatArrayOf(
                    1.0f, 0.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(1, 3),
                data = floatArrayOf(
                    1.0f, 0.0f, 1.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(2, 3),
            data = floatArrayOf(
                1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case15() = Case(
        name = "logical_and_table",
        description = "Logical and, the truth table",
        operation = "logical_and",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(4),
                data = floatArrayOf(
                    1.0f, 1.0f, 0.0f, 0.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(4),
                data = floatArrayOf(
                    1.0f, 0.0f, 1.0f, 0.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(4),
            data = floatArrayOf(
                1.0f, 0.0f, 0.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case16() = Case(
        name = "logical_not_table",
        description = "Logical not, both truth values",
        operation = "logical_not",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(4),
                data = floatArrayOf(
                    1.0f, 1.0f, 0.0f, 0.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(4),
            data = floatArrayOf(
                0.0f, 0.0f, 1.0f, 1.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case17() = Case(
        name = "logical_or_broadcast",
        description = "Logical or, [2, 3] against [3]",
        operation = "logical_or",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(2, 3),
                data = floatArrayOf(
                    0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(3),
                data = floatArrayOf(
                    0.0f, 1.0f, 0.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(2, 3),
            data = floatArrayOf(
                0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case18() = Case(
        name = "logical_or_table",
        description = "Logical or, the truth table",
        operation = "logical_or",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(4),
                data = floatArrayOf(
                    1.0f, 1.0f, 0.0f, 0.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(4),
                data = floatArrayOf(
                    1.0f, 0.0f, 1.0f, 0.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(4),
            data = floatArrayOf(
                1.0f, 1.0f, 1.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case19() = Case(
        name = "logical_xor_broadcast",
        description = "Logical xor, [2, 1, 2] against [3, 1]",
        operation = "logical_xor",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(2, 1, 2),
                data = floatArrayOf(
                    1.0f, 0.0f, 0.0f, 1.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(3, 1),
                data = floatArrayOf(
                    1.0f, 0.0f, 1.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(2, 3, 2),
            data = floatArrayOf(
                0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f,
                0.0f, 1.0f, 1.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case20() = Case(
        name = "logical_xor_table",
        description = "Logical xor, the truth table",
        operation = "logical_xor",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(4),
                data = floatArrayOf(
                    1.0f, 1.0f, 0.0f, 0.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(4),
                data = floatArrayOf(
                    1.0f, 0.0f, 1.0f, 0.0f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(4),
            data = floatArrayOf(
                0.0f, 1.0f, 1.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case21() = Case(
        name = "all_three_broadcast",
        description = "Where, condition [2, 1], branches [1, 3] and one value",
        operation = "where",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(2, 1),
                data = floatArrayOf(
                    1.0f, 0.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(1, 3),
                data = floatArrayOf(
                    -1.1690892f, 1.6567245f, 1.0593878f,
                ),
            ),
            Tensor(
                shape = intArrayOf(1),
                data = floatArrayOf(
                    0.31536937f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(2, 3),
            data = floatArrayOf(
                -1.1690892f, 1.6567245f, 1.0593878f, 0.31536937f, 0.31536937f, 0.31536937f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case22() = Case(
        name = "all_true",
        description = "Where, the condition is true everywhere",
        operation = "where",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(2, 3),
                data = floatArrayOf(
                    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(2, 3),
                data = floatArrayOf(
                    -0.17040335f, 2.2512267f, -0.13578597f, -1.3919116f, 0.087603316f, 0.8154936f,
                ),
            ),
            Tensor(
                shape = intArrayOf(2, 3),
                data = floatArrayOf(
                    -1.6449823f, 1.2883856f, 0.58101565f, 0.78547275f, 0.7762564f, -0.2754967f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(2, 3),
            data = floatArrayOf(
                -0.17040335f, 2.2512267f, -0.13578597f, -1.3919116f, 0.087603316f, 0.8154936f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case23() = Case(
        name = "condition_broadcasts",
        description = "Where, condition [4] against branches [2, 3, 4]",
        operation = "where",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(4),
                data = floatArrayOf(
                    0.0f, 1.0f, 1.0f, 0.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(2, 3, 4),
                data = floatArrayOf(
                    -0.26897508f, -0.2467454f, -1.3002305f, 0.1295889f, 0.13446152f, -1.3275025f, -0.054595426f, 1.2529423f,
                    -1.0598127f, -1.2205116f, -0.8680086f, 0.17781742f, -0.5776767f, 2.5766988f, -0.025468692f, 1.1544236f,
                    -0.4047628f, -0.7268089f, -0.31724873f, 1.169689f, -0.15595657f, -0.29539537f, 0.9809798f, 0.3338062f,
                ),
            ),
            Tensor(
                shape = intArrayOf(2, 3, 4),
                data = floatArrayOf(
                    -0.25090194f, 0.14395262f, 0.24709934f, 1.9806608f, 0.37903613f, 1.0568783f, 1.5251056f, 1.6880735f,
                    1.7848195f, 1.565623f, 1.273749f, 2.4549234f, -0.53109473f, -2.129292f, -1.5108654f, -1.9001913f,
                    0.5938892f, -1.1707878f, 0.7421509f, 1.2806598f, 0.76156116f, -1.3829999f, 1.5106955f, -0.4748131f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(2, 3, 4),
            data = floatArrayOf(
                -0.25090194f, -0.2467454f, -1.3002305f, 1.9806608f, 0.37903613f, -1.3275025f, -0.054595426f, 1.6880735f,
                1.7848195f, -1.2205116f, -0.8680086f, 2.4549234f, -0.53109473f, 2.5766988f, -0.025468692f, -1.9001913f,
                0.5938892f, -0.7268089f, -0.31724873f, 1.2806598f, 0.76156116f, -0.29539537f, 0.9809798f, -0.4748131f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case24() = Case(
        name = "minus_infinity",
        description = "Where, minus infinity where the condition is false",
        operation = "where",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(2, 5),
                data = floatArrayOf(
                    0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f,
                    0.0f, 0.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(2, 5),
                data = floatArrayOf(
                    -0.15106551f, -1.5387182f, 0.05008836f, 0.14500526f, -1.3952647f, 1.478323f, 1.3584764f, 1.3399768f,
                    -0.43740007f, -0.78165776f,
                ),
            ),
            Tensor(
                shape = intArrayOf(1),
                data = floatArrayOf(
                    Float.NEGATIVE_INFINITY,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(2, 5),
            data = floatArrayOf(
                Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, 0.05008836f, 0.14500526f, Float.NEGATIVE_INFINITY, 1.478323f, 1.3584764f, 1.3399768f,
                Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case25() = Case(
        name = "same_shape",
        description = "Where, three tensors of one shape",
        operation = "where",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(3, 4),
                data = floatArrayOf(
                    1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f,
                    0.0f, 0.0f, 1.0f, 1.0f,
                ),
            ),
            Tensor(
                shape = intArrayOf(3, 4),
                data = floatArrayOf(
                    -0.4185787f, -0.12964906f, -0.48628864f, 0.54052097f, -1.9842796f, -1.2391998f, 0.761876f, -1.981227f,
                    0.07453029f, 1.646272f, -1.288662f, -1.0889834f,
                ),
            ),
            Tensor(
                shape = intArrayOf(3, 4),
                data = floatArrayOf(
                    -1.1980369f, -1.686234f, -1.5263013f, -0.105099596f, 1.274943f, -1.5538923f, 0.8566645f, -0.49690056f,
                    -0.44298202f, 0.08217837f, 1.4819123f, -0.75006706f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(3, 4),
            data = floatArrayOf(
                -0.4185787f, -1.686234f, -1.5263013f, 0.54052097f, -1.9842796f, -1.5538923f, 0.761876f, -0.49690056f,
                -0.44298202f, 0.08217837f, -1.288662f, -1.0889834f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )
}
