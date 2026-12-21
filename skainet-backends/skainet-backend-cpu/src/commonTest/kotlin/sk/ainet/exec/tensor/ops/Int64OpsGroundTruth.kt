// Exported from the fixtures of skainet-ground-truth TS-025. Do not edit by hand:
// change the suite there, generate the fixtures and run
// ./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:exportGroundTruthFixtures
package sk.ainet.exec.tensor.ops

/**
 * The cases of ground truth suite TS-025 as Kotlin, for a test that cannot read the
 * GGUF fixtures: they are generated in Docker and read on the JVM only.
 * Tensor data is row-major. `ints`, `numbers` and `strings` hold the case's `op.*` values;
 * a value that is not there has the default of the reference.
 */
internal object Int64OpsGroundTruth {
    /**
     * `longs` holds the exact values of a tensor of integers and `bits` their width, 64 or 32;
     * `data` holds the same values as floats, rounded beyond 2^24. For any other tensor
     * `longs` is `null` and `bits` is 0.
     */
    class Tensor(val shape: IntArray, val data: FloatArray, val longs: LongArray? = null, val bits: Int = 0)

    private fun integers(bits: Int, shape: IntArray, longs: LongArray): Tensor =
        Tensor(shape, FloatArray(longs.size) { longs[it].toFloat() }, longs, bits)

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

    val cases: List<Case> = listOf(case0(), case1(), case2(), case3(), case4(), case5(), case6(), case7(), case8(), case9(), case10(), case11(), case12(), case13(), case14(), case15(), case16(), case17(), case18(), case19(), case20(), case21(), case22(), case23(), case24(), case25(), case26(), case27(), case28(), case29(), case30(), case31())

    fun case(name: String): Case = cases.single { it.name == name }

    private fun case0() = Case(
        name = "bool_to_int64",
        description = "bool to int64: true is 1",
        operation = "convert",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(5),
                data = floatArrayOf(
                    1.0f, 0.0f, 1.0f, 1.0f, 0.0f,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(5),
            longs = longArrayOf(
                1L, 0L, 1L, 1L, 0L,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = mapOf("from" to "bool", "to" to "int64"),
    )

    private fun case1() = Case(
        name = "float32_to_int64",
        description = "float32 to int64: the fraction is dropped, toward zero",
        operation = "convert",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(10),
                data = floatArrayOf(
                    2.9f, -2.9f, 0.5f, -0.5f, -0.0f, 3.0E9f, -3.0E9f, 1.0E18f,
                    1.6777216E7f, 123.0f,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(10),
            longs = longArrayOf(
                2L, -2L, 0L, 0L, 0L, 3000000000L, -3000000000L, 999999984306749440L,
                16777216L, 123L,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = mapOf("from" to "float32", "to" to "int64"),
    )

    private fun case2() = Case(
        name = "int32_to_int64",
        description = "int32 to int64: every value is kept",
        operation = "convert",
        inputs = listOf(
            integers(
                bits = 32,
                shape = intArrayOf(6),
                longs = longArrayOf(
                    0L, 1L, -1L, 2147483647L, -2147483648L, 123456789L,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(6),
            longs = longArrayOf(
                0L, 1L, -1L, 2147483647L, -2147483648L, 123456789L,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = mapOf("from" to "int32", "to" to "int64"),
    )

    private fun case3() = Case(
        name = "int64_to_bool",
        description = "int64 to bool: every value but zero is true",
        operation = "convert",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(13),
                longs = longArrayOf(
                    0L, -1L, 16777217L, -16777217L, 2147483648L, -2147483649L, 9007199254740993L, -9007199254740993L,
                    9223372036854775807L, Long.MIN_VALUE, 1L, 4294967296L, 0L,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(13),
            data = floatArrayOf(
                0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                1.0f, 1.0f, 1.0f, 1.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = mapOf("from" to "int64", "to" to "bool"),
    )

    private fun case4() = Case(
        name = "int64_to_float32",
        description = "int64 to float32: the nearest float",
        operation = "convert",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(14),
                longs = longArrayOf(
                    0L, -1L, 16777217L, -16777217L, 2147483648L, -2147483649L, 9007199254740993L, -9007199254740993L,
                    9223372036854775807L, Long.MIN_VALUE, 3L, -3L, 16777219L, 33554433L,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(14),
            data = floatArrayOf(
                0.0f, -1.0f, 1.6777216E7f, -1.6777216E7f, 2.1474836E9f, -2.1474836E9f, 9.007199E15f, -9.007199E15f,
                9.223372E18f, -9.223372E18f, 3.0f, -3.0f, 1.677722E7f, 3.3554432E7f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = mapOf("from" to "int64", "to" to "float32"),
    )

    private fun case5() = Case(
        name = "int64_to_int32",
        description = "int64 to int32: the low 32 bits are kept",
        operation = "convert",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(15),
                longs = longArrayOf(
                    0L, -1L, 16777217L, -16777217L, 2147483648L, -2147483649L, 9007199254740993L, -9007199254740993L,
                    9223372036854775807L, Long.MIN_VALUE, 7L, -7L, 4294967297L, 2147483647L, -2147483648L,
                ),
            ),
        ),
        result = integers(
            bits = 32,
            shape = intArrayOf(15),
            longs = longArrayOf(
                0L, -1L, 16777217L, -16777217L, -2147483648L, 2147483647L, 1L, -1L,
                -1L, 0L, 7L, -7L, 1L, 2147483647L, -2147483648L,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = mapOf("from" to "int64", "to" to "int32"),
    )

    private fun case6() = Case(
        name = "add_broadcast",
        description = "Sum of [3, 1, 4] and [2, 1], broadcast",
        operation = "add",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(3, 1, 4),
                longs = longArrayOf(
                    249480656653L, 794821687950L, -738178463703L, 719834968370L, -808314929940L, 949777467403L, 502405700157L, 720557370586L,
                    1072846819744L, -205902404953L, 955505612425L, -571918686558L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(2, 1),
                longs = longArrayOf(
                    239531672640L, 935539829727L,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(3, 2, 4),
            longs = longArrayOf(
                489012329293L, 1034353360590L, -498646791063L, 959366641010L, 1185020486380L, 1730361517677L, 197361366024L, 1655374798097L,
                -568783257300L, 1189309140043L, 741937372797L, 960089043226L, 127224899787L, 1885317297130L, 1437945529884L, 1656097200313L,
                1312378492384L, 33629267687L, 1195037285065L, -332387013918L, 2008386649471L, 729637424774L, 1891045442152L, 363621143169L,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case7() = Case(
        name = "add_large",
        description = "Sum of large integers",
        operation = "add",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(8),
                longs = longArrayOf(
                    9007199254740993L, -9007199254740993L, 16777217L, 3037000499L, -1L, 0L, 123456789012L, 7L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(8),
                longs = longArrayOf(
                    2L, 9007199254740992L, 16777217L, 3037000499L, 1L, -5L, -98765432L, -7L,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(8),
            longs = longArrayOf(
                9007199254740995L, -1L, 33554434L, 6074000998L, 0L, -5L, 123358023580L, 0L,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case8() = Case(
        name = "add_wraps",
        description = "Sum past the end of the range wraps around",
        operation = "add",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(4),
                longs = longArrayOf(
                    9223372036854775807L, Long.MIN_VALUE, 9223372036854775807L, Long.MIN_VALUE,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(4),
                longs = longArrayOf(
                    1L, -1L, 9223372036854775807L, Long.MIN_VALUE,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(4),
            longs = longArrayOf(
                Long.MIN_VALUE, 9223372036854775807L, -2L, 0L,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case9() = Case(
        name = "divide_toward_zero",
        description = "Quotient is cut toward zero",
        operation = "divide",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(10),
                longs = longArrayOf(
                    7L, -7L, 7L, -7L, 9007199254740993L, -9007199254740993L, 9223372036854775807L, Long.MIN_VALUE,
                    0L, 1L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(10),
                longs = longArrayOf(
                    2L, 2L, -2L, -2L, 2L, 2L, 3L, 3L,
                    5L, 9223372036854775807L,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(10),
            longs = longArrayOf(
                3L, -3L, -3L, 3L, 4503599627370496L, -4503599627370496L, 3074457345618258602L, -3074457345618258602L,
                0L, 0L,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case10() = Case(
        name = "multiply_large",
        description = "Product of large integers",
        operation = "multiply",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(8),
                longs = longArrayOf(
                    9007199254740993L, -9007199254740993L, 16777217L, 3037000499L, -1L, 0L, 123456789012L, 7L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(8),
                longs = longArrayOf(
                    2L, 9007199254740992L, 16777217L, 3037000499L, 1L, -5L, -98765432L, -7L,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(8),
            longs = longArrayOf(
                18014398509481986L, -9007199254740992L, 281475010265089L, 9223372030926249001L, -1L, 0L, 6253480973606518432L, -49L,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case11() = Case(
        name = "multiply_one_value",
        description = "Product of [2, 3] and one value",
        operation = "multiply",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(2, 3),
                longs = longArrayOf(
                    494071540L, -605711119L, 752302820L, 847790363L, 845473925L, 5985122L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(1),
                longs = longArrayOf(
                    -3L,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(2, 3),
            longs = longArrayOf(
                -1482214620L, 1817133357L, -2256908460L, -2543371089L, -2536421775L, -17955366L,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case12() = Case(
        name = "multiply_wraps",
        description = "Product past the end of the range wraps around",
        operation = "multiply",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(5),
                longs = longArrayOf(
                    9223372036854775807L, Long.MIN_VALUE, 4294967296L, 3037000500L, Long.MIN_VALUE,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(5),
                longs = longArrayOf(
                    2L, 2L, 4294967296L, 3037000500L, -1L,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(5),
            longs = longArrayOf(
                -2L, 0L, 0L, -9223372036709301616L, Long.MIN_VALUE,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case13() = Case(
        name = "subtract_large",
        description = "Difference of large integers",
        operation = "subtract",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(8),
                longs = longArrayOf(
                    9007199254740993L, -9007199254740993L, 16777217L, 3037000499L, -1L, 0L, 123456789012L, 7L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(8),
                longs = longArrayOf(
                    2L, 9007199254740992L, 16777217L, 3037000499L, 1L, -5L, -98765432L, -7L,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(8),
            longs = longArrayOf(
                9007199254740991L, -18014398509481985L, 0L, 0L, -2L, 5L, 123555554444L, 14L,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case14() = Case(
        name = "equal_neighbours",
        description = "Equal, neighbours a float cannot tell apart",
        operation = "equal",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(10),
                longs = longArrayOf(
                    16777217L, 16777216L, 9007199254740993L, 9007199254740992L, 9223372036854775807L, Long.MIN_VALUE, -1L, 0L,
                    5L, 9223372036854775806L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(10),
                longs = longArrayOf(
                    16777216L, 16777217L, 9007199254740992L, 9007199254740993L, 9223372036854775806L, -9223372036854775807L, -1L, 0L,
                    -5L, 9223372036854775807L,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(10),
            data = floatArrayOf(
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f,
                0.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case15() = Case(
        name = "equal_one_value",
        description = "Equal, [2, 5] against one value",
        operation = "equal",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(2, 5),
                longs = longArrayOf(
                    -2L, -1L, -1L, -1L, -1L, 1L, 1L, 1L,
                    -1L, 2L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(1),
                longs = longArrayOf(
                    0L,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(2, 5),
            data = floatArrayOf(
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case16() = Case(
        name = "greater_equal_neighbours",
        description = "Greater than or equal, neighbours a float cannot tell apart",
        operation = "greater_equal",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(10),
                longs = longArrayOf(
                    16777217L, 16777216L, 9007199254740993L, 9007199254740992L, 9223372036854775807L, Long.MIN_VALUE, -1L, 0L,
                    5L, 9223372036854775806L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(10),
                longs = longArrayOf(
                    16777216L, 16777217L, 9007199254740992L, 9007199254740993L, 9223372036854775806L, -9223372036854775807L, -1L, 0L,
                    -5L, 9223372036854775807L,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(10),
            data = floatArrayOf(
                1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f,
                1.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case17() = Case(
        name = "greater_neighbours",
        description = "Greater than, neighbours a float cannot tell apart",
        operation = "greater",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(10),
                longs = longArrayOf(
                    16777217L, 16777216L, 9007199254740993L, 9007199254740992L, 9223372036854775807L, Long.MIN_VALUE, -1L, 0L,
                    5L, 9223372036854775806L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(10),
                longs = longArrayOf(
                    16777216L, 16777217L, 9007199254740992L, 9007199254740993L, 9223372036854775806L, -9223372036854775807L, -1L, 0L,
                    -5L, 9223372036854775807L,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(10),
            data = floatArrayOf(
                1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
                1.0f, 0.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case18() = Case(
        name = "less_broadcast",
        description = "Less than, [3, 1, 4] against [2, 1], broadcast",
        operation = "less",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(3, 1, 4),
                longs = longArrayOf(
                    3L, -2L, -3L, 2L, -1L, 3L, -3L, 2L,
                    3L, 1L, 0L, -1L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(2, 1),
                longs = longArrayOf(
                    -1L, 1L,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(3, 2, 4),
            data = floatArrayOf(
                0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f,
                0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case19() = Case(
        name = "less_equal_neighbours",
        description = "Less than or equal, neighbours a float cannot tell apart",
        operation = "less_equal",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(10),
                longs = longArrayOf(
                    16777217L, 16777216L, 9007199254740993L, 9007199254740992L, 9223372036854775807L, Long.MIN_VALUE, -1L, 0L,
                    5L, 9223372036854775806L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(10),
                longs = longArrayOf(
                    16777216L, 16777217L, 9007199254740992L, 9007199254740993L, 9223372036854775806L, -9223372036854775807L, -1L, 0L,
                    -5L, 9223372036854775807L,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(10),
            data = floatArrayOf(
                0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f,
                0.0f, 1.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case20() = Case(
        name = "less_neighbours",
        description = "Less than, neighbours a float cannot tell apart",
        operation = "less",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(10),
                longs = longArrayOf(
                    16777217L, 16777216L, 9007199254740993L, 9007199254740992L, 9223372036854775807L, Long.MIN_VALUE, -1L, 0L,
                    5L, 9223372036854775806L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(10),
                longs = longArrayOf(
                    16777216L, 16777217L, 9007199254740992L, 9007199254740993L, 9223372036854775806L, -9223372036854775807L, -1L, 0L,
                    -5L, 9223372036854775807L,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(10),
            data = floatArrayOf(
                0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f,
                0.0f, 1.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case21() = Case(
        name = "not_equal_neighbours",
        description = "Not equal, neighbours a float cannot tell apart",
        operation = "not_equal",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(10),
                longs = longArrayOf(
                    16777217L, 16777216L, 9007199254740993L, 9007199254740992L, 9223372036854775807L, Long.MIN_VALUE, -1L, 0L,
                    5L, 9223372036854775806L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(10),
                longs = longArrayOf(
                    16777216L, 16777217L, 9007199254740992L, 9007199254740993L, 9223372036854775806L, -9223372036854775807L, -1L, 0L,
                    -5L, 9223372036854775807L,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(10),
            data = floatArrayOf(
                1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f,
                1.0f, 1.0f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case22() = Case(
        name = "sum_all",
        description = "Sum of every element",
        operation = "sum",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(3, 4, 5),
                longs = longArrayOf(
                    -21823773152202843L, 30566497614687684L, -2857262996081232L, -4122551704380485L, 33513867429149409L, 10525731703958494L, -1441792376425409L, -22573027252611735L,
                    21699397754614545L, 2553403565144976L, -4390447569605009L, 33385378223597207L, -19989553171908935L, -35196302508982838L, -4337129745907385L, -6924392076856542L,
                    35541168243408768L, -22275583538312335L, -22200217912032999L, 23618251749218822L, -2026435203949543L, -36008590237440768L, -30444109892641470L, -28675911944730657L,
                    26407556155400779L, 2088030371147352L, -30506526812143281L, -25615858930151221L, -34225797014246458L, -25198176313850103L, -4677761334656359L, 16466277871784496L,
                    27471597008344466L, 28284547610225454L, 995623845746331L, -14076322734163905L, 7442300526286216L, 7103493673645041L, -15364674500032593L, 2439933207985905L,
                    8470199535039784L, 9935980716536693L, -4579590571346041L, -19827752430328671L, 13700258224229806L, 33450050235212721L, 12295153209233160L, 981133040496935L,
                    -34662425358179990L, 15059882101479599L, 27360682825417332L, 10631211751559939L, 13989982401243465L, -34909181984083681L, 13432291627804370L, -18813747585375700L,
                    14367155447411826L, 24187785520765604L, 1877963372924121L, -14418080024137533L,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(),
            longs = longArrayOf(
                -32320190313064421L,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case23() = Case(
        name = "sum_axis",
        description = "Sum along axis 1",
        operation = "sum",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(3, 4, 5),
                longs = longArrayOf(
                    10118955316437180L, -14097584406067921L, -9911108229164721L, 18531410630213927L, 8539966986638650L, 29503714547693781L, 21834520638195350L, 4672070327205530L,
                    -21475069374822145L, -35198085704759074L, -14522680560677463L, -13022844548666336L, -31367359701738031L, -17816452777845948L, -28563234058781802L, 3235604336209237L,
                    6202671790463199L, -21432128476549095L, -11366001054061447L, 25860635788949981L, -21955836625147656L, 17159563329645063L, 3098128950633065L, -19349329637605133L,
                    -1384539136104599L, -6028639471419493L, 12608827975433483L, 29259293421689365L, -34444162341303736L, -3266253036187713L, -2768936420627934L, -19574880904583736L,
                    -3487272353631999L, -15057302719230519L, -22743329990503592L, 10566208732084012L, 28975948142031115L, 31831233551647562L, 23991407626015725L, 14601034553908375L,
                    -16768468719493552L, -8417306309274984L, -25720203249320844L, -14045787327795675L, -32280744265824808L, -33251756481733193L, -14538184269712802L, -32182615366092105L,
                    25485801268354570L, -4682883942806835L, 32583367471820936L, -9505170068163149L, 17380600330132926L, 1168312437927622L, -8581317276973243L, 15333180501747098L,
                    -12551453645225714L, 15426049713760145L, 32151115893405323L, -6129299127401105L,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(3, 5),
            longs = longArrayOf(
                28335593639662735L, 916763473924292L, -58038526080246317L, -32126112576515613L, -29360716987952245L, -20187203785111071L, 39169458542525925L, 60701383570337993L,
                -44859387072123663L, -12793087608887529L, -2103677227658711L, -45012114292376649L, -25096168571519878L, 44759442271891840L, -51674244613005991L,
            ),
        ),
        ints = mapOf("dim" to intArrayOf(1)),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case24() = Case(
        name = "sum_last_axis_kept",
        description = "Sum along the last axis, keeping it",
        operation = "sum",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(2, 6),
                longs = longArrayOf(
                    -4222266824996661L, -11254274941722087L, -29690160735473964L, 7241280449893112L, -28453863711552218L, -7395130671983217L, -34475715421652991L, -20781938432218916L,
                    -30509004304419464L, -9224496895543391L, -13718928478764848L, 16552008010825231L,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(2, 1),
            longs = longArrayOf(
                -73774416435835035L, -92158075521774379L,
            ),
        ),
        ints = mapOf("dim" to intArrayOf(-1), "keepdim" to intArrayOf(1)),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case25() = Case(
        name = "where_broadcast",
        description = "Where, condition [2, 1], branches [1, 3] and one value",
        operation = "where",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(2, 1),
                data = floatArrayOf(
                    1.0f, 0.0f,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(1, 3),
                longs = longArrayOf(
                    201120436369L, -318595637711L, 1025287607142L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(1),
                longs = longArrayOf(
                    -9007199254740993L,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(2, 3),
            longs = longArrayOf(
                201120436369L, -318595637711L, 1025287607142L, -9007199254740993L, -9007199254740993L, -9007199254740993L,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case26() = Case(
        name = "where_large",
        description = "Where, branches of large integers",
        operation = "where",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(10),
                data = floatArrayOf(
                    1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f,
                    0.0f, 1.0f,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(10),
                longs = longArrayOf(
                    0L, -1L, 16777217L, -16777217L, 2147483648L, -2147483649L, 9007199254740993L, -9007199254740993L,
                    9223372036854775807L, Long.MIN_VALUE,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(10),
                longs = longArrayOf(
                    Long.MIN_VALUE, 9223372036854775807L, -9007199254740993L, 9007199254740993L, -2147483649L, 2147483648L, -16777217L, 16777217L,
                    -1L, 0L,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(10),
            longs = longArrayOf(
                0L, 9223372036854775807L, -9007199254740993L, -16777217L, 2147483648L, 2147483648L, 9007199254740993L, 16777217L,
                -1L, Long.MIN_VALUE,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case27() = Case(
        name = "argmax_last_axis",
        description = "Position of the largest value along the last axis, as int64",
        operation = "argmax",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(4, 7),
                data = floatArrayOf(
                    -0.86889863f, -0.1434226f, -0.1586622f, 0.5375763f, -0.25836807f, 0.38256517f, -0.19030859f, -0.18580683f,
                    0.98442507f, 0.22145076f, -0.49183014f, -0.33231944f, -1.2646148f, 0.33989993f, 1.2506924f, -1.2000214f,
                    -0.18210179f, 0.2963427f, 0.3685084f, -0.90595615f, 1.006883f, -1.7702302f, -2.1773722f, 0.95169795f,
                    0.55236316f, 1.0350835f, 1.3494117f, -0.30845708f,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(4),
            longs = longArrayOf(
                3L, 1L, 0L, 5L,
            ),
        ),
        ints = mapOf("dim" to intArrayOf(-1)),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case28() = Case(
        name = "gather_by_int64",
        description = "Rows of a float table looked up by a grid of int64 indices",
        operation = "gather",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(5, 3),
                data = floatArrayOf(
                    -1.7598258f, 0.526187f, 1.5755283f, -1.0665911f, 0.30250072f, 0.099438064f, -0.26513585f, 0.3273694f,
                    -0.15887721f, 0.38270986f, 0.13280222f, -0.5967754f, -0.9963935f, 0.29059604f, 0.20256326f,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(3, 2),
                longs = longArrayOf(
                    0L, 4L, 2L, 2L, 3L, 1L,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(3, 2, 3),
            data = floatArrayOf(
                -1.7598258f, 0.526187f, 1.5755283f, -0.9963935f, 0.29059604f, 0.20256326f, -0.26513585f, 0.3273694f,
                -0.15887721f, -0.26513585f, 0.3273694f, -0.15887721f, 0.38270986f, 0.13280222f, -0.5967754f, -1.0665911f,
                0.30250072f, 0.099438064f,
            ),
        ),
        ints = mapOf("dim" to intArrayOf(0)),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case29() = Case(
        name = "gather_int64_rows",
        description = "Rows of an int64 table looked up by int64 indices",
        operation = "gather",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(4, 3),
                longs = longArrayOf(
                    -249489057326L, 890836184837L, -365720461256L, 927433177520L, 740864826561L, -652558439395L, 407740318625L, -388250948903L,
                    981507284722L, -236939810561L, -366923533573L, -700428249187L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(3),
                longs = longArrayOf(
                    3L, 0L, 3L,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(3, 3),
            longs = longArrayOf(
                -236939810561L, -366923533573L, -700428249187L, -249489057326L, 890836184837L, -365720461256L, -236939810561L, -366923533573L,
                -700428249187L,
            ),
        ),
        ints = mapOf("dim" to intArrayOf(0)),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case30() = Case(
        name = "int64_columns_by_int64",
        description = "Columns of an int64 table chosen by int64 indices",
        operation = "index_select",
        inputs = listOf(
            integers(
                bits = 64,
                shape = intArrayOf(3, 5),
                longs = longArrayOf(
                    497816208464L, 563247070128L, -526922134305L, -1048239142423L, 989347957662L, 1082211577816L, 857654735115L, 260168817508L,
                    -793413486257L, 614542110554L, 826934393673L, -915790350848L, 713596254314L, -971883279028L, -596937676455L,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(3),
                longs = longArrayOf(
                    4L, 1L, 1L,
                ),
            ),
        ),
        result = integers(
            bits = 64,
            shape = intArrayOf(3, 3),
            longs = longArrayOf(
                989347957662L, 563247070128L, 563247070128L, 614542110554L, 857654735115L, 857654735115L, -596937676455L, -915790350848L,
                -915790350848L,
            ),
        ),
        ints = mapOf("dim" to intArrayOf(1)),
        numbers = emptyMap(),
        strings = emptyMap(),
    )

    private fun case31() = Case(
        name = "rows_by_int64",
        description = "Rows of a float table chosen by int64 indices",
        operation = "index_select",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(6, 4),
                data = floatArrayOf(
                    -1.7042661f, -0.4486851f, -1.0911987f, -0.6123963f, -0.57147694f, 1.2171265f, 1.2732131f, -0.066180825f,
                    -0.7798778f, 0.5424833f, 1.6617761f, 0.566129f, 0.0030965228f, 1.2599686f, -1.7027847f, -0.7133274f,
                    0.30821216f, -1.2815375f, 0.06721897f, 0.10121372f, -0.64130086f, 0.751756f, 2.4412074f, 0.8378742f,
                ),
            ),
            integers(
                bits = 64,
                shape = intArrayOf(5),
                longs = longArrayOf(
                    5L, 0L, 0L, 3L, 2L,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(5, 4),
            data = floatArrayOf(
                -0.64130086f, 0.751756f, 2.4412074f, 0.8378742f, -1.7042661f, -0.4486851f, -1.0911987f, -0.6123963f,
                -1.7042661f, -0.4486851f, -1.0911987f, -0.6123963f, 0.0030965228f, 1.2599686f, -1.7027847f, -0.7133274f,
                -0.7798778f, 0.5424833f, 1.6617761f, 0.566129f,
            ),
        ),
        ints = mapOf("dim" to intArrayOf(0)),
        numbers = emptyMap(),
        strings = emptyMap(),
    )
}
