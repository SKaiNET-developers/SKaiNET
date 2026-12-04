// Exported from the fixtures of skainet-ground-truth TS-016. Do not edit by hand:
// change the suite there, generate the fixtures and run
// ./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:exportGroundTruthFixtures
package sk.ainet.lang.nn.loss

/**
 * The cases of ground truth suite TS-016 as Kotlin, for a test that cannot read the
 * GGUF fixtures: they are generated in Docker and read on the JVM only.
 * Tensor data is row-major. `ints`, `numbers` and `strings` hold the case's `op.*` values;
 * a value that is not there has the default of the reference.
 */
internal object RegressionLossesGroundTruth {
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

    val cases: List<Case> = listOf(case0(), case1(), case2(), case3(), case4(), case5(), case6(), case7(), case8())

    fun case(name: String): Case = cases.single { it.name == name }

    private fun case0() = Case(
        name = "msle_mean",
        description = "MSLE, mean",
        operation = "msle_loss",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(4, 3),
                data = floatArrayOf(
                    1.9133419f, 3.4520998f, 2.8936007f, 4.5974016f, 2.6809547f, 1.800738f, 0.7135848f, 0.6919039f,
                    4.2920666f, 1.5115511f, 3.1405404f, 3.688052f,
                ),
            ),
            Tensor(
                shape = intArrayOf(4, 3),
                data = floatArrayOf(
                    1.7763424f, 1.812314f, 1.9399676f, 4.7872257f, 0.91580725f, 1.9957962f, 0.48895335f, 1.3028079f,
                    4.059923f, 3.554093f, 4.9707327f, 4.6219015f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(),
            data = floatArrayOf(
                0.11352595f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = mapOf("reduction" to "mean"),
    )

    private fun case1() = Case(
        name = "msle_negative_predictions",
        description = "MSLE, predictions below zero count as zero",
        operation = "msle_loss",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(4, 3),
                data = floatArrayOf(
                    0.0021629445f, 0.5578514f, 0.7204769f, -2.3567908f, -0.12816241f, 1.6493703f, -1.7891883f, -2.4298396f,
                    -1.2049161f, -1.3164576f, -4.0130243f, -0.35999605f,
                ),
            ),
            Tensor(
                shape = intArrayOf(4, 3),
                data = floatArrayOf(
                    1.5062654f, 4.527846f, 0.53906834f, 0.8705551f, 2.737676f, 3.4790907f, 0.83823955f, 0.06586705f,
                    2.9132736f, 0.6466717f, 3.313223f, 4.3874335f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(),
            data = floatArrayOf(
                1.0267067f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = mapOf("reduction" to "mean"),
    )

    private fun case2() = Case(
        name = "msle_none",
        description = "MSLE, no reduction",
        operation = "msle_loss",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(4, 3),
                data = floatArrayOf(
                    3.6862779f, 0.3365255f, 4.9815774f, 4.4503145f, 1.8750173f, 1.5119448f, 1.8656275f, 2.3330965f,
                    2.5660071f, 4.61554f, 1.0867912f, 4.660531f,
                ),
            ),
            Tensor(
                shape = intArrayOf(4, 3),
                data = floatArrayOf(
                    2.0692134f, 1.027355f, 4.015313f, 2.874921f, 4.175595f, 4.8422227f, 3.331903f, 0.43612576f,
                    4.7448826f, 1.0795596f, 1.703043f, 4.6469307f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(4, 3),
            data = floatArrayOf(
                0.17911291f, 0.17360441f, 0.03104237f, 0.11638197f, 0.34562123f, 0.71242726f, 0.17075041f, 0.70888436f,
                0.22739828f, 0.98680705f, 0.06695188f, 5.786691E-6f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = mapOf("reduction" to "none"),
    )

    private fun case3() = Case(
        name = "msle_sum",
        description = "MSLE, sum",
        operation = "msle_loss",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(4, 3),
                data = floatArrayOf(
                    2.1093378f, 0.25329477f, 4.1753297f, 2.0242357f, 0.327029f, 4.3082232f, 1.9895083f, 1.3183188f,
                    4.2244835f, 4.515014f, 0.67971444f, 1.6015077f,
                ),
            ),
            Tensor(
                shape = intArrayOf(4, 3),
                data = floatArrayOf(
                    2.5662458f, 4.513673f, 2.2405508f, 1.2624168f, 4.0887337f, 0.99908f, 0.28554714f, 4.590303f,
                    1.0321293f, 0.8817265f, 2.3137865f, 4.234856f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(),
            data = floatArrayOf(
                9.762624f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = mapOf("reduction" to "sum"),
    )

    private fun case4() = Case(
        name = "msle_vector",
        description = "MSLE, one value per sample",
        operation = "msle_loss",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(16, 1),
                data = floatArrayOf(
                    0.80237603f, 2.5194016f, 4.9045215f, 4.337527f, 4.6121364f, 1.2237551f, 3.6271682f, 1.6523468f,
                    0.18448178f, 0.50536877f, 1.1556774f, 0.36015248f, 0.124618456f, 1.0583231f, 2.2739737f, 3.9271662f,
                ),
            ),
            Tensor(
                shape = intArrayOf(16, 1),
                data = floatArrayOf(
                    2.787308f, 5.026268f, 2.7012215f, 4.951237f, 4.6230445f, 4.0632954f, 4.744841f, 2.0551603f,
                    1.3942462f, 2.9659116f, 0.92259264f, 4.1307087f, 4.953122f, 3.1190436f, 1.6144389f, 1.5882907f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(),
            data = floatArrayOf(
                0.54670626f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = mapOf("reduction" to "mean"),
    )

    private fun case5() = Case(
        name = "mape_mean",
        description = "MAPE, mean",
        operation = "mape_loss",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(4, 3),
                data = floatArrayOf(
                    -2.0233886f, -2.41374f, -1.5248103f, -1.3977779f, 0.92371905f, -0.8917173f, 0.94607794f, 0.5063398f,
                    -2.3334649f, -0.73519164f, 2.8153167f, -2.8365316f,
                ),
            ),
            Tensor(
                shape = intArrayOf(4, 3),
                data = floatArrayOf(
                    -2.1768925f, -2.3109012f, -1.0083828f, -1.7014335f, 1.2994882f, -0.98202765f, 0.638283f, 0.8848071f,
                    -2.117937f, -1.3766621f, 2.2171173f, -2.1297908f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(),
            data = floatArrayOf(
                27.217367f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = mapOf("reduction" to "mean"),
    )

    private fun case6() = Case(
        name = "mape_none",
        description = "MAPE, no reduction",
        operation = "mape_loss",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(4, 3),
                data = floatArrayOf(
                    -1.5654016f, -0.6464697f, 0.79191387f, -3.154925f, -0.42941064f, 0.67842317f, -1.8312142f, 0.84153354f,
                    -1.9178522f, 1.0561322f, -2.3311648f, -0.9334996f,
                ),
            ),
            Tensor(
                shape = intArrayOf(4, 3),
                data = floatArrayOf(
                    -1.4400012f, -0.59641767f, 0.54767287f, -2.4827409f, -0.5674654f, 0.85379887f, -1.988162f, 1.7904626f,
                    -1.9009976f, 2.134633f, -2.3040676f, -2.035926f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(4, 3),
            data = floatArrayOf(
                8.708347f, 8.392114f, 44.596146f, 27.07428f, 24.328318f, 20.540634f, 7.894118f, 52.9991f,
                0.8866147f, 50.523945f, 1.1760603f, 54.14865f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = mapOf("reduction" to "none"),
    )

    private fun case7() = Case(
        name = "mape_sum",
        description = "MAPE, sum",
        operation = "mape_loss",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(4, 3),
                data = floatArrayOf(
                    -1.3612797f, 0.15425736f, -1.1978091f, -2.2688487f, -1.3574501f, 1.2770184f, 1.0644335f, -1.1736236f,
                    1.318368f, 1.6390703f, -1.5764756f, -0.039307594f,
                ),
            ),
            Tensor(
                shape = intArrayOf(4, 3),
                data = floatArrayOf(
                    -1.6893765f, 0.73861325f, -0.845868f, -1.7194198f, -1.1585684f, 1.6477875f, 0.8194505f, -1.1600219f,
                    1.0338931f, 2.0654502f, -1.8628983f, 0.5345899f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(),
            data = floatArrayOf(
                413.7199f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = mapOf("reduction" to "sum"),
    )

    private fun case8() = Case(
        name = "mape_vector",
        description = "MAPE, one value per sample",
        operation = "mape_loss",
        inputs = listOf(
            Tensor(
                shape = intArrayOf(16, 1),
                data = floatArrayOf(
                    0.59153974f, -0.38281015f, 1.5367547f, 2.257316f, -0.30876765f, -2.021068f, -2.814069f, -1.9643633f,
                    -0.9819797f, -0.43077385f, -1.3076539f, 1.5632929f, -2.1527264f, -1.442217f, 0.3856533f, 1.554002f,
                ),
            ),
            Tensor(
                shape = intArrayOf(16, 1),
                data = floatArrayOf(
                    1.347169f, -0.87262845f, 1.412872f, 2.4833293f, -0.6058569f, -1.5415301f, -2.0090947f, -2.320222f,
                    -1.9944326f, -0.74096024f, -1.1774487f, 1.2309138f, -1.47998f, -1.1580846f, 0.7574972f, 1.3125771f,
                ),
            ),
        ),
        result = Tensor(
            shape = intArrayOf(),
            data = floatArrayOf(
                33.36245f,
            ),
        ),
        ints = emptyMap(),
        numbers = emptyMap(),
        strings = mapOf("reduction" to "mean"),
    )
}
