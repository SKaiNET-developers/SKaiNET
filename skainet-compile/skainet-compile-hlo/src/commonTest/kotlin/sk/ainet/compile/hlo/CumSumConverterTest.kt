package sk.ainet.compile.hlo

import kotlin.test.Test
import kotlin.test.assertIs
import kotlin.test.assertTrue
import sk.ainet.lang.dag.cumSum
import sk.ainet.lang.dag.dag
import sk.ainet.lang.graph.dsl.toComputeGraph
import sk.ainet.lang.tensor.ops.TensorSpec
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int64

class CumSumConverterTest {

    private fun export(shape: List<Int>, dim: Int, dtype: String = "FP32"): String {
        val program = dag {
            val x = if (dtype == "Int64") input<Int64>("x", TensorSpec("x", shape, dtype)) else input<FP32>("x", TensorSpec("x", shape, dtype))
            output(cumSum(x, dim, "running"))
        }
        return StableHloConverterFactory.createExtended().convert(program.toComputeGraph(), "cum_sum").content
    }

    @Test
    fun the_last_axis_is_a_window_of_its_length_with_padding_in_front() {
        val mlir = export(listOf(2, 5), 1)
        assertTrue(mlir.contains("stablehlo.constant dense<0.0> : tensor<f32>"), mlir)
        assertTrue(mlir.contains("\"stablehlo.reduce_window\""), mlir)
        assertTrue(mlir.contains("stablehlo.add"), mlir)
        assertTrue(mlir.contains("window_dimensions = array<i64: 1, 5>"), mlir)
        assertTrue(mlir.contains("window_strides = array<i64: 1, 1>"), mlir)
        assertTrue(mlir.contains("padding = dense<[[0, 0], [4, 0]]> : tensor<2x2xi64>"), mlir)
        // The shape stays.
        assertTrue(mlir.contains("(tensor<2x5xf32>, tensor<f32>) -> tensor<2x5xf32>"), mlir)
    }

    @Test
    fun a_negative_dim_and_a_middle_axis() {
        val mlir = export(listOf(2, 3, 4), -2)
        assertTrue(mlir.contains("window_dimensions = array<i64: 1, 3, 1>"), mlir)
        assertTrue(mlir.contains("padding = dense<[[0, 0], [2, 0], [0, 0]]> : tensor<3x2xi64>"), mlir)
    }

    @Test
    fun integers_start_at_the_integer_zero() {
        val mlir = export(listOf(4), 0, "Int64")
        assertTrue(mlir.contains("stablehlo.constant dense<0> : tensor<i64>"), mlir)
        assertTrue(mlir.contains("(tensor<4xi64>, tensor<i64>) -> tensor<4xi64>"), mlir)
    }

    @Test
    fun the_module_passes_the_validator() {
        val module = StableHloConverterFactory.createExtended()
            .convert(
                dag {
                    val x = input<FP32>("x", TensorSpec("x", listOf(2, 3), "FP32"))
                    output(cumSum(x, 1, "running"))
                }.toComputeGraph(),
                "cum_sum",
            )
        assertIs<StableHloModule>(module)
        assertTrue(MlirValidator().validate(module.content).isEmpty(), MlirValidator().validate(module.content).toString())
    }
}
