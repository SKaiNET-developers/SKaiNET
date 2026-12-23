package sk.ainet.compile.hlo

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import sk.ainet.lang.dag.dag
import sk.ainet.lang.dag.fmod
import sk.ainet.lang.dag.remainder
import sk.ainet.lang.graph.dsl.toComputeGraph
import sk.ainet.lang.tensor.ops.TensorSpec
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int64

class RemainderConverterTest {

    private fun export(fmod: Boolean, integers: Boolean = false, divisor: List<Int> = listOf(2, 3)): String {
        val program = dag {
            if (integers) {
                val a = input<Int64>("a", TensorSpec("a", listOf(2, 3), "Int64"))
                val b = input<Int64>("b", TensorSpec("b", divisor, "Int64"))
                output(if (fmod) fmod(a, b, "r") else remainder(a, b, "r"))
            } else {
                val a = input<FP32>("a", TensorSpec("a", listOf(2, 3), "FP32"))
                val b = input<FP32>("b", TensorSpec("b", divisor, "FP32"))
                output(if (fmod) fmod(a, b, "r") else remainder(a, b, "r"))
            }
        }
        return StableHloConverterFactory.createExtended().convert(program.toComputeGraph(), "rem").content
    }

    @Test
    fun fmod_is_the_remainder_of_stablehlo_alone() {
        val mlir = export(fmod = true)
        assertEquals(1, Regex("stablehlo\\.remainder").findAll(mlir).count(), mlir)
        assertTrue(mlir.contains(": tensor<2x3xf32>"), mlir)
        assertFalse(mlir.contains("stablehlo.select"), mlir)
    }

    @Test
    fun remainder_adds_the_divisor_where_the_signs_differ() {
        val mlir = export(fmod = false)
        assertEquals(1, Regex("stablehlo\\.remainder").findAll(mlir).count(), mlir)
        assertTrue(mlir.contains("stablehlo.constant dense<0.0> : tensor<2x3xf32>"), mlir)
        assertTrue(mlir.contains("stablehlo.compare NE,"), mlir)
        assertEquals(2, Regex("stablehlo\\.compare LT,").findAll(mlir).count(), mlir)
        assertTrue(mlir.contains("stablehlo.xor") && mlir.contains("stablehlo.and"), mlir)
        assertTrue(mlir.contains(": tensor<2x3xi1>, tensor<2x3xf32>"), mlir)
        assertTrue(MlirValidator().validate(mlir).isEmpty(), MlirValidator().validate(mlir).toString() + "\n" + mlir)
    }

    @Test
    fun integers_compare_with_the_integer_zero() {
        val mlir = export(fmod = false, integers = true)
        assertTrue(mlir.contains("stablehlo.constant dense<0> : tensor<2x3xi64>"), mlir)
        assertTrue(mlir.contains(": tensor<2x3xi1>, tensor<2x3xi64>"), mlir)
    }

    @Test
    fun a_row_as_divisor_is_broadcast_first() {
        val mlir = export(fmod = false, divisor = listOf(3))
        assertTrue(mlir.contains("stablehlo.broadcast_in_dim"), mlir)
        assertTrue(mlir.contains(": tensor<2x3xi1>, tensor<2x3xf32>"), mlir)
    }
}
