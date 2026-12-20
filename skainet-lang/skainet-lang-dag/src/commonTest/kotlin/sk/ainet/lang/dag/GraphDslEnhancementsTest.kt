package sk.ainet.lang.dag

import sk.ainet.lang.tensor.ops.TensorSpec
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull

class GraphDslEnhancementsTest {

    @Test
    fun testTypeSafeDsl() {
        val program = dag {
            val x = input<FP32>("x", TensorSpec("x", listOf(1, 4), "Float32"))
            val w = parameter<FP32, Float>("w") { shape(4, 4) { ones() } }
            // Using generic op for now as matmul/add might be generated or in a different file
            // but the DSL should support typed values
            val out = op(sk.ainet.lang.tensor.ops.MatmulOperation<FP32, Float>(), listOf(x, w))
            output(out.first())
        }

        assertNotNull(program)
        assertEquals(3, program.nodes.size)
        // Check if types are preserved in metadata if possible, 
        // though GraphValue<T> is mainly for compile-time safety in DSL.
    }

    @Test
    fun testModuleSupport() {
        val linearModule = dagModule { inputs ->
            val x = inputs[0]
            val w = parameter<FP32, Float>("w") { shape(4, 4) { ones() } }
            val b = constant<FP32, Float>("b") { shape(4) { zeros() } }
            
            // Re-using op for demonstration
            val mm = op(sk.ainet.lang.tensor.ops.MatmulOperation<FP32, Float>(), listOf(x, w)).first()
            val out = op(sk.ainet.lang.tensor.ops.AddOperation<FP32, Float>(), listOf(mm, b))
            out
        }

        val program = dag {
            val x = input<FP32>("x", TensorSpec("x", listOf(1, 4), "Float32"))
            val y = module(linearModule, listOf(x))
            output(y.first())
        }

        assertNotNull(program)
        // input + (param + const + matmul + add) = 5 nodes
        assertEquals(5, program.nodes.size)
    }

    @Test
    fun boolean_operations_declare_bool_and_the_broadcast_shape() {
        lateinit var mask: GraphValue<*>
        lateinit var inside: GraphValue<*>
        lateinit var chosen: GraphValue<*>
        dag {
            val x = input<FP32>("x", TensorSpec("x", listOf(2, 3), "FP32", requiresGrad = true))
            val limit = input<FP32>("limit", TensorSpec("limit", listOf(3), "FP32"))
            val fill = input<FP32>("fill", TensorSpec("fill", listOf(1), "FP32"))
            mask = greater(x, limit)
            inside = logicalAnd(mask, logicalNot(equal(x, limit)))
            chosen = where(inside, x, fill)
            output(chosen)
        }

        assertEquals("Bool", mask.spec.dtype)
        assertEquals(listOf(2, 3), mask.spec.shape)
        assertEquals("Bool", inside.spec.dtype)
        assertEquals(false, inside.spec.requiresGrad)
        // The type of the branches, not of the Bool condition that is operand 0.
        assertEquals("FP32", chosen.spec.dtype)
        assertEquals(listOf(2, 3), chosen.spec.shape)
        assertEquals(true, chosen.spec.requiresGrad)
    }
}
