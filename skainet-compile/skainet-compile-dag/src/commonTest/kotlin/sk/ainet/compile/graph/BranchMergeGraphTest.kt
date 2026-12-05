package sk.ainet.compile.graph

import sk.ainet.lang.dag.*
import sk.ainet.lang.graph.DefaultComputeGraph
import sk.ainet.lang.graph.dsl.toComputeGraph
import sk.ainet.lang.tensor.ops.TensorSpec
import sk.ainet.lang.tensor.ops.ValidationResult
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The ways to merge two branches of a graph are expressible in the `dag` DSL with operations
 * that exist: add, concatenate, average, and the element-wise maximum and minimum. No merge
 * layer class is needed.
 */
class BranchMergeGraphTest {

    private fun operationsOf(program: GraphProgram): List<String> {
        val graph = program.toComputeGraph() as DefaultComputeGraph
        val validation = graph.validate()
        assertTrue(validation is ValidationResult.Valid, "Graph must validate: $validation")
        assertEquals(1, graph.getOutputNodes().size)
        return graph.nodes.map { it.operation.name }
    }

    private val spec = TensorSpec("x", listOf(1, 4, 8, 8), "FP32")

    @Test
    fun add_merges_two_branches() {
        val ops = operationsOf(dag {
            val x = input<FP32>("x", spec)
            output(add(relu(x), sigmoid(x)))
        })
        assertTrue("add" in ops, "$ops")
    }

    @Test
    fun concat_merges_two_branches_along_the_channels() {
        val ops = operationsOf(dag {
            val x = input<FP32>("x", spec)
            output(concat(listOf(relu(x), sigmoid(x)), dim = 1))
        })
        assertTrue("concat" in ops, "$ops")
    }

    @Test
    fun the_average_is_an_add_and_a_division() {
        val ops = operationsOf(dag {
            val x = input<FP32>("x", spec)
            output(divScalar(add(relu(x), sigmoid(x)), 2f))
        })
        assertTrue("add" in ops && "divScalar" in ops, "$ops")
    }

    @Test
    fun maximum_and_minimum_are_composed_from_add_subtract_and_abs() {
        // max(a, b) = (a + b + |a - b|) / 2 and min(a, b) = (a + b - |a - b|) / 2
        val maximum = operationsOf(dag {
            val x = input<FP32>("x", spec)
            val a = relu(x)
            val b = sigmoid(x)
            output(divScalar(add(add(a, b), abs(subtract(a, b))), 2f))
        })
        val minimum = operationsOf(dag {
            val x = input<FP32>("x", spec)
            val a = relu(x)
            val b = sigmoid(x)
            output(divScalar(subtract(add(a, b), abs(subtract(a, b))), 2f))
        })
        for (ops in listOf(maximum, minimum)) {
            assertTrue("abs" in ops && "subtract" in ops && "divScalar" in ops, "$ops")
        }
    }
}
