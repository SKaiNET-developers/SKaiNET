package sk.ainet.lang.graph

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import sk.ainet.tape.Execution
import sk.ainet.tape.ExecutionTape

/**
 * `record` blocks nest (#1730): an inner block has a tape of its own and leaves the tape of the
 * block around it recording. Before, a successful inner block stopped both.
 */
class NestedRecordTest {
    private val cpu = DirectCpuExecutionContext()
    private val ctx = DefaultGraphExecutionContext.tape(cpu.ops)
    private val x: Tensor<FP32, Float> =
        cpu.fromFloatArray(Shape(2, 3), FP32::class, floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f))

    private fun names(tape: ExecutionTape?): List<String> = assertNotNull(tape).operations.map { it.operation.name }

    @Test
    fun the_outer_block_goes_on_recording_after_an_inner_one() {
        var inner: ExecutionTape? = null
        var recordingAfterInner = false
        var depthInside = 0
        val (outer, _) = ctx.record {
            ops.relu(x)
            inner = record {
                depthInside = tapeStack.tapes.size
                ops.sigmoid(x)
            }.first
            recordingAfterInner = isRecording
            ops.tanh(x)
        }
        assertEquals(listOf("sigmoid"), names(inner))
        assertEquals(2, depthInside)
        assertTrue(recordingAfterInner, "the outer tape records after the inner block")
        assertEquals(listOf("relu", "tanh"), names(outer))
        assertFalse(ctx.isRecording)
        assertEquals(0, ctx.tapeStack.tapes.size)
    }

    @Test
    fun the_outer_block_goes_on_recording_after_an_inner_one_threw() {
        val (outer, _) = ctx.record {
            ops.relu(x)
            assertFailsWith<IllegalStateException> {
                record {
                    ops.sigmoid(x)
                    error("inner block fails")
                }
            }
            assertEquals(1, tapeStack.tapes.size, "the inner tape is gone, the outer one is not")
            assertTrue(isRecording)
            ops.tanh(x)
        }
        assertEquals(listOf("relu", "tanh"), names(outer))
        assertEquals(0, ctx.tapeStack.tapes.size)
    }

    @Test
    fun a_block_that_throws_leaves_no_tape_behind() {
        assertFailsWith<IllegalStateException> {
            ctx.record {
                record { ops.relu(x) }
                record<Unit> { error("fails two levels deep") }
            }
        }
        assertEquals(0, ctx.tapeStack.tapes.size)
        assertFalse(ctx.isRecording)
        // And the context records again.
        assertEquals(listOf("relu"), names(ctx.record { ops.relu(x) }.first))
    }

    @Test
    fun a_block_that_stops_its_own_recording_does_not_stop_the_one_around_it() {
        val (outer, _) = ctx.record {
            ops.relu(x)
            val (inner, _) = record {
                ops.sigmoid(x)
                stopRecording()
            }
            assertNull(inner, "the block took its tape itself")
            assertTrue(isRecording)
            ops.tanh(x)
        }
        assertEquals(listOf("relu", "tanh"), names(outer))
    }

    @Test
    fun both_recording_routes_keep_a_permutation_and_its_axes() {
        val cube: Tensor<FP32, Float> = cpu.fromFloatArray(Shape(2, 3, 4), FP32::class, FloatArray(24) { it.toFloat() })
        val axes = intArrayOf(2, 0, 1)
        val global = Execution.withTape { Execution.recordingOps(cpu.ops).permute(cube, axes) }
        val (local, _) = ctx.record { ops.permute(cube, axes) }
        for (tape in listOf(global, assertNotNull(local))) {
            val permute = tape.operations.single()
            assertEquals("permute", permute.operation.name)
            assertEquals(listOf(2, 0, 1), permute.operation.parameters["axes"])
            assertEquals(listOf(2, 3, 4), permute.inputs.single().shape)
            assertEquals(listOf(4, 2, 3), permute.outputs.single().shape)
        }
    }
}
