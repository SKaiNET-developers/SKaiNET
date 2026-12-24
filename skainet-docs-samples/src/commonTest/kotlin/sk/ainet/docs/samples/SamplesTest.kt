package sk.ainet.docs.samples

import kotlinx.coroutines.test.runTest
import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.tensor.toBooleanArray
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Executes every documentation sample so the snippets included into the Antora
 * pages are guaranteed to compile and run.
 */
class SamplesTest {

    @Test
    fun tensorBasics_constructs_and_computes() {
        val ctx = CpuExecutionContext.create()

        val one = TensorBasics.oneTensor(ctx)
        assertEquals(listOf(2, 2), one.shape.dimensions.toList())

        assertEquals(5, TensorBasics.initStrategies(ctx).size)

        val ops = TensorBasics.ops(ctx)
        assertEquals(listOf(4), ops.shape.dimensions.toList())

        val broadcast = TensorBasics.broadcast(ctx)
        assertEquals(listOf(2, 3), broadcast.shape.dimensions.toList())
        // first element: 1 + 10 + 100
        assertEquals(111f, broadcast.data.get(0, 0), 1e-4f)
    }

    @Test
    fun scheduleDemo_is_bit_identical_across_schedules_and_reports_regions() {
        val r = ScheduleDemo.run()
        assertTrue(r.defaultScheduleName.startsWith("coroutines("), "JVM default is the hardware coroutine schedule, got ${r.defaultScheduleName}")
        kotlin.test.assertContentEquals(r.sequential, r.scheduled, "a schedule never changes a result")
        assertEquals(1, r.regions.size, "one parallel region for one attention call")
        assertEquals(16, r.regions.single().elements)
        assertEquals(2, r.regions.single().tasks)
    }

    @Test
    fun quickstart_forward_produces_class_scores() {
        val pixels = FloatArray(784) { 0f }
        val scores = Quickstart.classify(pixels)
        assertEquals(listOf(1, 10), scores.shape.dimensions.toList())
    }

    @Test
    fun iris_classifier_learns_and_generalizes() = runTest {
        val r = IrisClassifier.run()
        assertTrue(r.lastLoss < r.firstLoss, "loss should decrease: ${r.firstLoss} -> ${r.lastLoss}")
        assertTrue(r.accuracy >= 0.80f, "held-out accuracy should be high on Iris, got ${r.accuracy}")
    }

    @Test
    fun every_optimizer_of_the_choice_page_lowers_the_loss() {
        for (name in OptimizerChoice.optimizers.keys) {
            val r = OptimizerChoice.run(name)
            assertTrue(r.lastLoss < r.firstLoss, "$name: loss should decrease: ${r.firstLoss} -> ${r.lastLoss}")
        }
    }

    @Test
    fun a_schedule_moves_the_optimizers_learning_rate() {
        val (first, peak, last) = OptimizerChoice.scheduledLearningRates()
        assertTrue(first < peak && last < peak, "warm-up then decay: $first, $peak, $last")
    }

    @Test
    fun a_classifier_with_global_pooling_takes_images_of_any_size() {
        val ctx = CpuExecutionContext.create()
        val model = PoolingSample.classifier(ctx)
        for (size in listOf(32, 20)) {
            val images = ctx.fromFloatArray<sk.ainet.lang.types.FP32, Float>(
                sk.ainet.lang.tensor.Shape(2, 3, size, size), sk.ainet.lang.types.FP32::class, FloatArray(2 * 3 * size * size) { 0.01f * (it % 7) }
            )
            assertEquals(listOf(2, 10), model.forward(images, ctx).shape.dimensions.toList())
        }
        val volumes = ctx.fromFloatArray<sk.ainet.lang.types.FP32, Float>(
            sk.ainet.lang.tensor.Shape(2, 1, 16, 32, 32), sk.ainet.lang.types.FP32::class, FloatArray(2 * 16 * 32 * 32) { 0.01f * (it % 7) }
        )
        assertEquals(listOf(2, 2), PoolingSample.volumeClassifier(ctx).forward(volumes, ctx).shape.dimensions.toList())
        val (perChannel, halved) = PoolingSample.functions(ctx)
        assertEquals(listOf(2, 4), perChannel.dimensions.toList())
        assertEquals(listOf(2, 4, 4), halved.dimensions.toList())
    }

    @Test
    fun a_training_run_reports_every_epoch_and_says_why_it_ended() {
        val history = TrainingRunSample.fit()
        assertTrue(history.size <= 300)
        assertTrue(history.last().loss < history.first().loss, "the loss falls")
        assertTrue(history.all { it.complete && it.validation != null })
        assertTrue(history.dropLast(1).all { it.stoppedBy == null })
        if (history.size < 300) assertTrue(history.last().stoppedBy != null)
    }

    @Test
    fun a_training_run_as_a_flow_gives_the_history_of_the_sequence() = runTest {
        val shown = mutableListOf<Int>()
        val history = TrainingRunSample.fitBesideAUserInterface { shown += it.epoch }
        // The same model, data and early stopping as fit(), which has one more condition that never holds.
        assertEquals(TrainingRunSample.fit(), history)
        assertTrue(shown.size >= history.size)
        assertEquals(history.map { it.epoch }, shown.take(history.size))
    }

    @Test
    fun a_training_run_can_end_inside_an_epoch() {
        val (steps, epochs) = TrainingRunSample.stopInsideAnEpoch()
        assertEquals(10, steps.size)
        assertEquals(listOf(true, true, false), epochs.map { it.complete })
        assertEquals("the step budget is used up", epochs.last().stoppedBy)
        assertEquals(null, epochs.last().validation)
    }

    @Test
    fun training_demo_learns_and_classifies() {
        val r = TrainingDemo.run()
        assertTrue(r.lastLoss < r.firstLoss, "loss should decrease: ${r.firstLoss} -> ${r.lastLoss}")
        assertTrue(r.accuracy >= 0.75f, "accuracy should be high on separable data, got ${r.accuracy}")
    }

    @Test
    fun classification_metrics_match_the_documented_values() {
        val ctx = CpuExecutionContext.create()

        assertEquals(0.5, ClassificationMetrics.macroPrecision(ctx), 1e-12)
        assertEquals(0.5, ClassificationMetrics.macroRecall(ctx), 1e-12)

        val (macroF1, microF1) = ClassificationMetrics.macroAndMicroF1(ctx)
        assertEquals(4.0 / 9.0, macroF1, 1e-12)
        assertEquals(0.5, microF1, 1e-12)

        val baseline = ClassificationMetrics.majorityClassBaseline(ctx)
        assertEquals(0.9, baseline.accuracy, 1e-12)
        assertEquals(0.0, baseline.recall, 1e-12)
        assertEquals(0.0, baseline.f1, 1e-12)

        // Two batches of the same four samples give the same macro F1 as one.
        val batch = ClassificationMetrics.predictions(ctx) to ClassificationMetrics.targets(ctx)
        assertEquals(4.0 / 9.0, ClassificationMetrics.overBatches(listOf(batch, batch), ctx), 1e-12)
    }

    @Test
    fun transposed_convolution_matches_the_documented_values() {
        val ctx = CpuExecutionContext.create()

        val overlap = TransposedConvolution.overlap(ctx)
        assertEquals(listOf(1, 1, 3, 3), overlap.shape.dimensions.toList())
        kotlin.test.assertContentEquals(floatArrayOf(1f, 3f, 2f, 4f, 10f, 6f, 3f, 7f, 4f), overlap.data.copyToFloatArray())

        val upsample = TransposedConvolution.upsample(ctx)
        assertEquals(listOf(1, 1, 4, 4), upsample.shape.dimensions.toList())
        kotlin.test.assertContentEquals(
            floatArrayOf(1f, 1f, 2f, 2f, 1f, 1f, 2f, 2f, 3f, 3f, 4f, 4f, 3f, 3f, 4f, 4f),
            upsample.data.copyToFloatArray(),
        )
    }

    @Test
    fun softmax_and_log_softmax_match_the_documented_values() {
        val ctx = CpuExecutionContext.create()

        val probabilities = SoftmaxSample.probabilities(ctx).data.copyToFloatArray()
        val documented = floatArrayOf(0.665f, 0.245f, 0.090f)
        for (i in documented.indices) {
            assertTrue(kotlin.math.abs(probabilities[i] - documented[i]) < 5e-4f, "softmax[$i] = ${probabilities[i]}")
        }

        val dominating = SoftmaxSample.dominating(ctx).data.copyToFloatArray()
        assertTrue(kotlin.math.abs(dominating[0] + 3.05e-8f) < 1e-10f, "logSoftmax[0] = ${dominating[0]}")
        assertTrue(kotlin.math.abs(dominating[1] + 18f) < 1e-5f && kotlin.math.abs(dominating[2] + 18f) < 1e-5f)
    }

    @Test
    fun normalization_group_norm_block_runs_on_a_batch_of_one() {
        val out = NormalizationLayers.forwardOne(FloatArray(3 * 16 * 16) { (it % 17) / 17f })
        assertEquals(listOf(1, 8, 16, 16), out.shape.dimensions.toList())
    }

    @Test
    fun boolean_masks_match_the_documented_values() {
        val ctx = CpuExecutionContext.create()

        assertContentEquals(booleanArrayOf(true, true, true, false), BooleanMask.padding(ctx).toBooleanArray())
        assertContentEquals(booleanArrayOf(false, false, true, true, true), BooleanMask.fromNumbers(ctx))
        assertContentEquals(floatArrayOf(1f, 1f, 1f, 0f), BooleanMask.asNumbers(ctx))
        assertContentEquals(booleanArrayOf(false, true, false, true), BooleanMask.negatives(ctx))
    }

    @Test
    fun comparisons_and_logic_match_the_documented_values() {
        val ctx = CpuExecutionContext.create()

        val comparisons = BooleanMask.comparisons(ctx)
        assertContentEquals(booleanArrayOf(true, false, false, false), comparisons.getValue("greater"))
        assertContentEquals(booleanArrayOf(true, false, true, false), comparisons.getValue("greaterEqual"))
        assertContentEquals(booleanArrayOf(false, true, false, false), comparisons.getValue("less"))
        assertContentEquals(booleanArrayOf(false, true, true, false), comparisons.getValue("lessEqual"))
        assertContentEquals(booleanArrayOf(false, false, true, false), comparisons.getValue("equal"))
        assertContentEquals(booleanArrayOf(true, true, false, true), comparisons.getValue("notEqual"))

        val (inside, outside) = BooleanMask.insideUnitRange(ctx)
        assertContentEquals(booleanArrayOf(false, true, true, true, false), inside)
        assertContentEquals(booleanArrayOf(true, false, false, false, true), outside)
    }

    @Test
    fun a_mask_with_minus_infinity_is_the_same_eagerly_and_in_stablehlo() {
        val masked = BooleanMask.maskScoresEagerly(CpuExecutionContext.create())
        assertContentEquals(floatArrayOf(0.5f, Float.NEGATIVE_INFINITY, 2f, Float.NEGATIVE_INFINITY), masked)

        val module = BooleanMask.maskScoresAsStableHlo()
        assertTrue("stablehlo.compare GT" in module, module)
        assertTrue("tensor<4xi1>" in module, module)
        assertTrue("stablehlo.select" in module, module)
    }

    @Test
    fun integers_are_exact_wrap_and_divide_as_documented() {
        val ctx = CpuExecutionContext.create()

        val (floats, integers) = IntegerTensors.floatsAndIntegers(ctx)
        assertContentEquals(floatArrayOf(16_777_216f, 16_777_216f, 20_000_000f), floats)
        assertContentEquals(longArrayOf(16_777_216L, 16_777_217L, 20_000_001L), integers)

        assertEquals(Long.MIN_VALUE to Int.MIN_VALUE, IntegerTensors.pastTheEnd(ctx))
        assertContentEquals(longArrayOf(3L, -3L, -3L, 0L), IntegerTensors.quotients(ctx))

        val (longs, ints) = IntegerTensors.conversions(ctx)
        assertContentEquals(longArrayOf(2L, -2L, Long.MAX_VALUE, 0L, Long.MIN_VALUE), longs)
        assertEquals(listOf(7, Int.MIN_VALUE, 1), ints)
    }

    @Test
    fun an_index_computation_is_the_same_eagerly_and_in_stablehlo() {
        val positions = IntegerTensors.flatIndexEagerly(CpuExecutionContext.create())
        assertContentEquals(longArrayOf(7L, 20_000_001L, 5_000_000_000_003L), positions)

        val module = IntegerTensors.flatIndexAsStableHlo()
        assertTrue("stablehlo.multiply" in module, module)
        assertTrue("stablehlo.add" in module, module)
        assertTrue("tensor<3xi64>" in module, module)
        assertTrue("f32" !in module, module)
    }

    @Test
    fun broadcasting_multiplies_six_rows_and_walks_them_by_offsets() {
        val ctx = CpuExecutionContext.create()

        val out = Broadcasting.multiplyRows(ctx)
        assertEquals(listOf(2, 3, 4), out.shape.dimensions.toList())
        assertContentEquals(
            floatArrayOf(
                2f, 4f, 6f, 8f, 6f, 12f, 18f, 24f, 4f, 12f, 20f, 28f,
                5f, 10f, 15f, 20f, 12f, 24f, 36f, 48f, 7f, 21f, 35f, 49f,
            ),
            out.data.copyToFloatArray(),
        )

        assertEquals("Shapes [2, 3] and [4] cannot be broadcasted", Broadcasting.mismatch(ctx))

        val a = intArrayOf(2, 3, 1)
        val b = intArrayOf(1, 3, 4)
        val outDims = Broadcasting.broadcastShape(a, b)
        assertContentEquals(intArrayOf(2, 3, 4), outDims)
        assertContentEquals(intArrayOf(3, 4), Broadcasting.broadcastShape(intArrayOf(3, 1), intArrayOf(4)))
        assertContentEquals(intArrayOf(3, 1, 0), Broadcasting.broadcastStrides(a, outDims))
        assertContentEquals(intArrayOf(0, 4, 1), Broadcasting.broadcastStrides(b, outDims))
        // Between the third row and the fourth, A goes on from 2 to 3 and B returns from 8 to 0.
        assertEquals(
            listOf(0 to 0, 1 to 4, 2 to 8, 3 to 0, 4 to 4, 5 to 8),
            Broadcasting.rowOffsets(a, b),
        )

        val module = Broadcasting.multiplyRowsAsStableHlo()
        assertTrue("stablehlo.broadcast_in_dim" in module, module)
        assertTrue("stablehlo.multiply" in module, module)
    }
}
