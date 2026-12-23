package sk.ainet.java;

import org.junit.jupiter.api.Test;
import sk.ainet.context.CpuExecutionContext;
import sk.ainet.context.ExecutionContext;
import sk.ainet.context.Phase;
import sk.ainet.context.TrainingExecutionContext;
import sk.ainet.lang.graph.RecordingExecutionContext;
import sk.ainet.lang.nn.Module;
import sk.ainet.lang.tensor.Tensor;
import sk.ainet.lang.types.DType;

import static org.junit.jupiter.api.Assertions.*;

/**
 * The execution contexts are created from Java with statics on the classes, under the same names as
 * the Kotlin verbs: {@code CpuExecutionContext.create()} for the context that calculates, and
 * {@code RecordingExecutionContext.forTraining / forExport / recording / symbolic} for the contexts
 * that record on top of it (#1808).
 */
class ExecutionContextStaticsTest {

    private final ExecutionContext cpu = CpuExecutionContext.create();

    @Test
    void theCpuContextIsCreatedOnTheClassOrByTheShortForm() {
        CpuExecutionContext created = CpuExecutionContext.create();
        assertEquals(Phase.EVAL, created.getPhase());
        assertNull(created.getSeed());
        assertFalse((ExecutionContext) created instanceof TrainingExecutionContext);

        CpuExecutionContext seeded = CpuExecutionContext.create(42L);
        assertEquals(Phase.EVAL, seeded.getPhase());
        assertEquals(42L, seeded.getSeed());

        // The short forms give the same kind of context.
        assertInstanceOf(CpuExecutionContext.class, SKaiNET.context());
        assertEquals(42L, SKaiNET.context(42L).getSeed());
    }

    @Test
    void forTrainingIsInTheTrainingPhaseAndRecordsGradients() {
        RecordingExecutionContext ctx = RecordingExecutionContext.forTraining(cpu);
        assertEquals(Phase.TRAIN, ctx.getPhase());
        assertInstanceOf(TrainingExecutionContext.class, ctx);
        assertNull(ctx.getSeed());
        // The base context is not changed.
        assertEquals(Phase.EVAL, cpu.getPhase());
    }

    @Test
    void forTrainingCarriesTheSeed() {
        RecordingExecutionContext ctx = RecordingExecutionContext.forTraining(cpu, 42L);
        assertEquals(Phase.TRAIN, ctx.getPhase());
        assertInstanceOf(TrainingExecutionContext.class, ctx);
        assertEquals(42L, ctx.getSeed());

        // Without a seed of its own, the training context keeps the seed of its base.
        assertEquals(7L, RecordingExecutionContext.forTraining(SKaiNET.context(7L)).getSeed());
    }

    @Test
    void forExportIsInTheEvaluationPhaseAndHasAGraph() {
        RecordingExecutionContext ctx = RecordingExecutionContext.forExport(cpu);
        assertEquals(Phase.EVAL, ctx.getPhase());
        assertNotNull(ctx.getComputeGraph());
    }

    @Test
    void recordingKeepsThePhaseOfItsBase() {
        RecordingExecutionContext ctx = RecordingExecutionContext.recording(cpu);
        assertEquals(Phase.EVAL, ctx.getPhase());
        assertNull(ctx.getComputeGraph());

        RecordingExecutionContext onTraining =
                RecordingExecutionContext.recording(RecordingExecutionContext.forTraining(cpu));
        assertEquals(Phase.TRAIN, onTraining.getPhase());
    }

    @Test
    void symbolicNeedsNoBaseContext() {
        RecordingExecutionContext ctx = RecordingExecutionContext.symbolic();
        assertEquals(Phase.EVAL, ctx.getPhase());
        assertNull(ctx.getComputeGraph());
    }

    @Test
    void aModelTrainsOnAContextFromForTraining() {
        ExecutionContext seededCpu = SKaiNET.context(42L);
        ExecutionContext ctx = RecordingExecutionContext.forTraining(seededCpu, 42L);

        Tensor<?, ?> x = SKaiNET.tensor(seededCpu, new int[]{4, 2}, DType.fp32(),
                new float[]{1f, 1f, 1f, -1f, -1f, 1f, -1f, -1f});
        Tensor<?, ?> y = SKaiNET.tensor(seededCpu, new int[]{4, 1}, DType.fp32(),
                new float[]{1f, 0.5f, -0.5f, -1f});

        Module<?, ?> model = new SequentialModelBuilder(ctx).input(2).dense(4).relu().dense(1).build();
        TrainingLoop loop = TrainingLoop.builder()
                .model(model)
                .loss(Losses.mse())
                .optimizer(Optimizers.adam(0.05))
                .context(ctx)
                .build();

        float first = loop.step(x, y);
        float last = first;
        for (int i = 0; i < 30; i++) last = loop.step(x, y);
        assertTrue(Float.isFinite(last));
        assertTrue(last < first, "from " + first + " to " + last);
    }
}
