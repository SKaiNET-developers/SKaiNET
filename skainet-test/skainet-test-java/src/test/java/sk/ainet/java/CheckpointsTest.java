package sk.ainet.java;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import sk.ainet.context.ExecutionContext;
import sk.ainet.lang.nn.Module;
import sk.ainet.lang.nn.training.RestoreReport;
import sk.ainet.lang.tensor.Tensor;
import sk.ainet.lang.types.DType;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests the Java entry to training checkpoints, {@link Checkpoints}. The run that is saved while it trains
 * and continued is tested in {@code CheckpointsFitTest} of {@code skainet-io-safetensors}.
 */
class CheckpointsTest {

    private final ExecutionContext ctx = SKaiNET.context();

    private final Tensor<?, ?> x = SKaiNET.tensor(ctx, new int[]{4, 2}, DType.fp32(),
            new float[]{1f, 1f, 1f, -1f, -1f, 1f, -1f, -1f});

    /** A new loop with new weights, as a new process has it. */
    private TrainingLoop newLoop() {
        Module<?, ?> model = new SequentialModelBuilder(ctx).input(2).dense(4).relu().dense(1).build();
        return TrainingLoop.builder()
                .model(model)
                .loss(Losses.mse())
                .optimizer(Optimizers.adam(0.05))
                .context(ctx)
                .build();
    }

    @Test
    void aSavedRunIsRestoredInANewLoop(@TempDir Path directory) {
        String file = directory.resolve("run.safetensors").toString();
        TrainingLoop saved = newLoop();
        Checkpoints.save(file, saved, 7);

        TrainingLoop other = newLoop();
        RestoreReport restored = Checkpoints.restore(file, other);

        assertEquals(7, restored.getEpoch());
        assertTrue(restored.getOptimizerRestored());
        assertTrue(restored.getChangedSettings().isEmpty());
        assertArrayEquals(answers(saved.model()), answers(other.model()));
        assertEquals(7, other.checkpoint(7).getEpoch());
        assertFalse(Files.exists(Path.of(file + ".tmp")), "no temporary file is left");
    }

    @Test
    void weightsGoFromOneModelToAnother(@TempDir Path directory) {
        String file = directory.resolve("weights.safetensors").toString();
        TrainingLoop trained = newLoop();
        Checkpoints.saveWeights(file, trained.model());

        Module<?, ?> other = newLoop().model();
        Checkpoints.loadWeights(file, other, ctx);

        assertArrayEquals(answers(trained.model()), answers(other));
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    private float[] answers(Module model) {
        return ((Tensor<?, ?>) model.forward(x, ctx)).getData().copyToFloatArray();
    }

    @Test
    void aFileThatDoesNotFitIsRefused(@TempDir Path directory) {
        String file = directory.resolve("run.safetensors").toString();
        Checkpoints.save(file, newLoop(), 1);

        Module<?, ?> wider = new SequentialModelBuilder(ctx).input(2).dense(8).relu().dense(1).build();
        IllegalArgumentException error =
                assertThrows(IllegalArgumentException.class, () -> Checkpoints.loadWeights(file, wider, ctx));
        assertTrue(error.getMessage().contains("weight"), error.getMessage());
    }
}
