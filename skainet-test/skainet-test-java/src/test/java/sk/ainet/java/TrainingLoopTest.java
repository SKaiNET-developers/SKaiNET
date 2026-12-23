package sk.ainet.java;

import kotlin.Pair;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import sk.ainet.context.ExecutionContext;
import sk.ainet.lang.graph.RecordingExecutionContext;
import sk.ainet.lang.nn.Module;
import sk.ainet.lang.nn.training.EpochReport;
import sk.ainet.lang.tensor.Tensor;
import sk.ainet.lang.types.DType;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Trains a model from Java as the page "Train a model from Java" shows it: a context from
 * {@link RecordingExecutionContext#forTraining}, a model from {@link SequentialModelBuilder} and a
 * {@link TrainingLoop}.
 */
class TrainingLoopTest {

    private final ExecutionContext cpu = SKaiNET.context();
    private final ExecutionContext ctx = RecordingExecutionContext.forTraining(cpu);

    private final Tensor<?, ?> x = SKaiNET.tensor(cpu, new int[]{4, 2}, DType.fp32(),
            new float[]{1f, 1f, 1f, -1f, -1f, 1f, -1f, -1f});
    private final Tensor<?, ?> y = SKaiNET.tensor(cpu, new int[]{4, 1}, DType.fp32(),
            new float[]{1f, 0.5f, -0.5f, -1f});

    private final Supplier<Iterator<Pair<Tensor<?, ?>, Tensor<?, ?>>>> data =
            () -> List.of(new Pair<Tensor<?, ?>, Tensor<?, ?>>(x, y)).iterator();

    private TrainingLoop newLoop() {
        Module<?, ?> model = new SequentialModelBuilder(ctx).input(2).dense(4).relu().dense(1).build();
        return TrainingLoop.builder()
                .model(model)
                .loss(Losses.mse())
                .optimizer(Optimizers.adam(0.05))
                .context(ctx)
                .build();
    }

    private static List<Double> losses(List<EpochReport> history) {
        return history.stream().map(EpochReport::getLoss).toList();
    }

    @Test
    void aPlainContextCanNotTrain() {
        Module<?, ?> model = new SequentialModelBuilder(cpu).input(2).dense(1).build();
        TrainingLoop loop = TrainingLoop.builder()
                .model(model).loss(Losses.mse()).optimizer(Optimizers.sgd(0.1)).context(cpu).build();

        IllegalArgumentException error = assertThrows(IllegalArgumentException.class, () -> loop.step(x, y));
        assertTrue(error.getMessage().contains("TrainingExecutionContext"), error.getMessage());
    }

    @Test
    void stepLowersTheLoss() {
        TrainingLoop loop = newLoop();
        float first = loop.step(x, y);
        float last = first;
        for (int i = 0; i < 30; i++) last = loop.step(x, y);
        assertTrue(last < first, "from " + first + " to " + last);
    }

    @Test
    void theFtrlOptimizerLowersTheLoss() {
        Module<?, ?> model = new SequentialModelBuilder(ctx).input(2).dense(4).relu().dense(1).build();
        TrainingLoop loop = TrainingLoop.builder()
                .model(model).loss(Losses.mse()).optimizer(Optimizers.ftrl(0.1)).context(ctx).build();
        float first = loop.step(x, y);
        float last = first;
        for (int i = 0; i < 30; i++) last = loop.step(x, y);
        assertTrue(last < first, "from " + first + " to " + last);
        // Every setting has a default, and all six can be given.
        assertNotNull(Optimizers.ftrl());
        assertNotNull(Optimizers.ftrl(0.05, -0.5, 0.1, 0.001, 0.01, 0.0));
    }

    @Test
    void trainRunsTheEpochs() {
        TrainingResult result = newLoop().train(data, 5);
        assertEquals(5, result.getEpochs());
        assertTrue(Float.isFinite(result.getFinalLoss()));
    }

    @Test
    void fitReturnsAFallingLossAndStopsEarly() {
        List<EpochReport> history = newLoop().fit(data, 30);
        assertEquals(30, history.size());
        assertTrue(history.get(29).getLoss() < history.get(0).getLoss());

        List<EpochReport> stopped = newLoop().fit(data, data, 2000, 3);
        assertTrue(stopped.size() < 2000, "ended after " + stopped.size() + " epochs");
        assertNotNull(stopped.get(stopped.size() - 1).getStoppedBy());
    }

    @Test
    void fitAsyncGivesTheHistoryOfFit() throws Exception {
        TrainingLoop blocking = newLoop();
        TrainingLoop background = newLoop();
        // Both loops start from the same weights.
        background.restore(blocking.checkpoint(0));

        List<Integer> seen = new CopyOnWriteArrayList<>();
        List<EpochReport> history = background.fitAsync(data, 10, report -> seen.add(report.getEpoch()))
                .get(60, TimeUnit.SECONDS);

        assertEquals(losses(blocking.fit(data, 10)), losses(history));
        assertEquals(List.of(1, 2, 3, 4, 5, 6, 7, 8, 9, 10), seen);

        List<EpochReport> stopped = newLoop().fitAsync(data, data, 2000, 3, 1, null).get(60, TimeUnit.SECONDS);
        assertTrue(stopped.size() < 2000, "ended after " + stopped.size() + " epochs");
        assertNotNull(stopped.get(stopped.size() - 1).getStoppedBy());
    }

    @Test
    void cancellingFitAsyncEndsTheRunAndTheLoopCanTrainOn() throws Exception {
        TrainingLoop loop = newLoop();
        CountDownLatch started = new CountDownLatch(1);
        AtomicInteger epochs = new AtomicInteger();
        CompletableFuture<List<EpochReport>> training = loop.fitAsync(data, Integer.MAX_VALUE, report -> {
            epochs.incrementAndGet();
            started.countDown();
        });

        assertTrue(started.await(60, TimeUnit.SECONDS));
        training.cancel(true);
        assertThrows(CancellationException.class, training::get);

        // The run has ended: no further epoch is reported.
        Thread.sleep(200);
        int afterCancel = epochs.get();
        Thread.sleep(200);
        assertEquals(afterCancel, epochs.get());
        assertEquals(3, loop.fit(data, 3).size());
    }

    @Test
    void anExceptionInOnEpochCompletesTheFutureWithIt() {
        CompletableFuture<List<EpochReport>> training = newLoop().fitAsync(data, 5, report -> {
            throw new IllegalStateException("stop here");
        });
        ExecutionException error = assertThrows(ExecutionException.class, () -> training.get(60, TimeUnit.SECONDS));
        assertEquals("stop here", error.getCause().getMessage());
    }

    @Test
    void aRunSavedAfterEveryEpochContinuesInANewLoop(@TempDir Path directory) {
        String start = directory.resolve("start.safetensors").toString();
        String file = directory.resolve("run.safetensors").toString();

        // Both runs start from the same weights, which a file carries from one loop to the other.
        TrainingLoop uninterrupted = newLoop();
        Checkpoints.save(start, uninterrupted, 0);
        List<EpochReport> expected = uninterrupted.fit(data, null, 10, 0);

        TrainingLoop first = newLoop();
        Checkpoints.restore(start, first);
        List<EpochReport> firstHalf = first.fit(data, null, 5, 0, 1,
                report -> Checkpoints.save(file, first, report.getEpoch()));

        TrainingLoop second = newLoop();
        int done = Checkpoints.restore(file, second).getEpoch();
        assertEquals(5, done);
        List<EpochReport> secondHalf = second.fit(data, null, 10 - done, 0, done + 1, null);

        assertEquals(List.of(6, 7, 8, 9, 10), secondHalf.stream().map(EpochReport::getEpoch).toList());
        List<Double> resumed = new ArrayList<>(losses(firstHalf));
        resumed.addAll(losses(secondHalf));
        assertEquals(losses(expected), resumed);
    }

    @Test
    @SuppressWarnings({"unchecked", "rawtypes"})
    void theTrainedModelRunsInThePlainContext() {
        TrainingLoop loop = newLoop();
        loop.fit(data, 20);
        Tensor<?, ?> answer = (Tensor<?, ?>) ((Module) loop.model()).forward(x, cpu);
        assertArrayEquals(new int[]{4, 1}, answer.getShape().getDimensions());
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    private float[] answerOfANewModel(ExecutionContext seeded) {
        Module<?, ?> model = new SequentialModelBuilder(seeded).input(2).dense(4).relu().dense(1).build();
        return ((Tensor<?, ?>) ((Module) model).forward(x, cpu)).getData().copyToFloatArray();
    }

    @Test
    void aSeededContextBuildsTheSameModelAgain() {
        float[] first = answerOfANewModel(SKaiNET.context(7L));
        assertArrayEquals(first, answerOfANewModel(SKaiNET.context(7L)));
        assertFalse(java.util.Arrays.equals(first, answerOfANewModel(SKaiNET.context(8L))));
        // The training context keeps the seed of its cpu.
        assertArrayEquals(first, answerOfANewModel(RecordingExecutionContext.forTraining(SKaiNET.context(7L))));
        // A seed given to the training context itself.
        assertArrayEquals(first, answerOfANewModel(RecordingExecutionContext.forTraining(cpu, 7L)));
    }
}
