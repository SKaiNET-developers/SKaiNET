package sk.ainet.java;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import sk.ainet.context.ExecutionContext;
import sk.ainet.lang.tensor.Tensor;
import sk.ainet.lang.tensor.ops.RoiAlignMode;
import sk.ainet.lang.tensor.ops.ScatterReduction;
import sk.ainet.lang.tensor.ops.TopK;
import sk.ainet.lang.types.DType;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests the Java-friendly tensor operations exposed by {@link TensorJavaOps}.
 */
class TensorJavaOpsTest {

    private static ExecutionContext ctx;

    @BeforeAll
    static void setUp() {
        ctx = SKaiNET.context();
    }

    // ---- Arithmetic ----

    @Test
    void add() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{2, 2}, DType.fp32(),
                new float[]{1f, 2f, 3f, 4f});
        Tensor<?, ?> b = SKaiNET.tensor(ctx, new int[]{2, 2}, DType.fp32(),
                new float[]{10f, 20f, 30f, 40f});

        Tensor<?, ?> c = TensorJavaOps.add(ctx, a, b);
        assertNotNull(c);
        assertArrayEquals(new int[]{2, 2}, c.getShape().getDimensions());

        float[] result = c.getData().copyToFloatArray();
        assertArrayEquals(new float[]{11f, 22f, 33f, 44f}, result, 1e-6f);
    }

    @Test
    void subtract() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{3}, DType.fp32(),
                new float[]{10f, 20f, 30f});
        Tensor<?, ?> b = SKaiNET.tensor(ctx, new int[]{3}, DType.fp32(),
                new float[]{1f, 2f, 3f});

        Tensor<?, ?> c = TensorJavaOps.subtract(ctx, a, b);
        float[] result = c.getData().copyToFloatArray();
        assertArrayEquals(new float[]{9f, 18f, 27f}, result, 1e-6f);
    }

    @Test
    void multiply() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{2, 2}, DType.fp32(),
                new float[]{1f, 2f, 3f, 4f});
        Tensor<?, ?> b = SKaiNET.tensor(ctx, new int[]{2, 2}, DType.fp32(),
                new float[]{5f, 6f, 7f, 8f});

        Tensor<?, ?> c = TensorJavaOps.multiply(ctx, a, b);
        float[] result = c.getData().copyToFloatArray();
        assertArrayEquals(new float[]{5f, 12f, 21f, 32f}, result, 1e-6f);
    }

    @Test
    void divide() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{4}, DType.fp32(),
                new float[]{10f, 20f, 30f, 40f});
        Tensor<?, ?> b = SKaiNET.tensor(ctx, new int[]{4}, DType.fp32(),
                new float[]{2f, 4f, 5f, 8f});

        Tensor<?, ?> c = TensorJavaOps.divide(ctx, a, b);
        float[] result = c.getData().copyToFloatArray();
        assertArrayEquals(new float[]{5f, 5f, 6f, 5f}, result, 1e-6f);
    }

    // ---- Linear Algebra ----

    @Test
    void matmul() {
        // [2x3] x [3x2] -> [2x2]
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{2, 3}, DType.fp32(),
                new float[]{1f, 2f, 3f, 4f, 5f, 6f});
        Tensor<?, ?> b = SKaiNET.tensor(ctx, new int[]{3, 2}, DType.fp32(),
                new float[]{7f, 8f, 9f, 10f, 11f, 12f});

        Tensor<?, ?> c = TensorJavaOps.matmul(ctx, a, b);
        assertArrayEquals(new int[]{2, 2}, c.getShape().getDimensions());

        float[] result = c.getData().copyToFloatArray();
        // Row 0: 1*7+2*9+3*11=58, 1*8+2*10+3*12=64
        // Row 1: 4*7+5*9+6*11=139, 4*8+5*10+6*12=154
        assertArrayEquals(new float[]{58f, 64f, 139f, 154f}, result, 1e-4f);
    }

    // ---- Activation Functions ----

    @Test
    void relu() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{4}, DType.fp32(),
                new float[]{-2f, -1f, 0f, 3f});

        Tensor<?, ?> r = TensorJavaOps.relu(ctx, a);
        float[] result = r.getData().copyToFloatArray();
        assertArrayEquals(new float[]{0f, 0f, 0f, 3f}, result, 1e-6f);
    }

    @Test
    void sigmoid() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{3}, DType.fp32(),
                new float[]{0f, 100f, -100f});

        Tensor<?, ?> s = TensorJavaOps.sigmoid(ctx, a);
        float[] result = s.getData().copyToFloatArray();
        assertEquals(0.5f, result[0], 1e-5f, "sigmoid(0) should be 0.5");
        assertTrue(result[1] > 0.99f, "sigmoid(100) should be close to 1.0");
        assertTrue(result[2] < 0.01f, "sigmoid(-100) should be close to 0.0");
    }

    @Test
    void softmax() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{1, 4}, DType.fp32(),
                new float[]{1f, 2f, 3f, 4f});

        Tensor<?, ?> s = TensorJavaOps.softmax(ctx, a, -1);
        float[] result = s.getData().copyToFloatArray();

        // All values should be positive
        for (float v : result) {
            assertTrue(v > 0f, "softmax values should be positive");
        }

        // Values should sum to approximately 1.0
        float sum = 0f;
        for (float v : result) {
            sum += v;
        }
        assertEquals(1.0f, sum, 1e-5f, "softmax values should sum to 1.0");

        // Values should be in ascending order (since input is ascending)
        for (int i = 1; i < result.length; i++) {
            assertTrue(result[i] > result[i - 1],
                    "softmax should preserve ordering of ascending inputs");
        }
    }

    // ---- Shape Operations ----

    @Test
    void reshape() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{2, 3}, DType.fp32(),
                new float[]{1f, 2f, 3f, 4f, 5f, 6f});

        Tensor<?, ?> r = TensorJavaOps.reshape(ctx, a, new int[]{3, 2});
        assertArrayEquals(new int[]{3, 2}, r.getShape().getDimensions());
        assertEquals(6, r.getVolume());
    }

    @Test
    void flatten() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{2, 3}, DType.fp32(),
                new float[]{1f, 2f, 3f, 4f, 5f, 6f});

        Tensor<?, ?> f = TensorJavaOps.flatten(ctx, a, 0, -1);
        assertEquals(1, f.getRank(), "Fully flattened tensor should have rank 1");
        assertEquals(6, f.getVolume());
    }

    @Test
    void squeeze() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{1, 3, 1}, DType.fp32(),
                new float[]{1f, 2f, 3f});

        Tensor<?, ?> s = TensorJavaOps.squeeze(ctx, a, null);
        assertArrayEquals(new int[]{3}, s.getShape().getDimensions());
    }

    @Test
    void unsqueeze() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{3}, DType.fp32(),
                new float[]{1f, 2f, 3f});

        Tensor<?, ?> u = TensorJavaOps.unsqueeze(ctx, a, 0);
        assertArrayEquals(new int[]{1, 3}, u.getShape().getDimensions());
    }

    // ---- Reductions ----

    @Test
    void sum() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{2, 3}, DType.fp32(),
                new float[]{1f, 2f, 3f, 4f, 5f, 6f});

        Tensor<?, ?> s = TensorJavaOps.sum(ctx, a, null);
        float[] result = s.getData().copyToFloatArray();
        assertEquals(21f, result[0], 1e-5f, "Sum of 1..6 should be 21");
    }

    @Test
    void mean() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{4}, DType.fp32(),
                new float[]{2f, 4f, 6f, 8f});

        Tensor<?, ?> m = TensorJavaOps.mean(ctx, a, null);
        float[] result = m.getData().copyToFloatArray();
        assertEquals(5f, result[0], 1e-5f, "Mean of {2,4,6,8} should be 5");
    }

    // ---- Comparisons and logic on Bool tensors ----

    @Test
    void comparisonsReturnBoolTensors() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{3}, DType.fp32(), new float[]{1f, 2f, 3f});
        Tensor<?, ?> b = SKaiNET.tensor(ctx, new int[]{3}, DType.fp32(), new float[]{2f, 2f, 2f});

        assertEquals("Bool", TensorJavaOps.greater(ctx, a, b).getDtype().getSimpleName());
        assertArrayEquals(new float[]{0f, 0f, 1f}, TensorJavaOps.greater(ctx, a, b).getData().copyToFloatArray(), 0f);
        assertArrayEquals(new float[]{0f, 1f, 1f}, TensorJavaOps.greaterEqual(ctx, a, b).getData().copyToFloatArray(), 0f);
        assertArrayEquals(new float[]{1f, 0f, 0f}, TensorJavaOps.less(ctx, a, b).getData().copyToFloatArray(), 0f);
        assertArrayEquals(new float[]{1f, 1f, 0f}, TensorJavaOps.lessEqual(ctx, a, b).getData().copyToFloatArray(), 0f);
        assertArrayEquals(new float[]{0f, 1f, 0f}, TensorJavaOps.equal(ctx, a, b).getData().copyToFloatArray(), 0f);
        assertArrayEquals(new float[]{1f, 0f, 1f}, TensorJavaOps.notEqual(ctx, a, b).getData().copyToFloatArray(), 0f);
    }

    @Test
    void logicOnBoolTensors() {
        Tensor<?, ?> a = SKaiNET.tensorFromInts(ctx, new int[]{4}, DType.bool(), new int[]{1, 1, 0, 0});
        Tensor<?, ?> b = SKaiNET.tensorFromInts(ctx, new int[]{4}, DType.bool(), new int[]{1, 0, 1, 0});

        assertArrayEquals(new float[]{0f, 0f, 1f, 1f}, TensorJavaOps.logicalNot(ctx, a).getData().copyToFloatArray(), 0f);
        assertArrayEquals(new float[]{1f, 0f, 0f, 0f}, TensorJavaOps.logicalAnd(ctx, a, b).getData().copyToFloatArray(), 0f);
        assertArrayEquals(new float[]{1f, 1f, 1f, 0f}, TensorJavaOps.logicalOr(ctx, a, b).getData().copyToFloatArray(), 0f);
        assertArrayEquals(new float[]{0f, 1f, 1f, 0f}, TensorJavaOps.logicalXor(ctx, a, b).getData().copyToFloatArray(), 0f);
    }

    @Test
    void whereChoosesByABoolTensor() {
        Tensor<?, ?> x = SKaiNET.tensor(ctx, new int[]{4}, DType.fp32(), new float[]{0.5f, -1f, 2f, 0f});
        Tensor<?, ?> zero = SKaiNET.tensor(ctx, new int[]{1}, DType.fp32(), new float[]{0f});
        Tensor<?, ?> minusInfinity = SKaiNET.tensor(ctx, new int[]{1}, DType.fp32(), new float[]{Float.NEGATIVE_INFINITY});

        Tensor<?, ?> masked = TensorJavaOps.where(ctx, TensorJavaOps.greater(ctx, x, zero), x, minusInfinity);

        assertArrayEquals(
                new float[]{0.5f, Float.NEGATIVE_INFINITY, 2f, Float.NEGATIVE_INFINITY},
                masked.getData().copyToFloatArray(), 0f);
        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> TensorJavaOps.where(ctx, x, x, x));
        assertEquals("where needs a Bool tensor, got FP32", error.getMessage());
    }

    @Test
    void floorAndCeil() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{4}, DType.fp32(),
                new float[]{-1.5f, -0.25f, 0.25f, 2f});

        assertArrayEquals(new float[]{-2f, -1f, 0f, 2f},
                TensorJavaOps.floor(ctx, a).getData().copyToFloatArray(), 0f);
        assertArrayEquals(new float[]{-1f, -0f, 1f, 2f},
                TensorJavaOps.ceil(ctx, a).getData().copyToFloatArray(), 0f);
    }

    @Test
    void roundTakesAHalfToTheEvenNeighbour() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{6}, DType.fp32(),
                new float[]{0.5f, 1.5f, 2.5f, -1.5f, 0.49f, 2.51f});

        assertArrayEquals(new float[]{0f, 2f, 2f, -2f, 0f, 3f},
                TensorJavaOps.round(ctx, a).getData().copyToFloatArray(), 0f);
    }

    @Test
    void topKGivesValuesAndPositions() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{2, 4}, DType.fp32(),
                new float[]{1f, 9f, 3f, 7f, -2f, -8f, 0f, -1f});

        TopK<?, ?> top = TensorJavaOps.topK(ctx, a, 2);
        assertArrayEquals(new float[]{9f, 7f, 0f, -1f}, top.getValues().getData().copyToFloatArray(), 0f);
        assertArrayEquals(new long[]{1, 3, 2, 3}, SKaiNET.toLongArray(top.getIndices()));

        TopK<?, ?> smallest = TensorJavaOps.topK(ctx, a, 1, 0, false);
        assertArrayEquals(new float[]{-2f, -8f, 0f, -1f}, smallest.getValues().getData().copyToFloatArray(), 0f);
        assertArrayEquals(new long[]{1, 1, 1, 1}, SKaiNET.toLongArray(smallest.getIndices()));
    }

    @Test
    void gatherElementsAndGatherNd() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{2, 3}, DType.fp32(),
                new float[]{1f, 2f, 3f, 4f, 5f, 6f});

        Tensor<?, ?> columns = SKaiNET.tensorFromLongs(ctx, new int[]{2, 2}, new long[]{2, 0, 1, 1});
        assertArrayEquals(new float[]{3f, 1f, 5f, 5f},
                TensorJavaOps.gatherElements(ctx, a, columns, 1).getData().copyToFloatArray(), 0f);

        // Index rows of two positions name elements; rows of one position name rows.
        Tensor<?, ?> elements = SKaiNET.tensorFromLongs(ctx, new int[]{2, 2}, new long[]{0, 2, 1, 0});
        assertArrayEquals(new float[]{3f, 4f},
                TensorJavaOps.gatherNd(ctx, a, elements).getData().copyToFloatArray(), 0f);
        Tensor<?, ?> rows = SKaiNET.tensorFromLongs(ctx, new int[]{1, 1}, new long[]{1});
        assertArrayEquals(new float[]{4f, 5f, 6f},
                TensorJavaOps.gatherNd(ctx, a, rows, 0).getData().copyToFloatArray(), 0f);
    }

    @Test
    void scatterNdWritesAndAdds() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{2, 3}, DType.fp32(),
                new float[]{1f, 2f, 3f, 4f, 5f, 6f});
        Tensor<?, ?> rows = SKaiNET.tensorFromLongs(ctx, new int[]{2, 2}, new long[]{0, 2, 0, 2});
        Tensor<?, ?> updates = SKaiNET.tensor(ctx, new int[]{2}, DType.fp32(), new float[]{10f, 20f});

        // Without a reduction the last update of an element stays.
        assertArrayEquals(new float[]{1f, 2f, 20f, 4f, 5f, 6f},
                TensorJavaOps.scatterNd(ctx, a, rows, updates).getData().copyToFloatArray(), 0f);
        assertArrayEquals(new float[]{1f, 2f, 33f, 4f, 5f, 6f},
                TensorJavaOps.scatterNd(ctx, a, rows, updates, ScatterReduction.ADD).getData().copyToFloatArray(), 0f);
    }

    @Test
    void nonMaxSuppressionKeepsTheBestOfOverlappingBoxes() {
        // Two boxes that overlap and one that is alone.
        Tensor<?, ?> boxes = SKaiNET.tensor(ctx, new int[]{1, 3, 4}, DType.fp32(),
                new float[]{0f, 0f, 2f, 2f, 0f, 0.5f, 2f, 2.5f, 5f, 5f, 6f, 6f});
        Tensor<?, ?> scores = SKaiNET.tensor(ctx, new int[]{1, 1, 3}, DType.fp32(),
                new float[]{0.5f, 0.9f, 0.7f});

        Tensor<?, ?> kept = TensorJavaOps.nonMaxSuppression(ctx, boxes, scores, 3, 0.5f);
        assertArrayEquals(new int[]{2, 3}, kept.getShape().getDimensions());
        assertArrayEquals(new long[]{0, 0, 1, 0, 0, 2}, SKaiNET.toLongArray(kept));
        // With the default overlap threshold of 0 the result is the same here; one box at most:
        assertArrayEquals(new long[]{0, 0, 1}, SKaiNET.toLongArray(TensorJavaOps.nonMaxSuppression(ctx, boxes, scores, 1)));
    }

    @Test
    void roiAlignReadsAGridOutOfARegion() {
        // A 4 by 4 map whose value is 10 * row + column; one region over pixels 0..2.
        float[] ramp = new float[16];
        for (int i = 0; i < 16; i++) ramp[i] = (i / 4) * 10f + i % 4;
        Tensor<?, ?> map = SKaiNET.tensor(ctx, new int[]{1, 1, 4, 4}, DType.fp32(), ramp);
        Tensor<?, ?> rois = SKaiNET.tensor(ctx, new int[]{1, 4}, DType.fp32(), new float[]{0f, 0f, 2f, 2f});
        Tensor<?, ?> batch = SKaiNET.tensorFromLongs(ctx, new int[]{1}, new long[]{0});

        Tensor<?, ?> grid = TensorJavaOps.roiAlign(ctx, map, rois, batch, 2, 2, 1);
        assertArrayEquals(new int[]{1, 1, 2, 2}, grid.getShape().getDimensions());
        assertArrayEquals(new float[]{0f, 1f, 10f, 11f}, grid.getData().copyToFloatArray(), 1e-5f);

        Tensor<?, ?> largest = TensorJavaOps.roiAlign(ctx, map, rois, batch, 1, 1, 2, 1f, false, RoiAlignMode.MAX);
        assertArrayEquals(new float[]{5.5f}, largest.getData().copyToFloatArray(), 1e-5f);
    }

    @Test
    void argMinAndArgMaxGiveInt64Positions() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{2, 3}, DType.fp32(),
                new float[]{4f, 1f, 1f, 2f, 9f, 9f});

        Tensor<?, ?> least = TensorJavaOps.argMin(ctx, a, 1);
        assertArrayEquals(new int[]{2}, least.getShape().getDimensions());
        // Equal values give the lowest index.
        assertArrayEquals(new long[]{1, 0}, SKaiNET.toLongArray(least));
        assertArrayEquals(new long[]{0, 1}, SKaiNET.toLongArray(TensorJavaOps.argMax(ctx, a, -1)));
        assertArrayEquals(new long[]{1, 0, 0}, SKaiNET.toLongArray(TensorJavaOps.argMin(ctx, a, 0)));
    }

    @Test
    void prodOfAllElementsAndAlongADimension() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{2, 3}, DType.fp32(),
                new float[]{1f, 2f, 3f, 4f, 0.5f, -1f});

        assertEquals(-12f, TensorJavaOps.prod(ctx, a).getData().copyToFloatArray()[0], 1e-5f);
        Tensor<?, ?> rows = TensorJavaOps.prod(ctx, a, 1);
        assertArrayEquals(new int[]{2}, rows.getShape().getDimensions());
        assertArrayEquals(new float[]{6f, -2f}, rows.getData().copyToFloatArray(), 1e-5f);

        // Integers are multiplied as integers.
        Tensor<?, ?> longs = SKaiNET.tensorFromLongs(ctx, new int[]{2}, new long[]{3037000500L, 3037000499L});
        assertArrayEquals(new long[]{3037000500L * 3037000499L}, SKaiNET.toLongArray(TensorJavaOps.prod(ctx, longs, 0)));
    }

    @Test
    void cumSumIsTheRunningSumAlongADimension() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{2, 3}, DType.fp32(),
                new float[]{1f, 2f, 3f, 4f, 5f, 6f});

        Tensor<?, ?> rows = TensorJavaOps.cumSum(ctx, a, 1);
        assertArrayEquals(new int[]{2, 3}, rows.getShape().getDimensions());
        assertArrayEquals(new float[]{1f, 3f, 6f, 4f, 9f, 15f}, rows.getData().copyToFloatArray(), 1e-6f);
        assertArrayEquals(new float[]{1f, 2f, 3f, 5f, 7f, 9f},
                TensorJavaOps.cumSum(ctx, a, 0).getData().copyToFloatArray(), 1e-6f);

        Tensor<?, ?> longs = SKaiNET.tensorFromLongs(ctx, new int[]{3}, new long[]{9007199254740992L, 1L, 1L});
        assertArrayEquals(new long[]{9007199254740992L, 9007199254740993L, 9007199254740994L},
                SKaiNET.toLongArray(TensorJavaOps.cumSum(ctx, longs, -1)));
    }

    @Test
    void remainderHasTheSignOfTheDivisorAndFmodThatOfTheDividend() {
        Tensor<?, ?> a = SKaiNET.tensor(ctx, new int[]{4}, DType.fp32(), new float[]{7f, -7f, 7f, -7f});
        Tensor<?, ?> b = SKaiNET.tensor(ctx, new int[]{4}, DType.fp32(), new float[]{3f, 3f, -3f, -3f});

        assertArrayEquals(new float[]{1f, 2f, -2f, -1f},
                TensorJavaOps.remainder(ctx, a, b).getData().copyToFloatArray(), 0f);
        assertArrayEquals(new float[]{1f, -1f, 1f, -1f},
                TensorJavaOps.fmod(ctx, a, b).getData().copyToFloatArray(), 0f);

        Tensor<?, ?> longs = SKaiNET.tensorFromLongs(ctx, new int[]{2}, new long[]{-9007199254740993L, 9007199254740993L});
        Tensor<?, ?> by = SKaiNET.tensorFromLongs(ctx, new int[]{2}, new long[]{10L, 10L});
        assertArrayEquals(new long[]{7L, 3L}, SKaiNET.toLongArray(TensorJavaOps.remainder(ctx, longs, by)));
        assertArrayEquals(new long[]{-3L, 3L}, SKaiNET.toLongArray(TensorJavaOps.fmod(ctx, longs, by)));
    }
}
