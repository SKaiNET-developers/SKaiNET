package sk.ainet.exec.tensor.ops

import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import sk.ainet.lang.tensor.GradState
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.VoidOpsTensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.data.FloatArrayTensorData
import sk.ainet.lang.tensor.ops.FakeQuantMode
import sk.ainet.lang.types.BF16
import sk.ainet.lang.types.Bf16Codec
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Fp16Codec
import sk.ainet.lang.types.Int32
import kotlin.reflect.KClass

/** `fakeQuantize(x, I8_ABSMAX)` on the CPU backend (#1505). */
class DefaultCpuOpsFakeQuantizeTest {
    private val dataFactory = DenseTensorDataFactory()
    private val ops = DefaultCpuOps(dataFactory)

    private fun <T : DType> tensor(dtype: KClass<T>, shape: Shape, values: FloatArray, requiresGrad: Boolean = false): Tensor<T, Float> =
        VoidOpsTensor(dataFactory.fromFloatArray<T, Float>(shape, dtype, values), dtype, GradState(requiresGrad = requiresGrad))

    private fun valuesOf(t: Tensor<*, *>): FloatArray = (t.data as FloatArrayTensorData<*>).buffer

    /** The definition, written out: one absmax scale for the vector, round half up, clamp, decode. */
    private fun definition(row: FloatArray): FloatArray {
        val amax = row.maxOf { abs(it) }
        if (amax == 0f) return FloatArray(row.size)
        val scale = amax / 127f
        return FloatArray(row.size) { (row[it] * (1f / scale)).roundToInt().coerceIn(-127, 127) * fp32(scale) }
    }

    /** The value as an FP32 holds it. On Kotlin/JS a Float is a double until it is stored. */
    private fun fp32(value: Float): Float = Float.fromBits(value.toRawBits())

    @Test
    fun aRowLandsOnItsOwnInt8Grid() {
        val x = tensor(FP32::class, Shape(1, 4), floatArrayOf(0.3f, -1.1f, 0.7f, 2.5f))
        val y = ops.fakeQuantize(x, FakeQuantMode.I8_ABSMAX)

        assertEquals(Shape(1, 4), y.shape)
        assertEquals(FP32::class, y.dtype)
        val scale = fp32(2.5f / 127f)
        assertContentEquals(floatArrayOf(15 * scale, -56 * scale, 36 * scale, 127 * scale), valuesOf(y))
    }

    @Test
    fun everyVectorAlongTheLastAxisHasItsOwnScale() {
        val values = floatArrayOf(
            0.3f, -1.1f, 0.7f, 2.5f,
            100f, -3f, 0.01f, 40f,
            -0.002f, 0.001f, 0.0005f, 0f,
        )
        val expected = (0 until 3).flatMap { definition(values.copyOfRange(it * 4, it * 4 + 4)).toList() }.toFloatArray()

        assertContentEquals(expected, valuesOf(ops.fakeQuantize(tensor(FP32::class, Shape(3, 4), values), FakeQuantMode.I8_ABSMAX)))
        // The same twelve numbers as [1, 3, 4]: the leading axes only group vectors.
        assertContentEquals(expected, valuesOf(ops.fakeQuantize(tensor(FP32::class, Shape(1, 3, 4), values), FakeQuantMode.I8_ABSMAX)))
    }

    @Test
    fun aVectorIsOneGroup() {
        val values = floatArrayOf(0.3f, -1.1f, 0.7f, 2.5f)
        assertContentEquals(definition(values), valuesOf(ops.fakeQuantize(tensor(FP32::class, Shape(4), values), FakeQuantMode.I8_ABSMAX)))
    }

    @Test
    fun aZeroVectorStaysZeroNextToANonZeroOne() {
        val y = ops.fakeQuantize(
            tensor(FP32::class, Shape(2, 3), floatArrayOf(0f, 0f, 0f, 1f, -2f, 0.5f)), FakeQuantMode.I8_ABSMAX
        )
        val out = valuesOf(y)
        assertTrue(out.take(3).all { it == 0f }, out.toList().toString())
        assertTrue(out.none { it.isNaN() })
        assertEquals(-2f, out[4])
    }

    @Test
    fun tiesRoundTowardPositiveInfinity() {
        // absmax 127 makes scale exactly 1, so the values are their own grid positions.
        val y = ops.fakeQuantize(
            tensor(FP32::class, Shape(1, 5), floatArrayOf(127f, 0.5f, 1.5f, -0.5f, -1.5f)), FakeQuantMode.I8_ABSMAX
        )
        assertContentEquals(floatArrayOf(127f, 1f, 2f, 0f, -1f), valuesOf(y))
    }

    @Test
    fun aSecondPassChangesNothingBeyondOneUlpOfTheScale() {
        val values = FloatArray(64) { ((it * 37) % 101 - 50) / 13f }
        val once = valuesOf(ops.fakeQuantize(tensor(FP32::class, Shape(4, 16), values), FakeQuantMode.I8_ABSMAX))
        val twice = valuesOf(ops.fakeQuantize(tensor(FP32::class, Shape(4, 16), once.copyOf()), FakeQuantMode.I8_ABSMAX))
        for (i in once.indices) assertTrue(abs(once[i] - twice[i]) <= 1e-6f * maxOf(1f, abs(once[i])), "[$i] ${once[i]} vs ${twice[i]}")
    }

    @Test
    fun narrowFloatsKeepTheirDtypeAndHoldRepresentableValues() {
        val values = floatArrayOf(0.3f, -1.1f, 0.7f, 2.5f)
        val fp16 = ops.fakeQuantize(tensor(FP16::class, Shape(1, 4), values), FakeQuantMode.I8_ABSMAX)
        assertEquals(FP16::class, fp16.dtype)
        valuesOf(fp16).forEach { assertEquals(Fp16Codec.decode(Fp16Codec.encode(it)), it) }

        val bf16 = ops.fakeQuantize(tensor(BF16::class, Shape(1, 4), values), FakeQuantMode.I8_ABSMAX)
        assertEquals(BF16::class, bf16.dtype)
        valuesOf(bf16).forEach { assertEquals(Bf16Codec.decode(Bf16Codec.encode(it)), it) }
    }

    @Test
    fun theGradientRequirementCarriesOver() {
        val y = ops.fakeQuantize(tensor(FP32::class, Shape(1, 2), floatArrayOf(1f, 2f), requiresGrad = true), FakeQuantMode.I8_ABSMAX)
        assertTrue(y.requiresGrad)
    }

    @Test
    fun integerTensorsAreRejected() {
        val data = dataFactory.fromIntArray<Int32, Int>(Shape(2), Int32::class, intArrayOf(1, 2))
        val e = assertFailsWith<IllegalArgumentException> {
            ops.fakeQuantize(VoidOpsTensor(data, Int32::class), FakeQuantMode.I8_ABSMAX)
        }
        assertTrue("fakeQuantize supports FP32, FP16 and BF16" in (e.message ?: ""), e.message)
    }
}
