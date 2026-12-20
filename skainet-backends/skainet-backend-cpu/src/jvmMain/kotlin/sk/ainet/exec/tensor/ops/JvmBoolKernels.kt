package sk.ainet.exec.tensor.ops

import jdk.incubator.vector.ByteVector
import jdk.incubator.vector.FloatVector
import jdk.incubator.vector.IntVector
import jdk.incubator.vector.VectorOperators
import jdk.incubator.vector.VectorShape
import jdk.incubator.vector.VectorSpecies

/**
 * The Vector API kernels of the logic operations and `where` (#1705). Each one does what the
 * scalar kernel of [BoolKernels] it replaces does, a vector at a time, and hands the elements
 * that do not fill a vector to that scalar kernel.
 *
 * The comparisons have no kernel here, on purpose. Measured on a million elements, the scalar
 * loop of [BoolKernels], which the JIT compiles without a branch, is faster than every way the
 * Vector API of JDK 21 offers to turn a mask of float lanes into bytes (see `BoolOps1MBench`).
 *
 * `where` goes the other way, from the bytes of the condition to a mask of float lanes:
 * [byteSpecies] is the byte vector with one byte per float lane (or more, where no byte vector
 * is that narrow). A step reads a whole byte vector of the condition and uses its first lanes.
 */
internal object JvmBoolKernels {
    private val floatSpecies: VectorSpecies<Float> = JvmVectorKernels.floatSpecies
    private val lanes: Int = floatSpecies.length()
    private val intSpecies: VectorSpecies<Int> =
        VectorSpecies.of(Int::class.javaPrimitiveType, floatSpecies.vectorShape())
    private val byteSpecies: VectorSpecies<Byte> =
        VectorSpecies.of(Byte::class.javaPrimitiveType, VectorShape.forBitSize(maxOf(64, lanes * 8)))
    private val byteWidth: Int = byteSpecies.length()
    private val wideBytes: VectorSpecies<Byte> = ByteVector.SPECIES_PREFERRED

    /** The condition bytes at [at] as a mask over the lanes of a float vector. */
    private fun mask(condition: ByteArray, at: Int) =
        (ByteVector.fromArray(byteSpecies, condition, at).convertShape(VectorOperators.B2I, intSpecies, 0) as IntVector)
            .compare(VectorOperators.NE, 0)
            .cast(floatSpecies)

    fun selectFloats(
        condition: ByteArray, co: Int,
        a: FloatArray, ao: Int, sa: Int,
        b: FloatArray, bo: Int, sb: Int,
        out: FloatArray, oo: Int, n: Int,
    ) {
        if (n <= 0) return
        val bound = n - byteWidth
        var i = 0
        if (sa == 1 && sb == 1) {
            while (i <= bound) {
                FloatVector.fromArray(floatSpecies, b, bo + i)
                    .blend(FloatVector.fromArray(floatSpecies, a, ao + i), mask(condition, co + i))
                    .intoArray(out, oo + i)
                i += lanes
            }
        } else if (sa == 1) {
            val y = FloatVector.broadcast(floatSpecies, b[bo])
            while (i <= bound) {
                y.blend(FloatVector.fromArray(floatSpecies, a, ao + i), mask(condition, co + i)).intoArray(out, oo + i)
                i += lanes
            }
        } else if (sb == 1) {
            val x = FloatVector.broadcast(floatSpecies, a[ao])
            while (i <= bound) {
                FloatVector.fromArray(floatSpecies, b, bo + i).blend(x, mask(condition, co + i)).intoArray(out, oo + i)
                i += lanes
            }
        } else {
            val x = FloatVector.broadcast(floatSpecies, a[ao])
            val y = FloatVector.broadcast(floatSpecies, b[bo])
            while (i <= bound) {
                y.blend(x, mask(condition, co + i)).intoArray(out, oo + i)
                i += lanes
            }
        }
        // The steps are 0 or 1, so the elements left over start `i` steps on in a run and where
        // they were for one value.
        BoolKernels.selectFloats(condition, co + i, a, ao + i * sa, sa, b, bo + i * sb, sb, out, oo + i, n - i)
    }

    fun logic(op: Logic, a: ByteArray, ao: Int, b: ByteArray, bo: Int, out: ByteArray, oo: Int, n: Int) {
        val width = wideBytes.length()
        val bound = wideBytes.loopBound(n)
        val zero: Byte = 0
        var i = 0
        while (i < bound) {
            val x = ByteVector.fromArray(wideBytes, a, ao + i).compare(VectorOperators.NE, zero)
            val y = ByteVector.fromArray(wideBytes, b, bo + i).compare(VectorOperators.NE, zero)
            val m = when (op) {
                Logic.AND -> x.and(y)
                Logic.OR -> x.or(y)
                Logic.XOR -> x.xor(y)
            }
            (m.toVector() as ByteVector).neg().intoArray(out, oo + i)
            i += width
        }
        BoolKernels.logic(op, a, ao + i, b, bo + i, out, oo + i, n - i)
    }

    fun not(a: ByteArray, ao: Int, out: ByteArray, oo: Int, n: Int) {
        val width = wideBytes.length()
        val bound = wideBytes.loopBound(n)
        val zero: Byte = 0
        var i = 0
        while (i < bound) {
            (ByteVector.fromArray(wideBytes, a, ao + i).compare(VectorOperators.EQ, zero).toVector() as ByteVector)
                .neg()
                .intoArray(out, oo + i)
            i += width
        }
        BoolKernels.not(a, ao + i, out, oo + i, n - i)
    }
}
