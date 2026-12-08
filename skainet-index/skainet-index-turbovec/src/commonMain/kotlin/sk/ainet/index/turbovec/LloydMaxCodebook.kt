package sk.ainet.index.turbovec

import kotlin.math.E
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * The scalar quantizer of one index shape: `2^bits` reconstruction values and the
 * `2^bits - 1` decision boundaries between them, both ascending.
 *
 * A coordinate's code is the number of [boundaries] below it.
 */
internal class Codebook(val boundaries: FloatArray, val centroids: FloatArray)

/**
 * Lloyd-Max quantizer for the coordinates of a rotated unit vector.
 *
 * A port of `turbovec/src/codebook.rs` (turbovec 1.1.2) and of the three `statrs` 0.17.1
 * functions it calls (Beta pdf, Beta cdf, `ln_gamma`). A coordinate of a unit vector in `dim`
 * dimensions follows `Beta((dim-1)/2, (dim-1)/2)` stretched to `[-1, 1]`; the solver iterates
 * the centroids of that distribution in 64-bit floats.
 *
 * What is reproducible and what is not:
 *
 * - The 64-bit iteration depends on `ln`, `exp` and `pow` of the platform and is *not*
 *   bit-identical between platforms, in the reference either.
 * - The result is: each centroid is rounded to a 32-bit float, and each boundary is the
 *   32-bit midpoint of two rounded centroids. The rounding absorbs the platform differences.
 *   The golden tests compare hashes of these 32-bit values with the reference.
 *
 * So the formulas here follow the reference term by term, but the guarantee is on the output,
 * not on the intermediate values.
 */
internal object LloydMaxCodebook {

    private const val MAX_ITERATIONS = 200
    private const val TOLERANCE = 1e-12
    private const val SIMPSON_TOLERANCE = 1e-14
    private const val SIMPSON_MAX_DEPTH = 50

    /**
     * Solves the codebook for [bits] in 2..4 and a [dim] the rotation accepts.
     *
     * Takes tens of milliseconds and is a pure function of its arguments; callers keep the
     * result.
     */
    fun solve(bits: Int, dim: Int): Codebook {
        require(bits in 2..4) { "bit width must be 2, 3 or 4, got $bits" }
        require(dim > 0 && dim % 8 == 0 && dim <= BlockHadamardRotation.MAX_DIM) {
            "dim must be a positive multiple of 8 up to ${BlockHadamardRotation.MAX_DIM}, got $dim"
        }
        val a = (dim.toDouble() - 1.0) / 2.0
        val beta = SymmetricBeta(a)
        val levels = 1 shl bits

        // Start within three standard deviations of the distribution on [-1, 1].
        val stdDev = sqrt(2.0 * a / ((2.0 * a + 1.0) * 4.0 * a))
        val spread = 3.0 * stdDev
        var centroids = DoubleArray(levels) { i -> -spread + 2.0 * spread * i.toDouble() / (levels.toDouble() - 1.0) }

        val edges = DoubleArray(levels + 1)
        for (iteration in 0 until MAX_ITERATIONS) {
            edges[0] = -1.0
            for (i in 0 until levels - 1) edges[i + 1] = (centroids[i] + centroids[i + 1]) / 2.0
            edges[levels] = 1.0

            val next = DoubleArray(levels)
            for (i in 0 until levels) {
                val lo = edges[i]
                val hi = edges[i + 1]
                val prob = beta.cdf((hi + 1.0) / 2.0) - beta.cdf((lo + 1.0) / 2.0)
                next[i] = if (prob < 1e-15) {
                    centroids[i]
                } else {
                    // Conditional mean: integral of x * pdf(x) over the cell, divided by its mass.
                    adaptiveSimpson(beta, lo, hi) / prob
                }
            }

            var maxChange = 0.0
            for (i in 0 until levels) maxChange = maxOf(maxChange, abs(centroids[i] - next[i]))
            centroids = next
            if (maxChange < TOLERANCE) break
        }

        // Round to 32 bits first, then take midpoints in 32 bits. A midpoint taken in 64 bits
        // sits a fraction of a 32-bit ulp from a rounding boundary and flips between platforms.
        val centroids32 = FloatArray(levels) { centroids[it].toFloat() }
        val boundaries = FloatArray(levels - 1) { (centroids32[it] + centroids32[it + 1]) * 0.5f }
        return Codebook(boundaries, centroids32)
    }

    /** The integrand of the conditional mean: `x * pdf((x + 1) / 2) / 2`. */
    private fun integrand(beta: SymmetricBeta, x: Double): Double = x * beta.pdf((x + 1.0) / 2.0) / 2.0

    private fun adaptiveSimpson(beta: SymmetricBeta, a: Double, b: Double): Double {
        val mid = (a + b) / 2.0
        val fa = integrand(beta, a)
        val fb = integrand(beta, b)
        val fm = integrand(beta, mid)
        val whole = (b - a) / 6.0 * (fa + 4.0 * fm + fb)
        return simpsonStep(beta, a, b, fa, fb, fm, whole, SIMPSON_TOLERANCE, SIMPSON_MAX_DEPTH)
    }

    private fun simpsonStep(
        beta: SymmetricBeta, a: Double, b: Double, fa: Double, fb: Double, fm: Double,
        whole: Double, tol: Double, depth: Int,
    ): Double {
        val mid = (a + b) / 2.0
        val m1 = (a + mid) / 2.0
        val m2 = (mid + b) / 2.0
        val fm1 = integrand(beta, m1)
        val fm2 = integrand(beta, m2)
        val left = (mid - a) / 6.0 * (fa + 4.0 * fm1 + fm)
        val right = (b - mid) / 6.0 * (fm + 4.0 * fm2 + fb)
        val refined = left + right
        return if (depth == 0 || abs(refined - whole) < 15.0 * tol) {
            refined + (refined - whole) / 15.0
        } else {
            simpsonStep(beta, a, mid, fa, fm, fm1, left, tol / 2.0, depth - 1) +
                simpsonStep(beta, mid, b, fm, fb, fm2, right, tol / 2.0, depth - 1)
        }
    }
}

/**
 * `Beta(a, a)` on `[0, 1]`: density and distribution function, as `statrs` 0.17.1 computes
 * them. [a] is at least 3.5 here (`dim >= 8`), so the special cases of the reference for a
 * shape of 1 or infinity do not occur and are not ported.
 */
internal class SymmetricBeta(private val a: Double) {

    /** `ln Γ(2a) - 2 ln Γ(a)`, the log of the normalizing constant. */
    private val lnNorm: Double = lnGamma(a + a) - lnGamma(a) - lnGamma(a)

    /** The normalizing constant by the gamma function, for the small-shape branch of [pdf]. */
    private val norm: Double = if (a > 80.0) Double.NaN else gamma(a + a) / (gamma(a) * gamma(a))

    fun pdf(x: Double): Double = when {
        x < 0.0 || x > 1.0 -> 0.0
        // The log form avoids overflow of the gamma function for large shapes.
        a > 80.0 -> exp(lnNorm + (a - 1.0) * ln(x) + (a - 1.0) * ln(1.0 - x))
        else -> norm * x.pow(a - 1.0) * (1.0 - x).pow(a - 1.0)
    }

    /** The regularized incomplete beta function `I_x(a, a)` by a continued fraction. */
    fun cdf(x: Double): Double {
        if (x <= 0.0) return 0.0
        if (x >= 1.0) return 1.0
        val bt = exp(lnNorm + a * ln(x) + a * ln(1.0 - x))
        // Both shapes are equal, so the reflection only replaces x by 1 - x.
        val reflect = x >= (a + 1.0) / (a + a + 2.0)
        val t = if (reflect) 1.0 - x else x

        val qab = a + a
        val qap = a + 1.0
        val qam = a - 1.0
        var c = 1.0
        var d = 1.0 - qab * t / qap
        if (abs(d) < FP_MIN) d = FP_MIN
        d = 1.0 / d
        var h = d

        for (step in 1..140) {
            val m = step.toDouble()
            val m2 = m * 2.0
            var aa = m * (a - m) * t / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if (abs(d) < FP_MIN) d = FP_MIN
            c = 1.0 + aa / c
            if (abs(c) < FP_MIN) c = FP_MIN
            d = 1.0 / d
            h = h * d * c

            aa = -(a + m) * (qab + m) * t / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if (abs(d) < FP_MIN) d = FP_MIN
            c = 1.0 + aa / c
            if (abs(c) < FP_MIN) c = FP_MIN
            d = 1.0 / d
            val del = d * c
            h *= del
            if (abs(del - 1.0) <= EPS) break
        }
        return if (reflect) 1.0 - bt * h / a else bt * h / a
    }

    internal companion object {
        private const val EPS = 0.00000000000000011102230246251565
        private const val FP_MIN = 2.2250738585072014e-308 / EPS

        // Lanczos approximation, the coefficients and constants of statrs.
        private const val GAMMA_R = 10.900511
        private val GAMMA_DK = doubleArrayOf(
            2.48574089138753565546e-5,
            1.05142378581721974210,
            -3.45687097222016235469,
            4.51227709466894823700,
            -2.98285225323576655721,
            1.05639711577126713077,
            -1.95428773191645869583e-1,
            1.70970543404441224307e-2,
            -5.71926117404305781283e-4,
            4.63399473359905636708e-6,
            -2.71994908488607703910e-9,
        )
        private const val LN_2_SQRT_E_OVER_PI = 0.6207822376352452223455184457816472122518527279025978
        private const val TWO_SQRT_E_OVER_PI = 1.8603827342052657173362492472666631120594218414085755

        private fun lanczosSum(x: Double): Double {
            var s = GAMMA_DK[0]
            for (i in 1 until GAMMA_DK.size) s += GAMMA_DK[i] / (x + i.toDouble() - 1.0)
            return s
        }

        /** `ln Γ(x)` for `x >= 0.5`. */
        fun lnGamma(x: Double): Double {
            require(x >= 0.5) { "lnGamma is implemented for x >= 0.5, got $x" }
            return ln(lanczosSum(x)) + LN_2_SQRT_E_OVER_PI + (x - 0.5) * ln((x - 0.5 + GAMMA_R) / E)
        }

        /** `Γ(x)` for `x >= 0.5`. */
        fun gamma(x: Double): Double {
            require(x >= 0.5) { "gamma is implemented for x >= 0.5, got $x" }
            return lanczosSum(x) * TWO_SQRT_E_OVER_PI * ((x - 0.5 + GAMMA_R) / E).pow(x - 0.5)
        }
    }
}
