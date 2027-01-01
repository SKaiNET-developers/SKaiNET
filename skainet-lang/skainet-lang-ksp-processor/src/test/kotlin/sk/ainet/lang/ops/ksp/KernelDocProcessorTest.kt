@file:OptIn(ExperimentalCompilerApi::class)

package sk.ainet.lang.ops.ksp

import com.tschuchort.compiletesting.JvmCompilationResult
import com.tschuchort.compiletesting.KotlinCompilation
import com.tschuchort.compiletesting.SourceFile
import com.tschuchort.compiletesting.configureKsp
import com.tschuchort.compiletesting.kspProcessorOptions
import com.tschuchort.compiletesting.symbolProcessorProviders
import java.io.File
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.jetbrains.kotlin.compiler.plugin.ExperimentalCompilerApi
import org.junit.Test

class KernelDocProcessorTest {

    private val backendSource = """
        package test

        import sk.ainet.lang.ops.Backend
        import sk.ainet.lang.ops.Kernel
        import sk.ainet.lang.ops.UsesKernel

        @Kernel(
            name = "add_f32", source = "elementwise.metal", computes = "out[i] = a[i] + b[i]",
            grid = "one thread per element", dtypes = ["FP32"], variants = ["add_f16"],
        )
        @Kernel(name = "fill_f32", source = "elementwise.metal", computes = "out[i] = value")
        internal object ElementwiseKernels

        interface Ops {
            fun add(): String
            fun matmul(): String
            fun reshape(): String
        }

        @Backend(id = "gpu")
        class GpuOps : Ops {
            @UsesKernel("add_f32", "add_f16", otherwise = "host loop for integers")
            override fun add(): String = "add"

            @UsesKernel(otherwise = "library matrix product")
            override fun matmul(): String = "matmul"

            override fun reshape(): String = "reshape"

            @UsesKernel("add_f32", note = "a helper, not an operator")
            fun accumulate(): String = "acc"
        }
    """.trimIndent()

    /**
     * What the processor said and wrote. The errors are the processor's own: the harness of this
     * module does not get through the compilation that follows symbol processing, so the exit
     * code says nothing about the processor.
     */
    private class Run(val result: JvmCompilationResult, val json: JsonObject?) {
        val errors: List<String> = result.messages.lines().filter { it.startsWith("e: [ksp]") }
    }

    private fun compile(source: String, options: Map<String, String> = emptyMap()): Run {
        val compilation = KotlinCompilation().apply {
            sources = listOf(SourceFile.kotlin("test/Backend.kt", source))
            configureKsp {}
            symbolProcessorProviders = mutableListOf(KernelDocProcessorProvider())
            kspProcessorOptions = options.toMutableMap()
            inheritClassPath = true
            messageOutputStream = System.out
        }
        val result = compilation.compile()
        val file = compilation.workingDir.walkTopDown().firstOrNull { it.isFile && it.name == "kernels.json" }
        return Run(result, file?.let { Json.parseToJsonElement(it.readText()).jsonObject })
    }

    private fun JsonObject.strings(key: String): List<String> =
        getValue(key).jsonArray.map { it.jsonPrimitive.content }

    @Test
    fun kernelsAndTheirUsersLandInTheJson() {
        val run = compile(backendSource, mapOf("skainet.module" to "gpu-backend", "skainet.version" to "1.2.3"))
        assertEquals(emptyList(), run.errors)
        val json = assertNotNull(run.json, "kernels.json should be generated")

        assertEquals("gpu-backend", json.getValue("module").jsonPrimitive.content)
        assertEquals("1.2.3", json.getValue("version").jsonPrimitive.content)

        val kernels = json.getValue("kernels").jsonArray.map { it.jsonObject }
        assertEquals(listOf("add_f32", "fill_f32"), kernels.map { it.getValue("name").jsonPrimitive.content })
        val add = kernels.first()
        assertEquals("elementwise.metal", add.getValue("source").jsonPrimitive.content)
        assertEquals("out[i] = a[i] + b[i]", add.getValue("computes").jsonPrimitive.content)
        assertEquals("one thread per element", add.getValue("grid").jsonPrimitive.content)
        assertEquals(listOf("FP32"), add.strings("dtypes"))
        assertEquals(listOf("add_f16"), add.strings("variants"))
        assertEquals("ElementwiseKernels", add.getValue("declaredIn").jsonPrimitive.content)
        // Named twice by `add` (as itself and as its variant), once by the helper: listed once each.
        assertEquals(listOf("GpuOps.add", "GpuOps.accumulate"), add.strings("usedBy"))
        // A kernel no function names is still in the catalog, with no user.
        assertEquals(emptyList(), kernels.last().strings("usedBy"))

        val functions = json.getValue("functions").jsonArray.map { it.jsonObject }.associateBy { it.getValue("name").jsonPrimitive.content }
        assertEquals(setOf("add", "matmul", "accumulate"), functions.keys)
        val addFn = functions.getValue("add")
        assertEquals("GpuOps", addFn.getValue("owner").jsonPrimitive.content)
        assertEquals("gpu", addFn.getValue("backend").jsonPrimitive.content)
        assertTrue(addFn.getValue("operator").jsonPrimitive.boolean)
        assertEquals(listOf("add_f32", "add_f16"), addFn.strings("kernels"))
        assertEquals("host loop for integers", addFn.getValue("otherwise").jsonPrimitive.content)
        assertEquals(emptyList(), functions.getValue("matmul").strings("kernels"))
        assertEquals("library matrix product", functions.getValue("matmul").getValue("otherwise").jsonPrimitive.content)
        assertFalse(functions.getValue("accumulate").getValue("operator").jsonPrimitive.boolean)

        // The override without the annotation is reported, not silently missing.
        assertEquals(listOf("GpuOps.reshape"), json.strings("unannotated"))
    }

    @Test
    fun theSameSourcesGiveTheSameFile() {
        assertEquals(compile(backendSource).json, compile(backendSource).json)
    }

    @Test
    fun anUnknownKernelNameIsAnError() {
        val run = compile(backendSource.replace("\"add_f32\", note", "\"ad_f32\", note"))
        assertTrue(run.errors.any { "@UsesKernel on GpuOps.accumulate names 'ad_f32', which no @Kernel declares" in it }, run.result.messages)
    }

    @Test
    fun aNameDeclaredTwiceIsAnError() {
        val run = compile(backendSource.replace("name = \"fill_f32\"", "name = \"add_f16\""))
        assertTrue(run.errors.any { "Kernel 'add_f16' is declared twice" in it }, run.result.messages)
    }

    @Test
    fun anOperatorWithoutTheAnnotationIsAnErrorWhenRequired() {
        val run = compile(backendSource, mapOf("skainet.kernels.requireOperators" to "true"))
        assertTrue(run.errors.any { "GpuOps.reshape overrides an operator of a @Backend class and carries no @UsesKernel" in it }, run.result.messages)
    }

    @Test
    fun theManifestMustListTheDeclaredKernels() {
        fun manifest(vararg names: String): String =
            File.createTempFile("kernels", ".txt").apply {
                deleteOnExit()
                writeText("# kernels found in the sources\n" + names.joinToString("\n"))
            }.absolutePath

        val same = compile(backendSource, mapOf("skainet.kernels.manifest" to manifest("add_f32", "add_f16", "fill_f32")))
        assertEquals(emptyList(), same.errors)

        val undeclared = compile(backendSource, mapOf("skainet.kernels.manifest" to manifest("add_f32", "add_f16", "fill_f32", "mul_f32")))
        assertTrue(undeclared.errors.any { "Kernels in the sources without a @Kernel declaration (1): mul_f32" in it }, undeclared.result.messages)

        val gone = compile(backendSource, mapOf("skainet.kernels.manifest" to manifest("add_f32", "add_f16")))
        assertTrue(gone.errors.any { "@Kernel declarations without a kernel in the sources (1): fill_f32" in it }, gone.result.messages)
    }

    @Test
    fun aModuleWithoutKernelsWritesNothing() {
        val run = compile("package test\nfun plain(): Int = 1")
        assertEquals(emptyList(), run.errors)
        assertEquals(null, run.json)
    }
}
