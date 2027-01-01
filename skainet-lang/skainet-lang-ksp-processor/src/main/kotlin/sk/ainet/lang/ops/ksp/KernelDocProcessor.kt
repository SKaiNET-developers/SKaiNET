package sk.ainet.lang.ops.ksp

import com.google.devtools.ksp.getDeclaredFunctions
import com.google.devtools.ksp.processing.CodeGenerator
import com.google.devtools.ksp.processing.Dependencies
import com.google.devtools.ksp.processing.KSPLogger
import com.google.devtools.ksp.processing.Resolver
import com.google.devtools.ksp.processing.SymbolProcessor
import com.google.devtools.ksp.processing.SymbolProcessorEnvironment
import com.google.devtools.ksp.processing.SymbolProcessorProvider
import com.google.devtools.ksp.symbol.KSAnnotated
import com.google.devtools.ksp.symbol.KSAnnotation
import com.google.devtools.ksp.symbol.KSClassDeclaration
import com.google.devtools.ksp.symbol.KSFile
import com.google.devtools.ksp.symbol.KSFunctionDeclaration
import com.google.devtools.ksp.symbol.KSNode
import com.google.devtools.ksp.symbol.Modifier
import java.io.File
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put

/**
 * Collects the `@Kernel` declarations of a module and the functions that name them in
 * `@UsesKernel`, and writes `kernels.json`: the kernel-side companion of `operators.json`.
 *
 * Processor options:
 * - `skainet.module`, `skainet.version`: copied into the output.
 * - `skainet.kernels.manifest`: a text file with one kernel name per line (`#` starts a comment),
 *   written by the backend's build from the kernel sources. Declared and existing names must then
 *   be the same set.
 * - `skainet.kernels.requireOperators=true`: every `override` function of a `@Backend` class must
 *   carry `@UsesKernel`.
 *
 * A name in `@UsesKernel` that no `@Kernel` declares, and a name declared twice, are errors.
 * The output has no timestamp: the same sources give the same file.
 */
class KernelDocProcessor(
    private val codeGenerator: CodeGenerator,
    private val logger: KSPLogger,
    private val options: Map<String, String> = emptyMap(),
) : SymbolProcessor {

    private data class KernelDecl(
        val name: String,
        val source: String,
        val computes: String,
        val grid: String,
        val dtypes: List<String>,
        val variants: List<String>,
        val note: String,
        val declaredIn: String,
    )

    private data class Use(
        val owner: String,
        val function: String,
        val backend: String,
        val operator: Boolean,
        val kernels: List<String>,
        val otherwise: String,
        val note: String,
    ) {
        val qualified: String get() = if (owner.isEmpty()) function else "$owner.$function"
    }

    private var done = false

    override fun process(resolver: Resolver): List<KSAnnotated> {
        if (done) return emptyList()
        done = true

        val kernels = mutableListOf<KernelDecl>()
        val origin = mutableMapOf<String, KSNode>()
        val annotated = resolver.getSymbolsWithAnnotation(KERNEL) + resolver.getSymbolsWithAnnotation(KERNEL_CONTAINER)
        for (symbol in annotated.distinct()) {
            for (annotation in symbol.annotations.flatMap { it.unwrap() }) {
                if (!annotation.isNamed(KERNEL)) continue
                val decl = KernelDecl(
                    name = annotation.string("name"),
                    source = annotation.string("source"),
                    computes = annotation.string("computes"),
                    grid = annotation.string("grid"),
                    dtypes = annotation.strings("dtypes"),
                    variants = annotation.strings("variants"),
                    note = annotation.string("note"),
                    declaredIn = symbol.label(),
                )
                kernels += decl
                origin[decl.name] = symbol
            }
        }

        val uses = resolver.getSymbolsWithAnnotation(USES_KERNEL)
            .filterIsInstance<KSFunctionDeclaration>()
            .map { function ->
                val annotation = function.annotations.first { it.isNamed(USES_KERNEL) }
                val owner = function.parentDeclaration as? KSClassDeclaration
                Use(
                    owner = owner?.simpleName?.asString().orEmpty(),
                    function = function.simpleName.asString(),
                    backend = owner?.backendId().orEmpty(),
                    operator = Modifier.OVERRIDE in function.modifiers,
                    kernels = annotation.strings("kernels"),
                    otherwise = annotation.string("otherwise"),
                    note = annotation.string("note"),
                ) to function
            }
            .toList()

        val unannotated = resolver.getSymbolsWithAnnotation(BACKEND)
            .filterIsInstance<KSClassDeclaration>()
            .flatMap { cls ->
                cls.getDeclaredFunctions()
                    .filter { Modifier.OVERRIDE in it.modifiers }
                    .filter { fn -> fn.annotations.none { it.isNamed(USES_KERNEL) } }
                    .map { "${cls.simpleName.asString()}.${it.simpleName.asString()}" to it }
            }
            .toList()

        if (kernels.isEmpty() && uses.isEmpty()) return emptyList()

        // Every name a kernel can be looked up by, once.
        val declared = mutableMapOf<String, KernelDecl>()
        for (kernel in kernels) {
            for (name in listOf(kernel.name) + kernel.variants) {
                val earlier = declared.put(name, kernel)
                if (earlier != null) {
                    logger.error("Kernel '$name' is declared twice: in ${earlier.declaredIn} and in ${kernel.declaredIn}", origin[kernel.name])
                }
            }
        }
        for ((use, function) in uses) {
            for (name in use.kernels) {
                if (name !in declared) {
                    logger.error("@UsesKernel on ${use.qualified} names '$name', which no @Kernel declares", function)
                }
            }
        }
        if (options["skainet.kernels.requireOperators"] == "true") {
            for ((name, function) in unannotated) {
                logger.error("$name overrides an operator of a @Backend class and carries no @UsesKernel", function)
            }
        }
        options["skainet.kernels.manifest"]?.takeIf { it.isNotBlank() }?.let { path ->
            val file = File(path)
            if (!file.isFile) {
                logger.error("Kernel manifest not found: $path")
                return@let
            }
            val existing = file.readLines().map { it.substringBefore('#').trim() }.filter { it.isNotEmpty() }.toSet()
            (existing - declared.keys).sorted().takeIf { it.isNotEmpty() }?.let {
                logger.error("Kernels in the sources without a @Kernel declaration (${it.size}): ${it.joinToString()}")
            }
            (declared.keys - existing).sorted().takeIf { it.isNotEmpty() }?.let {
                logger.error("@Kernel declarations without a kernel in the sources (${it.size}): ${it.joinToString()}")
            }
        }

        val usedBy = mutableMapOf<KernelDecl, MutableList<String>>()
        for ((use, _) in uses) {
            for (name in use.kernels) declared[name]?.let { usedBy.getOrPut(it) { mutableListOf() } += use.qualified }
        }

        val json = buildJsonObject {
            put("schema", SCHEMA)
            put("version", options["skainet.version"]?.takeIf { it.isNotBlank() } ?: "unknown")
            put("module", options["skainet.module"].orEmpty())
            put("kernels", JsonArray(kernels.map { kernel ->
                buildJsonObject {
                    put("name", kernel.name)
                    put("source", kernel.source)
                    put("computes", kernel.computes)
                    put("grid", kernel.grid)
                    put("dtypes", kernel.dtypes.toJson())
                    put("variants", kernel.variants.toJson())
                    put("note", kernel.note)
                    put("declaredIn", kernel.declaredIn)
                    put("usedBy", usedBy[kernel].orEmpty().distinct().toJson())
                }
            }))
            put("functions", JsonArray(uses.map { (use, _) ->
                buildJsonObject {
                    put("name", use.function)
                    put("owner", use.owner)
                    put("backend", use.backend)
                    put("operator", use.operator)
                    put("kernels", use.kernels.toJson())
                    put("otherwise", use.otherwise)
                    put("note", use.note)
                }
            }))
            put("unannotated", unannotated.map { it.first }.toJson())
        }

        codeGenerator.createNewFile(Dependencies.ALL_FILES, "", "kernels", "json").use { out ->
            out.write(PRETTY.encodeToString(kotlinx.serialization.json.JsonObject.serializer(), json).toByteArray())
        }
        logger.info("Generated kernels.json with ${kernels.size} kernels and ${uses.size} functions")
        return emptyList()
    }

    /** A repeated annotation may arrive wrapped in its container; this gives the annotations inside. */
    private fun KSAnnotation.unwrap(): List<KSAnnotation> =
        if (isNamed(KERNEL_CONTAINER)) {
            (arguments.firstOrNull { it.name?.asString() == "value" }?.value as? List<*>)
                .orEmpty().filterIsInstance<KSAnnotation>()
        } else listOf(this)

    private fun KSAnnotation.isNamed(qualified: String): Boolean =
        shortName.asString() == qualified.substringAfterLast('.') &&
            annotationType.resolve().declaration.qualifiedName?.asString() == qualified

    private fun KSAnnotation.string(name: String): String =
        arguments.firstOrNull { it.name?.asString() == name }?.value as? String ?: ""

    private fun KSAnnotation.strings(name: String): List<String> =
        when (val value = arguments.firstOrNull { it.name?.asString() == name }?.value) {
            is List<*> -> value.filterIsInstance<String>()
            is Array<*> -> value.filterIsInstance<String>()
            is String -> listOf(value)
            else -> emptyList()
        }

    private fun KSClassDeclaration.backendId(): String =
        annotations.firstOrNull { it.isNamed(BACKEND) }?.string("id").orEmpty()

    private fun KSAnnotated.label(): String = when (this) {
        is KSClassDeclaration -> simpleName.asString()
        is KSFunctionDeclaration ->
            listOfNotNull((parentDeclaration as? KSClassDeclaration)?.simpleName?.asString(), simpleName.asString())
                .joinToString(".")
        is KSFile -> fileName
        else -> toString()
    }

    private fun List<String>.toJson(): JsonArray = JsonArray(map { JsonPrimitive(it) })

    private companion object {
        const val KERNEL = "sk.ainet.lang.ops.Kernel"
        const val KERNEL_CONTAINER = "sk.ainet.lang.ops.Kernel.Container"
        const val USES_KERNEL = "sk.ainet.lang.ops.UsesKernel"
        const val BACKEND = "sk.ainet.lang.ops.Backend"
        const val SCHEMA = "https://skainet.ai/schemas/kernel-doc/v1"
        val PRETTY = Json { prettyPrint = true }
    }
}

/** Provider for [KernelDocProcessor]. */
class KernelDocProcessorProvider : SymbolProcessorProvider {
    override fun create(environment: SymbolProcessorEnvironment): SymbolProcessor =
        KernelDocProcessor(environment.codeGenerator, environment.logger, environment.options)
}
