package sk.ainet.test.groundtruth

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.long
import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.io.safetensors.StreamingSafeTensorsReader
import java.io.File
import kotlin.system.exitProcess

/**
 * Reads the SafeTensors files the `safetensors` library wrote with [StreamingSafeTensorsReader]
 * and holds what it finds to their manifest.
 *
 * The reference writes, SKaiNET reads. The folder comes from the `stref.write` command of
 * skainet-ground-truth's `pytorch` module: files written by `safetensors` from PyTorch tensors
 * and NumPy arrays, and `expected.json` with the metadata of every file and the dtype, shape and
 * bytes of every tensor. The bytes in the manifest are those of the arrays before they were
 * written.
 *
 * Usage: `SafeTensorsReferenceCheck <folder>`
 */
public object SafeTensorsReferenceCheck {

    @JvmStatic
    public fun main(args: Array<String>) {
        require(args.size == 1) { "usage: SafeTensorsReferenceCheck <folder>" }
        val folder = File(args[0])
        val manifest = Json.parseToJsonElement(folder.resolve("expected.json").readText()).jsonObject
        val reference = manifest["reference"]?.jsonObject
        println("reference: " + reference?.entries?.joinToString(", ") { "${it.key} ${it.value.jsonPrimitive.content}" })

        val files = manifest.getValue("files").jsonArray.map { it.jsonObject }
        var failed = 0
        var tensors = 0
        for (entry in files) {
            val file = entry.getValue("file").jsonPrimitive.content
            val errors = try {
                check(folder.resolve(file), entry)
            } catch (e: Exception) { // a file the reader cannot open is the finding
                listOf("cannot be read: ${e::class.simpleName}: ${e.message}")
            }
            tensors += entry.getValue("tensors").jsonArray.size
            if (errors.isEmpty()) {
                println("ok   $file")
            } else {
                failed++
                println("FAIL $file")
                errors.forEach { println("       $it") }
            }
        }
        if (failed > 0) {
            println("$failed of ${files.size} files are not read as the reference wrote them")
            exitProcess(1)
        }
        println("${files.size} files, $tensors tensors read as the reference wrote them")
    }

    private fun check(file: File, entry: JsonObject): List<String> {
        val errors = mutableListOf<String>()
        StreamingSafeTensorsReader.open(JvmRandomAccessSource.open(file)).use { reader ->
            val metadata = entry.getValue("metadata").jsonObject.mapValues { it.value.jsonPrimitive.content }
            if (reader.metadata.toMap() != metadata) {
                for (key in (metadata.keys + reader.metadata.keys).sorted()) {
                    if (reader.metadata[key] != metadata[key]) {
                        errors += "metadata ${show(key)}: ${reader.metadata[key]?.let(::show)}, expected ${metadata[key]?.let(::show)}"
                    }
                }
            }

            val expected = entry.getValue("tensors").jsonArray.map { it.jsonObject }
            val names = expected.map { it.getValue("name").jsonPrimitive.content }
            val found = reader.tensors.associateBy { it.name }
            if (found.keys != names.toSet() || reader.tensors.size != names.size) {
                errors += "tensors ${reader.tensors.map { show(it.name) }.sorted()}, expected ${names.map(::show).sorted()}"
            }
            for (tensor in expected) {
                val name = tensor.getValue("name").jsonPrimitive.content
                val info = found[name] ?: continue
                val dtype = tensor.getValue("dtype").jsonPrimitive.content
                val shape = tensor.getValue("shape").jsonArray.map { it.jsonPrimitive.long }
                val bytes = tensor.getValue("values").jsonObject.getValue("bytes").jsonPrimitive.content
                if (info.dtype != dtype) errors += "${show(name)}: dtype ${info.dtype}, expected $dtype"
                if (info.isUnknownType) errors += "${show(name)}: $dtype is not a type the reader knows"
                if (info.shape != shape) errors += "${show(name)}: shape ${info.shape}, expected $shape"
                val count = shape.fold(1L) { a, b -> a * b }
                if (info.elementCount != count) errors += "${show(name)}: ${info.elementCount} elements, expected $count"
                if (hex(reader.loadTensorData(info)) != bytes) errors += "${show(name)}: values differ"
            }
        }
        return errors
    }

    private fun hex(bytes: ByteArray): String = bytes.joinToString("") { "%02x".format(it) }

    /** A string with what cannot be seen made visible. */
    private fun show(text: String): String =
        text.map { c -> if (c < ' ') "\\u%04x".format(c.code) else c.toString() }.joinToString("", "\"", "\"")
}
