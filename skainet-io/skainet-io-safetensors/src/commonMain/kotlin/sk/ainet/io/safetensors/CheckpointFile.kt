package sk.ainet.io.safetensors

import kotlinx.io.Sink
import kotlinx.io.buffered
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem
import kotlinx.io.readByteArray
import sk.ainet.context.ExecutionContext
import sk.ainet.io.ByteArrayRandomAccessSource
import sk.ainet.io.RandomAccessSource
import sk.ainet.io.openRandomAccessSource
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.optim.OptimizerState
import sk.ainet.lang.nn.training.TrainingCheckpoint
import sk.ainet.lang.nn.training.checkpoint
import sk.ainet.lang.nn.training.restore
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.TensorId
import sk.ainet.lang.types.DType

/*
 * The checkpoint file of SKEEP-011, format version 1: one SafeTensors file.
 *
 * Every later version of SKaiNET has to read it. Adding a `skainet.` metadata entry that an older reader can ignore
 * does not change the version; anything an older reader would misread does.
 */
private const val FORMAT_VERSION: Int = 1

private const val VERSION: String = "skainet.checkpoint.version"
private const val EPOCH: String = "skainet.checkpoint.epoch"
private const val OPTIMIZER: String = "skainet.optimizer."
private const val OPTIMIZER_TYPE: String = OPTIMIZER + "type"
private const val SETTING: String = "setting."
private const val BUFFER: String = "skainet.buffer."
private const val DTYPE: String = "skainet.dtype."
private const val USER: String = "user."
private const val SLOT_TENSOR: String = "optimizer/"

/**
 * Writes this checkpoint to [sink] as one SafeTensors file, which Python's `safetensors` can open too. The sink is
 * flushed and not closed.
 *
 * The names in the file are the places in the model, such as `model.conv1.weight`. Tensors of the optimizer are
 * called `optimizer/<slot>/<place>`. Nothing is converted.
 *
 * Use [saveCheckpoint] for a file. This function is for a target without a file system, or to write elsewhere.
 *
 * @throws IllegalArgumentException if a tensor can't be stored, for example because it is quantized. The message
 *   lists every such tensor, and nothing is written.
 */
public fun TrainingCheckpoint.writeTo(sink: Sink) {
    val problems = ArrayList<String>()
    val tensors = LinkedHashMap<String, StoredTensor>()
    val metadata = LinkedHashMap<String, String>()

    fun add(name: String, tensor: Tensor<*, *>) {
        val stored = tensor.toStored()
        if (stored.problem != null) problems += "$name ${stored.problem}"
        if (stored.tensor != null && tensors.put(name, stored.tensor) != null) problems += "$name is there twice"
    }

    fun check(id: TensorId) {
        val readable = try {
            TensorId.parse(id.canonical) == id
        } catch (_: IllegalArgumentException) {
            false
        }
        if (!readable) problems += "$id can't be read back as a name. Check the names of its layers for empty parts between dots"
        if (id.canonical.startsWith(SLOT_TENSOR)) problems += "$id starts with '$SLOT_TENSOR', which is reserved for the optimizer"
    }

    metadata[VERSION] = FORMAT_VERSION.toString()
    metadata[EPOCH] = epoch.toString()
    for ((id, tensor) in parameters) {
        check(id)
        add(id.canonical, tensor)
    }
    for ((id, tensor) in buffers) {
        check(id)
        add(id.canonical, tensor)
        metadata[BUFFER + id.canonical] = "true"
    }
    optimizer?.let { state ->
        metadata[OPTIMIZER_TYPE] = state.type
        for ((name, value) in state.values) {
            if (name == "type" || name.startsWith(SETTING)) problems += "the optimizer value '$name' has a reserved name"
            metadata[OPTIMIZER + name] = value.toString()
        }
        for ((name, value) in state.settings) metadata[OPTIMIZER + SETTING + name] = value.toString()
        for ((id, slots) in state.slots) {
            for ((slot, tensor) in slots) {
                if (slot.isEmpty() || '/' in slot) problems += "the optimizer tensor '$slot' of $id needs a name without '/'"
                add("$SLOT_TENSOR$slot/$id", tensor)
            }
        }
    }
    for ((name, tensor) in tensors) {
        if (tensor.dtype != tensor.type.dtype) metadata[DTYPE + name] = checkNotNull(StoredType.of(tensor.dtype)).fileName
    }
    for ((key, value) in this.metadata) metadata[USER + key] = value
    require(problems.isEmpty()) { report("The checkpoint of epoch $epoch can't be written", problems) }

    SafeTensorsWriter.write(sink) {
        metadata.forEach { (key, value) -> metadata(key, value) }
        tensors.forEach { (name, tensor) ->
            tensor(name, tensor.type.fileName, tensor.shape.dimensions.map { it.toLong() }, tensor.sizeInBytes, tensor.write)
        }
    }
}

/**
 * Reads a checkpoint written by [writeTo] or [saveCheckpoint]. The tensors compute with the ops of [ctx]. [source] is
 * not closed.
 *
 * @throws IllegalArgumentException if [source] is not a complete checkpoint, or if it was written in a newer format.
 *   The message lists every problem.
 */
public fun readCheckpoint(source: RandomAccessSource, ctx: ExecutionContext): TrainingCheckpoint =
    readCheckpoint(source, ctx, withOptimizer = true)

private fun readCheckpoint(source: RandomAccessSource, ctx: ExecutionContext, withOptimizer: Boolean): TrainingCheckpoint {
    val reader = openHeader(source)
    val metadata = reader.metadata
    val version = requireNotNull(metadata[VERSION]) {
        "This SafeTensors file is not a checkpoint of SKaiNET: it has no '$VERSION'. SafeTensorsParametersLoader reads the tensors of any file."
    }
    val number = requireNotNull(version.toIntOrNull()?.takeIf { it >= 1 }) { "The checkpoint has the format version '$version', which is not a version" }
    require(number <= FORMAT_VERSION) {
        "The checkpoint has format version $number, and this version of SKaiNET reads up to $FORMAT_VERSION. Use a newer SKaiNET."
    }

    val problems = ArrayList<String>()
    val epoch = metadata[EPOCH]?.toIntOrNull()?.takeIf { it >= 0 }
    if (epoch == null) problems += "the epoch is ${metadata[EPOCH]?.let { "'$it'" } ?: "missing"}"

    val entries = ArrayList<FileEntry>()
    val names = HashSet<String>()
    for (info in reader.tensors) {
        if (!names.add(info.name)) problems += "${info.name} is there twice"
        fileEntry(info, metadata, source.size, problems)?.let { entries += it }
    }
    for (key in metadata.keys) {
        if (key.startsWith(BUFFER) && key.removePrefix(BUFFER) !in names) problems += "${key.removePrefix(BUFFER)} is missing"
    }
    val type = metadata[OPTIMIZER_TYPE]
    if (type == null && entries.any { it.slot != null }) problems += "there are tensors of an optimizer, and '$OPTIMIZER_TYPE' is missing"
    val values = LinkedHashMap<String, Double>()
    val settings = LinkedHashMap<String, Double>()
    for ((key, value) in metadata) {
        if (!key.startsWith(OPTIMIZER) || key == OPTIMIZER_TYPE) continue
        val name = key.removePrefix(OPTIMIZER)
        val parsed = value.toDoubleOrNull()
        if (parsed == null) {
            problems += "'$key' is '$value', which is not a number"
        } else if (name.startsWith(SETTING)) {
            settings[name.removePrefix(SETTING)] = parsed
        } else {
            values[name] = parsed
        }
    }
    if (epoch == null || problems.isNotEmpty()) throw IllegalArgumentException(report("The checkpoint is damaged", problems))

    val parameters = LinkedHashMap<TensorId, Tensor<*, *>>()
    val buffers = LinkedHashMap<TensorId, Tensor<*, *>>()
    val slots = LinkedHashMap<TensorId, MutableMap<String, Tensor<*, *>>>()
    for (entry in entries) {
        if (entry.slot != null && !withOptimizer) continue
        val tensor = readStored(source, entry.offset, entry.type, entry.dtype, entry.shape, ctx)
        when {
            entry.slot != null -> slots.getOrPut(entry.id) { LinkedHashMap() }[entry.slot] = tensor
            entry.isBuffer -> buffers[entry.id] = tensor
            else -> parameters[entry.id] = tensor
        }
    }
    return TrainingCheckpoint(
        epoch = epoch,
        parameters = parameters,
        buffers = buffers,
        optimizer = if (type != null && withOptimizer) OptimizerState(type, values, slots, settings) else null,
        metadata = metadata.filterKeys { it.startsWith(USER) }.mapKeys { (key, _) -> key.removePrefix(USER) },
    )
}

/**
 * Saves [checkpoint] as the file [path], for example `"run.safetensors"`. A file that is already there is replaced.
 *
 * The checkpoint is first written to `<path>.tmp` and then renamed. If the program is stopped meanwhile, the previous
 * file is still complete. The directory must exist, and two programs must not save to the same [path] at once.
 *
 * ```kotlin
 * run.epochs(ctx, train, validation)
 *     .onEach { if (it.complete) saveCheckpoint("run.safetensors", run.checkpoint(it.epoch)) }
 *     .take(50)
 *     .toList()
 * ```
 *
 * @throws IllegalArgumentException if a tensor can't be stored, see [writeTo]
 * @throws UnsupportedOperationException in a browser, which has no files. Use [writeTo] there.
 */
public fun saveCheckpoint(path: String, checkpoint: TrainingCheckpoint) {
    val temporary = Path("$path.tmp")
    onFileSystem("writeTo") {
        try {
            SystemFileSystem.sink(temporary).buffered().use { checkpoint.writeTo(it) }
            replaceFile(temporary.toString(), path)
        } catch (e: Throwable) {
            try {
                SystemFileSystem.delete(temporary, mustExist = false)
            } catch (_: Throwable) {
                // The first error is the one to report.
            }
            throw e
        }
    }
}

/**
 * Reads the checkpoint in the file [path]. `run.restore(...)` puts it into a run.
 *
 * ```kotlin
 * val epoch = run.restore(loadCheckpoint("run.safetensors", ctx)).epoch
 * run.epochs(ctx, train, validation, firstEpoch = epoch + 1).take(50 - epoch).toList()
 * ```
 *
 * @throws IllegalArgumentException if the file is not a complete checkpoint or has a newer format, see [readCheckpoint]
 * @throws kotlinx.io.files.FileNotFoundException if there is no such file
 * @throws UnsupportedOperationException in a browser, which has no files. Use [readCheckpoint] there.
 */
public fun loadCheckpoint(path: String, ctx: ExecutionContext): TrainingCheckpoint =
    openFile(path).use { readCheckpoint(it, ctx) }

/**
 * Saves the weights and buffers of [model] as the file [path], to share a finished model. It is a checkpoint without
 * an optimizer, written like [saveCheckpoint] does.
 */
public fun <T : DType, V> saveWeights(path: String, model: Module<T, V>, metadata: Map<String, String> = emptyMap()) {
    saveCheckpoint(path, model.checkpoint(metadata = metadata))
}

/**
 * Puts the weights and buffers in the file [path] into [model]. The file can be one of [saveWeights] or of
 * [saveCheckpoint]; the state of an optimizer in it is not read.
 *
 * @throws IllegalArgumentException if the file is damaged or does not fit [model], which is then unchanged
 */
public fun <T : DType, V> loadWeights(path: String, model: Module<T, V>, ctx: ExecutionContext) {
    model.restore(openFile(path).use { readCheckpoint(it, ctx, withOptimizer = false) })
}

private class FileEntry(
    val id: TensorId,
    val slot: String?,
    val isBuffer: Boolean,
    val type: StoredType,
    val dtype: DType,
    val shape: Shape,
    val offset: Long,
)

/** What [info] describes, or `null` after its problems were added to [problems]. */
private fun fileEntry(info: StreamingSafeTensorInfo, metadata: Map<String, String>, fileSize: Long, problems: MutableList<String>): FileEntry? {
    val name = info.name
    val known = problems.size
    val type = StoredType.ofFile(info.dtype)
    if (type == null) problems += "$name is stored as ${info.dtype}, which a checkpoint can't hold"

    var dtype = type?.dtype
    metadata[DTYPE + name]?.let { wanted ->
        dtype = StoredType.ofFile(wanted)?.dtype
        if (type != null && dtype !in type.dtypes) problems += "$name is stored as ${info.dtype} and can't have the dtype '$wanted'"
    }

    var volume = 1L
    for (size in info.shape) {
        volume = if (size < 0 || size > Int.MAX_VALUE || (size > 0 && volume > Int.MAX_VALUE / size)) -1 else volume * size
        if (volume < 0) break
    }
    if (volume < 0) {
        problems += "$name has the shape ${info.shape}, which is not possible"
    } else if (type != null && info.sizeInBytes != volume * type.bytesPerElement) {
        problems += "$name has ${info.sizeInBytes} bytes, and its shape ${info.shape} needs ${volume * type.bytesPerElement}"
    }
    if (info.dataOffsetStart < 0 || info.absoluteDataOffset + info.sizeInBytes > fileSize) problems += "$name ends after the end of the file"

    var slot: String? = null
    var path = name
    if (name.startsWith(SLOT_TENSOR)) {
        val rest = name.removePrefix(SLOT_TENSOR)
        slot = rest.substringBefore('/', missingDelimiterValue = "")
        path = rest.substringAfter('/')
        if (slot.isEmpty()) problems += "$name does not name a tensor of an optimizer"
    }
    val id = try {
        TensorId.parse(path)
    } catch (_: IllegalArgumentException) {
        problems += "'$name' is not the name of a tensor in a model"
        null
    }
    if (problems.size > known || id == null || type == null) return null
    val shape = Shape(*IntArray(info.shape.size) { info.shape[it].toInt() })
    return FileEntry(id, slot, (BUFFER + name) in metadata, type, checkNotNull(dtype), shape, info.absoluteDataOffset)
}

/** The header of the file, with one kind of error for whatever is wrong with it. */
private fun openHeader(source: RandomAccessSource): StreamingSafeTensorsReader {
    require(source.size >= HEADER_SIZE_BYTES) { "This is not a SafeTensors file: it has only ${source.size} bytes" }
    val start = source.readAt(0, HEADER_SIZE_BYTES)
    val headerSize = start.foldRight(0L) { byte, size -> (size shl 8) or (byte.toLong() and 0xFF) }
    require(headerSize in 1..MAX_HEADER_SIZE && headerSize <= source.size - HEADER_SIZE_BYTES) {
        "This is not a complete SafeTensors file: it has ${source.size} bytes, and its first bytes announce a header of $headerSize"
    }
    return try {
        StreamingSafeTensorsReader.open(source)
    } catch (e: RuntimeException) {
        throw IllegalArgumentException("The header of the SafeTensors file can't be read: ${e.message}", e)
    }
}

private fun report(title: String, problems: List<String>): String =
    problems.joinToString(separator = "\n", prefix = "$title:\n") { "- $it" }

private fun openFile(path: String): RandomAccessSource =
    openRandomAccessSource(path) ?: onFileSystem("readCheckpoint") {
        // A target with files but without random access, or a file that is not there, which fails here with its name.
        SystemFileSystem.source(Path(path)).buffered().use { ByteArrayRandomAccessSource(it.readByteArray()) }
    }

/** Runs [block], which uses files. In a browser it fails with the name of the function to use [instead]. */
private inline fun <R> onFileSystem(instead: String, block: () -> R): R {
    if (!hasFileSystem()) throw UnsupportedOperationException("There are no files on this platform. Use $instead.")
    return block()
}

private fun hasFileSystem(): Boolean = try {
    SystemFileSystem.exists(Path("."))
    true
} catch (_: Throwable) {
    false
}

/** Puts the file [source] in the place of [target] in one step, so that there is a complete file at every moment. */
internal expect fun replaceFile(source: String, target: String)
