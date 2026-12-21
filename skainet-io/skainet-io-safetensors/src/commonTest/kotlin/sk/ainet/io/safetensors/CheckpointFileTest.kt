package sk.ainet.io.safetensors

import kotlinx.io.Buffer
import kotlinx.io.buffered
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem
import kotlinx.io.files.SystemTemporaryDirectory
import kotlinx.io.readByteArray
import kotlinx.io.writeString
import sk.ainet.context.ExecutionContext
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.io.ByteArrayRandomAccessSource
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.TrainingRunner
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.MSELoss
import sk.ainet.lang.nn.normalization.BatchNormalization
import sk.ainet.lang.nn.optim.ChangedSetting
import sk.ainet.lang.nn.optim.Optimizer
import sk.ainet.lang.nn.optim.OptimizerState
import sk.ainet.lang.nn.optim.adadelta
import sk.ainet.lang.nn.optim.adagrad
import sk.ainet.lang.nn.optim.adam
import sk.ainet.lang.nn.optim.adamax
import sk.ainet.lang.nn.optim.adamw
import sk.ainet.lang.nn.optim.clipGradNorm
import sk.ainet.lang.nn.optim.ftrl
import sk.ainet.lang.nn.optim.laprop
import sk.ainet.lang.nn.optim.rmsprop
import sk.ainet.lang.nn.optim.sgd
import sk.ainet.lang.nn.topology.collectParams
import sk.ainet.lang.nn.training.Batch
import sk.ainet.lang.nn.training.CheckpointContent
import sk.ainet.lang.nn.training.EpochReport
import sk.ainet.lang.nn.training.TrainingCheckpoint
import sk.ainet.lang.nn.training.checkpoint
import sk.ainet.lang.nn.training.epochs
import sk.ainet.lang.nn.training.evaluate
import sk.ainet.lang.nn.training.restore
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.TensorId
import sk.ainet.lang.tensor.data.Bf16DenseTensorData
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.data.Fp16DenseTensorData
import sk.ainet.lang.tensor.data.NarrowFloatInputMajorTensorData
import sk.ainet.lang.tensor.data.Q8_0Quantizer
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.types.BF16
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.lang.types.Int64
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.types.Int8
import kotlin.io.encoding.Base64
import kotlin.random.Random
import kotlin.reflect.KClass
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFails
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** Checkpoints as files (SKEEP-011). The comparisons are exact on purpose: nothing is converted. */
class CheckpointFileTest {

    private val ctx: DefaultGraphExecutionContext = run {
        val dataFactory = DenseTensorDataFactory()
        DefaultGraphExecutionContext(
            baseOps = DefaultCpuOps(dataFactory),
            phase = Phase.TRAIN,
            tensorDataFactory = dataFactory,
            createTapeFactory = { _ -> DefaultGradientTape(true) },
        )
    }

    private fun matrix(rows: Int, columns: Int, seed: Int): Tensor<FP32, Float> {
        val random = Random(seed)
        return ctx.fromFloatArray(Shape(rows, columns), FP32::class, FloatArray(rows * columns) { random.nextFloat() * 2 - 1 })
    }

    private val batches: List<Batch<FP32, Float>> = List(3) { matrix(4, 2, 10 + it) to matrix(4, 1, 20 + it) }

    private class Chain(override val modules: List<Module<FP32, Float>>) : Module<FP32, Float>() {
        override val name = "chain"
        override fun onForward(input: Tensor<FP32, Float>, ctx: ExecutionContext): Tensor<FP32, Float> =
            modules.fold(input) { x, layer -> layer.forward(x, ctx) }
    }

    /** Two models with another [seed] have the same layers and other weights. */
    private fun model(seed: Int): Module<FP32, Float> {
        val random = Random(seed)
        val mlp = sequential<FP32, Float>(ctx) {
            input(2)
            dense(4, "hidden") { weights { randn(std = 0.5f, random = random) } }
            activation { it.ops.tanh(it) }
            dense(1, "out") { weights { randn(std = 0.5f, random = random) } }
        }
        return Chain(listOf(BatchNormalization(numFeatures = 2, name = "norm"), mlp))
    }

    private fun runOf(model: Module<FP32, Float>, optimizer: Optimizer): TrainingRunner<FP32, Float> {
        model.collectParams().forEach(optimizer::addParameter)
        return training {
            model { model }
            loss { MSELoss() }
            optimizer { optimizer }
        }
    }

    private fun TrainingRunner<FP32, Float>.train(epochs: Int, firstEpoch: Int = 1): List<EpochReport> =
        epochs(ctx, batches, firstEpoch = firstEpoch).take(epochs).toList()

    private fun Module<*, *>.weights(): List<List<Float>> = collectParams().map { it.value.data.copyToFloatArray().toList() }

    private fun id(path: String) = TensorId.parse(path)

    private fun TrainingCheckpoint.toBytes(): ByteArray = Buffer().also { writeTo(it) }.readByteArray()

    private fun read(bytes: ByteArray): TrainingCheckpoint = readCheckpoint(ByteArrayRandomAccessSource(bytes), ctx)

    private val optimizers: Map<String, () -> Optimizer> = mapOf(
        "sgd" to { sgd(0.01) },
        "sgd with momentum" to { sgd(0.01, momentum = 0.9) },
        "adam" to { adam(0.05) },
        "adam with amsgrad" to { adam(0.05, amsgrad = true) },
        "adamw" to { adamw(0.05) },
        "rmsprop" to { rmsprop(0.01, momentum = 0.9) },
        "adagrad" to { adagrad(0.05) },
        "adadelta" to { adadelta() },
        "adamax" to { adamax(0.05) },
        "laprop" to { laprop(0.01) },
        "ftrl" to { ftrl(0.05, l1 = 0.001, l2 = 0.01) },
        "adam with a clipped norm" to { adam(0.05).clipGradNorm(0.5) },
    )

    @Test
    fun a_new_run_continues_from_a_file_as_if_it_had_not_stopped() {
        for ((name, newOptimizer) in optimizers) {
            val uninterrupted = runOf(model(1), newOptimizer())
            uninterrupted.train(10)
            val file = uninterrupted.checkpoint(10, metadata = mapOf("data" to "a \"quoted\"\nline, ü")).toBytes()
            val rest = uninterrupted.train(10, firstEpoch = 11)

            val checkpoint = read(file)
            assertEquals(mapOf("data" to "a \"quoted\"\nline, ü"), checkpoint.metadata)
            val resumed = runOf(model(2), newOptimizer())
            val report = resumed.restore(checkpoint)
            assertEquals(10, report.epoch)
            assertTrue(report.optimizerRestored)
            assertEquals(emptyList(), report.changedSettings, name)
            assertEquals(rest, resumed.train(10, firstEpoch = 11), "$name: reports")
            assertEquals(uninterrupted.model.weights(), resumed.model.weights(), "$name: weights")
        }
    }

    @Test
    fun a_changed_setting_is_reported_after_reading_a_file() {
        val source = runOf(model(1), adam(0.05))
        source.train(1)
        val report = runOf(model(2), adam(0.05, beta1 = 0.8)).restore(read(source.checkpoint(1).toBytes()))
        assertEquals(listOf(ChangedSetting("beta1", 0.9, 0.8)), report.changedSettings)
    }

    @Test
    fun weights_only_leave_the_optimizer_out() {
        val run = runOf(model(1), adam(0.05))
        run.train(1)
        val full = run.checkpoint(1).toBytes()
        val weights = run.checkpoint(1, CheckpointContent.WEIGHTS).toBytes()
        assertNotNull(read(full).optimizer)
        assertNull(read(weights).optimizer)
        assertTrue(weights.size < full.size)
    }

    @Test
    fun a_model_takes_the_weights_of_a_full_checkpoint_and_can_be_evaluated() {
        val trained = runOf(model(1), adam(0.05))
        trained.train(2)
        val fresh = model(2)
        fresh.restore(read(trained.checkpoint(2).toBytes()))
        assertEquals(trained.model.weights(), fresh.weights())
        assertEquals(trained.evaluate(ctx, batches), runOf(fresh, adam(0.05)).evaluate(ctx, batches))
    }

    @Test
    fun a_file_that_does_not_fit_leaves_the_model_unchanged() {
        val good = model(1).also { runOf(it, adam(0.05)).train(1) }.checkpoint()
        val bad = TrainingCheckpoint(1, good.parameters - id("model.norm.weight"), good.buffers - id("model.norm.running_var") + (id("model.x.y") to matrix(1, 1, 1)), null)
        val target = model(2).also { runOf(it, adam(0.05)).train(1) }
        val before = target.weights()
        val message = assertFailsWith<IllegalArgumentException> { target.restore(read(bad.toBytes())) }.message.orEmpty()
        assertTrue("model.norm.weight is missing" in message && "model.x.y is not a buffer" in message, message)
        assertEquals(before, target.weights())
    }

    @Suppress("UNCHECKED_CAST")
    private fun <T : DType> tensorOf(data: TensorData<*, *>, dtype: KClass<T>): Tensor<T, Float> = ctx.fromData(data as TensorData<T, Float>, dtype)

    private fun checkpointOf(vararg tensors: Pair<String, Tensor<*, *>>) =
        TrainingCheckpoint(1, tensors.associate { (name, tensor) -> id(name) to tensor }, emptyMap(), null)

    private fun infoOf(bytes: ByteArray) = StreamingSafeTensorsReader.open(ByteArrayRandomAccessSource(bytes))

    @Test
    fun every_form_of_tensor_is_read_back_as_it_was() {
        // A value that 16 bits can't hold, and the ones that are easily lost.
        val values = floatArrayOf(0.1f, -0f, Float.NaN, Float.NEGATIVE_INFINITY, Float.MIN_VALUE, 1e30f)
        val small = floatArrayOf(0.5f, -1f, 2.5f, -64f, 0f, 1f)
        val shape = Shape(2, 3)
        val bytes = checkpointOf(
            "m.fp32" to ctx.fromFloatArray<FP32, Float>(shape, FP32::class, values),
            "m.fp16" to ctx.fromFloatArray<FP16, Float>(shape, FP16::class, values),
            "m.bf16" to ctx.wrapFloatArray<BF16, Float>(shape, BF16::class, values),
            "m.packed_fp16" to tensorOf(Fp16DenseTensorData.fromFloatArray(shape, small), FP16::class),
            "m.packed_bf16" to tensorOf(Bf16DenseTensorData.fromFloatArray(shape, small), BF16::class),
            "m.packed_as_fp32" to tensorOf(Bf16DenseTensorData.fromFloatArray(shape, small), FP32::class),
            "m.input_major" to tensorOf(
                NarrowFloatInputMajorTensorData.fromRowMajor(shape, Bf16DenseTensorData.fromFloatArray(shape, small).packedData, sk.ainet.lang.types.Bf16Codec),
                FP32::class,
            ),
            "m.int32" to ctx.fromIntArray<Int32, Int>(Shape(3), Int32::class, intArrayOf(Int.MIN_VALUE, 0, 16777217)),
            "m.int8" to ctx.fromByteArray<Int8, Byte>(Shape(3), Int8::class, byteArrayOf(-128, 0, 127)),
            "m.scalar" to ctx.fromFloatArray<FP32, Float>(Shape(1), FP32::class, floatArrayOf(3f)),
        ).toBytes()

        val stored = infoOf(bytes).tensors.associate { it.name to it.dtype }
        assertEquals("F32", stored["m.bf16"], "the elements as they are stored, not rounded to the dtype")
        assertEquals("BF16", stored["m.packed_as_fp32"])

        val read = read(bytes).parameters
        fun bits(name: String) = read.getValue(id(name)).data.copyToFloatArray().map { it.toRawBits() }
        for (name in listOf("m.fp32", "m.fp16", "m.bf16")) assertEquals(values.map { it.toRawBits() }, bits(name), name)
        for (name in listOf("m.packed_fp16", "m.packed_bf16", "m.packed_as_fp32", "m.input_major")) {
            assertEquals(small.map { it.toRawBits() }, bits(name), name)
            assertEquals(2, read.getValue(id(name)).data.view!!.format.encoding.let { (it as sk.ainet.lang.tensor.storage.TensorEncoding.Dense).bytesPerElement })
        }
        assertEquals(
            listOf<KClass<*>>(FP32::class, FP16::class, BF16::class, FP16::class, BF16::class, FP32::class, FP32::class, Int32::class, Int8::class, FP32::class),
            read.values.map { it.dtype },
        )
        assertEquals(listOf<Any?>(Int.MIN_VALUE, 0, 16777217), List(3) { read.getValue(id("m.int32")).data.get(it) })
        assertEquals(listOf<Any?>((-128).toByte(), 0.toByte(), 127.toByte()), List(3) { read.getValue(id("m.int8")).data.get(it) })
        assertEquals(shape, read.getValue(id("m.fp32")).shape)
    }

    @Test
    fun an_int64_tensor_keeps_every_bit() {
        // Integers no float holds, and the two ends of the range.
        val values = longArrayOf(9_007_199_254_740_993L, -9_007_199_254_740_993L, Long.MIN_VALUE, Long.MAX_VALUE, 0L, 16_777_217L)
        // More than one chunk of 64 KiB, and not in the order of its storage.
        val many = LongArray(20_000) { it * 1_000_000_007L - 9_007_199_254_740_993L }
        val grid = ctx.fromLongArray(Shape(100, 200), many)
        val bytes = checkpointOf(
            "m.steps" to ctx.fromLongArray(Shape(2, 3), values),
            "m.many" to grid,
            "m.turned" to ctx.ops.transpose(grid),
        ).toBytes()

        assertEquals("I64", infoOf(bytes).tensors.first { it.name == "m.steps" }.dtype)
        val read = read(bytes).parameters
        @Suppress("UNCHECKED_CAST")
        fun longs(name: String) = (read.getValue(id(name)) as Tensor<Int64, Long>).also {
            assertEquals<Any>(Int64::class, it.dtype, name)
        }.toLongArray()
        assertContentEquals(values, longs("m.steps"))
        assertEquals(Shape(2, 3), read.getValue(id("m.steps")).shape)
        assertContentEquals(many, longs("m.many"))
        @Suppress("UNCHECKED_CAST")
        assertContentEquals((ctx.ops.transpose(grid) as Tensor<Int64, Long>).toLongArray(), longs("m.turned"))
    }

    @Test
    fun a_tensor_larger_than_one_chunk_keeps_every_value() {
        val values = FloatArray(40_000) { it.toFloat() }
        val read = read(checkpointOf("m.w" to ctx.fromFloatArray<FP32, Float>(Shape(200, 200), FP32::class, values)).toBytes())
        assertContentEquals(values, read.parameters.getValue(id("m.w")).data.copyToFloatArray())
    }

    @Test
    fun what_can_not_be_stored_is_refused_before_anything_is_written() {
        val quantized = tensorOf(Q8_0Quantizer.quantize(FloatArray(64) { it.toFloat() }, Shape(2, 32)), FP32::class)
        val bad = TrainingCheckpoint(
            epoch = 1,
            parameters = mapOf(id("m.q") to quantized, TensorId(listOf("m", "a..b"), "w") to matrix(1, 1, 1)) + model(1).checkpoint().parameters,
            buffers = mapOf(id("m.q") to matrix(1, 1, 1)),
            optimizer = OptimizerState("own", mapOf("type" to 1.0), mapOf(id("m.q") to mapOf("a/b" to matrix(1, 1, 1)))),
        )
        val sink = Buffer()
        val message = assertFailsWith<IllegalArgumentException> { bad.writeTo(sink) }.message.orEmpty()
        listOf("m.q is quantized (Q8_0)", "m.a..b.w can't be read back", "'type' has a reserved name", "'a/b' of m.q", "model.norm.weight has no values yet")
            .forEach { assertTrue(it in message, "'$it' in:\n$message") }
        assertEquals(0, sink.size)
    }

    /** A file with this header and [dataSize] bytes of data. */
    private fun file(header: String, dataSize: Int): ByteArray = Buffer().apply {
        val bytes = header.encodeToByteArray()
        for (i in 0 until 8) writeByte((bytes.size.toLong() shr (8 * i)).toByte())
        write(bytes)
        write(ByteArray(dataSize))
    }.readByteArray()

    private fun problemsOf(bytes: ByteArray): String = assertFailsWith<IllegalArgumentException> { read(bytes) }.message.orEmpty()

    @Test
    fun a_damaged_file_is_refused_with_every_problem() {
        val message = problemsOf(
            file(
                """{"__metadata__": {"skainet.checkpoint.version": "1", "skainet.checkpoint.epoch": "-3", "skainet.optimizer.lr": "fast",
                    "skainet.buffer.m.gone": "true", "skainet.dtype.m.int": "F32"},
                    "m.short": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]},
                    "m.long": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                    "m.odd": {"dtype": "U16", "shape": [1], "data_offsets": [0, 2]},
                    "m.int": {"dtype": "I32", "shape": [1], "data_offsets": [0, 4]},
                    "m.huge": {"dtype": "F32", "shape": [65536, 65536], "data_offsets": [0, 4]},
                    "m.int": {"dtype": "I32", "shape": [1], "data_offsets": [0, 4]},
                    "m..x": {"dtype": "I8", "shape": [1], "data_offsets": [0, 1]},
                    "optimizer/m": {"dtype": "I8", "shape": [1], "data_offsets": [0, 1]},
                    "optimizer/m/m.w": {"dtype": "I8", "shape": [1], "data_offsets": [0, 1]}}""",
                dataSize = 4,
            ),
        )
        listOf(
            "the epoch is '-3'", "'skainet.optimizer.lr' is 'fast'", "m.gone is missing", "m.short has 4 bytes",
            "m.long ends after the end of the file", "m.odd is stored as U16", "m.int is stored as I32 and can't have the dtype 'F32'",
            "m.huge has the shape", "m.int is there twice", "'m..x' is not the name", "optimizer/m does not name",
            "'skainet.optimizer.type' is missing",
        ).forEach { assertTrue(it in message, "'$it' in:\n$message") }
    }

    @Test
    fun a_file_cut_off_at_any_point_is_refused() {
        val run = runOf(model(1), adam(0.05))
        run.train(1)
        val file = run.checkpoint(1).toBytes()
        for (size in 0 until file.size step 13) problemsOf(file.copyOf(size))
        problemsOf(file.copyOf(file.size - 1))
    }

    @Test
    fun another_safetensors_file_and_a_newer_version_are_refused() {
        assertTrue("not a checkpoint of SKaiNET" in problemsOf(file("""{"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}""", 4)))
        val newer = problemsOf(file("""{"__metadata__": {"skainet.checkpoint.version": "2"}}""", 0))
        assertTrue("version 2" in newer && "up to 1" in newer, newer)
        assertTrue("'x'" in problemsOf(file("""{"__metadata__": {"skainet.checkpoint.version": "x"}}""", 0)))
        assertTrue("not a complete SafeTensors file" in problemsOf("This is a text and nothing else".encodeToByteArray()))
    }

    @Test
    fun an_entry_a_later_version_may_add_is_ignored() {
        val bytes = file("""{"__metadata__": {"skainet.checkpoint.version": "1", "skainet.checkpoint.epoch": "4", "skainet.new": "x", "other": "y"}}""", 0)
        val checkpoint = read(bytes)
        assertEquals(4, checkpoint.epoch)
        assertEquals(emptyMap(), checkpoint.metadata)
    }

    /**
     * A file of format version 1, frozen. If this test fails, released checkpoints can't be read any more: correct the
     * reader and leave the file alone.
     */
    @Test
    fun the_frozen_file_of_version_1_is_still_read() {
        val checkpoint = read(Base64.decode(VERSION_1))
        assertEquals(7, checkpoint.epoch)
        assertEquals(mapOf("note" to "frozen"), checkpoint.metadata)
        assertEquals(listOf("model.a.weight", "model.a.half"), checkpoint.parameters.keys.map { it.canonical })
        val weight = checkpoint.parameters.getValue(id("model.a.weight"))
        assertEquals(Shape(2, 3), weight.shape)
        assertEquals(bits(1f, 2f, 3f, 4f, 5f, 0.1f), bits(*weight.data.copyToFloatArray()))
        val half = checkpoint.parameters.getValue(id("model.a.half"))
        assertEquals<KClass<*>>(BF16::class, half.dtype)
        assertEquals(bits(0.1f), bits(*half.data.copyToFloatArray()))
        assertEquals(listOf(0.25f), checkpoint.buffers.getValue(id("model.a.running_mean")).data.copyToFloatArray().toList())
        val optimizer = checkNotNull(checkpoint.optimizer)
        assertEquals("adam", optimizer.type)
        assertEquals(mapOf("lr" to 0.05, "step" to 21.0), optimizer.values)
        assertEquals(mapOf("beta1" to 0.9), optimizer.settings)
        assertEquals(listOf(-1f), optimizer.slots.getValue(id("model.a.half")).getValue("m").data.copyToFloatArray().toList())
    }

    /** On JS a Float constant has more digits than 32 bits hold, so values are compared by their bits. */
    private fun bits(vararg values: Float): List<Int> = values.map { it.toRawBits() }

    private fun canUseFiles(): Boolean = try {
        val probe = Path(SystemTemporaryDirectory, "skainet-probe-${Random.nextInt().toUInt()}")
        SystemFileSystem.sink(probe).close()
        SystemFileSystem.delete(probe)
        true
    } catch (_: Throwable) {
        false
    }

    @Test
    fun files_are_saved_replaced_and_loaded() {
        if (!canUseFiles()) {
            assertFails { saveCheckpoint("run.safetensors", model(1).also { runOf(it, adam(0.05)).train(1) }.checkpoint()) }
            assertFails { loadCheckpoint("run.safetensors", ctx) }
            return
        }
        val directory = Path(SystemTemporaryDirectory, "skainet-checkpoint-${Random.nextInt().toUInt()}")
        SystemFileSystem.createDirectories(directory)
        try {
            val path = Path(directory, "run.safetensors").toString()
            val run = runOf(model(1), adam(0.05))
            run.train(1)
            saveCheckpoint(path, run.checkpoint(1))
            run.train(1, firstEpoch = 2)
            val second = run.checkpoint(2)
            saveCheckpoint(path, second)
            assertContentEquals(second.toBytes(), SystemFileSystem.source(Path(path)).buffered().use { it.readByteArray() })
            assertEquals(2, loadCheckpoint(path, ctx).epoch)

            // A save that fails leaves the old file and nothing else.
            val quantized = tensorOf(Q8_0Quantizer.quantize(FloatArray(32), Shape(1, 32)), FP32::class)
            assertFailsWith<IllegalArgumentException> { saveCheckpoint(path, checkpointOf("m.q" to quantized)) }
            assertEquals(2, loadCheckpoint(path, ctx).epoch)
            assertEquals(listOf("run.safetensors"), SystemFileSystem.list(directory).map { it.name })

            // What a program that was stopped while saving leaves behind.
            SystemFileSystem.sink(Path("$path.tmp")).buffered().use { it.writeString("half a file") }
            assertEquals(2, loadCheckpoint(path, ctx).epoch)
            saveCheckpoint(path, second)

            val fromRun = model(3)
            loadWeights(path, fromRun, ctx)
            assertEquals(run.model.weights(), fromRun.weights())
            val shared = Path(directory, "model.safetensors").toString()
            saveWeights(shared, run.model, mapOf("task" to "demo"))
            val fromWeights = model(4)
            loadWeights(shared, fromWeights, ctx)
            assertEquals(run.model.weights(), fromWeights.weights())
            assertEquals(mapOf("task" to "demo"), loadCheckpoint(shared, ctx).metadata)

            val missing = Path(directory, "missing.safetensors").toString()
            val error = assertFailsWith<kotlinx.io.IOException> { loadCheckpoint(missing, ctx) }
            assertTrue("missing.safetensors" in error.message.orEmpty(), "${error.message}")
            assertFalse(SystemFileSystem.exists(Path(missing)))
        } finally {
            SystemFileSystem.list(directory).forEach { SystemFileSystem.delete(it) }
            SystemFileSystem.delete(directory)
        }
    }

    private companion object {
        const val VERSION_1: String =
            "wgIAAAAAAAB7Il9fbWV0YWRhdGFfXyI6IHsic2thaW5ldC5jaGVja3BvaW50LnZlcnNpb24iOiAiMSIsICJza2FpbmV0LmNoZWNr" +
                "cG9pbnQuZXBvY2giOiAiNyIsICJza2FpbmV0LmJ1ZmZlci5tb2RlbC5hLnJ1bm5pbmdfbWVhbiI6ICJ0cnVlIiwgInNrYWluZXQu" +
                "b3B0aW1pemVyLnR5cGUiOiAiYWRhbSIsICJza2FpbmV0Lm9wdGltaXplci5sciI6ICIwLjA1IiwgInNrYWluZXQub3B0aW1pemVy" +
                "LnN0ZXAiOiAiMjEuMCIsICJza2FpbmV0Lm9wdGltaXplci5zZXR0aW5nLmJldGExIjogIjAuOSIsICJza2FpbmV0LmR0eXBlLm1v" +
                "ZGVsLmEuaGFsZiI6ICJCRjE2IiwgInNrYWluZXQuZHR5cGUub3B0aW1pemVyL20vbW9kZWwuYS5oYWxmIjogIkJGMTYiLCAidXNl" +
                "ci5ub3RlIjogImZyb3plbiJ9LCAibW9kZWwuYS53ZWlnaHQiOiB7ImR0eXBlIjogIkYzMiIsICJzaGFwZSI6IFsyLCAzXSwgImRh" +
                "dGFfb2Zmc2V0cyI6IFswLCAyNF19LCAibW9kZWwuYS5oYWxmIjogeyJkdHlwZSI6ICJGMzIiLCAic2hhcGUiOiBbMV0sICJkYXRh" +
                "X29mZnNldHMiOiBbMjQsIDI4XX0sICJtb2RlbC5hLnJ1bm5pbmdfbWVhbiI6IHsiZHR5cGUiOiAiRjMyIiwgInNoYXBlIjogWzFd" +
                "LCAiZGF0YV9vZmZzZXRzIjogWzI4LCAzMl19LCAib3B0aW1pemVyL20vbW9kZWwuYS5oYWxmIjogeyJkdHlwZSI6ICJGMzIiLCAi" +
                "c2hhcGUiOiBbMV0sICJkYXRhX29mZnNldHMiOiBbMzIsIDM2XX19AACAPwAAAEAAAEBAAACAQAAAoEDNzMw9zczMPQAAgD4AAIC/"
    }
}
