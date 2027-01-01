# Changelog

## [Unreleased]

### Added

- **Kernel annotations and a generated kernel catalog** (`skainet-lang-ksp-annotations`,
  `skainet-lang-ksp-processor`): `@Kernel` declares a compute kernel of a backend (a shader function, a SIMD routine,
  a library function) with what it computes, its unit of parallel work and its element types; `@UsesKernel` on a
  backend's operator names the kernels that compute it. `KernelDocProcessor` writes `kernels.json` from both: the
  catalog, who uses each kernel, and the kernels nothing uses. It reports a name that no `@Kernel` declares, and on
  request (`skainet.kernels.requireOperators`, `skainet.kernels.manifest`) an operator of a `@Backend` class without
  the annotation and a difference between the declared kernels and the ones in the sources. Source retention:
  nothing reaches a binary.

## [1.0.0-beta02] - 2026-12-30

Headline: **quantized GGUF models decode faster on the CPU, and a backend can keep state between forward steps.**
The native Q4_K, Q6_K and Q8_0 kernels have an AVX2 lane on x86-64, about twice the tokens per second on a
`Q4_K_M` file, and the Q4_K kernel is faster on ARM with dot-product instructions. `ResidentTensorOps` is a new
optional interface of a backend for tensors that live between steps in the memory it calculates in. A seeded model
with explicit initializers is reproducible, and an Android app can use `skainet-data-simple`. Nothing breaks
against 1.0.0-beta01.

### Added

- **A benchmark for the native Q4_K, Q6_K and Q8_0 kernels** (`engine-native-quant-matmul`): packed weights in GGUF
  file order with one and four threads, the path a mapped GGUF model decodes with. The existing `engine-q4-gemm`
  and `engine-q8-matmul` time the Panama and scalar kernels.
- **Resident tensors** (`skainet-lang-core`, `skainet-backend-cpu`; SKEEP-015, #1849): `ResidentTensorOps`, an
  optional interface of a backend beside `TensorOps`. A resident tensor lives between forward steps in the memory the
  backend calculates in, `writeSlice` writes one step into it, and `evaluate` runs deferred work at the end of a step.
  The CPU backend implements it with a heap array. It is `@InternalSkainetApi`, for backends and model libraries.

### Changed

- **`Q4_K_M` files decode more than twice as fast on x86-64** (`skainet-backend-native-cpu`). The native Q4_K, Q6_K and
  Q8_0 kernels have an AVX2 lane, chosen at run time; a processor without AVX2 and FMA keeps the code it had. On a
  Core i7-9750H, against 1.0.0-beta01: Qwen3-1.7B `Q4_K_M` 8.6 to 19 tokens per second, Qwen3.6-27B `Q4_K_M` 0.61 to
  1.44, Qwen3-1.7B `Q8_0` 10 to 13. They include a faster attention loop in SKaiNET-transformers.
  One thread of the kernel alone: Q4_K 3.8 times, Q6_K 4.7 times, Q8_0 1.7 times; with four threads memory is the limit.
- **The native Q4_K kernel is faster on ARM processors with dot-product instructions**
  (`skainet-backend-native-cpu`). It adds up the activations once per call, no longer once per row and block, and
  unpacks the block scales with vector instructions. On one Cortex-A55 core (Synaptics SL2619): 1.5 times as fast
  built with GCC 8.3, 1.28 times with Clang 19. Results are bit-identical.
- **Results of these kernels can move in the last digits.** Q4_K and Q6_K do the float operations of the portable code
  in the same order and give its bits when the same compiler builds both. Q8_0 adds in another order. Outputs stay
  within 1e-6 of the largest one, and where two tokens are almost equally likely the choice can change.
- **`skainet-backend-api` and `skainet-backend-cpu` use the default source set hierarchy of Kotlin Multiplatform**
  (#902, #1851). The hand-written `dependsOn` wiring is gone, and with it the build warning that the default
  hierarchy template was not applied. The published variants and dependencies are the same; the metadata now also
  has a `webMain` source set shared by JS and Wasm.
- **The architecture diagram shows the context deciding what runs** (docs, README). It no longer shows
  `ctx.ops.matmul(x, w)` and an `ExecutionContext` that hands out `TensorOps`: the code panel builds up from a tensor
  expression in `context(ctx) { }` to a model to a training run, the tensor is shown as data without operations,
  and each execution box names the context that gives it.

### Fixed

- **A failed dataset download in a browser says why** (#1842). `MNIST.loadTrain()` with its default addresses
  cannot work in a page: the server sends no `Access-Control-Allow-Origin` header, and the browser reports only
  "Failed to fetch". The MNIST and Fashion-MNIST loaders for Kotlin/JS and Kotlin/Wasm now name the address,
  the usual cause and the way out. The data-sources tutorial and the documentation of `MNIST` show the
  configuration with files served by the page itself.
- **An explicit `randn`, `uniform` or `randomInit` in a `weights { }` or `bias { }` block follows the seed**
  (#1843). They took `Random.Default` unless a random source was given, so a model like
  `dense(500) { weights { randn(std = 0.1f) } }` started with other weights on every run, also with
  `sequential(ctx, seed = 42)` or a seeded context. They now use the new `TensorCreationScope.defaultRandom`,
  which in a model follows the seed of the model, or of the context when the model has none. A random source
  that is given still wins, and outside a model the default stays `Random.Default`. The bias of a layer draws
  from another stream than its weights.
- **An Android app can use `skainet-data-simple`** (#1841). The module declared the Android namespace of
  `skainet-data-api`, `sk.ainet.core.api`, and the manifest merger refuses two libraries with one namespace, so
  an app with the MNIST loader did not build. The namespace is now `sk.ainet.data.simple`. The new task
  `checkAndroidNamespaces` fails when two modules share a namespace, and CI runs it.
- **`skainet-data-simple` passes on `skainet-data-api` and `skainet-lang-core`** (#1844). Its public API uses their
  types (`MNISTDataset` extends `Dataset`), but they were `implementation` dependencies, so code that used
  `MNISTDataset` did not compile until the build named `skainet-data-api` too.

- **SKaiNET-transformers builds against a local engine again** (`-PuseLocalSkainet=true`). This build now includes its
  `build-logic` inside `pluginManagement`, so its convention plugins no longer replace the published
  `sk.ainet.multiplatform` in a build that includes this one.

## [1.0.0-beta01] - 2026-12-25

Headline: **the first beta of SKaiNET Core.** Thirteen modules carry a promise from here on: a change that breaks
your code is announced by a deprecation warning one beta release before. Two opt-in annotations say what the
promise does not cover. Since 0.70.0 a tensor prints its values, a model prints its summary, a tensor gives its
statistics and a histogram, and a training run can report gradients, weights and the update ratio of chosen
layers while it runs. This release still has breaking changes against 0.70.0: `MLP` is `Sequential`,
`ActivationsWrapperModule` is `Activation`, `pprint()` is removed, and API that nothing used is gone.

### Beta

This is the first beta of SKaiNET Core. **What beta promises:** in a module named as beta, a change that breaks
your code is announced by a deprecation warning at least one beta release before. The promise covers source,
binary and behaviour (the same call gives the same result, within the documented tolerance).

- **Beta:** `skainet-lang-core`, `skainet-lang-models`, `skainet-lang-dag`, `skainet-backend-cpu`,
  `skainet-compile-core`, `-dag`, `-hlo`, `-opt`, `skainet-io-core`, `skainet-pipeline`, `skainet-frontend-core`,
  `-text`, `skainet-model-identity`. The build checks an API dump of each.
- **Alpha:** every other published module, the loaders for GGUF, ONNX and SafeTensors included. They move to
  beta when they have an API dump.
- **Outside the promise, inside a beta module:** what is marked `@InternalSkainetApi` or
  `@ExperimentalSkainetApi`.
- **How to get it:** by its full version. A version range or an update bot does not choose a pre-release.

**Planned before 1.0.0**, each with a deprecation first where it changes a beta API:

- `model.summary(input)` with the input and output shape of every layer replaces `Module.describe` (#1822).
- The Java entry point and the how-to page for the watch of a training run; the outputs of layers in the
  watch (#1826).
- API dumps for the alpha modules that are meant to become beta.
- The classes of the network DSL that end in `Impl` leave the public API.

### Removed

- **API that nothing outside `skainet-lang-core` used** (first step of the API review for the beta, #1820). Removed
  without a deprecation, as every change before the first beta:
  - `QuantizedMatmul`, `TernaryMatmul` and the extensions `matmulQ8_0`, `matmulQ4_K`, `matmulTernary`, deprecated
    since SKEEP-003. `ctx.ops.matmul(input, weight)` chooses the kernel for a packed weight from its view. The
    scalar loops live on as a reference in the tests of `skainet-backend-cpu`.
  - The packages `sk.ainet.benchmark` and `sk.ainet.lang.tensor.benchmark`: a benchmark DSL that nothing ran,
    tests included. The benchmarks of the project are the JMH and Wasm harnesses under `skainet-backends/benchmarks`.
  - `sk.ainet.lang.utils.table`, the text table behind `Module.describe`, is internal now.

### Changed

- **Two opt-in annotations say what the compatibility promise of the beta does not cover** (`skainet-lang-core`,
  #1820). `@InternalSkainetApi` marks the API that the modules of SKaiNET share: `sk.ainet.lang.memory`,
  `.memory.plan`, `.memory.trace`, `sk.ainet.lang.tensor.storage` and `sk.ainet.lang.tensor.scratch`.
  `@ExperimentalSkainetApi` marks API that is meant for users and not settled: `Module.describe`, which
  `summary(input)` will replace (#1822), `TensorEncoding`, `MemoryTracker`, `TraceEvent` and `RecordingTraceSink`. **What you see:** a compiler warning where your
  code uses one of them, and nothing else: no call changes. A library on top of SKaiNET that uses the shared API,
  such as a backend or a loader, adds `compilerOptions.optIn.add("sk.ainet.InternalSkainetApi")` to its build.
  The API dump of `skainet-lang-core` no longer lists what is marked internal: 722 to 585 public types.
- **Breaking: `MLP` is `Sequential`, `ActivationsWrapperModule` is `Activation`, and `pprint()` is removed**
  (`skainet-lang-core`, #1822): the class that `sequential { }` and `stage { }` build holds any layers, not only
  those of a multilayer perceptron, and is now called what it is. `Activation` has a new optional `function`
  that names the function for `summary()` and `toString()`; the Java `SequentialModelBuilder` sets it, so its
  layers print as `Activation(function=relu)`. `Tensor.pprint()` and `TensorData.pprint()` printed every element
  unaligned; use `tensor.pretty()`, or `println(tensor)`. To print every element of a large tensor:
  `tensor.pretty(TensorPrintOptions(threshold = Int.MAX_VALUE))`. There are no deprecated aliases. The name of
  the root of a `sequential { }` model stays `MLP`, so tensor names in saved checkpoints do not change.

### Added

- **A training run reports what the model looks like, for a live view** (`skainet-lang-core`, #1826):
  `run.stepFlow(ctx, data, watch = Watch(model.select(".block"), every = 10))` and
  `run.steps(ctx, data, watch)` fill the new `StepReport.watched` with one `WatchedParameter` for each parameter
  of the chosen layers: the statistics of its gradient (the one the update of the step used), of its weights
  after the update, and the update ratio, which is the size of the change divided by the size of the parameter.
  `histogramBuckets` adds a histogram of both. `Watch.all(model)` watches every layer with parameters. A report
  holds numbers and no tensor. `stopWhen("a value is not finite") { r -> r.watched.any { !it.isFinite } }` ends a
  run at the step where it goes wrong. Gradients could not be seen from outside a step before: the step clears
  them before it reports. A step that is not watched costs what it cost.
- **`tensor.histogram(buckets)`** (`skainet-lang-core`, #1826): the values of a tensor counted into buckets of
  equal width, as `numpy.histogram` does: `edges` and `counts` to draw, and the counts of values that are not a
  number, infinite, or outside a given `range`. `println(histogram)` prints one line with a bar for each bucket.
- **`tensor.stats()`** (`skainet-lang-core`, #1822): minimum, maximum, mean and standard deviation of a tensor,
  and how many of its values are not a number or infinite. `stats().isFinite` answers the first question when a
  loss turns to NaN. It prints as one line: `count=8 min=2.0000 max=9.0000 mean=5.0000 std=2.0000`. It reads
  every element, so it is a call of its own and not part of `toString()`.
- **Reference page "Stability levels and project status"** (docs, #1820): the two scales that say how mature
  something is. A project status for a repository (official, incubator, research, obsolete) with the conditions for
  entering the incubator and for leaving it, and a stability level for a module or API (experimental, alpha, beta,
  stable) with what each promises, how a level is shown (module table, opt-in annotation, API dump, version name),
  the deprecation cycle and the release names of the beta line (`1.0.0-beta01`). The scales follow JetBrains; the
  page lists what is the same and what differs. SKaiNET-labs is an incubator project under these rules.
- **`println(tensor)` shows the values, and `model.summary()` shows the model** (`skainet-lang-core`, #1822): a tensor
  prints its type and shape and then its values in aligned columns, as NumPy and PyTorch do. A tensor with more
  than 1,000 elements shows its edges only, so a weight with millions of values prints in a few lines and reads
  only those. `tensor.pretty(TensorPrintOptions(precision, threshold, edgeItems, lineWidth, header))` sets the
  form for one call and `TensorPrintOptions.default` for all. Before, `println(tensor)` printed a class name and
  an address. `model.summary()` prints the tree of layers with each layer's settings and parameter count, folds
  layers built alike into one line (`3 x Linear(in=8, out=8, bias=true)`) and ends with the totals; it needs no
  input shape and no forward pass. A layer names its settings with the new `ModuleNode.attributes`; `Linear`
  (which now has `inFeatures` and `outFeatures` as properties), the convolutions, the normalizations, `Dropout`,
  `Flatten`, the 2-D pools, `Upsample2d`, `Lstm`, `Gru`, `LeakyReLU` and `Softmax` do. `toString()` of a module
  is one line with type, name and settings.
- **Explanation page "How broadcasting works"** (docs, `skainet-docs-samples`): how an elementwise operation on
  tensors of different shapes is computed. The shape rule, strides that are 0 where an operand broadcasts, the walk
  over the rows of the result with one offset per operand, the loops for the equal, one-value and bias cases, the
  paths of `Int64`, `Bool` and the other element types, the gradient summed back to the shape of the operand, and
  `stablehlo.broadcast_in_dim` in the compiled form. With a figure for light and dark themes. The examples are
  compiled and run by `skainet-docs-samples` (`Broadcasting.kt`), and a test keeps the StableHLO module on the page
  in step with the converter.

### Fixed

- **CI pulls the Node and the Python base image from `mirror.gcr.io`** (#1680). The public registry of AWS answered
  the runners of GitHub with `toomanyrequests: Data limit exceeded`, which failed the docs build and the
  ground-truth job. The digests are the same, so the images are the same.
- **A context wrapper passes on everything it does not change, and a rebuilt wrapper keeps what it changed**
  (`skainet-lang-core`): the context of `train(ctx) { }`, `eval(ctx) { }` and `withPhase` did not pass on
  `scratch` and `memoryTracker`, and ignored `withTensorDataFactory`. `withSeed` on the context of
  `withSchedule { }` gave a context without the schedule, and `withSeed`, `withSchedule` and
  `withTensorDataFactory` on the context of `forwardScope { }` gave one without the scope.
  `PhasedExecutionContext` now delegates to its base, so a member added to `ExecutionContext` is passed on
  without a change here, and a test walks every wrapper of the core.

## [0.70.0] - 2026-12-24

Headline: **the execution context decides what runs.** A tensor no longer carries operations: it is data, type,
shape, id and gradient state, and `a + b` runs on the context in scope, through a Kotlin context parameter. The
execution contexts are named by role: `CpuExecutionContext` calculates, `RecordingExecutionContext` records, and
`cpu.forTraining()`, `cpu.forExport()` and `cpu.recording()` create a recording context from a backend context.
The training run is also a `Flow`, so an app with a user interface stays responsive while a model trains, and Java
gets `TrainingLoop.fitAsync(...)`. On Android the JNI provider carries the fused FP32 kernels for softmax,
normalization, attention, convolution and GELU. `Int32` tensors compute on their arrays. The docs have the tutorial
"Train MNIST in five minutes" and the explanation pages "Execution contexts", "Data, operations and the execution
context" and "Integer tensors".
**This release has breaking changes, without a deprecation release**: the context classes have new names and the
old entry points are gone, `Tensor.ops`, `bind(ctx)` and `withOps` are removed, `optimizer.step()` takes the
context, the Java functions of `TensorJavaOps` take the context as first argument, and `skainet-lang-core` depends
on `kotlinx-coroutines-core`. The entries below give the migration.

### Changed

- **Breaking: the execution contexts are named by role, and verbs create a recording context** (`skainet-lang-core`,
  `skainet-backend-cpu`, `skainet-compile-dag`, SKEEP-013, #1808): a class name now says whether a context
  calculates, records, wraps another context or does not calculate. There are no deprecated aliases: code that uses
  an old name does not compile. Old name, then new name:
  - `DirectCpuExecutionContext` is `CpuExecutionContext`. It has **no `phase` parameter** and is always in the
    evaluation phase; `create(phase)` is gone. To train, use `cpu.forTraining()`. For dropout without gradients, use
    `cpu.withPhase(Phase.TRAIN)` or `train(cpu) { }`.
  - `DefaultGraphExecutionContext` is `RecordingExecutionContext`. Its constructor is internal.
  - `GraphExecutionContextSettings` is `RecordingSettings`.
  - `cpu.forkGraphExecutionContext(Phase.TRAIN)` and `DefaultGraphExecutionContext.training(cpu, seed)` are
    `cpu.forTraining(seed)`: training phase and gradient tape in one call.
  - `DefaultGraphExecutionContext.graph(cpu.ops)` and `.tapeAndGraph(cpu.ops)` are `cpu.forExport()` or
    `cpu.forExport(graph)`.
  - `DefaultGraphExecutionContext.tape(cpu.ops)`, `.eager(cpu.ops)`, the constructor and
    `cpu.forkGraphExecutionContext(Phase.EVAL)` are `cpu.recording()`.
  - `DefaultGraphExecutionContext()` and the companion functions without operations are
    `RecordingExecutionContext.symbolic()`. Such a context records shapes and types and calculates nothing; the
    name now says so, and no other call creates one.
  - The interface `GraphExecutionContext` is removed. Its members are on `RecordingExecutionContext`; code that
    needs gradients asks for `TrainingExecutionContext`.
  - `DefaultDataExecutionContext` is `DataOnlyExecutionContext`.
  - `NeuralNetworkExecutionContext` and `DefaultNeuralNetworkExecutionContext` are one class, `DefinitionContext`.
  - `PhaseOverridingExecutionContext` is `PhasedExecutionContext`. New beside `train { }` and `eval { }`:
    `ctx.withPhase(phase)`.
  - Java: `Training.context(cpu)` and `Training.context(cpu, seed)` are `RecordingExecutionContext.forTraining(cpu)`
    and `forTraining(cpu, seed)`; the class `sk.ainet.java.Training` is removed. New statics:
    `RecordingExecutionContext.forExport(cpu)`, `recording(cpu)` and `symbolic()`. `SKaiNET.context()` is unchanged.

  The verbs take the whole context where the old calls took `cpu.ops`, so the seed, the tensor storage and the
  schedule of the CPU context come along. To migrate: the page "Migrate to the new execution context names" has
  the full table and a script for the plain renames.

- **Breaking: a tensor has no operations; the execution context in scope decides what runs** (all modules,
  SKEEP-014, #1812): `Tensor.ops` is removed, and with it `OpsBoundTensor`, `withOps`, `bind(ctx)` and
  `VoidOpsTensor`. A tensor is data, type, shape, id and gradient state. The operators and the tensor functions
  (`+`, `matmul`, `relu`, `sum`, ...) take the context from the scope, through a Kotlin context parameter. Before,
  `a + b` ran on the operations of `a`: with tensors from two contexts `a + b` was recorded and `b + a` silently
  was not. Now both run on the context in scope. There is no deprecation period. To migrate:

  | Before | After |
  |---|---|
  | `a + b`, `x.relu()` in your own code | `context(ctx) { a + b }`, or `ctx.ops.add(a, b)` |
  | `a + b` inside `ctx.record { }`, `train(ctx) { }`, `eval(ctx) { }`, `skainet(ctx) { }`, `computation(ctx) { }`, `withSchedule { }`, `forwardScope { }` | unchanged: the block has its context in scope |
  | `activation { it.tanh() }` and the other lambdas of the model DSL | unchanged: they run in the context of `forward` |
  | `x.ops.matmul(x, y)` | `ctx.ops.matmul(x, y)` |
  | a function of your own that computes with tensors | declare `context(ctx: ExecutionContext)` on it |
  | `x.bind(ctx)`, `x.withOps(ops)` | delete the call |
  | `OpsBoundTensor.fromData(data, dtype, ops)`, `VoidOpsTensor(data, dtype)` | `DataTensor(data, dtype)`, or `ctx.fromData(data, dtype)` |
  | `optimizer.step()` | `optimizer.step(ctx)` |
  | `tensor.accumulateGrad(g)` | `tensor.accumulateGrad(g, ctx.ops)` |
  | `class MyTensor : Tensor { override val ops ... }` | remove the member |
  | Java: `TensorJavaOps.add(a, b)` | `TensorJavaOps.add(ctx, a, b)` |

  A tape of `DefaultExecutionTape` computes on the operations of the context that started it; one that no context
  started has none. `BatchNormalization` keeps its running variance in shape (C). The generated tracing wrapper
  (`KspTensorOps`) returns the results of the wrapped operations as they are. The explanation page "Data, operations
  and the execution context" states the rule.

### Added

- **The execution context as a core concept in the docs** (docs, #1808): the explanation page "Execution contexts"
  (the eight things a context decides, the context types and their responsibilities, the three jobs of recording,
  phase and recording as two switches, the naming rule, the layers, one context for one run) with four figures;
  the how-to pages "Choose an execution context" (the one call for each task, in Kotlin and in Java) and "Migrate
  to the new execution context names"; SKEEP-013; and an entry on the docs homepage, in the README and in the
  concepts section of the architecture page. `ExecutionContextPageTest` fails when the explanation page does not
  name a public context type.
- **The training run as a flow, for apps with a user interface** (`skainet-lang-core`, #1682):
  `run.epochFlow(ctx, train, validation)` gives the reports of `run.epochs(...)` as a `Flow` and gives way after
  every training step and every validation batch, so a chart, a progress bar and a cancel button keep working while
  a model trains; in a browser, where training shares one thread with the page, the page stays responsive.
  Cancelling the collecting coroutine ends the run after the step that is running. With it come
  `run.stepFlow(...)`, `Flow<StepReport>.epochs { }` with a block that may suspend, `stopWhen` and
  `untilNoImprovement` for a flow, and `run.evaluateYielding(...)`. From Java,
  `TrainingLoop.fitAsync(...)` returns a `CompletableFuture<List<EpochReport>>`, reports every epoch to a
  `Consumer`, and ends the run when the future is cancelled. `skainet-lang-core` now depends on
  `kotlinx-coroutines-core` (API); SKEEP-010 has an amendment that says why. The how-to page "Train a model and
  decide when to stop" has the section "Training beside a user interface".
- **Tutorial "Train MNIST in five minutes"** (docs): a new Kotlin project of three files that downloads MNIST, trains
  a `784 -> 128 -> 10` network for two epochs and reaches 96 % test accuracy. The page gives the whole build file and
  the whole `Main.kt`; its blocks are parts of `MnistFiveMinutes.kt` in `skainet-docs-samples`, which the build
  compiles and trains on generated images, without the download. The project was run from the page against a
  local build of these sources.
- **Fused FP32 kernels on Android** (`skainet-backend-jni-cpu`, #1276): the JNI provider now carries the kernels of
  `f32_fused.c`, `f32_conv.c` and `f32_ops.c` that the JVM binds through FFM and Kotlin/Native through cinterop:
  softmax and log-softmax over the last dimension, layer norm and RMS norm, scaled dot-product attention with its
  masks, `conv1d` / `conv2d` / `conv3d`, and GELU in both forms. The ops class of the CPU backend asks the provider
  for them, so an app that has `skainet-backend-jni-cpu` on its classpath uses them without a change. The arrays
  are pinned and read in place. Measured on an arm64 emulator with 4 cores (Android 12, Apple M4 Pro host) on the
  shapes of a whisper-tiny encoder, Kotlin loop against kernel: attention `[1, 6, 1500, 64]` 1034 ms to 52 ms, the
  two convolutions of the stem 92 ms to 2.8 ms and 270 ms to 5.6 ms, softmax `[1500, 1500]` 12.8 ms to 1.1 ms,
  GELU `[1500, 1536]` 32 ms to 6.9 ms (tanh form) and 26 ms to 4.8 ms (erf form); layer norm `[1500, 384]` takes
  0.2 ms. Results agree with the Kotlin loops to below 1e-6 of the size of the result (`JniFusedKernelParityTest`,
  on device); they are not bit-identical, since the kernels sum in four lanes.
- **`Fp32GeluKernel` and `KernelProvider.geluFp32()`** (`skainet-backend-api`, #1276): a provider can carry GELU
  for dense FP32. The common ops class uses it from 4096 elements on. Only the JNI provider has one so far.
- **Int32 tensors compute on their `IntArray`** (`skainet-backend-cpu`, #1767): `add`, `subtract`, `multiply` and
  `divide` of two `Int32` tensors, with any broadcast, run one loop over the arrays, and `reshape`, `transpose`,
  `permute`, `concat`, `split`, `narrow`, `indexSelect` and `gatherNd` copy blocks of them, as they already did
  for `Int64`. Before, an `Int32` tensor went element by element through the boxed path. `unfold` gets the array
  walk for `Int64` and `Int32`; it had one for floats only. Measured on a million elements, old path against new
  (Apple M4 Pro): on the JVM `add` 73 ms to 0.3 ms, `indexSelect` of rows 20 ms to 0.2 ms, `concat` 80 ms to
  0.3 ms, `unfold` of `Int64` 92 ms to 2.5 ms; on Wasm (Node and Chrome) `add` 102 ms to 1.2 ms, `transpose`
  41 ms to 0.9 ms, `unfold` 125 ms to 2 ms; on macOS native (debug binary) `add` 785 ms to 4.7 ms, `reshape`
  425 ms to 0.2 ms. In the browser as JavaScript an `Int32` `add` takes 0.7 ms.
- **Integer tensors that are never read take no memory** (`skainet-lang-core`, #1767): `LazyZeroLongArrayTensorData`
  is the `Int64` form of the lazy zeros floats and `Int32` already had, and `DenseTensorDataFactory.placeholder`
  returns it. The `Int64` result of an operation on a tape, such as the positions of an `argMax`, allocated its
  whole `LongArray` before, 8 bytes per element; now the array is allocated on the first read.
- **Explanation page "Integer tensors"** (docs, #1767): why integers are not stored as floats, the two widths,
  overflow, division, the conversion rules, and one index computation run eagerly, compiled to StableHLO (the
  module on the page is the one the sample emits, and it was run with IREE) and imported from ONNX.

### Fixed

- **`convert` to `Int8` keeps the low 8 bits** (`skainet-backend-cpu`, #1767): a value outside the range of 8 bits was
  stored as it was, so a tensor tagged `Int8` could hold 128 or 300. It now wraps as a conversion to `Int32`
  does: 128 becomes -128, 300 becomes 44. Found while writing the conversion tests between `Int64` and `Int8`.
- **The typed loops of the arithmetic no longer slow each other down on WebAssembly** (`skainet-backend-cpu`, #1767):
  the float, `Int64` and `Int32` loops of `add`, `subtract`, `multiply` and `divide` were inlined into one function,
  and a Wasm engine optimized only the loop that ran first; the element type used second was about three times
  slower (4.2 ms against 1.2 ms for a million elements on Node). Each loop is a function of its own now, as are
  the integer loops of `transpose`, `permute` and `unfold`.

## [0.69.0] - 2026-12-23

Headline: **a core without use-case code, and much more of ONNX.** Image code moved to SKaiNET-vision and the audio
value types to SKaiNET-audio; the C and Minerva exporters moved to SKaiNET-labs. The ONNX importer reads 94
operators where it read 57, imports networks exported from PyTorch, and is checked against ONNX Runtime. `Bool` is a
new element type with comparisons, logic and `where`; `Int64` tensors hold exact integers and are read from and
written to files. New operations for detection models (`topK`, `gatherNd`, `gatherElements`, `scatterNd`,
`nonMaxSuppression`, `roiAlign`) come with gradients and StableHLO export. Training has checkpoints in memory and as
files, seeds for initial weights, and forward hooks that intervene; layers are found by role and name with
`model.select(...)`. On Kotlin/Native the operations use the C kernels of a registered provider for matrix products,
softmax, normalization, attention and convolution. Files written by `GGUFWriter` now follow the dimension order of
the format. The build uses Kotlin 2.5.0, so a Kotlin/Native consumer needs a compiler of that version or later.
**This release has breaking changes**: the modules `skainet-io-image`, `skainet-data-media`, `skainet-compile-c` and
`skainet-compile-minerva` are gone without a deprecation release, `TensorOps.argMax` returns `Int64` indices,
`TensorOps` and `DType` have new members, layers start with Glorot uniform weights, and a repeated layer name within
a block is an error. The entries below give the migration.

### Added

- **ONNX: `Round`, `ArgMin`, `ReduceProd`, `CumSum` and `Mod` are checked against ONNX Runtime**
  (`skainet-io-onnx`). Suite TS-023 of `skainet-ground-truth` has 42 cases for them (UC-018), 467
  in all, and the importer gives the result of ONNX Runtime for each: halves of both signs for
  `Round`, the first of equal values for `ArgMin`, zeros and int64 products beyond a float64
  for `ReduceProd`, int64 sums for `CumSum`, every pair of signs with and without `fmod` for
  `Mod`. Three cases are refused at import with the reason, as documented: `ArgMin` with
  `select_last_index`, `CumSum` with `reverse` and with `exclusive`. 87 of the 94 operators
  have a reference case now; the other seven are computed at import or not run by ONNX Runtime.
  One thing the cases showed about the reference: with `fmod`, ONNX Runtime computes an integer
  remainder in float64, so `(2^53 + 1) mod 2` is 0 there and 1 in SKaiNET, which keeps the integers.
- **Softmax, normalization and attention kernels on Kotlin/Native** (`skainet-backend-native-cpu`, #910): the
  provider `NativeKnKernelProvider` now carries the fused row kernels of `f32_fused.c` and the direct `x · Wᵀ`
  kernel, the same C routines the JVM provider binds through FFM: `NativeKnFp32SoftmaxKernel`,
  `NativeKnFp32NormKernel` (layer norm and RMS norm), `NativeKnFp32AttentionKernel` and
  `NativeKnFp32MatmulWtKernel`. The arrays are pinned and read in place, so a call copies nothing.
- **Operations on native targets use the kernels of a registered provider** (`skainet-backend-cpu`, #910): the
  common ops class asks the kernel registry for softmax and log-softmax over the last dimension, attention, dense
  matmul and `x · Wᵀ`, and offers layer norm and RMS norm through the `FusedNormOps` hook. On Linux native targets
  that is every one of them after `installNativeKernels()`; on Apple targets softmax, the normalizations and
  attention (dense matmul stays with Accelerate). Without a provider above the scalar one nothing changes, and
  the JVM and the browser tier keep their own paths. Measured with a release binary on an Apple M4 Pro, common
  loop against kernel: attention with 8 heads over 1500 positions 1726 ms to 59 ms, `x · Wᵀ` of 1500×512 by
  2048×512 221 ms to 10 ms, matmul 512×512 72 ms to 0.7 ms, softmax 1500×1500 4.6 ms to 0.9 ms. The kernels run
  on several threads, the loops on one.
- **A convolution kernel for native targets** (`skainet-backend-api`, `skainet-backend-native-cpu`,
  `skainet-backend-cpu`, #910): `KernelProvider.convFp32()` returns an `Fp32ConvKernel`, one routine for conv1d,
  conv2d and conv3d over three spatial dimensions, with groups, stride, padding, dilation and bias. The cinterop
  provider on Kotlin/Native has it (`NativeKnFp32ConvKernel`, the C routine `skainet_f32_conv`), and the common ops
  class asks for it for dense FP32 operands. The new function has a default that returns `null`, so a provider
  outside this repository needs no change. Measured as above: the first two convolutions of the Whisper base
  encoder, 80 to 512 channels over 3000 frames 195 ms to 3.2 ms, and 512 to 512 with stride 2 613 ms to 8.1 ms.

- **Layers are found by role and name** (`skainet-lang-core`, SKEEP-012, #1688): `model.select(".block[0] .norm")`
  gives the normalization layers of the first block as a list of `SelectedLayer` (path and module). A step that starts
  with a dot is a role and is found at any depth; any other step is a path, with `/` between levels; `[0]` and `[0..3]`
  count within each result of the step before. Nothing found is an `IllegalArgumentException` that names the failing
  step and, for a role no layer has, lists the roles of the model; `selectOrEmpty` returns an empty list. `ModuleNode`
  has `roles`, empty unless said: the three normalization layers have `norm`, and `stage(id, roles = setOf(...))` gives
  roles to a block (also `stage(id, dtype, roles)`). `forwardHooks` takes a selection in `observe` and `replace` and
  recognizes the layers themselves, so `bindPaths` is not needed for it. New how-to page "Find layers in a model".
  A class that implements `NeuralNetworkDsl` or `ForwardHooksBuilder` outside this repository has to add the new
  members.
- **What ONNX support means, in the docs**: the page "How SKaiNET imports ONNX" has a section "How far the
  coverage goes". It states what the importer holds to (opsets 13 to 20, the operators of the reference list
  within their limits, a refusal that names operator and node for everything else), that the list grows when a
  model is refused and not to complete the standard's list, and that language models come as GGUF or
  SafeTensors through `SKaiNET-transformers` and not as ONNX.
- **`remainder` and `fmod`** (#1788): the remainder of a division in its two forms, element-wise with the
  broadcasting of `divide`. `remainder` has the sign of the divisor (Python's `%`, `torch.remainder`:
  `remainder(-7, 3) = 2`), `fmod` that of the dividend (C's `fmod`: `fmod(-7, 3) = -1`). A float divisor of
  zero gives `NaN`; Int32 and Int64 are computed in integers, and an integer divisor of zero gives the
  dividend. `TensorOps`, `Tensor.remainder()` / `Tensor.fmod()`, `TensorJavaOps`; both run in a `dag { }`,
  record on the tapes and are differentiable (1 for the dividend, minus the whole quotient for the divisor).
  StableHLO: `fmod` is `stablehlo.remainder`, `remainder` adds the divisor where the signs differ; the node
  name `remainder`, which no operation produced before, no longer exports as the plain `stablehlo.remainder`.
  ONNX `Mod` imports to one or the other by its `fmod` attribute (the importer now reads 94 operators).
  The float kernel gives the bits of Kotlin's `%` without calling it: one million pairs take 2 to 3.5 ms on
  the JVM and 3.7 ms on WASI, where `%` takes 10 ms and 20 ms; Apple targets use vForce (`fmod` 0.7 ms).
- **`cumSum`** (#1790): the running sum along a dimension, `cumSum([1, 2, 3, 4]) = [1, 3, 6, 10]`, with the shape
  of the input. Int32 and Int64 are summed as integers; floats are summed in order, one running value for each
  line, so every platform gives the same bits. `TensorOps.cumSum`, `Tensor.cumSum()`, `TensorJavaOps.cumSum`; it
  runs in a `dag { }`, records on the tapes, exports as one `stablehlo.reduce_window` with `stablehlo.add`
  (`CumSumConverter`), and ONNX `CumSum` imports to it with a constant `axis` (`reverse=1` and `exclusive=1`
  are refused; the importer now reads 93 operators). Differentiable: an element gets the upstream gradient
  summed from its position to the end of its line. One million floats take the time of one pass over the
  array: 0.7 to 0.9 ms on the JVM, 1.1 to 1.3 ms on WASI, 4.0 to 4.7 ms on macOS (debug).
- **`prod`** (#1789): the product of all elements or along a dimension, with the shapes of `sum`; the product
  over no element is 1, and Int32 and Int64 are multiplied as integers. `TensorOps.prod`, `Tensor.prod()`,
  `TensorJavaOps.prod`; it runs in a `dag { }`, records on the tapes, exports as `stablehlo.reduce` with
  `stablehlo.multiply` from 1, and ONNX `ReduceProd` imports to it (the importer now reads 92 operators).
  Differentiable: the gradient of an element is the product of the others of its group, taken without a
  division by the element, so a zero among the values gives the exact gradient and no `NaN`. One million
  floats take the time of a `sum`: 0.3 to 1.9 ms on the JVM, 0.8 ms on WASI, 2.4 to 4.3 ms on macOS (debug).
- **`argMin`** (#1786): the index of the smallest value along a dimension, the mirror of `argMax`: the dimension
  is removed, equal values give the lowest index, the positions are `Int64`, and a `NaN` is never the smallest.
  `TensorOps.argMin`, `TensorJavaOps.argMin` (and `TensorJavaOps.argMax`, which had no Java entry); a `dag { }`
  node `argMin` and `argMax` now runs in the graph executor; StableHLO export through
  `ArgMaxOperationsConverter` with the minimum in place of the maximum; ONNX `ArgMin` imports
  (`select_last_index=1` is refused, as for `ArgMax`; the importer now reads 91 operators).
  Both searches read a dense FP32 tensor as an array: one million floats take 0.6 ms on the JVM and 0.5 to 2.7 ms
  on WASI, where the element-by-element path they took before needs 8 ms and 27 ms.
- **`round`** (#1787): element-wise rounding to the nearest whole number, a half to the even neighbour (0.5 to 0,
  1.5 to 2, 2.5 to 2), as IEEE 754, `torch.round` and ONNX `Round` round. `TensorOps.round`, the extension
  `Tensor.round()`, `TensorJavaOps.round`; it runs in a `dag { }`, records on the tapes, exports as
  `stablehlo.round_nearest_even`, and ONNX `Round` imports to it (the importer now reads 90 operators).
  Non-differentiable, like `floor` and `ceil`; an integer tensor is returned as it is. One million floats take
  the time of a `floor` on the JVM (0.47 ms), on macOS through vForce (0.50 ms) and on WASI (1.4 ms): the Wasm
  targets round by adding and taking away 2^52, since `kotlin.math.round` takes 5 ms there. On JS it is
  `kotlin.math.round`, 7 ms for one million.
- **Whole exported networks are imported and run in the build** (`skainet-io-onnx`, #1772): the new ground truth
  suite TS-026 holds narrow versions of the fixed-shape part of two detectors (a MobileNetV3-style and a
  ResNet-style backbone, each with a feature pyramid and heads) as `torch.onnx.export` wrote them at opsets 13
  and 17, with the result of ONNX Runtime. `OnnxExportedModelsGroundTruthTest` imports each from its bytes and
  runs it in the graph executor; the four agree with ONNX Runtime to about one part in a million. The fixture
  exporter writes a string beyond 8000 characters in pieces, since a class file holds no longer constant than
  65535 bytes.
- **Reference streams for the inflate, gzip and tar readers** (tests, #1770): `ArchiveReferenceStreamsTest` in
  `skainet-data-simple` decodes, on every target, 44 DEFLATE streams (all ten zlib levels, four strategies, a small
  window, flushes, and six streams assembled bit by bit), 8 gzip files (among them the system `gzip`) and 6 tar
  archives from Python `tarfile` and `bsdtar`, and checks that 48 corrupt streams are refused, each with the reason it
  was made for. `scripts/generate_archive_reference_streams.py` writes the fixture file and records what zlib and
  Python did with every corrupt stream.

- **`conv1d`, `conv3d`, `convTranspose1d` and `convTranspose2d` of the shared CPU ops run over float arrays**
  (`skainet-backend-cpu`, #1776), as `conv2d` does: dense FP32 tensors go to `Conv2dKernel` (a `conv1d` is one row
  of a map), the new `Conv3dKernel` and the new `ConvTranspose2dKernel` (which also takes `convTranspose1d`); the
  padding is settled by the loop bounds, nothing is boxed, and the output channels are split over the schedule
  of the ops. The results are the same to the last bit. Before and after on a JVM without the vector module:
  `conv1d` (64 channels, 1024 long, kernel 5) 212 ms and 7 ms, `conv3d` (16 channels, 12×16×16, kernel 3) 331 ms
  and 13 ms, `convTranspose2d` (64 channels, 14×14, kernel 4, stride 2) 270 ms and 13 ms, `convTranspose1d`
  (64 channels, 1024 long, kernel 4, stride 2) 207 ms and 29 ms. On WASI and on Wasm in the browser the four
  take 13 to 23 ms where they took 375 to 940 ms. Other element types keep the element-by-element path.
- **The operator reference shows types with their arguments** (`skainet-lang-ksp-processor`): signatures, parameters
  and return types on the generated pages carry the type parameters and arguments of the source, as in
  `fun <T : DType, V> argMax(tensor: Tensor<T, V>, dim: Int): Tensor<Int64, Long>`. They held the class name
  alone, so `argMax` (Int64 positions, #1766), the comparisons (`Tensor<Bool, Boolean>`) and `split`
  (`List<Tensor<T, V>>`) all read `Tensor` or `List`, like the operators that keep the type of their input.
- **`conv2d` of the shared CPU ops runs over float arrays** (`skainet-backend-cpu`, #1776): dense FP32 input and
  weights go to `Conv2dKernel`, whose innermost loop is one weight times a stretch of an input row, with the
  padding settled by the loop bounds; nothing is boxed or allocated, and the output channels are split over the
  schedule of the ops. The shared kernel is what runs on a JVM started without `--add-modules
  jdk.incubator.vector` and on every platform without a convolution of its own, and it computed each element
  through boxed reads. The results are the same to the last bit. One 3×3 convolution of 64 channels on 28×28,
  before and after: JVM 419 ms and 11 ms, Wasm in the browser 905 ms and 25 ms, WASI 1491 ms and 23 ms, macOS
  arm64 (debug binary of the tests) 6795 ms and 147 ms; JS in the browser 20 ms after (no figure before). A
  ResNet-50 backbone with a pyramid and a RetinaNet head on a 224×224 picture, on a JVM without the vector
  module: 163 s before, 4.8 s on one thread and 1.1 s with the default schedule. FP16, BF16 and integer
  tensors keep the element-by-element path, as do `conv1d`, `conv3d` and the transposed convolutions.
- **ONNX: networks exported from PyTorch import** (`skainet-io-onnx`, `skainet-compile-dag`, #1772): three forms
  `torch.onnx.export` writes were refused. A bound of `Clip` that is the output of a `Constant` node (every
  `ReLU6`) now counts as constant, like an initializer. A `Shape` of a value inside the graph folds from the shape
  the importer worked out, where the model declares none (PyTorch declares none), so the `Reshape`, `Slice` and
  `Resize` behind it get their constants. A `Resize` in the mode nearest with constant `sizes`
  (`interpolate(size=...)`, in every feature pyramid) imports as the node `resizeNearest`: the source row and column
  of each output position are worked out at import and read with `indexSelect`, for a ratio that need not be a
  whole number. No method is added to `TensorOps`. Checked by hand on the backbones and heads of three
  `torchvision` detectors (SSDlite, RetinaNet, Faster R-CNN, opset 17), which import and give the results of ONNX
  Runtime; a test of whole models in the build is the rest of #1772. The post-processing of a detector does not
  import, its shapes depend on the values.
- **MNIST, Fashion-MNIST and CIFAR-10 load from their compressed files on every target** (`skainet-data-simple`,
  #1424, #1769): the loaders on Linux, macOS and iOS refused `.gz` and `.tar.gz`, and so did not work with their
  default URIs; on Linux and macOS they did not download at all. They now read `http(s)` URIs through Ktor and local
  paths or `file://` URIs through kotlinx-io, keep downloads under the cache directory, and decode with an inflater
  (RFC 1951), gzip reader (RFC 1952) and tar reader written in Kotlin in common code. No zlib binding and no new
  third-party dependency. CIFAR-10 also loads in the browser targets. As the input comes from the network, the decoder
  has an output limit, checks CRC-32 and length, refuses invalid code tables, distances before the start and tar names
  that leave the archive root, and raises only `DatasetArchiveFormatException` for bad input. Tested against streams
  made by zlib, the malformed streams of zlib's own coverage test, and on the JVM against `java.util.zip` in every
  level and strategy and with random damage. The decoder is slower than zlib: the 170 MB CIFAR-10 archive takes about
  4 s on the JVM and about 47 s in a debug build on macOS arm64, once, before the batch files are cached. On native
  targets `useEnvironmentHuggingFaceToken` and `hf://` URIs are not supported.
- **Gradient of `scatterNd` with the reduction `MULTIPLY`** (`skainet-compile-dag`, #1751): a position holds the
  input times every update written to it, and each of these factors takes the product of the others. The rule does
  not divide by a factor that is zero: it works from the product of the updates that are not zero and the number of
  those that are, so one zero among the updates of a position gives that update its gradient and the others none.
  Checked against finite differences, with a position written three times. `backward()` failed here before; with
  this rule every reduction of `scatterNd` has a gradient and no backward rule fails by design.
- **StableHLO export of `roiAlign`** (`skainet-compile-hlo`, #1751): in the mode average with a fixed
  `samplingRatio`. The mean of the bilinear samples of a cell separates into the two axes, so the export computes
  one weight matrix per axis from the regions (`[cells, regions, pixels]`) and the result is two
  `stablehlo.dot_general`; no element is gathered, and the picture of a region is a one-hot factor of the row
  weights. Compiled with `iree-compile` 3.11 and run, with the results of a NumPy port of the CPU kernel, for
  regions inside the map, past its edges and outside it. Refused with a reason: the mode max, which does not
  separate, and `samplingRatio = 0`, where the number of sample points depends on the regions. This closes the
  export list of #1751; `nonMaxSuppression` cannot be exported, its result has no static shape.
- **IRPA: a `ConstantSource.FileRange` can be written on Kotlin/Native** (`skainet-io-iree-params`, #1423, #1756,
  contributed by @jay23606): the native actual of the file-range transfer maps the range with `mmap(2)` and copies it
  into the archive, where it threw `NotImplementedError` before. A tensor stored as a byte range of a GGUF or
  safetensors file can so be exported to `.irpa` on macOS, iOS and Linux as on JVM and Android. A range that is not
  inside the file is rejected with an `IllegalArgumentException`. wasmJs has no file access.
- **IRPA: a `ConstantSource.FileRange` can be written on wasmWasi** (`skainet-io-iree-params`, #1759): WASI has no
  `mmap`, so the range is read in chunks through kotlinx-io; the file has to be in a directory the host preopened. A
  range outside the file is rejected as on the other targets. With this the transfer works wherever files exist; only
  the browser (wasmJs) is left, as a platform limit. The tests of the transfer are common now and run on JVM,
  Kotlin/Native and WASI.
- **StableHLO export of `gatherNd` with batch axes** (`skainet-compile-hlo`, #1751): the index rows get the
  position on each batch axis in front, from an `iota`, and the result is the same single `stablehlo.gather` as
  without batch axes. One and two batch axes were compiled with `iree-compile` 3.11 and run, with the results of
  NumPy. The export refused such a `gatherNd` before.
- **Gradient of `roiAlign`** (`skainet-compile-dag`, #1751): for the feature map, in both modes. In mode average
  each neighbour of a sample point takes its interpolation weight of the cell's gradient, divided by the number of
  points; in mode max the one neighbour that gave the cell takes its weight of it. The regions get no gradient.
  The rule runs over float arrays with the sampling tables of the forward kernel, and is checked against finite
  differences. With it no `@Diff` operation is a stub; `scatterNd` with `MULTIPLY` is the one reduction that still
  fails in `backward()`.
- **Gradients of `gatherElements`, `gatherNd`, `scatterNd` and `topK`** (`skainet-compile-dag`, #1751): the
  backward rules replace the stubs that failed. `gatherElements`, `gatherNd` (with batch axes too) and `topK` add
  the gradient back at the elements or slices that were read, through the `scatterNd` kernel. `scatterNd` gives a
  written position's gradient to its update and the rest to the input; with `ADD` both take it, with `MAX` and
  `MIN` whichever gave the result. Each rule is checked against finite differences. Still without a rule, and
  failing with the issue number when a gradient reaches them: `roiAlign`, and `scatterNd` with `MULTIPLY`.
- **StableHLO export of `gatherNd`, `gatherElements`, `scatterNd` and `topK`** (`skainet-compile-hlo`, #1751):
  `gatherNd` is one `stablehlo.gather` over the index rows, `gatherElements` a gather of single elements whose
  index vectors join the positions with an `iota` of the other axes, `scatterNd` one `stablehlo.scatter` with
  its reduction as the update computation, and `topK` a `chlo.top_k` (another axis is moved to the end and back;
  the smallest are the largest of `-x`, or of `~x` for integers, which has no overflow). `topK` is the first
  exported operation with two results that are not slices of one. Each form was compiled with `iree-compile`
  3.11 and run, with the results of NumPy. `roiAlign` is exported by its own converter;
  `nonMaxSuppression` cannot be, its result has no static shape.
- **The gradient gaps of the detection operations are marked** (`skainet-lang-core`, `skainet-compile-dag`, #1751):
  `gatherElements`, `gatherNd`, `scatterNd`, `roiAlign` and `topK` are differentiable and carry `@Diff`; their
  backward rules are not written yet and are listed as stubs, so the operator coverage matrix shows ❌ in the
  Backward column where it showed "not differentiable". A `backward()` that reaches one of them fails with
  `UnsupportedOperationException` and the issue number, so that training cannot go on without that gradient
  unnoticed. A graph where no gradient reaches the operation trains as before. Issue #1751 tracks the rules and the StableHLO export.
- **`roiAlign`** (`skainet-lang-core`, `skainet-backend-cpu`, `skainet-compile-dag`, `skainet-lang-dag`, #1698):
  an operation of `TensorOps` with an extension on `Tensor`, an entry in `TensorJavaOps` and a `dag { }` builder.
  `roiAlign(input, rois, batchIndices, outputHeight, outputWidth, samplingRatio, spatialScale, aligned, mode)`
  reads a grid of fixed size out of each region `[x1, y1, x2, y2]` of a feature map
  `[pictures, channels, height, width]` by bilinear interpolation, which gives the regions a detector proposes one
  size. `aligned` moves a coordinate by half a pixel (the form of `torchvision` with `aligned=True` and of ONNX
  from opset 16); `RoiAlignMode.MAX` computes what ONNX Runtime computes for `mode=max`. The CPU kernel works out
  the neighbours and weights of the sample points once a region and reuses them for every channel: 1000 regions of
  256 channels to 7 by 7 cells with 2 by 2 points take 132 ms on the JVM (148 ms when every point of every channel
  is interpolated on its own). It is recorded on a tape and replayed by the graph executor; it has no gradient
  and no StableHLO export.
- **ONNX: `RoiAlign`** (`skainet-io-onnx`, #1698): the importer reads the operator, 89 in all, with both modes and
  both coordinate forms; a model of an opset below 16 gets the form without the half pixel shift. Ground truth
  suite TS-023 holds 425 cases (25 new). With this the operators of detection models planned in #1698 are in.
- **`scatterNd` and `nonMaxSuppression`** (`skainet-lang-core`, `skainet-backend-cpu`, `skainet-compile-dag`,
  #1698): two more operations of `TensorOps`, with entries in `TensorJavaOps`. `scatterNd(indices, updates,
  reduction)` gives a copy of a tensor with the updates written at the index rows, the other direction of
  `gatherNd`; with a `ScatterReduction` (`ADD`, `MULTIPLY`, `MAX`, `MIN`) an update is combined with the element it
  meets, so an element named twice takes both. The data is FP32, `Int64` or `Int32`. `nonMaxSuppression(boxes,
  scores, maxOutputBoxesPerClass, iouThreshold, scoreThreshold, centerPointBox)` drops, of every two boxes that
  overlap too much, the one with the lower score, for each batch and class on its own, and gives the rows
  `[batch, class, box]` of the boxes that stay as an `Int64` tensor. The length of that result depends on the
  values, so the operation runs eagerly and in the graph executor and has no static-shape compile path. On the
  JVM: `scatterNd` of a million single elements 5 ms (16 ms writing element by element) and of 1000 rows of 1000
  0.2 ms; `nonMaxSuppression` of 5000 boxes that keeps 3200 of them 8.7 ms, where a plain loop over sorted objects
  takes 17.7 ms. Both are recorded on a tape and replayed by the graph executor; neither has a gradient or a
  StableHLO export.
- **`topK` and `nonMaxSuppression` in `dag { }`** (`skainet-lang-dag`, #1698): the two operations the generator of
  the graph DSL has no form for have builders written by hand. `topK(tensor, k, dim, largest)` is one node and
  returns `TopKValues(values, indices)`; `nonMaxSuppression(boxes, scores, ...)` returns an `Int64` value without
  a shape, since the number of its rows is known only when the graph runs. The graph DSL now declares the right
  shape and type for the results of `gatherElements`, `gatherNd` and `topK`; before, a `gatherNd` built in
  `dag { }` declared the shape of its data. A graph with a `nonMaxSuppression` runs in the graph executor and
  cannot be exported to StableHLO: export the network up to its boxes and scores and run the suppression on the
  result.
- **ONNX: `ScatterND` and `NonMaxSuppression`** (`skainet-io-onnx`, #1698): the importer reads the two operators,
  88 in all. `ScatterND` is read with every reduction; `NonMaxSuppression` needs its three limits as constants of
  the model, and its result has no shape until the graph runs. Ground truth suite TS-023 holds 400 cases (34 new).
- **`topK`, `gatherElements` and `gatherNd`** (`skainet-lang-core`, `skainet-backend-cpu`, `skainet-compile-dag`,
  #1698): three operations of `TensorOps`, with extension functions on `Tensor` and entries in `TensorJavaOps`.
  `topK(k, dim, largest)` gives the `k` largest or smallest elements along an axis, sorted, and their positions as
  an `Int64` tensor, in a `TopK(values, indices)`; of two equal elements the one at the lower position comes first.
  `gatherElements(indices, dim)` reads one element for every index (`torch.gather`), and `gatherNd(indices,
  batchDims)` reads the element or slice each row of positions names. Indices are `Int64` or `Int32`; one outside
  its axis throws `IndexOutOfBoundsException`. The data can be FP32, `Int64`, `Int32` or `Bool`, each with a loop
  over its own array. On the JVM, for a million elements: `gatherElements` 2.5 ms and `gatherNd` 3.7 ms where
  reading element by element takes 11 and 14 ms; `gatherNd` of whole rows 0.1 ms; `topK` with `k = 10` over 1000
  rows of 1000 takes 2.8 ms where sorting each row takes 79 ms. The three are recorded on a tape and replayed by
  the graph executor (`topK` as one node with two outputs). They have no gradient and no StableHLO export yet.
- **ONNX: `TopK`, `GatherElements` and `GatherND`** (`skainet-io-onnx`, #1698): the importer reads the three
  operators, 86 in all. `TopK` needs a constant `k`; its second output is an `Int64` tensor. A negative index of
  `GatherElements` and `GatherND` counts from the end of its axis. Ground truth suite TS-023 now holds 366 cases
  (97 new): 55 for these operators and 42 that run integer tensors through the operators that take them, with
  integer inputs and results stored and compared exactly.
- **Int64 tensors in files** (`skainet-io-safetensors`, `skainet-io-gguf`, #1719): a training checkpoint holds an
  `Int64` tensor (stored as `I64`) and gives it back with every bit; before, a checkpoint with one could not be
  written. The SafeTensors loaders read an `I64` tensor as `Int64` when that type is requested.
  `StreamingGgufParametersLoader` and `GgufParametersLoader` read a GGUF `I64` tensor as `Int64`; the writer already
  wrote one.
- **ONNX: integer tensors** (`skainet-io-onnx`, `skainet-compile-dag`, `skainet-backend-cpu`, #1719): an `INT64` or
  `INT32` value of a model is a tensor of that type when the graph runs. `OnnxWeightLoader.loadConstants` gives an
  integer constant as an `Int64` or `Int32` tensor with every bit; a graph input declared `INT64` is fed as an
  `Int64` tensor (`ctx.fromLongArray`). `Equal`, `Greater`, `Less` and their kin compare the integers, so two of them
  that are one float differ, and the limit "an integer constant is compared as a 32-bit float" is gone. `Add`, `Sub`,
  `Mul`, `Div`, `Sum`, `Abs`, `Neg`, `Sign`, `ReduceSum`, `ReduceMean`, `Where`, `Cast` and the shape operators
  already ran on integers; `Max`, `Min`, `ReduceMax`, `ReduceMin` and `Relu` now do, chosen by comparison since a
  difference can pass the end of the range, and `Clip` takes integer bounds, one past 2^24 included. `Gather` reads
  a list of values (rank 1) with indices given at run time. `MatMul` and `Pow` stay float-only. On the CPU backend
  `relu` and `argMax` have `Int64` kernels. New explanation section "Integer tensors" in the ONNX import page.
- **`abs`, `sign`, `clamp` and `mean` on `Int64`** (`skainet-backend-cpu`, #1719): the four threw "Unsupported
  dtype" for an `Int64` tensor. `mean` is the exact sum divided by the count, cut toward zero, as for `Int32`;
  `clamp` takes its float bounds as the integers they hold. The scalar forms (`addScalar`, `mulScalar`,
  `divScalar` and the others), `floor` and `ceil` computed the right integers before, through a tensor filled with
  the scalar or element by element; all of these now run one loop over the `LongArray`: 0.6 to 1.7 ms for a
  million elements on the JVM. A recorded graph replays `Int64` operations to the same integers, and an integer
  tensor gets no gradient (`Int64GraphTest`).
- **Operations on `Int64`** (`skainet-backend-cpu`, #1719, step 3 of 4): `add`, `subtract`, `multiply` and `divide`,
  the six comparisons, `where` and `sum` compute on the 64-bit integers themselves, with broadcasting, and
  `indexSelect` and `gather` take `Int64` indices and `Int64` tables. `reshape`, `concat`, `split`, `narrow`,
  `transpose` and `permute` move `Int64` elements as blocks. A result past the end of the range wraps around, a
  quotient is cut toward zero, and dividing by 0 gives 0 as for `Int32`. 31 of the 32 cases of ground truth suite
  TS-025 match PyTorch exactly on JVM, JS, Wasm, WASI and macOS; the one left is `argMax`, which still returns its
  positions in the type of its input. A million elements take 0.3 to 1.2 ms per operation on the JVM, within three
  times FP32; on Kotlin/JS, where a `Long` is an object, `add` takes about 18 ms. The rules are in
  `reference/element-types.adoc`.
- **Ground truth with exact integers** (`skainet-test-groundtruth`, #1719, step 2 of 4): a case of
  `skainet-ground-truth` can hold a tensor of 64-bit or 32-bit integers as integers. `GroundTruthTensor.longs` has
  the exact values and `integerBits` their width; an exported Kotlin fixture writes them as `longArrayOf(...)`.
  Before, every tensor of a case was a float32, which rounds an integer beyond 2^24. The new suite TS-025 holds
  32 cases on Int64 against PyTorch; `Int64OpsGroundTruthTest` checks `convert` against it on every target and
  names the operations that get their Int64 kernels in the next step.
- **SafeTensors is checked against the `safetensors` library** (`skainet-test-groundtruth`), in both directions.
  `checkSafeTensorsWriterReadback` has the `safetensors` library and PyTorch read files `SafeTensorsWriter` wrote:
  every dtype, a scalar, an empty tensor, names and metadata that need escaping, and an F16 tensor converted from
  FP32. `checkSafeTensorsReference` has `StreamingSafeTensorsReader` read files `safetensors` wrote from PyTorch
  tensors and NumPy arrays. Both run in the Ground Truth Validation workflow.
- **`Int64` tensors hold exact 64-bit integers** (`skainet-lang-core`, `skainet-backend-cpu`, #1719, step 1 of 4):
  an `Int64` tensor has storage of its own, a `LongArray` (`DenseLongArrayTensorData`, `Storage.Heap.longs`).
  Create one with `ctx.fromLongArray(shape, longs)`, `zeros`, `ones`, `full` or the tensor DSL's generators, read it
  with `toLongArray()`; from Java `SKaiNET.tensorFromLongs` and `SKaiNET.toLongArray`. `convert` goes to and from
  `Int64`: an integer or a boolean is kept exactly, a float loses its fraction toward zero and is held inside the
  range (NaN gives 0), and `Int64` to `Int32` keeps the low 32 bits. Before, no factory could create an `Int64`
  tensor. Arithmetic, comparisons and the model formats follow in the next steps; the rules are in
  `reference/element-types.adoc`.
- **`writeExportToFile` outside the JVM** (`skainet-compile-json`, #1420): the JSON export is written to a file on
  every Kotlin/Native target (Apple, Linux, Android native), under Node.js for JS and Wasm, and under WASI into a
  preopened directory. Directories above the file are created. In a browser, which has no files, it throws
  `UnsupportedOperationException` and names `toJsonString()`; before, every target but JVM and Android threw
  `NotImplementedError`.
- **`Bool` element type** (`skainet-lang-core`, #1705): `Bool` is the type of a mask, one byte per element. Create
  one with `ctx.fromBooleanArray`, `zeros` or `ones`, read it with `toBooleanArray()`, and cast with `convert`:
  to `Bool`, every value except zero is true (NaN included); from `Bool`, true is 1. `DType.bool()` for Java.
  `DTypeMapping` maps `BOOL` to `Bool` without loss, the SafeTensors reader describes a `BOOL` tensor as `Bool` and
  loads it as `Bool` on request, and the StableHLO export writes it as `i1`. Explained in
  `explanation/booleans.adoc`.
- **Comparisons, logic and `where` on `Bool` tensors** (`skainet-lang-core`, `skainet-backend-cpu`,
  `skainet-compile-dag`, `skainet-compile-hlo`, #1705): `greater`, `greaterEqual`, `less`, `lessEqual`, `equal` and
  `notEqual` compare two tensors of one element type and return a `Bool` tensor; `logicalNot`, `logicalAnd`,
  `logicalOr` and `logicalXor` combine `Bool` tensors; `where(condition, a, b)` takes each element from `a` or `b`.
  All of them broadcast. A comparison with NaN is false, except `notEqual`. `where` is differentiable in both
  branches, so `where(mask, x, minusInfinity)` masks scores without the NaN that `0 * -inf` gives. In Kotlin also
  `a greater b`, `p and q`, `!p` and `mask.where(a, b)`; in Java on `TensorJavaOps`; in the graph DSL as nodes with
  a `Bool` output. They are recorded on the tape, replayed by the graph executor and exported to StableHLO as
  `compare`, `not`, `and`, `or`, `xor` and `select` on `i1`. Checked against PyTorch by ground truth suite TS-024
  (26 cases, on every target) and against IREE for the exported modules. `lt` and `ge` are unchanged.
  On FP32, Int32 and `Bool` operands they run as kernels over plain arrays, whatever the shapes: operands that
  broadcast are cut into runs, so no element loop computes an index. On the JVM the logic operations and `where`
  use the Vector API; the comparisons keep the scalar kernel there, which measured faster. A million FP32 elements
  on an Apple M-series core: `greater` 0.25 ms, `logicalAnd` 0.03 ms, `where` 0.13 ms, the last as fast as `add`
  (`BoolOps1MBench` in the JMH module). The browser SIMD pack has no kernel for them yet and runs the scalar ones.
- **ONNX import of comparisons, logic, `Where` and `Cast` to bool** (`skainet-io-onnx`, `skainet-compile-dag`,
  #1705, #1698): `Greater`, `GreaterOrEqual`, `Less`, `LessOrEqual`, `Equal`, `Not`, `And`, `Or`, `Xor` and `Where`
  are imported as nodes that run on the `Bool` operations, and `Cast` accepts `BOOL` as its target. `Equal` and
  `Where` were computed at import only; a node with a run-time input was refused. The importer now reads 80
  operators. `OnnxWeightLoader.loadConstants(graph, ctx)` returns everything an imported graph needs besides its
  inputs: the initializers and the values folded at import, a `BOOL` one as a `Bool` tensor.
  `ComputeGraphExecutor.executeMixed` runs a graph whose inputs and results have more than one element type.
  Checked against ONNX Runtime by 39 new cases of ground truth suite TS-023, at opsets 13 and 20.
- **`floor` and `ceil`** (`skainet-lang-core`, `skainet-backend-cpu`, `skainet-compile-dag`, #1698): element-wise
  rounding down and up to a whole number, as `ops.floor(x)`, `x.floor()` and `TensorJavaOps.floor(x)`, and the same
  for `ceil`. A whole number, an infinity and NaN stay as they are, zeros keep their sign, and a tensor of an integer
  type is returned unchanged. Neither has a gradient. They are recorded on the tape, replayed by the graph executor
  and exported to StableHLO as `floor` and `ceil`. On dense FP32 data they run as a loop over the array, which the
  JVM vectorises (a million elements in 0.24 ms as an op, against 0.10 ms for a plain copy), and through vForce on
  Apple targets. The browser SIMD pack has no kernel of its own for them yet and uses the loop.
- **ONNX `Floor`, `Ceil`, `Range` and `Slice` with a step** (`skainet-io-onnx`, `skainet-compile-dag`,
  `skainet-compile-hlo`, #1698): `Floor` and `Ceil` are imported as nodes that run. `Range` is computed at import
  when its three inputs are known then, as they are for the positions of a model exported with fixed shapes. `Slice`
  accepts `steps` of 1 or more on a run-time input, and any step on an input known at import; before, a step other
  than 1 was refused. The StableHLO export of an imported `Slice` now writes its `starts`, `ends`, `axes` and
  `steps`; before, it wrote a slice of the whole tensor. The importer reads 83 operators. Checked against ONNX
  Runtime by 18 new cases of ground truth suite TS-023. A check of a whole transformer encoder against ONNX Runtime
  is tracked in SKaiNET-transformers#580.
- **Reference page for element types** (docs): `reference/element-types.adoc` lists the 15 element types with
  storage width, signedness and StableHLO type, and a second table with the name of each type in ONNX, SafeTensors
  and GGUF files; a test keeps both in step with `DType.entries` and the readers. `onnxDataType` and `ggufDataType`
  give the format-neutral `DataType` of an ONNX or GGUF tensor type.
- **ONNX import on a stated version** (`skainet-io-onnx`, #1698): the importer is tested against opset 20, what PyTorch
  exports by default, and accepts opsets 13 to 20. `OnnxGraphView.opsetImports` carries the versions of the file,
  `OnnxOpset` the accepted range. Where an operator changed its form inside the range, both forms are read:
  `ReduceMean` takes its axes as an attribute (up to opset 17) or as an input (from 18).
- **ONNX operators of image classifiers** (`skainet-io-onnx`, `skainet-compile-dag`): `AveragePool`,
  `GlobalAveragePool`, `GlobalMaxPool`, `Flatten`, `Identity`, `Dropout` (inference), `ReduceSum`, `HardSigmoid`,
  `HardSwish`, `Elu`, `PRelu`, `Max`, `Min`, `Sum`, `Neg`, `Abs`, `Exp` and `Log` import and run. `ReduceMean` runs
  over several axes and with `keepdims`; `Softmax` reads its `axis`. `MaxPool`, `Resize` and `Upsample` were mapped
  but could not run; they run now, `MaxPool` with strides and padding, `Resize` and `Upsample` for nearest neighbour
  with whole-number scales.
- **ONNX operators of a transformer block** (`skainet-io-onnx`, #1698): `LayerNormalization` (any `axis`, with or
  without bias), `Gelu` (exact and `tanh`), `Erf`, `LogSoftmax` and `Reciprocal` are imported and run, each checked
  against ONNX Runtime.
- **More ONNX operators** (`skainet-io-onnx`, #1698): `Expand` and `Tile` (constant shape and repeats), `ReduceMax`
  and `ReduceMin` (axes as attribute or constant input), `ArgMax`, `Sin`, `Cos` and `Sign` are imported and run,
  each checked against ONNX Runtime. `ArgMax` gives its indices as floating-point numbers.
- **ONNX `GRU` and `InstanceNormalization`** (`skainet-io-onnx`, #1698): `GRU` (forward, both forms of
  `linear_before_reset`, with or without bias and initial state) and `InstanceNormalization` (any number of spatial
  axes) are imported and run, each checked against ONNX Runtime.
- **ONNX operators in the operator coverage matrix** (docs, #1698): `OnnxCoverageDumpTest` writes the supported
  operators, the operation each one runs as and its number of ground-truth models to `onnx-coverage.json`;
  `generateDocs` renders an *ONNX* column and an *ONNX operators* table in `reference/ops-status-matrix.adoc` and a
  link in the operator reference index. The docs workflow runs the dump with the other two.
- **ONNX operators checked against ONNX Runtime** (`skainet-io-onnx`, #1698): `OnnxOperatorsGroundTruthTest` imports
  the 212 one-node models of ground truth suite TS-023, for opsets 13 to 20, and compares each result with the one
  ONNX Runtime computed for the same file. 63 of the 72 supported operators have such cases.
- **The list of supported ONNX operators** (`skainet-io-onnx`): `OnnxOperators.supported` names the 57 operators the
  importer reads and the forms of each that run. The reference page "ONNX operators" is that list, kept in step by a
  test; the explanation page "How SKaiNET imports ONNX" describes the importer and the choice of versions.
- **3D pooling** (`skainet-lang-core`): `MaxPool3d`, `AvgPool3d`, `GlobalAvgPool3d` and `GlobalMaxPool3d`, the tensor
  functions `maxPool3d`, `avgPool3d`, `globalAvgPool3d` and `globalMaxPool3d`, and the same four entries in the network
  DSL, for `[N, C, D, H, W]`. They are composed from `maxPool2d` and `avgPool2d`, over height and width and then over
  depth: no new kernel, `TensorOps` is unchanged. See the how-to page "Choose a pooling layer".
- **3D transposed convolution** (`skainet-lang-core`): the module `TransposedConv3d` and the tensor function
  `convTranspose3d`, with stride, padding, output padding, dilation and groups, and the weight layout of PyTorch
  `ConvTranspose3d`. It is composed from `conv3d` over the input with zeros between its values, so it runs on every
  backend and trains without a gradient rule of its own; it computes more than a dedicated kernel would.
- **`RepeatVector`** (`skainet-lang-core`): `[N, F]` becomes `[N, n, F]`, as a module and as `repeatVector(n)` in the
  network DSL.
- **FTRL optimizer** (`skainet-lang-core`): `FtrlOptimizer`, the factory `ftrl()` and `Optimizers.ftrl()` for Java.
  FTRL-Proximal with `l1`, `l2`, `beta` and `learningRatePower`, after `tf.keras.optimizers.Ftrl` without the shrinkage
  variant. Its L1 term sets weights to exactly zero. A checkpoint stores its state as `n` and `z` per parameter.
- **Seeds for initial weights** (`skainet-lang-core`): `sequential(ctx, seed = 42) { ... }` gives the same weights on
  every run and every platform. `DirectCpuExecutionContext.create(seed = 42)` and the new
  `cpu.forkGraphExecutionContext(phase = Phase.TRAIN) { seed = 42 }` (`skainet-compile-dag`) put the seed on the execution context, whose new `random`
  property is then the source for every model built on it; `ctx.withSeed(42)` does the same for an existing context
  and keeps its kind. A seed
  on the model has priority. From Java, `SKaiNET.context(seed)` creates a seeded context, `Training.context(base)` keeps
  its seed and `Training.context(base, seed)` sets one. A layer takes its seed from the model seed and its path, such
  as `encoder.linear-0`, so a named layer keeps its weights when layers are added or removed around it.
- **Named random sources** (`skainet-lang-core`): `ctx.random("dropout.encoder")` gives a source of random numbers
  that follows from the seed of the context and the name alone, whatever was drawn before. `ctx.seed` is the seed the
  context was created with, or `null`. Inside a model, `random(layerName)` gives the source of a layer from the model
  seed and the layer's path; layers added as extensions of the DSL use it for their initial values.
- **Named weight initializers** (`skainet-lang-core`): `glorotUniform()`, `glorotNormal()`, `heUniform()`,
  `heNormal()`, `lecunUniform()`, `lecunNormal()`, `orthogonal(gain)` and `identity(gain)` in the `weights { }` block of
  a layer. They take the number of inputs and outputs from the shape of the weights and follow the seed of the model.
  See the how-to page "Choose the initial weights".
- **Forward hooks that intervene** (`skainet-lang-core`): `InterveningForwardHooks` extends `ForwardHooks` with
  `replaceOutput(module, input, output)`. What it returns is passed on in place of the module's own output, so
  activation patching, ablation and steering need no change to the model: the hooks belong to the execution context,
  and the same model runs unpatched in any other context. The order for one module is `onForwardBegin`, the forward
  pass, `replaceOutput`, `onForwardEnd`, and `onForwardEnd` gets the replacement. A replacement of a tensor must be a
  tensor of the same shape, or the forward pass fails at that module with its name. Plain `ForwardHooks` behave as
  before, and a context without hooks still pays nothing. `withForwardHooks` is inline, so a module outside this
  repository that calls it directly applies replacements only once it is compiled against this version; modules that
  go through `Module.forward` do so at once.
- **`forwardHooks<T, V> { ... }`** (`skainet-lang-core`): a dtype-typed DSL over these hooks, in the style of the
  network DSL. `observe(path) { call -> ... }` and `replace(path) { call -> tensor }` name modules by their path
  (bound with `bindPaths`, else the module's name), exactly or with a `Regex` that must match the whole path, and
  `call.output` is a `Tensor<T, V>`. `replace` rules run in the order written, each seeing the result of the one
  before; `observe` rules see the final output. Outputs that are not tensors of dtype `T` are not seen by any rule.
- **Training checkpoints in memory** (`skainet-lang-core`, SKEEP-011, #1674): `run.checkpoint(epoch)` copies the
  parameters, the buffers of layers and the optimizer state of a `TrainingRunner`, and `run.restore(checkpoint)` puts
  them back, so a run continues with the same arithmetic as if it had not stopped. `CheckpointContent.WEIGHTS` leaves
  the optimizer out. A checkpoint that does not fit is refused with every problem in one message, and the model and the
  optimizer stay as they were. `BestCheckpoint` keeps the best epoch of a run. `steps` and `epochs` have an overload
  with `firstEpoch`. Nothing is saved without being asked for.
- **Training checkpoints as files** (`skainet-io-safetensors`, SKEEP-011, #1674): `saveCheckpoint(path, checkpoint)`
  writes one SafeTensors file and `loadCheckpoint(path, ctx)` reads it, so a run continues in a new process with the
  same arithmetic. A file that is already there is replaced in one step, so a program that is stopped while saving does
  not destroy it. A damaged file is refused with every problem in one message, and a file of a newer format with both
  versions. `writeTo(sink)` and `readCheckpoint(source, ctx)` work without a file system, in a browser for example.
  `saveWeights` and `loadWeights` store a model without its optimizer. Every later version will read these files.
  Quantized tensors can't be saved this way.
- **Training checkpoints from Java** (`skainet-io-safetensors`, `skainet-lang-core`, SKEEP-011, #1674):
  `Checkpoints.save(path, loop, epoch)` and `Checkpoints.restore(path, loop)` save and continue the run of a
  `TrainingLoop`, and `Checkpoints.saveWeights` and `Checkpoints.loadWeights` store a model without its optimizer.
  `TrainingLoop` gets `checkpoint(epoch)`, `restore(checkpoint)`, `context()` and a `fit` overload with `firstEpoch`
  and a callback that is called after every epoch.
- **`Module.checkpoint()` and `Module.restore(checkpoint)`** (`skainet-lang-core`, SKEEP-011, #1674): the weights and
  buffers of a model without a `TrainingRunner`.
- **Optimizer state can be saved and restored** (`skainet-lang-core`, SKEEP-011, #1674): `StatefulOptimizer` extends
  `Optimizer` with `exportState(idOf)` and `restoreState(state, idOf)`. All optimizers implement it, and so does
  `clipGradNorm` or `clipGradValue` of one. An `OptimizerState` holds the learning rate, the step count and the
  running averages, so a new optimizer continues a run with the same arithmetic. A state that does not fit is refused
  with every problem in one message, and the optimizer stays as it was. Settings such as `beta1` come from the code;
  `restoreState` returns the ones that differ from the saved run. `Optimizer` itself is unchanged.
- **Layer buffers** (`skainet-lang-core`, SKEEP-011, #1674): `ModuleBuffers` gives access to tensors that belong to a
  layer but are not trained. `BatchNormalization` has `running_mean` and `running_var`.

### Changed

- **The architecture page shows the repositories and the modules** (`docs`): section 3.1 has the layers of the
  repositories (core, SKaiNET-vision and SKaiNET-audio, SKaiNET-transformers, the blueprints, applications) with what
  each may and must not depend on, and what follows for where preprocessing, models and blueprints live. Section 5.1
  has a diagram of the module groups taken from the build files and a module table that matches the current build:
  the frontend, model identity, data, index and Wasm modules are added, image I/O and the language models are no
  longer named.

- **The docs homepage starts with what the library is for** (docs, #978): it says in two sentences what SKaiNET
  does, then offers the table "Start in 5 minutes" with seven goals, the dependency and the first network, and only
  then lists what the core contains and which libraries are built on it (transformers, vision, audio, labs). The
  README has the same opening and the same table and links to the same pages. "Kotlin getting started" now begins
  with the dependency and the imports. `StartPathsTest` in `skainet-docs-samples` fails when the two tables differ
  in a goal or a destination, when a linked page is missing, or when the README names another version than
  `docs/antora.yml`. The pages of the docs and the README are now inputs of `:skainet-docs-samples:jvmTest`, so a
  change to a page runs the page tests again.

- **A JSON Schema for the JSON export is generated from the model; the unused Jackson entries are gone** (#578):
  a JVM test of `skainet-compile-json` generates a schema from the `@Serializable` `SkJsonExport` with kotlinx-schema
  0.6.0, and checks with the Kotlin validator the build already uses that the golden export is valid and that six
  kinds of wrong document are refused. Both libraries are test dependencies of the JVM target only: kotlinx-schema is
  experimental and has no wasmWasi and no Android-native build, which the module targets. The version catalog loses
  the library entries `jackson-databind` and `com.networknt:json-schema-validator`, which no build script used. The
  version `jacksonDatabind` stays: it pins the Jackson that Dokka and other build plugins bring to the build classpath.

- **SKEEP-012 is reduced to the mechanism** (docs, #1688): the proposal for selecting layers by role and name now
  covers `roles`, `select` and the selector syntax in core and names no model family. The roles of transformer
  layers, the structure of the transformer models and attention heads moved to SKaiNET-transformers #588.
- **Breaking: `TensorOps.argMax` returns `Tensor<Int64, Long>` for every input type** (`skainet-lang-core`,
  `skainet-backend-cpu`, `skainet-compile-*`, #1766): for a float tensor the positions came back as whole-numbered
  floats in the type of the input, for an `Int64` tensor as `Int64`, and from the ONNX importer as `Int64`. Now
  there is one result type, as in PyTorch and ONNX, and it is the index type `gather` and `indexSelect` take.
  What changes for callers: code that reads the result as `Tensor<FP32, Float>` no longer compiles and reads `Long`
  values; an implementation of `TensorOps` has to change the signature of its override. **The StableHLO export of
  `argMax` is `i64`, it was `i32`**, both from a traced model and from `dag { }`: a host that reads the output buffer
  of a compiled module as 32-bit integers has to read 64-bit ones, or the model converts before the output
  (`ops.convert(ops.argMax(x, -1), Int32)`). `Int32` values are now compared exactly; they went through `Float`
  before, where two values past 2^24 can be equal.
- **SafeTensors `I64` as `Int32` is checked** (`skainet-io-safetensors`, #1719): loading an `I64` tensor as `Int32`
  cut each value to 32 bits and printed a warning, so a value outside the range of an `Int` came out as another
  number. It is refused now, with the value and its position; a tensor whose values fit loads as before, without
  the warning. Load as `Int64` to keep every value.
- **ONNX: integer constants are no longer floats** (`skainet-io-onnx`, #1719): `OnnxWeightLoader.loadConstants`
  returned every `INT64` and `INT32` constant as an `FP32` tensor. It now returns `Int64` and `Int32` tensors, and an
  operation does not mix an integer tensor with a float one. **A model that combines an integer graph input with an
  integer constant needs that input as an integer tensor now**; a float tensor given for it is refused with both
  types in the message. The indices of a `Gather` can still be floats. `loadInitializers` and `decodeInitializer`,
  which read the weights of a module, are unchanged.
- **ONNX `ArgMax` gives `Int64` indices** (`skainet-io-onnx`, `skainet-compile-dag`, #1719), as the standard types
  them; they were floats in the type of the input. `TensorOps.argMax` itself is unchanged for float tensors.
- **`indexSelect` and `gather` check their indices and copy blocks** (`skainet-backend-cpu`, #1719): an index
  below 0 or past the end of the axis throws `IndexOutOfBoundsException` that names the index, on every target.
  From a dense FP32 or Int64 table the selected runs are copied as blocks: a thousand rows of a thousand elements
  take 0.2 ms on the JVM for FP32, where the element-by-element path, still used for an Int32 table, takes 15 ms.
- **`TensorOps` has two more new members, `floor` and `ceil`** (#1698): a class that implements `TensorOps` itself
  needs them; one that extends `DefaultCpuOps` or `VoidTensorOps` does not.
- **`narrow` and `unfold` copy blocks** (`skainet-backend-cpu`): on dense FP32 data both copy runs of the source
  array instead of reading one element at a time through an index. Measured on the JVM for an 8 x 128 x 1024
  tensor: `narrow` of half an axis takes 0.09 ms and `unfold` with windows of 16 every 8 elements 2 ms; the
  element-by-element path, which other element types still take, needs about 15 ms and 110 ms for the same shapes.
  Results are unchanged. An imported ONNX `Slice` and a `Gather` of one index run on `narrow`.
- **`TensorOps` has eleven new members** (#1705): the comparisons, the logic operations and `where`. A class that
  implements `TensorOps` itself needs them; one that extends `DefaultCpuOps` or `VoidTensorOps` does not.
- **`DType` has a fifteenth member, `Bool`** (#1705): code with an exhaustive `when` over `DType` needs a `Bool`
  branch. `DType.entries` and `DTypeMapping.allSkainetTypes()` have 15 entries. `DTypeMapping.toSkainetDType(BOOL)`
  returns `Bool` (was `null`), `findBestMatch(BOOL)` returns `Bool` without loss (was `Int8`, lossy), and
  `StreamingSafeTensorsReader` reports `Bool` for a `BOOL` tensor (was `UInt8`).
- **An ONNX model that can not run is refused at import** (`skainet-io-onnx`, #1698):
  `OnnxToComputeGraphImporter.import` throws `OnnxImportException` with every reason in one message: an opset outside
  13 to 20, each node of an operator that is not imported, and each node outside the limits of its operator. Before,
  such a model was imported with placeholders and failed at the first of them when the graph ran.
  `OnnxImportOptions(lenient = true)` imports it as before, to look at the graph, and
  `OnnxToComputeGraphImporter.problems(view)` returns the reasons without throwing.
- **Dropout follows the seed of the context** (`skainet-lang-core`): a `Dropout` layer without a `Random` of its own
  takes the random numbers of its masks from the context of the forward pass. On a context with a seed it draws from
  `ctx.random("dropout.<name>")`, so a seeded training run repeats its masks. Give each dropout layer its own name:
  two with the same name get the same masks on a seeded context. A `Random` passed to the constructor is used as
  before, and a context without a seed behaves as before.
- **Layers start with Glorot uniform weights** (`skainet-lang-core`): a `dense`, `conv1d`, `conv2d`, `conv3d` or `gru`
  layer that sets no weights used to start with zero weights, and such a model did not learn. It now starts with
  Glorot uniform weights and a zero bias. **A model trained without a `weights { }` block gets other results than
  before**; `weights { zeros() }` keeps the old start. The values are computed on first read, so a model that loads
  its weights from a file still allocates nothing for them. Layers with integer or low-bit weights keep zero weights.
- **Layer names are unique within a block, and a repeated name is an error** (`skainet-lang-core`, #1673). An unnamed
  nested `sequential { }` is named `sequential-<position>`. Before, each one was called `MLP`, so two of them shared a
  path and `assignTensorIds` lost the parameters of one without a warning. The outermost block is still `MLP`. Two
  layers with the same name in one block now fail when the model is built, and `assignTensorIds` fails when two
  different parameters have the same id. **To migrate:** give repeated layers their own `id`, and update code that finds
  a layer in an unnamed nested block by its path.

### Fixed

- **StableHLO: a module that ends in `topK` returns both results** (`skainet-compile-hlo`). An
  output node with more than one result gave the module only its first: a `dag { }` whose
  outputs are the values and the positions of `topK` exported a function that returned the
  values, with the positions computed and dropped. Every output of an output node that has a
  value is a result of the module now, in the order of the outputs. Found by the row for
  `topK` of the IREE conformance suite (SKaiNET-developers/skainet-iree-conformance#31).
- **gzip and tar readers: three findings of the review** (`skainet-data-simple`, #1771): a gzip file of very many
  small members was joined by copying the whole result once per member, and the length field at the end of the file
  was used as the size of the first array of every member; the members are now appended to one array that doubles,
  and the field is a hint for the first member only. The first output array of the inflater was at least 1024 bytes
  even under a smaller limit; it now never passes the limit. The position after a tar entry is computed as a 64-bit
  number, which matters for an archive within 511 bytes of the largest array.
- **Dataset loaders: limits on what is downloaded and what reaches the cache** (`skainet-data-simple`, #1771): the
  CIFAR-10 reader of the native and browser targets wrote every `.bin` entry of the archive into its cache under the
  last segment of its path, so two entries with the same file name in different directories took each other's place.
  It now keeps the six batch files only and refuses an archive that holds one of them twice. Downloads of these
  targets were held whole in memory whatever their size; they are now read as they arrive and refused beyond a limit
  (64 MiB for a MNIST or Fashion-MNIST file, 256 MiB for the CIFAR-10 archive), also when the server declares no
  length. The decoded size of a MNIST or Fashion-MNIST file is limited to 64 MiB, where it was 1 GiB.
- **CIFAR-10 on the JVM and on Android: an archive could write files outside the cache directory**
  (`skainet-data-simple`, #1771): both loaders had a tar reader of their own that wrote every regular entry under the
  name the archive gave it, so an entry named `../x` was written outside the cache. They now read the archive with
  the common tar reader, which refuses such names, and write only the six batch files, each under its fixed name; a
  batch file that is in the archive twice is refused. The JVM and Android loaders for MNIST, Fashion-MNIST and
  CIFAR-10 have the same limits as the other targets on what they download and decode (64 MiB for a MNIST or
  Fashion-MNIST file; 256 MiB downloaded and 512 MiB decoded for CIFAR-10), and a damaged gzip stream is reported
  as `DatasetArchiveFormatException`.
- **Nine docs pages had no page title** (docs, #978): their first heading was a section (`==` or `====`), so the
  site showed them without a title in the browser tab and in search results. The headings of these pages are
  promoted so that each page starts with one `=` title; the text is unchanged.

- **Unicode normalisation works on Kotlin/Native and Wasm/WASI; BERT accent stripping no longer does nothing there**
  (`skainet-frontend-text`, #1661): `UnicodeNormalization.normalize` returned its input on these targets, so
  `Normalizer.Bert` with accent stripping, `StripAccents`, and the `NFD`, `NFKD`, `NFKC` and `NFC` blocks of a
  `tokenizer.json` left "ü" and "é" as they were, and an uncased BERT tokenizer gave other token ids on iOS, macOS and
  Linux than on the JVM and than Hugging Face, without an error. These targets now normalise with tables of Unicode
  16.0 that ship with the module (about 85 KB of source), in plain Kotlin, the same code on all of them.
  `UnicodeNormalization.isExact` is `true` on every target. Checked on the JVM against `java.text.Normalizer` for
  every code point in all four forms and for 200 000 random sequences of marks, Hangul jamo and composites.
- **The MNIST and Fashion-MNIST loaders for Kotlin/JS can be linked** (`skainet-data-simple`): their gzip path was
  JavaScript with `async`/`await` in `@JsFun`, which the Kotlin/JS compiler cannot parse, so an executable that
  contained the loader did not link. Nothing linked one in this build before the module had common tests. The loaders
  use the inflater in common code now.
- **Mapped files on Kotlin/Native: page size and range check** (`skainet-lang-core`, `NativeMappedStorage.map`):
  the mapping assumed 4 KiB pages. Where pages are 16 KiB (Apple Silicon, some arm64 Linux and Android kernels) a
  file offset that is not a multiple of 16 KiB was refused by `mmap`, so mapping a tensor at such an offset failed
  with "mmap(...) failed". The page size is now asked from the system. A range that is not inside the file is
  rejected with an `IllegalArgumentException`; until now `mmap` accepted it, the rest of the last page read as
  zeros and a later page ended the process with `SIGBUS`. Failures of `open` and `mmap` carry the system error text.
- **The exporter's validator read an operation with several results as undefined values** (`skainet-compile-hlo`):
  of `%a, %b = …` only the last name counted as defined, so a module that used the first was refused with
  "Undefined SSA value". Every name in front of the `=` is a definition now.
- **ONNX: the shape of a `Gather` with indices given at run time** (`skainet-io-onnx`): the importer declared the
  shape of the data for the result when the two shapes happened to broadcast, for example `[5, 4]` for 4 rows
  picked from 5. It now declares the shape of the indices followed by the rest of the data. The values were right
  before; a node that read the declared shape was not.
- **A kernel gives the same result on its first call as on later ones** (`skainet-backend-cpu`, #1261): the
  Vector API kernels summed the lanes of an accumulator with `reduceLanes(ADD)`, whose order HotSpot leaves open:
  one lane after the other in the interpreter, as a tree once C2 has compiled the kernel. The first calls of a
  matmul in a JVM therefore differed in the last bit from later ones (about 26,000 of 153,600 elements for
  300x64 times 64x512), and a result could change again after a deoptimization. All 39 float reductions in the
  FP32 and quantized kernels now add the lanes in one fixed order, the tree C2 uses on the platform, so compiled
  code computes the bits it did before on AArch64 and on x86-64 with JDK 25; on x86-64 with JDK 21 the last bit of
  a result can differ from before. The tiled FP32 matmul takes 3 to 10 % longer on an Apple M-series core.
- **ONNX `Clip` ignored integer bounds** (`skainet-io-onnx`, #1719): `min` and `max` given as `INT64` or `INT32`
  constants were not read, and the node passed its data through unclipped.
- **CPU backend messages with an unfilled placeholder** (`skainet-backend-cpu`): a type mismatch of two operands and
  an unsupported type in `relu` printed `${a.dtype}` literally. Both name the types now.
- **StableHLO export of integer tensors** (`skainet-lang-core`, `skainet-compile-hlo`, #1719): a recorded `Int64`
  tensor was written as `f32` wherever the operation did not name the element types itself (`sum`, `mean`,
  `narrow`, `concat`, `convert`, `clamp`, the scalar forms, the indices of `indexSelect`), so the module computed on
  floats without a word. The trace session listed the element types it knew and gave every other one FP32; `FP64`,
  `Int16` and the unsigned integers fell through the same way. It now takes the type from the tensor. And a constant
  of an integer tensor is an integer, for `Int32` as well: the zero a `sum` starts from was `dense<0.0> :
  tensor<i32>`, the count of a `mean` `dense<4.0>`, a scalar `dense<3.0>` and the start of `argMax` the bit pattern
  of minus infinity, none of which is a valid integer constant. A `Long` scalar is written with every bit, and the
  float bounds of `clamp` as the integers they hold. `TypeMapper` gets `isFloatElement`, `splatLiteral` and
  `lowestLiteral`.
- **Recording keeps every operation, and `record` blocks nest** (`skainet-compile-core`, `skainet-compile-dag`,
  #1730): `Execution.recordingOps` passed 47 operations on to the backend without putting them on the tape, among
  them `permute`, `narrow`, `gather`, `indexSelect`, `where`, `convert`, the comparisons, `sum`, `mean` and `exp`, so
  a model exported through `ModelExportFacade` or `CCodegenFacade` could miss steps of what it computed. Each is now
  a node named after the operation, with its non-tensor arguments as parameters (`permute` has its `axes`), as the
  tracing wrapper of a graph context records them. And a `record { }` block inside another one no longer ends the
  outer recording: `DefaultGraphExecutionContext.record` stopped twice on success, which took the tape of the block
  around it as well. The stack of tapes is now as deep after a block as before it, also when the block throws.
- **`WeightMapper` gave equal-shaped weights to the wrong layers when the order of the tensors changed**
  (`skainet-io-core`, #1729). Two layers of one shape got each other's weights when the checkpoint listed them in
  another order, and `validateAllParametersMapped` passed. Now every parameter is matched by name before any is
  matched by shape, and the name is the parameter's path in the module tree, its `TensorId`
  (`model.head.score.weight`): unique in a model whose layers have unique names. A file may leave out leading
  segments (`score.weight`) or put its own in front (`module.model.head.score.weight`). Under a `model.*` layer
  and in the shape fallback a tensor is assigned only when one tensor and one parameter are left to choose from.
  **Behaviour change:** when there is a choice and no name decides, no parameter is changed,
  `MappingResult.ambiguousParams` lists each parameter with its candidates, and `validateAllParametersMapped`
  throws. A file whose tensors have no usable names but are known to be in the order of the parameters loads as
  before with `MappingConfig(ambiguousShapeMatch = AmbiguousShapeMatch.IN_ORDER)`. A layer that is used twice
  counts as one parameter. `ModuleNode.parameterIds()` (`skainet-lang-core`) lists the `TensorId` of every
  parameter without assigning anything.
  before with `MappingConfig(ambiguousShapeMatch = AmbiguousShapeMatch.IN_ORDER)`.
- **F16 tensors in a SafeTensors file written by SKaiNET** (`skainet-io-safetensors`): `SafeTensorsWriter.tensorF16`
  and `floatArrayToF16Bytes` round each FP32 value to the nearest half float, a tie to the even neighbour, as NumPy
  and PyTorch do. Before, the value was truncated, so about every second weight was one step too low: 0.1 was
  written as `0x2E65` where NumPy writes `0x2E66`, and the float just below 2 as the half float below 2.
- **Int32 operands reach their kernels** (`skainet-backend-cpu`): the helper that hands the array of a dense Int32
  tensor to a kernel had a condition that was always true, so it gave no array for any tensor. Comparisons, `where`
  and `convert` on Int32 tensors gave the right results but read one element at a time. Measured on the JVM for a
  million elements: `greater` 0.5 ms (was 21 ms), `where` 0.8 ms (was 68 ms), `convert` to FP32 0.09 ms (was 8.8 ms).
  The changelog entry for the comparisons said that Int32 operands ran as kernels over plain arrays; they do now.
- **F16 tensors in a GGUF file written by SKaiNET** (`skainet-io-gguf`): `GGUFWriter` converts FP32 values to half
  floats rounded to nearest, a tie to the even neighbour, as ggml does. Before, it rounded a tie up, and a value
  whose mantissa rounded up into the next power of two lost the carry: the float just below 2 was written as 1.
  This reached every tensor `skainet-quantize` keeps dense as F16. `checkQuantizeCliReadback`
  (`skainet-test-groundtruth`) now runs `skainet-quantize` and has llama.cpp quantize the same input; the
  tool's output must hold the same bytes for every tensor.
- **Quantizers write the bytes llama.cpp writes** (`skainet-lang-core`): `Q8_0Quantizer`, `TernaryCodec.encodeTq1_0`
  and `encodeTq2_0` round a value halfway between two codes away from zero, as C's `roundf` does. Before, such a
  value went towards positive infinity (Q8_0) or to the even neighbour (ternary), which gave another code than
  llama.cpp for the same weight. `Q4_0Quantizer` writes a block scale below the normal half-float range rounded to
  nearest even, where it truncated. Both only show for particular values: weights on an exact half step, and
  blocks whose largest weight is below about 5e-4. `checkQuantizeReference` (`skainet-test-groundtruth`) holds the
  four quantizers to llama.cpp's own blocks, byte for byte, on suite TS-102 of skainet-ground-truth.
- **GGUF files written by SKaiNET follow the dimension order of the format** (`skainet-io-gguf`, #1672):
  `GGUFWriter` stores a tensor's dimensions fastest-changing first, as llama.cpp and `gguf-py` expect. Before, it
  stored them unreversed, so other tools saw every tensor of rank 2 and above transposed; this included the
  output of `skainet-quantize`. `GgufTensorEntry.shape` is the tensor's own shape (`[out, in]`), and the writer
  reverses it. The last tensor is now padded to the alignment; without that, llama.cpp refused a file whose last
  tensor did not end on a boundary. Every file carries `skainet.writer.revision`, a note of provenance that no
  reader needs. `checkGgufWriterReadback` (`skainet-test-groundtruth`) reads the writer's files back with
  `gguf-py` and with llama.cpp's own reader.
  **Behaviour change:** `StreamingGgufParametersLoader` returns the file's dimension list by default, so a file
  written by this version loads with reversed shapes unless you pass
  `WeightForm(shape = WeightShapeOrientation.OUT_IN)`. `OUT_IN` now reverses tensors of every rank, not only 2-D
  ones, and the views of `StreamingGGUFReader.loadTensorView` and `loadTensorViewMapped` have the tensor's own
  shape, where they had the file's dimension list. Files written by 0.68.0 and earlier keep their unreversed
  dimensions; write them again to correct them.
- **Broadcasting with a tensor without elements** (`skainet-backend-cpu`): an extent of 0 against 1 gave 1, so
  `add` of a `[0, 3]` and a `[1, 3]` tensor returned three elements. It is now 0, as in NumPy and PyTorch, for every
  operation of the CPU backend that broadcasts. On Apple targets an operation on a tensor without elements failed
  in the Accelerate kernels with an index error; it now takes the common path.
- **Graph inputs matched by a part of a node id** (`skainet-compile-dag`): `ComputeGraphExecutor` gave an input to
  every input node whose id contained the key, so a tensor fed as `a` also replaced a constant called `init_mask`.
  A node now takes the key that is its id or the name of its output; only a node no key names is still matched by
  a part of its id.
- **A loss that is infinite or NaN gave a NaN gradient everywhere** (`skainet-compile-dag`, #1705): the backward pass
  built its seed as `loss * 0 + 1`, which is NaN for a loss that is not finite, although the gradient does not depend
  on the value of the loss. The seed is now 1 whatever the loss holds, as in PyTorch. Found by the TS-024 case that
  masks with minus infinity.
- **An imported ONNX `Transpose` ignored its `perm`** (`skainet-compile-dag`, `skainet-io-onnx`, #1698): the graph
  executor swapped the last two axes whatever the node said, so `perm = [0, 2, 3, 1]` or the ONNX default (all axes
  reversed) gave a tensor of the wrong layout. The executor now applies the permutation. Found by the ONNX Runtime cases.
- **ONNX `Split` without sizes** (`skainet-io-onnx`, #1698): a `Split` into equal parts (`num_outputs`, or one part
  per output) failed when the graph ran. It is now imported and run.
- **ONNX `Slice` with a step other than 1 is refused at import** (`skainet-io-onnx`, #1698); before, the import
  passed and the graph failed when it ran.
- **Shapes the ONNX importer declares** (`skainet-io-onnx`, #1698): for a model without value information the shape
  was wrong for `Concat` and `Split` on a negative axis, `Reshape` with `0` or `-1`, `Slice` with negative or
  out-of-range bounds, `Transpose` with `perm`, and `MatMul` by a vector or with broadcast batches. The values
  were right; a later node that read the declared shape was given a wrong one.
- **The shape an imported 2D `Conv` declares** (`skainet-io-onnx`): for a model without value information the importer
  declared the shape of the input as the shape of the output. It now computes the output shape from the weight,
  the strides, the padding and the dilations. The values were right; a later node that read the declared shape
  was given a wrong one. Found by the ONNX Runtime cases.
- **Training from Java works** (`skainet-compile-dag`, `skainet-lang-core`, #1692): `Training.context(SKaiNET.context())`
  creates the context a `TrainingLoop` trains in. The context from `SKaiNET.context()` records nothing, so every
  training call with it failed, and Java had no call for one that does. `TrainingLoop.step` and `train` also failed
  when they read the loss, which is a tensor without dimensions; they read it correctly now. A Java test trains a
  model with `step`, `train` and `fit`.
- **Gradients of broadcast inputs whose first dimension is 1** (`skainet-compile-dag`): the gradient of a `[1, 3]`
  input broadcast against `[2, 1, 3]` was summed into a single number, which was wrong for every element, and no error
  was raised. The gradient of a `[1]` input, such as the bias of a layer with one output, had the shape `[]`; its value
  was right. Both now have the shape and the values of the input's own gradient.
- **Batch normalization of images after more than one training batch.** The running variance was updated with a factor
  of shape (C), which broadcast its (1,C,1,1) to (1,C,1,C), so the next evaluation failed in a reshape. The factor now
  has the shape of the variance.
- **IRPA: a file range above 2 GiB is written (#1422).** `IrpaWriter` on JVM and Android refused a
  `ConstantSource.FileRange` larger than `Int.MAX_VALUE` bytes, because it mapped the whole range with one
  `FileChannel.map` call. The range is now mapped as a sequence of windows of at most `Int.MAX_VALUE` bytes and
  streamed in order, so the bytes in the archive are the same as in the source file. Native and wasm are unchanged:
  they have no file-range path yet.
- **Cross-entropy with a masked class (a logit of `-inf`).** `CrossEntropyLoss` with class indices returned NaN
  for the loss and for every gradient of the row. Two causes: the loss multiplied the log-probabilities by a one-hot,
  and `0 * -inf` is NaN; and the gradient tape made its zero tensors as `x * 0`, which is NaN where `x` is infinite.
  The loss now picks the target's log-probability with `gather`, and the tape clamps before it multiplies by zero.
  A masked class gets a gradient of exactly 0, and a masked target gives a loss of `+inf`, as in PyTorch. Soft
  targets are unchanged: a probability of 0 on a masked class still gives NaN, as `-(p * log_softmax)` does in
  PyTorch.
- **bf16 log-softmax through IREE on x86_64.** The StableHLO export of log-softmax counts the entries at the maximum
  with a mask, and turned the mask into numbers with `stablehlo.convert` from `i1`. For bf16 on x86_64, iree-compile
  3.11 lowers that convert to a call of `__truncsfbf2`, which its linker cannot resolve, so the module did not
  compile. The export now uses `stablehlo.select` of 1 and 0, as the comparison operations already do. The values
  are the same in every bit.

### Removed

- **Image code moved to SKaiNET-vision** (#1747): core keeps the general transform pipeline and no use-case code,
  as with audio. Removed: the whole `skainet-io-image` module (`PlatformBitmapImage`, image/tensor conversion); from
  `skainet-data-transform` the image steps (`resize`, `crop`, `centerCrop`, `rotate`, `pad`, `toTensor`), the presets
  `imageNetPreprocessing`, `mnistPreprocessing`, `cifar10Preprocessing` and the constants `ImageNet`, `CIFAR10Norm`,
  `MNISTNorm`; from `skainet-data-media` the classes `Image`, `ImageLayout`, `ColorSpace`, `BoundingBox`,
  `Letterbox`; and the `skainet-grayscale-cli` sample. `skainet-data-transform` keeps `Transform`, `pipeline()` and
  the tensor steps and no longer depends on an image module.
  `0.68.0` is the last version with these classes on Maven Central and stays there; with a later release take them
  from https://github.com/SKaiNET-developers/SKaiNET-vision, where the packages are `sk.ainet.vision.image`,
  `sk.ainet.vision.transform` and `sk.ainet.vision.media` and the names are unchanged. There is no deprecation release.
- **`skainet-data-media` is removed; `Audio` and `ChannelLayout` moved to SKaiNET-audio** (#1748): after the image
  classes went to SKaiNET-vision the module held only these two, which are audio value types. The module is no longer
  built, published or listed in the BOM. `0.68.0` is its last version on Maven Central and stays there; with a later
  release take the classes from `sk.ainet.audio:audio-media` (SKaiNET-audio 0.3.0 or later), where the package is
  `sk.ainet.audio.media` and the names are unchanged. There is no deprecation release.

- **`skainet-compile-c` moved to SKaiNET-labs** (#1735): Arduino C/C++ generation is no longer part of this
  repository or of the SKaiNET BOM. `sk.ainet.core:skainet-compile-c:0.68.0` is the last version on Maven Central
  and stays there. The code and its history continue as a standalone Gradle project at
  https://github.com/SKaiNET-developers/SKaiNET-labs/tree/main/arduino, which depends on SKaiNET from Maven Central;
  the package is unchanged. There is no deprecation release: pin `0.68.0` of the artifact, or build from
  SKaiNET-labs. Limitation of 0.68.0: for a dense layer with ReLU the generated C++ returned 15 wrong scores of 27
  on a host while the JVM CPU backend was right, so check the numbers of generated code before relying on them;
  in SKaiNET-labs an export is refused unless the caller opts in. The export contracts in `sk.ainet.compile.export`
  and the StableHLO backend are unchanged.
- **`skainet-compile-minerva` moved to SKaiNET-labs** (#1716): the Minerva secure MCU export backend is no longer
  part of this repository or of the SKaiNET BOM. `sk.ainet.core:skainet-compile-minerva:0.68.0` is the last version
  on Maven Central. The code, its documentation and its history continue as a standalone Gradle project at
  https://github.com/SKaiNET-developers/SKaiNET-labs/tree/main/minerva, which depends on SKaiNET from Maven Central;
  package and task names are unchanged. There is no deprecation release: pin `0.68.0` of the artifact, or build from
  SKaiNET-labs. The export contracts in `sk.ainet.compile.export` are unchanged.

## [0.68.0] - 2026-12-08

Headline: **more of the training toolbox, and a vector index.** A training run is a lazy sequence of reports, with
early stopping and gradient clipping as operators on it. Five optimizers (RMSProp, AdaGrad, AdaDelta, Adamax,
LaProp), seven activations, global and 1D pooling, zero padding and cropping, two regression losses, two regression
metrics and `DistillationLoss` are new. The new module `skainet-index-turbovec` is a quantized vector index: a port
of the Rust library turbovec that stores embeddings in 2 to 4 bits per coordinate and reads and writes its file
format. Softmax collapse is fixed in `logSoftmax` and cross-entropy, and the backward pass of attention is many
times faster. **This release has breaking changes**: the memory planner's own transformer estimate and its
`kv`/`forward` fields are removed without a deprecation release, a plan without a cost model is now weights and
heap headroom for every format, and `logSoftmax` at a dominating entry returns a number around `-1e-8` where it
returned `0`. The entries below give the migration.

### Fixed

- **Softmax collapse: cross-entropy keeps the gradient of a dominating target (#1646).** With a margin above
  about 16.6 in FP32, `logSoftmax` returned exactly 0 at the largest logit, `CrossEntropyLoss` had a loss of 0 and
  no gradient at the target, and the gradients of a row no longer summed to zero (Barron et al. 2026,
  https://arxiv.org/abs/2610.31642). `logSoftmax` now computes `(x - max) - log1p(sum of the others)` in the
  Kotlin kernel, the native kernel and the StableHLO export, and the backward passes of `softmax` and `logSoftmax`
  restore the zero sum. Values of `logSoftmax` at a dominating entry change from `0` to a number around `-1e-8`;
  nothing else moves by more than rounding. Held to a float64 reference by the ground-truth suite `TS-021`.
  New page *Softmax collapse* under Mathematical theory, and hand-written sections for both operators.
  Cross-entropy with probabilities as targets has a second defect of the paper, which is still open.
- **`permute` and elementwise operations with a general broadcast leave the per-element path (#1639).** On dense
  FP32, `add`, `subtract`, `multiply` and `divide` took a fast path only for equal shapes, a scalar and a
  last-dimension bias; any other broadcast (`[..., s, 1]` against `[..., s, s]`, a 1 in the middle, both operands
  broadcasting) is now one pass over the output. `permute` copies along the last output axis with one fixed source
  stride, without a division per element. Both are in the common backend. With #1636 this is most of the attention
  backward pass: one self-attention of a Whisper-tiny encoder layer, forward and backward at batch 32, went from
  6.8 s to 1.9 s. Held to PyTorch by suites `TS-019` and `TS-020` of skainet-ground-truth.
- **An identity `permute` no longer doubles its gradient (#1639).** It returned the input tensor itself, so a
  gradient tape saw the result and the input as one node and added the gradient twice. It now returns a tensor of
  its own that shares the data. Found by `TS-020`.

- **A matrix product with batch dimensions on both operands has a kernel (#1636).** `matmul` of dense FP32 tensors
  of rank 2 or more, with leading dimensions that are equal or broadcast (`[b, h, 1, s, d] · [b, h, r, d, s]`), ran
  through the per-element loop. It is now the rank-2 product of each pair of trailing matrices: the direct loop on
  every platform, and on the JVM the registered FP32 kernel for large matrices, split over the schedule by matrix.
  The backward pass of `scaledDotProductAttention` is five such products: one self-attention of a Whisper-tiny
  encoder layer (6 heads, 400 frames, head dimension 64) went from 12.1 s to 0.24 s for forward and backward at
  batch 1, and it runs with `skainet.strict.kernels=true`. Held to PyTorch by suite `TS-014` of
  skainet-ground-truth.

### Removed

- **The memory planner's own transformer estimate is removed.** The engine prices weights; what a model allocates
  besides them is supplied by the architecture library as a `RuntimeCostModel` (added in 0.67.0). Removed from
  `skainet-lang-core`: `ModelGeometry`, `KvCacheMode`, `kvBytesFor`, `MemoryPlans.kvElements`,
  `MemoryPlans.forwardBytes`, `PlanInput.geometry`, `PlanInput.kvMode`, `PlanInput.prefillChunk`,
  `PlanInput.DEFAULT_PREFILL_CHUNK`, `MemoryPlan.kvBytes`, `MemoryPlan.kvBytesAlternate`,
  `MemoryPlan.forwardBytes`, `PlannerProfile.kvMode` and `PlannerProfile.prefillChunk`. Removed from
  `skainet-io-gguf`: `StreamingGGUFReader.ggufGeometry()` and the `prefillChunk` and `kvMode` parameters of
  `planInput`. The removal is direct, without a deprecation release. SKEEP-003 is amended.

  **A plan built without a cost model is now weights and heap headroom**, for GGUF as for safetensors and ONNX.
  Until now a GGUF plan added the engine's estimate of a KV cache and a forward slab; that estimate did not match
  what SKaiNET-transformers allocates.

  Migration:

  - with SKaiNET-transformers (0.67.0 or later): `reader.planInput(ctx, runtime = reader.decoderMemoryCost())`, or
    `metadata.memoryCost()` for Gemma;
  - without it: implement `RuntimeCostModel` for your architecture and pass it as `runtime`;
  - `plan.kvBytes` is `plan.modelScopeBytes`, `plan.forwardBytes` is `plan.stepScopeBytes`.
- `skainet-plan` loses `--kv` and `--prefill-chunk` and plans weights only; it prints a line that says so. A plan
  that includes a model's caches comes from the tool of the architecture library.

### Changed

- **`PlannerProfile.kvAutoQuantizeAbove` is `cheaperVariantAbove`.** It is the share of the budget above which a
  profile takes the variant the cost model offers through `cheaper()`. A profile no longer names a cache format,
  and a plan without a cost model is never switched. The profile report prints "cheaper variant over 80.0%".
- **`MemoryPlan` stores `modelScopeBytes` and `stepScopeBytes`** as constructor properties, in the place of
  `kvBytes`, `kvBytesAlternate` and `forwardBytes`.
- **`TraceEvent.Plan` carries `modelScopeBytes` and `stepScopeBytes`** instead of `kvBytes` and `forwardBytes`, and
  the Perfetto export writes the plan's arguments as `model_scope` and `step_scope` instead of `kv` and `forward`.
  A consumer of exported traces that reads the old keys has to follow.
- **A plan suggests a shorter context only when it saves memory.** The `--ctx N` suggestion is priced through the
  cost model and left out when the saving is zero, as it is for a plan without one.
- `StreamingGGUFReader.planInput` takes its default context from the header's `<arch>.context_length`, as before,
  and reads no other architecture key. The plan header no longer prints "N layers".

### Added

- **`skainet-index-turbovec`: a quantized vector index (#1658).** New module with `TurboQuantIndex`: it stores
  vectors in 2, 3 or 4 bits per coordinate and finds the stored vectors with the largest inner product with a query.
  A port of the Rust library turbovec 1.1.2: the stored codes are bit-identical to the reference on JVM, Native, JS
  and Wasm, and search returns the same indices with scores within `1e-5`. `calibrate`, `add` and `search` take a
  `FloatArray` or a `Tensor<FP32, Float>` of shape `[rows, dim]`. `search` takes an optional mask, and `swapRemove`
  removes a vector by position. `IdMapIndex` wraps the index with caller-chosen 64-bit ids: `add(vectors, ids)`,
  `remove(id)`, and `search` with an optional allowlist of ids. `toBytes` and `fromBytes` on both classes save and
  load an index in the turbovec file format, version 8: the Rust library loads these bytes, and files it wrote load
  here. On a JVM started with `--add-modules jdk.incubator.vector`, on a CPU with 256-bit vectors, the search uses a
  Vector API kernel (one query against 100 000 vectors of 768 dimensions at 4 bits: 7.6 ms; scalar: 40 ms); results
  are identical with and without it. No file or stream API yet. Depends on `skainet-lang-core` only. Benchmarks:
  `TurboQuantIndexBench` in `jvm-cpu-jmh`. Documentation: the tutorial "Vector search: getting started", two how-to
  guides, an explanation page and a reference page, with samples run in CI.

- **LaProp optimizer.** `LaPropOptimizer` and the factory `laprop()` in `sk.ainet.lang.nn.optim`, and
  `Optimizers.laprop()` for Java: Adam with the gradient divided by the root of its second moment before the
  momentum is taken (Ziyin, Wang and Ueda 2020, https://arxiv.org/abs/2002.04839, Algorithm 1). The defaults are
  those of the paper (`lr = 4e-4`, `beta1 = 0.9`, `beta2 = 0.999`, `epsilon = 1e-15`). Weight decay is decoupled
  by default; `decoupledWeightDecay = false` adds it to the gradient. `torch.optim` has no LaProp, so the
  ground-truth suite `TS-009` holds it to the algorithm of the paper, which the suite checks against the form of
  the authors' code.
- **`DistillationLoss`: knowledge distillation from teacher logits (#1646).** `forward(studentLogits,
  teacherLogits)` gives `T² · KL(softmax(teacher / T) ‖ softmax(student / T))`, with the gradient `T · (q - p)`
  computed from the difference of the logits. It is exactly zero when student and teacher are equal, where the
  difference of two probabilities is rounding noise (softmax cancellation: Barron et al. 2026,
  https://arxiv.org/abs/2610.31642). `Losses.distillation()` for Java. Held to a float64 reference by the
  ground-truth suite `TS-022`. `CrossEntropyLoss` with probabilities as targets is unchanged.
- **Two tensor operations: `log1p` and `stopGradient`.** `log1p(x)` is `log(1 + x)` for an argument far below 1.
  `stopGradient(x)` has the value of `x` and no gradient, which is how a loss sets a gradient of its own. Both are
  on `TensorOps` (an implementation of that interface outside this repository has to add them), with a backward
  rule, the tensor extensions `log1p()` and `stopGradient()`, and a StableHLO export (`stablehlo.log_plus_one`;
  an identity).
- **Two regression metrics: `MeanAbsoluteError` and `MeanSquaredError`** in `sk.ainet.lang.nn.metrics`, with the
  factories `meanAbsoluteError()` and `meanSquaredError()`. They accumulate over batches like the classification
  metrics, so `evaluate` and `run.epochs` report them. Held to scikit-learn by the ground-truth suite `TS-008`,
  whose metric cases gain the target encoding `value`.
- **A training run is a sequence of reports (SKEEP-010).** `run.steps(ctx, data)` gives a lazy
  `Sequence<StepReport>` and `run.epochs(ctx, train, validation, metrics)` a `Sequence<EpochReport>`, in
  `sk.ainet.lang.nn.training`. Nothing is trained until the sequence is pulled. The epoch limit is `take`, the
  history is `toList()`, and two operators are new: `stopWhen(reason) { }` and `untilNoImprovement(patience) { }`
  (early stopping). The operator that ends a run writes its reason on the last report (`stoppedBy`). Epochs are an
  aggregation of steps, so a condition on a step can end a run inside an epoch; that epoch is reported as not
  complete. There is no callback interface. `evaluate(model, ctx, data, loss, metrics)` runs a model over a data
  set in the evaluation phase. Java: `TrainingLoop.fit(...)` returns the history as a list. `trainStep`,
  `TrainingRunner.step` and `TrainingRunner.train` are unchanged.
- **Gradient clipping: `optimizer.clipGradNorm(maxNorm)` and `optimizer.clipGradValue(limit)`**, optimizers that
  wrap another one and clip the gradients before its step, by the rules of `torch.nn.utils`. The ground-truth
  suite `TS-009` holds both.
- **Zero padding and cropping of a feature map.** `ZeroPadding2d` and `Cropping2d` in `sk.ainet.lang.nn`, the
  function `crop2d(left, right, top, bottom)` on a tensor beside the existing `pad2d`, and the DSL entries
  `zeroPadding2d` and `cropping2d`, each also with one amount for every side. Cropping is two `narrow`
  operations. Values and gradients are held to PyTorch by the ground-truth suite `TS-017`. `NeuralNetworkDsl`
  gains two methods. The graph DSL tutorial now shows how two branches are merged with operations (add,
  concatenate, average, maximum, minimum).
- **Two regression losses: MSLE and MAPE.** `MSLELoss` (mean squared logarithmic error) and
  `MAPELoss` (mean absolute percentage error, in percent) in `sk.ainet.lang.nn.loss`, with `Losses.msle()` and
  `Losses.mape()` for Java. Both are composed from tensor operations, so the gradient tape records them. They
  follow the Keras conventions: MSLE counts a value below zero as zero, MAPE divides by `max(|target|, 1e-7)`.
  They are held to the reference by ground-truth suite `TS-016` (values and gradients).
- **Global pooling and 1D pooling.** `GlobalAvgPool2d`, `GlobalMaxPool2d`, `MaxPool1d` and `AvgPool1d` in
  `sk.ainet.lang.nn`, the functions `globalAvgPool2d()`, `globalMaxPool2d()`, `maxPool1d()` and `avgPool1d()` on a
  tensor (`sk.ainet.lang.tensor`), and the same four entries in the network DSL. Global pooling gives `[N, C]`
  (`keepDims = true` gives `[N, C, 1, 1]`), and a `dense` layer that follows infers its input size. They are
  composed from `maxPool2d` and `avgPool2d`, so there is no new kernel and `TensorOps` does not change. Values and
  gradients are held to PyTorch by the ground-truth suite `TS-015`. `NeuralNetworkDsl` gains four methods, which
  an implementation of that interface outside this repository has to add.
- **Seven more activations: ReLU6, hard sigmoid, hard swish, softplus, Mish, SELU and PReLU.** Each is a function
  on a tensor (`relu6()`, `hardSigmoid()`, `hardSwish()`, `softplus(beta)`, `mish()`, `selu()`, `prelu(slope)` in
  `sk.ainet.lang.tensor`) and a module in `sk.ainet.lang.nn.activations`; all but PReLU also have an entry in the
  network DSL. `PReLU` has a learned slope, one for the whole input or one per channel. They are composed from
  existing operations, so every backend, the gradient tape and the graph export handle them without a new kernel.
  Values and gradients are held to `torch.nn.functional` by the ground-truth suite `TS-018` (18 cases), and
  `ComposedActivationsTest` runs the suite's forward cases on every target. New how-to page *Choose an
  activation*.

- **Four more optimizers: RMSProp, AdaGrad, AdaDelta and Adamax.** `RmsPropOptimizer`, `AdaGradOptimizer`,
  `AdaDeltaOptimizer` and `AdamaxOptimizer` in `sk.ainet.lang.nn.optim`, with the factories `rmsprop()`,
  `adagrad()`, `adadelta()` and `adamax()` and their Java counterparts on `sk.ainet.java.Optimizers`. They
  implement `Optimizer` like SGD and Adam, have a mutable `lr` for schedules, take L2 weight decay, and each has
  `reset()`. The update rules and defaults are those of `torch.optim`, and the ground-truth suite `TS-009` holds
  them to it (see *Optimizer cases* below). New how-to page
  *Choose an optimizer*; its examples are compiled and run by `skainet-docs-samples` (`OptimizerChoice.kt`).

- **Optimizer cases in the ground-truth harness.** `skainet-test-groundtruth` can check an optimizer against
  `torch.optim`: a fixture named `optimizer.<name>` holds a value, one gradient per step and the value after every
  step, and `OptimizerExecutor` (`GroundTruthValidator.validateOptimizer`) runs it on the SKaiNET optimizer. The
  suite `TS-009` of `skainet-ground-truth` has 24 cases for SGD, Adam, AdamW, RMSProp, AdaGrad, AdaDelta and
  Adamax; SGD and Adam had unit tests only before. The Ground Truth Validation workflow now also runs when
  `sk.ainet.lang.nn.optim` changes.

- **The ground-truth harness checks gradients.** A fixture can store the gradients of its inputs (`grad_input_<i>`)
  and the seed of the backward pass (`grad_result`). `GroundTruthValidator.validate(testCase, validateGradients =
  true)` records the operation, starts the backward pass from the seed and compares what arrives at each input; it
  needs a validator created with a `TrainingExecutionContext`. Until now this option reported every gradient as
  failed. The harness also runs `scaled_dot_product_attention` cases, and suite `TS-013` of `skainet-ground-truth`
  (14 cases over every option of the forward) is validated forward and backward against PyTorch autograd.

- **Every reference value comes from `skainet-ground-truth`; the repository holds no reference script.**
  `scripts/reference/` is removed. Its five generators are suites there: `TS-010` transposed convolution and
  `TS-011` group normalization (PyTorch), `TS-012` Silero VAD (ONNX Runtime), and `TS-101` GGUF dequantization in
  the new `llamacpp` module (llama.cpp, with the C harness). The check of the attention backward derivation is
  part of suite `TS-013` there, which also stores the gradients as fixtures.

  The tests of other modules still run on every target: `skainet-test-groundtruth` exports a suite as a Kotlin
  object (`exportGroundTruthFixtures`), and writes `GgufIqTables.kt` and the two dequantization fixtures of
  `skainet-io-gguf` from `TS-101` (`exportDequantReference`, which replaces
  `:skainet-io:skainet-io-gguf:generateDequantReference`). `checkGroundTruthFixtures` and `checkDequantReference`
  fail when a committed file is not the export of its suite; the Ground Truth Validation workflow runs both. The
  dequantization reference is unchanged bit for bit. `ConvTranspose2dTorchReference` and `GroupNormTorchReference`
  are replaced by `ConvTranspose2dGroundTruth` and `GroupNormGroundTruth`, and the Silero golden text file by
  `SileroVadGroundTruth`.

  The harness runs `conv_transpose2d` and `group_norm` cases. `group_norm` runs the `GroupNormalization` layer, so
  `OperationExecutor` and `GroundTruthValidator` take an optional `ExecutionContext`
  (`GroundTruthValidator(context)`), and `OperationParams` has `outputPadding`, `numGroups` and `eps`.

- **The loading helpers take the architecture library's cost model.** `ResolvedGguf.resolve`, `AndroidGguf.plan`,
  `AndroidGguf.fits` and `AndroidGguf.profiledPlan` open the file themselves, so they take a factory,
  `runtime = { reader -> ... }`, that builds the `RuntimeCostModel` from the open header. The default plans weights
  only.

## [0.67.0] - 2026-12-03

Headline: **the engine is neutral about model architecture.** The KV cache family and the built-in model families
are removed; both now live in SKaiNET-transformers, and callers pass a family registry and a name map where the
engine used to assume one. The memory planner takes what a model costs besides its weights from the library that
knows the architecture (`RuntimeCostModel`), so its own transformer estimate can go in a later release.
`fakeQuantize` makes activation quantization a graph op, and a `Linear` over a ternary weight now quantizes its
input on every backend and in the StableHLO export. **This release has breaking changes**: the removals are direct,
without a deprecation release, the registry and name-map defaults changed, `TensorOps` has a new abstract method,
and results of ternary `Linear` layers on JVM and Android change by up to one int8 step per input value. The
entries below give the migration.

### Added

- **`fakeQuantize`: activation quantization as a graph op.** `TensorOps.fakeQuantize(x, FakeQuantMode.I8_ABSMAX)`
  rounds a float tensor onto the int8 absmax grid of the ternary kernels (one scale per vector along the last axis)
  and returns it in its own dtype, so the rounding can be recorded, exported and trained through. CPU kernel on the
  numbers of `I8Absmax`, straight-through backward rule, Java facade `TensorJavaOps.fakeQuantize`, and a StableHLO
  lowering (`abs`, `reduce` max, `floor(v + 0.5)`, `clamp`, `select`) that a target can keep fused as the composite
  `skainet.fake_quantize`. FP32, FP16 and BF16 modules agree with the CPU backend on IREE 3.11.0. First part of #1505;
  no layer calls the op yet.

- **The memory planner takes a model's other costs as input.** `PlanInput.runtime` carries a `RuntimeCostModel`
  from the library that knows the architecture: `costs(ctx)` returns the plan's lines besides the weights, each a
  `RuntimeCost` with a `CostScope` (`MODEL` for memory held while the model is loaded, `STEP` for one forward pass),
  and `cheaper()` offers a variant that needs less, as a `RuntimeCostAlternative`. A plan that does not fit suggests
  that variant, and a `PlannerProfile` takes it once the plan passes the profile's threshold. `MemoryPlan` gains
  `runtimeCosts`, `modelScopeBytes` and `stepScopeBytes`. `planInput` of the GGUF, safetensors and ONNX readers take
  `runtime`, so a safetensors or ONNX plan is no longer limited to weights. Without a cost model every plan has the
  numbers and the report it had before.

### Changed

- **`PlanInput` and `MemoryPlan` have one more constructor parameter** (`runtime`, `runtimeCosts`; both last, with
  a default). Kotlin callers compile unchanged; the JVM signatures of the constructors and of `copy` change. The
  `planInput` extensions of the three readers get a new last parameter, which changes their JVM signatures too.
- **The planner's own transformer estimate is on its way out.** `ModelGeometry`, `KvCacheMode`,
  `MemoryPlans.kvElements`, `MemoryPlans.forwardBytes`, `StreamingGGUFReader.ggufGeometry()` and the `geometry`,
  `kvMode` and `prefillChunk` fields of `PlanInput` still work and are not yet annotated as deprecated. They will be
  removed once SKaiNET-transformers supplies its own cost model. New callers pass `PlanInput.runtime`.
- **`TensorOps` has a new abstract method, `fakeQuantize`.** Implementors of the interface must add the override
  (#1505).
- **A `Linear` over a ternary weight quantizes its input on every backend.** When the weight's encoding asks for int8
  activations (`TQ1_0`, `TQ2_0`, `BITNET_B1_58`, `TernaryPacked`), `Linear` now calls
  `fakeQuantize(input, FakeQuantMode.I8_ABSMAX)` before the matmul. Until now only a backend with an int8 ternary
  kernel registered (wasm) quantized, inside the kernel dispatcher; the default JVM and Android backends computed on
  the unquantized activation, and the StableHLO export did not quantize at all. **Results of ternary `Linear` layers
  on JVM and Android change** by up to one int8 step per input value. Dense, `Q*` and `BITNET_PLANES` weights are
  unaffected. The quantization is now part of the traced graph and of the exported module; a ternary `Linear`
  exported with `PackedConstantHandling.DEQUANTIZE` agrees with the CPU backend on IREE 3.11.0. SKEEP-003 decision 5
  is amended accordingly. Closes #1505.

- **Family registries default to empty.** `FrontEndResolver`, `TextFrontEnds.resolver` and
  `TokenizerFactory.resolver` took `ModelFamilyRegistry.builtIn` by default and now take
  `ModelFamilyRegistry.empty`. Tokenizers and front ends resolve from side files and metadata as before. Without a
  registry, `identify(view).family` is the lower-cased architecture (`qwen2`, not `qwen`) and no family decorates
  the result.
- **Name maps are supplied by the caller.** `StreamingGGUFReader.nameMap(registry)` and `tensorIds(map)` have no
  default any more. `StreamingGGUFReader.planInput` defaults `nameMap` to `null`; `ResolvedGgufLoading.resolve`,
  `AndroidGgufLoading.plan` and `AndroidGgufLoading.profiledPlan` take a `registry` (default empty). A plan built
  without a name map has the same numbers and identifies weights by their checkpoint names, so
  `skainet plan --list` matches checkpoint names (`blk.3.*`).
- The plan report prints its "unmapped tensors" line only when some weights were identified and others were not.
  A plan built without any name map (SafeTensors, ONNX, GGUF without a registry) no longer lists every tensor there.

### Removed

- **The KV cache family is removed from the engine.** The engine is neutral about architecture; KV caches, attention
  windows and rings over positions belong to the architecture library. No model, loader or application used these
  types. Removed from `skainet-lang-core`: `KvCacheStore`, `KvCacheConfig`, `KvCacheMemoryReport`,
  `DefaultKvCacheStore`, `TurboQuantKvCacheStore`, the `@KvCache` annotations and `KvCacheAnnotationResolver`,
  `CompressedKvAttention`, `WindowedKV`, `WindowedAttention`, `TurboQuantPresets` / `TurboQuantPreset` and
  `TurboQuantUsage`. Removed from `skainet-backend-cpu`: `JvmTurboQuantKernels`, which had no caller. The removal is
  direct, without a deprecation release. The TurboQuant codec stays (`TurboQuantCodec`, `TurboQuantConfig`,
  `RandomRotation`, `ScalarQuantizer`, `QjlResidual`, `BitPacker`), as do `TensorEncoding.TurboQuantPolar*`, the
  storage primitives, the attention op and the memory planner. SKEEP-003 decision 4 is withdrawn. Supersedes #1504.

  Migration, in SKaiNET-transformers:

  - a sliding-window cache (`DefaultKvCacheStore(slidingWindow = true)`, `WindowedKV`): `PositionalKVCache(window = N)`;
  - a compressed cache (`TurboQuantKvCacheStore`, `KvCacheStore.turboQuant(...)`): `TurboQuantKVCache`;
  - the presets (`TurboQuantPresets`): `TurboQuantKvPreset`. Its `safe-lowbit` stores keys as 8-bit TurboQuant
     codes, not as `Q8_0`.
- The tutorial "TurboQuant: Getting Started" is removed from the engine documentation; the page on TurboQuant now
  describes the codec only. The KV cache pages are in the SKaiNET-transformers documentation.

- **The engine ships no model families.** Removed from `skainet-model-identity`: `TransformerNameMaps`, the four
  descriptors in `sk.ainet.model.families` (`LlamaFamilyDescriptor`, `QwenFamilyDescriptor`,
  `GemmaFamilyDescriptor`, `BertFamilyDescriptor`) and `ModelFamilyRegistry.builtIn`. Which models exist, and how
  they spell their tensors, is knowledge of the architecture library. The mechanism stays: `ModelIdentity`,
  `ModelFormat`, `CheckpointView`, `NameMap`, `RoleTableNameMap`, `ModelFamilyDescriptor`, `ModelFamilyRegistry`
  (`empty`, `of(...)`, `+`). The removal is direct, without a deprecation release. SKEEP-006 is amended.

  Migration:

  - with SKaiNET-transformers: pass `TransformersFamilies.registry` where a registry is taken; the name tables are
    `sk.ainet.apps.llm.families.TransformerNameMaps`;
  - without it: declare a `ModelFamilyDescriptor` per family and build `ModelFamilyRegistry.of(...)`.

## [0.66.0] - 2026-11-30

Headline: **every tensor type a ggml 1.0 writer produces now loads from GGUF, and Silero VAD imports end to end
from ONNX.** The new decoders (IQ1, IQ2, IQ3, MXFP4, NVFP4, Q1_0, Q2_0, F8_E4M3, plus Q4_1 and the K-quants) are
held bit for bit to llama.cpp's own reference data, which also exposed and fixed wrong Q2_K and Q3_K decoding. The
ONNX importer gains `LSTM`, `If` with a constant condition and import-time constant folding. Dense FP32 matmul is
faster on three tiers: Kotlin/Native through the C kernels, Android through JNI (FP16 and BF16 too), and the JVM,
where a heap product now runs on the context's schedule. Training fixes: normalization layers built with default
parameters train, and a projection on activations with batch dimensions no longer takes the scalar fallback. The
StableHLO export lowers thirteen more operators (eight elementwise ops, `tril`, `pad2d`, `unfold`, `conv3d` and
`convTranspose1d`), each checked against the CPU backend on IREE. No breaking changes.

### Documentation

- **The operator docs generator writes Markdown.** `GenerateDocumentationTask` with `DocumentationFormat.MARKDOWN`
  threw `NotImplementedError`; it now writes `index.md`, one page per operator and `ops-status-matrix.md`, mirroring
  the AsciiDoc output. `scripts/test_docs_markdown_stub.py` keeps the stub from coming back. The HTML format is still
  a stub (#1418, contributed by @jay23606).
- **How SKaiNET handles GGUF is explained.** New explanation page *How SKaiNET handles GGUF*: the layered
  reading stack (`RandomAccessSource` → `StreamingGGUFReader` → `StreamingGgufParametersLoader` → checkpoint
  view), metadata-only inspection (tensor directory, typed metadata, memory planning from the header alone),
  the streaming loader's fail-fast pre-scan and its per-type policy (packed, ternary, widened to FP32), and
  how the tokenizer vocabulary travels in the file's own `tokenizer.ggml.*` metadata. The examples write,
  inspect, load and tokenize against a toy GGUF file and are compiled and run by `skainet-docs-samples`
  (`GgufHandling.kt`); the README points at the page from the GGUF quickstart.
- **Block layouts and llama.cpp reference data for the GGUF IQ1, IQ2, IQ3 and MXFP4 types.** New reference page
  *GGUF block layouts: IQ and MXFP4* gives the byte layout and decoding rule of the eight types `DequantOps` does not
  decode yet. `scripts/reference/gguf_iq_reference` links llama.cpp's own `ggml-quants.c` and generates the grid tables
  (`GgufIqTables`, not used yet) and a fixture of raw blocks with the floats llama.cpp decodes from them.
  `GgufIqDequantReferenceTest` holds every implemented type to it bit for bit; the existing `IQ4_NL` and `IQ4_XS`
  decoders pass (#1409).
- **`groupNorm` is documented.** New how-to page *Choose a normalization layer*: what `batchNorm`, `groupNorm` and
  `layerNorm` average over, when to prefer GroupNorm (small batches; Wu & He 2018) and its `torch.nn.GroupNorm`
  semantics. The example is compiled and run by `skainet-docs-samples` (`NormalizationLayers.kt`) (#1382).
- **The DARC validation of a metric shows in the docs.** `OperatorDocProcessor` now also collects every public
  `Metric` implementation and reads `@DarcValidated` from its `compute()` function (`metrics` in `operators.json`,
  schema updated). The operator coverage matrix gains a *Metrics* table with the ✅ / ⚠ / ✖ state, the reviewer and
  the date. Until now the annotation was read only from `TensorOps` functions, so the validation of `Precision`,
  `Recall` and `F1Score` was in the source and on no page (follow-up of #1235).
- **`convTranspose2d` has operator documentation.** New partial `partials/ops/tensorops/convtranspose2d.adoc`:
  definition and output-size formula, why it is not the inverse of `conv2d`, what `outputPadding` is for, and the
  checkerboard-artifact caveat. The examples are compiled and run by `skainet-docs-samples`
  (`TransposedConvolution.kt`). The coverage matrix shows ⚠ (prose, not yet DARC-validated) instead of ✖ (#1377).
- **SKEEP-009 (Implemented): ground-truth validation for stateful metrics.** Defines a fixture convention for metric
  cases (a sequence of batches, one expected scalar, scikit-learn as the reference) and a `MetricExecutor` beside
  `OperationExecutor`. The document records what was built and how each acceptance criterion is met (#1223).
- **The attention backward pass is derived and checked.** New theory page *Backward pass of scaled dot-product
  attention*: the adjoint for query, key, value and the dense mask, and how scale, causal, sliding window, key padding,
  grouped-query attention and a decode step enter it. `scripts/reference/sdpa_backward_check.py` compares the formulas
  with PyTorch autograd for every option. The check found that a query row with no attended key gets non-zero
  gradients for query and key (#1572) (#1385).
- **Precision, recall and F1 are documented.** Three partials under `partials/ops/metrics/` (definition, intuition,
  example, references) and a *Precision, recall and F1* section in the metrics how-to. The examples are compiled and
  run by `skainet-docs-samples` (`ClassificationMetrics.kt`) (#1234).

### Added

- **A dense heap FP32 matmul on the JVM runs on the context's schedule (#1609).** `DefaultCpuOpsJvm` multiplied
  two heap tensors with one kernel call on the calling thread, whatever the schedule, and training does most of
  its products there: activations, upstream gradients and their products are heap tensors. The product is now
  split over the schedule by output columns, at multiples of 64. That is a multiple of the Panama kernel's column
  tile and of every vector width it runs at, so each task's call sees the same tiles at the same offsets, and the
  result is bit-identical to the sequential one. Products with at most 8 rows stay one call. On a 6-core
  i7-9750H, `[400, 384] × [384, 384]` goes from 4.5 ms to 1.4 ms and `[400, 384] × [384, 1536]` from 19.1 ms to
  3.8 ms. `DenseMatmulCoroutineParityTest` holds the scheduled product to the sequential one.
- **Dense FP32 matmul is accelerated on Kotlin/Native (#722).** `NativeKnKernelProvider` now serves
- **Dense FP32, FP16 and BF16 matmul on the Android JNI tier — attention leaves the scalar path (#1275).**
  `skainet_jni.c` gains shims for `skainet_fp32_matmul` (strided GEMM), `skainet_fp32_matmul_wt`
  (`X · Wᵀ`, attention's `QKᵀ` shape without a transpose copy) and the FP16/BF16 narrow-float matmuls —
  the NEON kernels the FFM tier already binds, threaded over output rows through the shared row pool.
  `JniKernelProvider` serves them at native priority, so `KernelDispatch` picks them up on Android
  through the existing self-installing path; on-device parity tests against the scalar references
  (including padded offset/stride operands, the #1173 class of bug) join `JniKernelParityTest`, and the
  kernel support matrix now shows `native-jni` for `Float32`/`Float16`/`BFloat16` on Android (and
  `Float32` for `native-cinterop`, completing #722's bookkeeping). `NativeKnKernelProvider` now serves
  `matmulFp32()` through the statically linked C kernels (`skainet_fp32_matmul`: NEON on aarch64,
  runtime-dispatched AVX2+FMA on x86_64) — the same routine the JVM FFM provider uses — so
  `linuxX64`/`linuxArm64` binaries that call `installNativeKernels()` + `KernelPacks.install(...)` stop
  running dense matmul on the scalar floor. No external BLAS needed: the kernels ship inside the klib
  (#941), so there is no "library not installed" case to fall back from. Held to the scalar reference
  in the native test suite, including offset/stride handling.
- **ONNX `LSTM` nodes import and execute.** Forward direction, layout 0, default activations: the
  executor implements the opset recurrence directly in ONNX terms (gate order i, o, f, c in
  `W [1, 4H, in]`/`R [1, 4H, H]`, `B [1, 8H]` = Wb ++ Rb, optional B/initial_h/initial_c tracked by
  presence flags since empty-named inputs are not wired), emitting `Y [seq, 1, batch, H]`, `Y_h` and
  `Y_c`. Bidirectional/reverse, custom activations, `sequence_lens`, peepholes and `clip` keep the
  loud placeholder. Held to an independent scalar reimplementation of the recurrence; consuming `Y_h`
  downstream exercises the multi-output wiring (#1279).
- **Silero VAD imports end to end through the ONNX graph importer — the #1279 gate holds.** The pinned
  upstream `silero_vad.onnx` (v6.3) imports without hand edits — `OnnxImportOptions(pinnedInputs = sr→16000)`
  folds the sample-rate `If`, the STFT padding chain folds to one reflect pad, and every remaining node
  executes — and its speech probabilities match a committed ONNX Runtime golden within 1e-4 over 1050
  consecutive frames (three clips, `[2, 1, 128]` state carried across calls; measured worst |diff| ≈ 2e-7).
  The model is downloaded on demand (`:skainet-io:skainet-io-onnx:downloadSileroVadFixture`, SHA-256
  verified, never committed); `SileroVadImportParityTest` skips when it is absent. The golden regenerates
  with `scripts/reference/silero_vad_golden/generate_silero_vad_golden.py` (onnxruntime is a
  generation-time dependency only).
- **ONNX `If` with an import-time-constant condition inlines the taken branch.** The condition may be
  an initializer, a folded chain, or — new — a *pinned input*: `OnnxImportOptions(pinnedInputs)` fixes a
  graph input to a scalar at import, which is what resolves Silero VAD's sample-rate branch
  (`If(Equal(sr, 16000))` over the runtime input `sr`). The taken branch's nodes splice in (outputs take
  over the If node's names, colliding node names get prefixed), its initializers and value infos hoist to
  the top level, and nested `If`s resolve iteratively. An `If` whose condition stays unknown keeps the
  loud placeholder, naming the condition and the pinning option (#1279).
- **The ONNX importer folds constants at import and understands the shape/dtype ops around them.**
  A new import-time constant folder (seeded from initializers and `Constant` nodes) evaluates
  `Shape`, `ConstantOfShape`, `Concat`, `Reshape`, `Slice` (any step, ±), `Transpose`, `Cast`,
  `Squeeze`/`Unsqueeze`, `Gather`, `Equal`, `Where` and int64 arithmetic over known values, so whole
  shape-computation chains (Silero VAD's STFT padding block) disappear at import; a folded value a
  runtime op still needs surfaces as a synthetic initializer. On the runtime side: `Cast` maps ONNX
  element types to SKaiNET dtypes, `Gather` with a constant index lowers to `narrow` (any axis, any
  rank; the scalar form drops the axis), `Squeeze`/`Unsqueeze` take their axes as attribute or
  constant input, `Pad` gains reflect mode on the last axis, `Pow` with a constant scalar exponent
  lowers to `powScalar`, and `Reshape`/`Slice`/`Split` accept their opset ≥ 10/13 constant-input
  forms (`0`-copy and one `-1` resolved against the runtime shape). `Shape`, `ConstantOfShape`,
  `Equal` and `Where` on runtime values keep the fail-loudly placeholder (#1279).
- **GGUF tensors of type IQ1_S and IQ1_M can be loaded — every ggml 1.0 type now loads.** `DequantOps`
  decodes the two 1.5/1.75-bpw codebook formats (50 and 56 bytes for 256 elements; IQ1_M has no fp16 field of its
  own — its block scale is reassembled from the high nibbles of the four `scales` words) to FP32 with llama.cpp's
  `iq1s_grid`, bit-identical to llama.cpp on the reference blocks of #1409, and the streaming loader accepts both
  types widened to dense FP32. With this, every type a ggml-1.0 writer can put into a GGUF file loads (#1413).
- **GGUF files quantized as IQ3_XXS or IQ3_S now load.** The two
  3-bit decoders of #1412 landed while the loader-gate widening (#1588) was in flight, so they missed their gate
  entry and the streaming loader still rejected both types at the pre-scan. They now load widened to dense FP32
  with a `widen-no-packed-storage` trace event, like the other types without packed storage (#1412).
- **GGUF tensors of type Q1_0, Q2_0 and F8_E4M3 can be loaded.**
  `DequantOps` decodes the three remaining ggml-1.0 formats (Q1_0: fp16 scale + sign bits, 18 bytes/128 elements;
  Q2_0: fp16 scale + 2-bit codes, 18 bytes/64 elements; F8_E4M3: dense OCP FP8, held to the reference on all 256
  byte values including both NaN encodings) bit-identical to llama.cpp, and the streaming loader accepts them
  widened to FP32 (#1588).
- **GGUF tensors of type NVFP4 can be loaded.** `DequantOps` decodes the ggml-1.0 microscaling block (36 bytes
  for 64 elements: four 16-element sub-blocks, each with an unsigned E4M3 scale byte over the shared MXFP4 value
  table) to FP32, bit-identical to llama.cpp's `dequantize_row_nvfp4` on the reference blocks, and the streaming
  loader accepts the type (widened to FP32, like the other types without packed storage) (#1588).
- **GGUF files quantized as Q4_1, Q2_K, Q3_K, IQ4_NL, IQ4_XS, MXFP4, IQ2_XXS, IQ2_XS or IQ2_S now load.** These
  types had bit-exact decoders but were still rejected by `StreamingGgufParametersLoader`'s fail-fast pre-scan.
  They have no packed `TensorData` yet, so they load widened to dense FP32 — right values, no memory saving (up
  to ~16× for the 2-bit formats) — and each such tensor emits a `widen-no-packed-storage` trace event, like the
  ternary types before them (#1033). Q8_1 and Q8_K stay rejected on purpose: ggml never writes these dot-product
  intermediates into GGUF files, so a file claiming them is malformed (#1588).
- **The GGUF type enum is in sync with ggml v1.0.0.** `GGMLQuantizationType` gains the four ids ggml defines past
  MXFP4 — `NVFP4` (40, four 16-element sub-blocks with UE4M3 scales), `Q1_0` (41, fp16 scale + sign bits), `Q2_0`
  (42, fp16 scale + 2-bit codes) and the dense 8-bit float `F8_E4M3` (43) — with their block sizes in
  `GGML_QUANT_SIZES`, and documents the id ranges upstream removed (4-5, 31-33, 36-38, with `I2_S`'s reuse of 36).
  A file holding these types is now named precisely in the loader's fail-fast report instead of appearing as an
  unknown id; decoding them is separate work (#1588).
- **GGUF tensors of type IQ3_XXS and IQ3_S can be loaded.** `DequantOps` decodes the two 3-bit codebook formats
  (98 and 110 bytes for 256 elements) to FP32 with llama.cpp's grid and sign tables, bit-identical to llama.cpp on
  the reference blocks of #1409 (#1412).
- **The llama.cpp dequantization reference now covers the legacy, K-quant and ternary types.** The #1409 harness
  gains Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, Q2_K–Q8_K, TQ1_0/TQ2_0 and the ggml-1.0 types (NVFP4, Q1_0, Q2_0, F8_E4M3,
  the last four pending decoders), written as a second generated fixture `GgufQuantDequantReference` and held
  bit for bit by `GgufQuantDequantReferenceTest`; the existing K-quant and ternary decoders pass unchanged. The
  reference is re-pinned to llama.cpp `8e23278c` (vendoring ggml ≥ 1.0) and can be regenerated with the new
  `:skainet-io:skainet-io-gguf:generateDequantReference` Gradle task (`-PllamaCppDir=…`) (#1588).
- **GGUF tensors of type IQ2_XXS, IQ2_XS and IQ2_S can be loaded.** `DequantOps` decodes the three 2-bit codebook
  formats (66, 74 and 82 bytes for 256 elements) to FP32 with llama.cpp's grid and sign tables, bit-identical to
  llama.cpp on the reference blocks of #1409 (#1411).
- **StableHLO export lowers `conv3d` and `convTranspose1d`.** Both no longer fail export with "No converter found".
  `conv3d` is one `stablehlo.convolution` over three spatial dims (`[b, f, 0, 1, 2]x[o, i, 0, 1, 2]`), with `groups`
  as `feature_group_count` and the bias broadcast along the feature axis. `convTranspose1d` is the 1D form of the
  `convTranspose2d` rewrite: the kernel is flipped with `stablehlo.reverse`, read as `[i, o, 0]`, the stride becomes
  `lhs_dilate` and the padding becomes `dilation * (K - 1) - padding`, plus `outputPadding` on the high side;
  `groups != 1` is rejected, as for 2D. Both keep the tensor's own element type for the float family and for integer tensors. On IREE 3.11.0
  (`llvm-cpu`) they compile and match the CPU backend on strided, padded, dilated and grouped cases in FP32, FP16 and
  BF16. The StableHLO column of the operator coverage matrix gains two ops
  (#1398, #1399; part of #1389).
- **GGUF tensors of type MXFP4 can be loaded.** `DequantOps` decodes the MXFP4 block (17 bytes for 32 elements: a
  shared exponent byte and 4-bit codes) to FP32, bit-identical to llama.cpp on the reference blocks of #1409,
  including the subnormal and overflowing exponents (#1410).
- **StableHLO export lowers `tril`, `pad2d` and `unfold`.** The three shape ops no longer fail export with "No
  converter found". `tril` builds its mask from two `stablehlo.iota` index tensors (`column - row <= k`) and selects
  between the input and zero; `pad2d` is `stablehlo.pad` with zero fill on the H and W axes of an NCHW tensor;
  `unfold` takes one strided `stablehlo.slice` per window element and concatenates them on a new trailing axis, so no
  transpose is needed. All three need static shapes and report a named failure otherwise. All three keep the tensor's own element type for the float family and for integer tensors (the zero fill is an
  integer or a float literal to match). On IREE 3.11.0 (`llvm-cpu`) they compile and match the CPU backend exactly in
  FP32, FP16, BF16 and Int32. The StableHLO column of the operator coverage matrix gains
  three ops (#1395, #1396, #1397; part of #1389).
- **FP16, BF16 and I8 constants can be externalized in the StableHLO export.** `ConstantByteSerializer` wrote only
  FP32, FP64, I32 and I64; a constant of another dtype stayed inline under `ConstantMaterializationPolicy.ExternalAlways`
  with a "fell back to inline" comment. FP16 and BF16 are now written as 2 little-endian bytes (narrowed with
  `Fp16Codec` / `Bf16Codec`) and I8 as 1 byte (#1419).
- **StableHLO export lowers eight more elementwise ops.** `elu`, `leakyRelu`, `logSoftmax`, `log2`, `log10`, `lt`,
  `ge` and `powScalar` no longer fail export with "No converter found". `elu` and `leakyRelu` lower to
  `stablehlo.select` over a `compare GT` mask; a traced `logSoftmax` node takes the log path of the softmax lowering
  (until now only reachable through `softmax` with `log = true`); `log2` and `log10` are `stablehlo.log` divided by
  ln 2 and ln 10; `lt` and `ge` compare against a splat of `value` and return a 1 / 0 mask in the input dtype, as the
  CPU backend does; `powScalar` is `stablehlo.power` with a splat exponent. All eight lower in FP32, FP16, BF16 and
  FP64 with the tensor's own element type throughout; `lt` and `ge` also lower for integer tensors, and the six
  float-only ops report a named failure for an integer tensor instead of emitting float constants into it. On IREE
  3.11.0 (`llvm-cpu`) all eight compile and match the CPU backend in FP32 (within 1e-6), FP16 and BF16. The StableHLO
  column of the operator coverage matrix goes from 51 to 59 of 67 (#1390, #1391, #1392, #1393, #1394; part of #1389).

### Fixed

- **Normalization layers built without initial scale and shift train.** `LayerNormalization`,
  `GroupNormalization` and `BatchNormalization` created their default scale and shift as read-only placeholders, so
  an optimizer step silently zeroed the scale and left the shift at zero; nothing failed and nothing was logged.
  The defaults are now declared parameters (`DeclaredParameterData`, `isDeclaredOnly`) that become real tensors on
  the input's context at the first forward pass, and SGD and Adam fail with a clear message on a parameter that is
  still only declared. `BatchNormalization` also reshapes
  its scale and shift on the input's ops, so a layer whose parameters come from another context trains.
  `NormalizationDefaultParametersTest` trains each layer built both ways and compares the steps (#1597).
- **A projection trained on activations with batch dimensions no longer takes the scalar fallback.** The tape's
  matmul backward computed the weight gradient of `a · W` for `a` of shape `[batch…, rows, k]` as the batched
  product `aᵀ · upstream` summed over the batch. No CPU kernel serves a batched product, so a `Linear` trained
  on `[1, 400, 384]` activations took about 3 s per step on the JVM against 34 ms for the same rows as
  `[400, 384]`. The batch now folds into the rows, and the gradient is the single 2-D product
  `reshape(a, [M, k])ᵀ · reshape(upstream, [M, n])`: 41 ms per step. Both copies of the matmul backward are
  changed; `BatchedActivationWeightGradientTest` holds the gradient to the flat input's and checks that no
  batched matmul is asked for (#1607).
- **The JVM artifact ships `native/linux-arm64/libskainet_kernels.so`.** The publish workflow's ubuntu leg
  already cross-built the aarch64 kernels for the K/N static archive but never staged the shared library, so
  a linux-arm64 JVM (Raspberry Pi, Qualcomm boards, Graviton) silently fell back to the ~1000× reference
  kernel. The cross-build step now also stages and uploads the `.so` (guarded by an `objdump`/`sdot` check so
  a featureless build fails the job, like the Apple legs), and the publish job bundles it alongside the other
  three platforms. `NativeLibraryLoader` also stops failing mutely: a missing resource or a failed
  `System.load` prints one `[SKaiNET]` line naming the resource path and the consequence (#1356).
- **Imported ONNX graphs with Conv, Gemm, Concat, Split or Slice nodes now execute — and correctly.**
  The importer accepted these ops but the executor could not run them: Conv had no executor case at all
  (and 1-D convolutions were mapped as 2-D); Gemm dropped `transA`/`transB`, `alpha`/`beta` and the C bias;
  Concat always ran on axis 0 whatever the `axis` attribute said; Split and Slice threw. Conv now dispatches
  to `conv1d`/`conv2d` by spatial rank (asymmetric pads and `auto_pad` fail loudly), Gemm maps to a dedicated
  `onnxGemm` with full semantics, Concat/Split honor their axis (negative axes normalized, unequal split
  sizes lower to `narrow`), and Slice lowers to `narrow` chains. Tanh, Pow, Sqrt and single-axis
  `keepdims=0` ReduceMean gain converters; attribute decoding is type-aware, so an explicit `transB = 0`
  or `keepdims = 0` is no longer indistinguishable from an absent attribute, and a symbolic (`dim_param`)
  dimension no longer silently shrinks a value-info shape's rank. Groundwork for the Silero VAD import
  gate (#1279).
- **Q2_K and Q3_K dequantization now matches llama.cpp — every value was wrong before.** The Q2_K decoder read
  `d`/`dmin` from the start of the block (they are stored at the end, after `scales[16]` and `qs[64]`), took the
  scale from the wrong nibble, divided by 15 and walked the quants in the wrong order; Q3_K additionally unpacked
  its 6-bit scales without ggml's `kmask` scheme, the `-32` offset and the hmask `-4` rule. Both are rewritten to
  mirror `dequantize_row_q2_K`/`_q3_K` and are now held to the reference bit for bit. Latent until now: the
  streaming loader rejects both types, so no production load returned the wrong values. The Q8_1 block size is
  also corrected from a pre-GGUF 40-byte layout (fp32 fields) to ggml's 36 bytes (fp16 `d`+`s`); upstream has no
  Q8_1 dequantizer to pin it to, since ggml never writes the type into files (#1588).
- **Causal attention with more queries than keys no longer throws.** `scaledDotProductAttention(causal = true)` with
  `seqQ > seqKV` and neither window nor key lengths raised `ArrayIndexOutOfBoundsException` in the Kotlin CPU kernel.
  The call now uses the key-range path: a query row before the first key attends to nothing and returns the mean of
  the value rows, as the native kernel and the dense mask already did (#1577).
- **Attention backward: a query row with no attended key gets zero gradient for query, key and mask.** Such a row
  (for example `keyLengths[b] = 0`) outputs the mean of its value rows, which does not depend on query or key, but
  `scaledDotProductAttentionBackward` returned gradients of ordinary size for them. `dS` of an empty row is now zero;
  the value gradient is unchanged (#1572).
- **The operator-schema check fails again when a file is invalid.** `validateOperatorSchema` printed `✗ INVALID` for
  the `operators.json` of `skainet-lang-core` and still succeeded: the validator returned no error messages and the
  task fails only on messages. The validator now returns one message per violation. The violation itself is fixed
  too: the schema gains the `lowering` property that `gelu`, `erf` and `scaledDotProductAttention` emit.
- **`convTranspose1d` on the CPU backend computes Int32 and rejects unsupported dtypes clearly.** The kernel cast
  every element to `Float`: FP32, FP16 and BF16 worked, Int32 and Int8 failed with a `ClassCastException`. It now
  dispatches like `conv1d` (float family and Int32) and rejects other dtypes with "Unsupported dtype for
  convTranspose1d". It also validates rank, channel counts, stride, dilation, padding and output padding like
  `convTranspose2d`, accepts a bias of shape `[1, C_out, 1]`, and no longer accepts a weight whose `C_in` differs from
  the input (#1421).
- **The native row-pool worker returns a value.** `skainet_row_pool_worker` ended without a `return`, which GCC
  reports as `-Wreturn-type` in `skainet_row_threads.c`. It now ends with `return NULL;`, and the native CPU library
  is built with `-Werror=return-type` on GCC and Clang so the same mistake fails the build (#1358).

### Tests

- **`convTranspose2d` is DARC-validated.** The review checked the doc partial against the CPU kernel, the three
  citations against the claims they back, and reran the kernel, backward, StableHLO and ONNX tests.
  `TensorOps.convTranspose2d` carries `@DarcValidated`; the coverage matrix shows ✅. Three new finite-difference tests
  cover what the backward tests left out: the input gradient with groups 2 and dilation, the weight gradient and the
  bias gradient (#1378).
- **GroupNormalization is checked against PyTorch values.** `GroupNormalizationTest` gains five cases that compare
  the layer with `torch.nn.GroupNorm` outputs (1, 2, 3 and 6 groups with gamma / beta, one case without affine) within
  1e-5. The values come from `scripts/reference/groupnorm_reference.py`, which also asserts that PyTorch uses the
  biased variance (#1380).
- **Precision, recall and F1 are DARC-validated.** The review checked the three doc partials, the documented examples,
  all nine citations against the claims they back, and the code against the documented contract. `Precision`,
  `Recall` and `F1Score` carry `@DarcValidated` on `compute()`. The badge is in the source only: the doc generator
  reads the annotation from `TensorOps` functions, not from a `Metric`. A new `MetricsFp16Test` covers FP16
  predictions and FP16 one-hot targets, which had no test (#1235).
- **`convTranspose2d` is checked against PyTorch over its parameter grid.** `ConvTranspose2dOpsTest` compares the CPU
  kernel with `torch.nn.functional.conv_transpose2d` on seven seeded cases covering stride (1,1) / (2,2) / (2,1),
  padding, output padding, dilation (1,1) / (2,2), groups 1 / 2 and bias, within 1e-5. The values come from
  `scripts/reference/conv_transpose2d_reference.py`; `--raises` lists the argument combinations PyTorch rejects
  (#1372).
- **Accuracy, precision, recall and F1 are validated against scikit-learn in the ground-truth suite (SKEEP-009).**
  `skainet-test-groundtruth` gains a path for metric cases: a fixture named `metric.<name>` holds (predictions,
  targets) batches and one expected value. `GroundTruthMetricCase`, `toMetricCase()`, `MetricExecutor` (accuracy,
  precision, recall, f1) and `GroundTruthValidator.validateMetric` run it; every case also checks `reset()`. An
  unknown metric or parameter fails the case. `GroundTruthLoader` keeps string `op.*` values. The `TS-008`
  integration test runs 32 generated cases (macro / micro / binary, several batches, one-hot targets, threshold,
  zero denominators), and a change under `nn/metrics/` now starts the `Ground Truth Validation` workflow (#1223).
- **Metric values are pinned bit for bit on every tested target.** `MetricsPlatformParityTest` feeds 6,000 samples
  in three batches and requires the exact `Double` bits of accuracy, precision, recall and F1 (macro and micro) on
  JVM, Kotlin/Native, JS and Wasm. The expected bits equal scikit-learn's on the same labels (#1232, #1233).
- **The CPU backend's common tests run on the Android compilation.** `skainet-backend-cpu` enables Android host
  tests, so `testAndroidHostTest` (the `test (android)` CI leg) runs its 67 `commonTest` suites, the metric tests
  among them (#1230).
- **The metric tests run on Apple targets in CI.** A new workflow, `Apple targets - metric tests`, runs
  `macosArm64Test` and `iosSimulatorArm64Test` of `skainet-backend-cpu` for `sk.ainet.exec.metrics.*` on a macOS
  runner. It starts when the metrics or their tests change, once a week, and by hand; not on every commit (#1231).
- **Ground-truth test cases know their use case.** `GroundTruthLoader` reads the use case from the fixture file name
  (`TS_008_UC_003.<function>.gguf` → `UC-003`); it looked for a `UC-` path part, which the fixture producer never
  writes, so `useCase` was always `null`, validation reports said "Use Case: N/A" and `cases["TS-001", "UC-001"]`
  found nothing.

## [0.65.0] - 2026-11-22

Headline: **one storage model. Weights stay in their packed form from the file to the kernel, and the old storage
layer is removed** (SKEEP-003). The streaming readers return a `TensorView` over a tensor's bytes, heap or mapped,
without decoding them; the ops choose a kernel from the view's format, not from the data's class; and
`TensorStorage`, `BufferHandle`, `LogicalDType` and the second view mechanism are gone. This release has breaking
changes: see *Removed* for the migration of each removed type, and the two entries marked **Breaking** (the packed
block types are `TensorData<FP32, Float>`; the two `MemorySegment` weight classes are removed).

### Added

- **`ConstantSource.readBytes(offset, length)` and `ConstantSource.writeTo(sink)`** (`skainet-io-iree-params`, SKEEP-003, #1507): read the bytes of an externalized constant in the form a packager writes them (the bytes of a `Bytes` source, the little-endian FP32 bytes of a `Floats` source, the file's bytes of a `FileRange`), in parts or whole into a `kotlinx.io.Sink`. This is what `DefaultBufferResolver().resolve(handle).readBytes(...)` was before `BufferHandle` was removed: code that packages `ExternalParameterRef.source` itself (a safetensors writer, a digest) calls these instead of matching the three source classes.
- **Tutorial "Weights at 1.7 bits", how-to "Define your own low-bit encoding", and a before/after section in the memory model page** (docs, `skainet-docs-samples`, SKEEP-003, #1507): the tutorial stores one weight six ways in a GGUF file (FP32, FP16, Q8_0, Q4_0, TQ2_0, TQ1_0) and reads all six through `TensorView`: decode, map, measure, convert, multiply. The how-to defines a packed format outside the library with `TensorEncoding.Opaque`, a `BlockDecoder` and a registered `ViewKernel`. Both samples are compiled and run by `skainet-docs-samples`, which gains a JVM source set (`docs/modules/ROOT/examples/kotlin-jvm`) for samples that need files.
- **`TensorData.transposeOf`** (`skainet-lang-core`, SKEEP-003, #1507): the data this one is the unmaterialized transpose of, `null` for ordinary data. `TransposedWeightTensorData` answers with its weight. The ops read it instead of checking for that class, so any data that wraps a weight this way is routed to `matmulWeightTransposed` the same.
- **`TensorView.requantizeTo(encoding)` and `TensorView.describe()`** (`skainet-lang-core`, SKEEP-003 / SKEEP-008, #1507): `requantizeTo` is the lossy re-encoding that `TensorStorage.requantizeTo` was: it quantizes the view's values with the quantizers the loaders use (Q8_0, Q4_0, BITNET_PLANES), returns a view over the new packed bytes, keeps the tensor id, and checks the encoding and the shape before it reads a value. The lossless direction is the existing `materialize()`, whose error for a packed target now names `requantizeTo`. `describe()` is the one-line rendering for a view, with storage kind, owner, scope and storage id.
- **The streaming readers return views: `loadTensorView` and `loadTensorViewMapped`** (`skainet-io-gguf`, `skainet-io-safetensors`, SKEEP-003, #1507): `StreamingGGUFReader` and `StreamingSafeTensorsReader` get `loadTensorView(tensor)` / `loadTensorView(name)`, a `TensorView` over the heap array the tensor was read into, and `loadTensorViewMapped(tensor, filePath, scope)`, a view over the tensor's mapped byte range with no heap array (so a tensor above 2 GB works; the caller closes `view.storage`). `StreamingShardedSafeTensorsReader` gets `loadTensorViewMapped(tensor)` / `(name)` and `shardPathOf(tensor)`. The bytes are not decoded or copied after the read: `view.format` says what they are, `view.get` and `toFloatArray` decode, a kernel takes `view.storage`. `formatOf(tensor)` gives the format without loading anything, also for a GGML type no decoder reads.
- **`TensorView.ofBytes(storage, shape, format)` and `StorageBlockDecoder`** (`skainet-lang-core`, SKEEP-003, #1507): a view over a tensor's bytes as a model file has them (dense little-endian, or packed blocks in row-major order), for any storage kind. `StorageBlockDecoder` decodes the GGML block formats from heap, off-heap or mapped storage; before, the common code could only decode a packed view through the data class that owned a heap array. `TernaryBlockDecoder` reads any storage kind as well, a dense view over heap bytes is readable, and signed integers read from bytes keep their sign. `MemoryTracker.record(name, view)` records a view.
- **`TensorData.heapFloats` / `heapFloatsOffset`** (`skainet-lang-core`, SKEEP-003, #1507): the array behind dense FP32 heap data and the index of element 0, `null` for everything else. It is the answer `view` gives (dense FP32 format, gap-free layout, heap float storage) as two plain reads, for op fast paths that run on every small tensor. `FloatArrayTensorData` and `StorageFloatTensorData` implement it. `SmallTensorOpsBench` (JMH) measures `add`, `multiply`, `relu` and a one-row `matmul` on 16, 256 and 4,096 elements.
- **`PackedBlockStorage.blockAxis` and `packedBlockTensorData(encoding, shape, bytes, blockOrder, blockAxis)`** (`skainet-lang-core`, SKEEP-003, #1507): the `[in, out]` label over a relayouted packed weight now says what it is. `blockAxis` is the axis the blocks run along: the last one for a weight as loaded, `0` for the label. The seven block classes (`Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) take it as a constructor parameter, and `packedView` / `toFloatArray()` honour it, so the label decodes the transposed weight where it used to decode the wrong blocks. The factory maps an encoding to its block class, so code outside the data package builds a packed tensor from a `Format` without naming the classes.
- **View kernels run under the caller's schedule** (`skainet-backend-api`, SKEEP-003 / SKEEP-005, #1507): `ViewKernel.run(inputs, out, sink, schedule)` and the `schedule` parameter of `KernelDispatch.matmulExact`. A kernel with a parallel section takes its split from the ops instance that called it; the default implementation ignores the schedule. `PackedViewMatmulKernel` passes it to the Q4_K and Q5_K kernels, whose SPI has a scheduled entry. `PackedOpsMatmulBench` (JMH) measures what the ops layer adds on top of the bare Q4_K kernel.
- **`KernelDispatch.matmulExact` / `hasKernel` and `KernelPacks.installMissingPacked`** (`skainet-backend-api`, SKEEP-003, #1507): `matmulExact(a, b, out)` runs the kernel registered for exactly this operand pair and reports whether it ran, with no adapter and no reference fallback. `installMissingPacked()` registers, for each packed format without a feed-order kernel, the one of the best available provider that carries it.
- **Activation ids for eager execution in debug mode** (`skainet-lang-core`, SKEEP-003 decision 10, #1503): with `SKAINET_MEMORY_DEBUG=1`, every allocation from a `ForwardScope` without an id is named `<scope>.act#step=<step>,n=<ordinal>` (the ordinal counts allocations within the step, so an op keeps its number from step to step) and recorded in the debug ledger with its allocation site. A use-after-reset error now names the activation and where it was allocated and reset; `MemoryDebug.report()` and trace events show the id, and `data.view.id` carries it. The ledger keeps one step of closed activations. Without debug mode nothing changes: eager activations stay anonymous.
- **Optional axis labels on `Shape`** (`skainet-lang-core`, SKEEP-003 decision 8, #1503): `Shape(2, 16, 64).withAxisLabels("batch", "seq", "dim")` or `Shape.labeled("batch" to 2, "seq" to 16, "dim" to 64)`, then `shape["seq"]`, `shape.axisOf("seq")` and `shape.axisLabels`. Labels are for readability only: `equals`, `hashCode` and `copy()` ignore them, operations do not carry them to their results, and a shape without labels behaves and prints as before.
- **Debug-mode warning for element-wise reads of packed tensors** (`skainet-lang-core`, SKEEP-003 decision 3, #1503): with `SKAINET_MEMORY_DEBUG=1`, `TensorView.get()` on a packed view counts its reads per storage. At 1,024 reads (`MemoryDebug.packedReadWarnThreshold`), and again each time the count doubles, it prints a warning with the tensor id, the encoding and the calling site, or calls `MemoryDebug.onPackedElementReads` if set. Each such read decodes a whole block; the warning points at loops that should use a packed kernel or `materialize()` once. `MemoryDebug.report()` lists the storages. Off by default.
- **Guards for SKEEP-003's acceptance criteria** (build, `skainet-backend-cpu`, docs, #1501): `./gradlew checkTensorDataDowncasts` counts the downcasts to concrete `TensorData` classes outside the data package (162 in 21 files today) against `config/tensor-data-downcast-allowlist.txt`, so a new one fails the build and the list can only shrink; it runs in the `stub-markers` CI leg. `ForwardScopeFlatMemoryTest` runs 300 forward passes under a forward scope on the JVM and asserts that direct memory, the live heap and the slab stay flat. `reference/benchmark-baseline.adoc` records the JMH numbers for matmul, elementwise and reductions that a dispatch or storage change is compared against, replacing the baseline deleted in #1106.

### Changed

- **`QuantizedMatmul` and `TernaryMatmul` are deprecated** (`skainet-lang-core`, SKEEP-003, #1507): `ops.matmul(input, weight)` chooses the kernel for a packed weight from the weight's view, for every encoding and storage kind; the helpers are scalar and typed on the data interfaces. `matmulAutoDispatch` now calls `ctx.ops.matmul` (same result for Q8_0, Q4_K and ternary weights, `ScalarQuantHelperParityTest`), and `isQ8_0Weight` / `isQ4_KWeight` / `isQuantizedWeight` / `isTernaryWeight` read the view's encoding instead of the data's class. The typed entry points (`matmulQ8_0`, `matmulQ4_K`, `TernaryMatmul.matmul`, the extension functions) keep their behaviour. The downcast allowlist goes from 18 to 8.
- **SKEEP-003 is `Implemented`, with an amendment** (docs, #932, #1500, #1507): an audit at 0.64.0 found the new storage model in use and the old layer still in place; this release removes that layer. The proposal's status section checks the five acceptance criteria one by one against the tests that prove them. The downcast criterion is met with 8 recorded exceptions (162 at the start), none of which chooses a kernel in a backend; the benchmark criterion with three recorded slowdowns on operands of a few hundred elements. An amendment of 2026-11-22 states where the end state differs from the decision of 2026-08-22: a heap data class owns its array and lends it to a `Storage` marked `Borrowed`, the view of a heap packed data class decodes through its data object, and the `TensorData` façades are not deleted. `DenseTensorDataFactory` creating FP16 / BF16 tensors over a `FloatArray` is recorded as by design. SKEEP-003a no longer lists #1148 as open, and SKEEP-002's status records the Q4_K / Q6_K mapped staging of #1190.
- **Int8 byte data and the unsqueeze wrapper have a view** (`skainet-lang-core`, SKEEP-003 §4.1, #1507): Int8 data from `DenseTensorDataFactory` (`fromByteArray`, `wrapByteArray`, and the other Int8 creation paths) exposes a dense Int8 view over its bytes, built once. `UnsqueezedTensorData` exposes its base's view with the unit axis inserted, and passes the base's `encoding`, `heapFloats` and `heapFloatsOffset` through. Both returned `null` before. Byte data that holds unpacked Int4 or ternary values (one value per byte) still has no view: no dense format describes it. `MmapFloatTensorData` and the private boxed copy of a slice still have none.
- **Breaking: the packed block types are `TensorData<FP32, Float>`, and `get` on them returns the decoded value** (`skainet-lang-core`, SKEEP-003 rule 3, #1507): `Q4_0TensorData`, `Q5_0TensorData`, `Q5_1TensorData`, `Q8_0TensorData`, `Q4_KTensorData`, `Q5_KTensorData`, `Q6_KTensorData` and `BitNetB158TensorData` were `TensorData<DType, Byte>`, and `get` returned the quantization code. A packed weight is logically FP32, so the type now says so: `get` decodes through the data's view (one block per call: for inspection, not for loops), `packedBlockTensorData(...)` returns `TensorData<FP32, Float>?`, and `BufferPackedTensorData.get` decodes too, where it returned the code as a float. `set` throws `UnsupportedOperationException`: there is no one code for a value. To migrate: read codes with `getCode(block, element)` or from `packedData`; an `as TensorData<FP32, Float>` cast on these types is no longer needed. `TernaryTensorData` is unchanged (`TensorData<Ternary, Byte>`: its values are the codes).
- **A data object has one storage handle and one view for its life** (`skainet-lang-core`, SKEEP-003 §4.1, #1507): `view` of `DenseFloatArrayTensorData`, `StorageFloatTensorData`, the narrow-float classes, the packed block classes (`Q4_0` … `Q6_K`, ternary, BitNet) and `BufferPackedTensorData` is built on first use and kept; `packedView` is the same object. Before, every read wrapped the array in a new `Storage` handle and built a new layout and view. **Behaviour change:** two reads of `data.view` return the same view, so `view.storage.id` is stable per data object; code that relied on a fresh `StorageId` per read sees one id. In memory debug mode `StorageFloatTensorData` still builds its view per read, because that view carries the debug id.
- **The common `matmul`, `transpose` and `gather` no longer check for the marker and narrow-float classes** (`skainet-backend-cpu`, SKEEP-003, #1507): `matmul` and `transpose` in `DefaultCpuOps` read `TensorData.transposeOf`; the free transpose of input-major narrow floats is recognised by the view (two-byte floats whose transpose is the heap buffer as it lies). 4 downcasts became 1; the allowlist total is 18 of 162. The one left is `gather` asking for `RowDequantSource`, a public capability that classes outside this repository implement for tables without a view. **Behaviour widens:** `gather` on a packed or narrow-float table that has no `dequantRow` of its own reads the touched rows through the table's decoding view. Before, it used element access, which on packed data returns the stored code.
- **A sidecar-resident tensor's view is the sidecar bytes; the wasm ops find resident operands by the view** (`skainet-backend-wasm-simd`, `skainet-backend-cpu`, SKEEP-003, #1507): `WasmLinearTensorData.view` is dense FP32 over its `WasmLinearStorage`, with nothing copied; before, the view was the heap mirror and asking for it downloaded the tensor. `WasmCpuOps` no longer names a data class (1 downcast became none; the allowlist total is 21 of 162). Behaviour widens: a contiguous slice of a resident tensor is read in place by the sidecar ops, where it was downloaded and staged again. The heap mirror moved into the storage (`WasmLinearStorage.heapMirror()`, `isMirrored`, `writeFloat`), so a slice and its source share one download. `heapFloats` of resident data is still the mirror, so the common fast paths work as before; it is the one data class whose `heapFloats` is a copy of what `view` describes. Two hooks keep common code on the heap copy: `DefaultCpuOps.offHeapFloatWindow(view)` (the wasm tier answers with the mirror, for slices), and the common matmul paths that hand an activation to a heap kernel take the view over `heapFloats` when the data's own view is off-heap.
- **The JVM ops choose the narrow-float kernels from the view; `NarrowFloatInputMajorTensorData` has a view** (`skainet-backend-cpu`, `skainet-lang-core`, SKEEP-003, #1507): the input-major narrow floats expose the transposed view of their buffer (strided, so a row-major kernel does not take it). `DefaultCpuOpsJvm` no longer names a data class: 48 downcasts became none.
- **Externalized constants travel as `ConstantSource`, not `BufferHandle`** (`skainet-compile-hlo`, `skainet-io-iree-params`, SKEEP-003, #1507): `ExternalParameterRef.source` has the new type `sk.ainet.compile.hlo.ConstantSource` with three cases: `Bytes(data, offset, sizeInBytes)`, `Floats(data)` and `FileRange(path, fileOffset, sizeInBytes)`. `IrpaWriter` writes the same bytes as before for each. The compiler now has its own carrier and no longer depends on the old storage layer; by the SKEEP-003a rule it does not take `Storage` either. **Migration:** `BufferHandle.Owned(bytes)` and `BufferHandle.Borrowed(bytes)` become `ConstantSource.Bytes(bytes)`, `BufferHandle.Floats(values)` becomes `ConstantSource.Floats(values)`, and `BufferHandle.FileBacked(path, offset, size)` becomes `ConstantSource.FileRange(path, offset, size)`. A device-resident handle was never accepted by the writer and has no counterpart.
- **Code outside the backends reads tensor data by what it says, not by its class** (`skainet-lang-core`, `skainet-io-gguf`, `skainet-io-safetensors`, `skainet-compile-dag`, `skainet-test-groundtruth`, apps, SKEEP-003, #1507): `asIndices`, the float buffers of `QuantizedMatmul` / `TernaryMatmul`, the constant extraction of `TraceToGraphBuilder`, `GGUFWriter`'s flattening, the feed-order step of the GGUF and SafeTensors loaders, `skainet-quantize` and `TensorAssertions.extractFloatData` use `TensorData.heapFloats` or the data's view. 18 downcasts are gone; 34 remain of 162, each with its reason in the allowlist. Behaviour widens: a slab-backed tensor is checked and copied from its own offset in one pass. `GGUFWriter` no longer copies a float or int tensor that is one whole heap array before writing it.
- **The wasm ops take heap operands by what the data says, not by its class** (`skainet-backend-wasm-simd`, SKEEP-003, #1507): `WasmCpuOps` stages a heap operand from `TensorData.heapFloats` and its offset, and one helper decides where a weight's sidecar copy comes from. 10 downcasts in the file became 1: sidecar-resident data is still found by its class, because its view is the heap mirror until the façade work. Behaviour changes in three places. A resident weight passed to `matmulWeightTransposed` is read in place; it was downloaded to the heap and uploaded again. A weight that fills a heap storage owned by the model or ambient scope is uploaded once and kept, like a plain array; it was staged per call. A weight in an array that a forward scope owns is always staged, so a reused slab is never read from a kept copy.
- **Layout and index ops read dense data through its window, not its class** (`skainet-backend-cpu`, SKEEP-003, #1507): the dense fast paths of `transpose` and `permute`, the index reads of `gather` and `indexSelect`, and `convert` in `DefaultCpuOps` take the source from `TensorData.heapFloats` or the data's view (heap floats or heap ints, gap-free). 16 downcasts in the file became 4. Behaviour widens: a slab-backed activation and a contiguous slice now take the fast `transpose` and `permute`, and are read as indices without a per-element call. `DenseIntArrayTensorData` builds its view once and keeps it, so an embedding lookup does not pay for one per call. The four that stay need a view the data does not have yet: the transposed-weight marker (2), the narrow-float transpose, and the `RowDequantSource` contract in `gather`.
- **Conv, the Accelerate ops and JVM `mean` no longer check the data's class** (`skainet-backend-cpu`, SKEEP-003, #1507): `chooseConv1d` / `chooseConv2d` / `chooseConv3d` in `DefaultCpuOpsJvm` and `matmul`, `sum`, `mean`, `transpose`, `relu` and the elementwise ops in `AccelerateCpuOps` take their arrays from `floatsFromZero(data)`: the whole array of dense FP32 heap data that starts at index 0, read from `TensorData.heapFloats`. 24 downcasts became 12 in the JVM file and the 18 in the Accelerate file are gone. One fix on the way: a conv bias the vector kernel cannot read (not heap floats from index 0) sends the call to the generic path; it used to be dropped silently.
- **The dense fast paths read what the data says about itself, not its class** (`skainet-backend-cpu`, `skainet-lang-core`, SKEEP-003, #1507): `floatBufferOf` / `floatWindowOf` in `DefaultCpuOps` and `denseWindow`, `heapActivation`, `residentDenseWeight`, `wholeFloats`, `floatWinOf` and the segment matmul selection in `DefaultCpuOpsJvm` ask `TensorData.heapFloats` first and the data's view second (dense FP32, gap-free, heap or `SegmentStorage`). 20 downcasts became 16 in the common file and 37 became 24 in the JVM file. Behaviour widens: a contiguous slice and a slab-backed activation now take every fast path, where some helpers knew only `FloatArrayTensorData`. The off-heap copy of a dense weight is cached by the identity of its array, no longer of its data object. `MemorySegmentTensorData.view` is built once per data object. A dense `matmul` no longer builds the weight's view to find out it is not packed (a cost #1518 added).
- **The JVM packed matmul uses the same key lookup** (`skainet-backend-cpu`, SKEEP-003, #1507): `DefaultCpuOpsJvm` no longer has its own class ladder, relayout cache and kernel fields for Q8_0, Q4_0 and Q4_K; the heap block formats go through the common code, which on this tier takes the feed-order kernels first (`preferFeedOrderPackedKernels`). 48 downcasts in the file became 37. The same provider kernels run. Q4_K still runs under the ops' schedule; Q5_K now does too (it ran under the hardware default). The pre-SPI fallbacks to `JvmQuantizedVectorKernels.matmulQ8_0Vec` / `matmulQ4_KVec` in the ops are gone: they were reachable only with a hand-registered provider set that lacks those kernels, and such a weight now goes to the next tier (a row-major pack, then the decoding reference kernel). Narrow floats and the MemorySegment weights still dispatch by class.
- **The common packed matmul chooses its kernel by `KernelKey`, not by class** (`skainet-backend-cpu`, `skainet-backend-api`, SKEEP-003, #1507): `matmul` with a packed right-hand operand, `matmulWeightTransposed` and `relayoutPackedWeightForKernels` in `DefaultCpuOps` read the weight's `Format` and layout from its view and look the kernel up in `KernelDispatch`. The seven-way `is Q…TensorData` ladders are gone (51 downcasts in the file became 20). Results are bit-identical: the same provider kernels run. What changes: the result of `relayoutPackedWeightForKernels` and of the internal relabel carries `blockOrder = INPUT_BLOCK_MAJOR` and `blockAxis = 0`; a batch is passed to the kernel by offset, without a copy per row; the kernel run appears in the trace; a weight view that is a slice of a packed weight is treated as packed. `KernelPacks.install()` now also installs packed kernels the best provider lacks from the next provider that has them, as the ladder did. A hand-built `[in, out]` packed operand without a block axis is still read as feed-order bytes.
- **`sliceView { }`, `slice()`, `sliceRanges()` and `sliceAt()` return `Tensor<T, V>`** (`skainet-lang-core`, SKEEP-003 §4.6, #1502), no longer the deprecated `TensorView<T, V>`. The slice still reads and writes the source tensor without a copy. New: its `data.view` is the memory-model view (`narrow` / `step` / `squeeze` over the source's storage), so kernels see a slice like any other view; writes through a slice work at any rank (the old view threw above four source dimensions, #1416); and slicing a slice folds into one index mapping. Code that used `parentTensor`, `viewShape` or `indexMapping` on the result must change: the shape is `shape`, and there is no handle back to the source.

### Removed

- **Breaking: `Q4MemorySegmentTensorData`, `Q8MemorySegmentTensorData` and their marker interfaces are removed** (`skainet-lang-core`, `skainet-backend-cpu`, SKEEP-003 §4.1, #1507): no loader or factory produced these two classes; only tests built them. With them go the Vector API kernels that read a Q4_0 / Q8_0 weight from a `MemorySegment` (and an unused Q4_K one) and the route to them in the JVM ops. To migrate: a packed weight on the heap is `Q4_0BlockTensorData(shape, bytes)` / `Q8_0BlockTensorData(shape, bytes)`; one outside the heap is `BufferPackedTensorData(shape, storage, encoding)` over mapped or direct storage. Both take `transpose` and `matmulWeightTransposed` as before. Dense `MemorySegmentTensorData` is not affected.
- **`TensorStorage`, `BufferHandle` and the layer around them** (`skainet-lang-core`, `skainet-io-core`, SKEEP-003, #1507): the old storage descriptor is gone, and `sk.ainet.lang.memory` (`Storage`, `TensorView`) is the one storage model. Removed: `TensorStorage`, `TensorStorageFactory`, `BufferHandle`, `BufferHandleFactory`, `BufferAccessor` / `BufferResolver` / `DefaultBufferResolver` and the accessor classes, `JvmFileBackedResolver`, `PackedBlockStorage.toTensorStorage`, `MemoryTracker.record(name, TensorStorage)`, the `TensorStorage.describe()` and `TensorStorage.format` extensions, and on the KV cache `KvCacheStore.readKeyStorage` / `readValueStorage` with `CompressedKvAttention.loadKeyStorageRaw` / `loadValueStorageRaw`. **Migration:**
  - `storage.repackTo(TensorEncoding.Dense(4))` becomes `view.materialize()`; `storage.requantizeTo(encoding)` becomes `view.requantizeTo(encoding)` (see *Added*). SKEEP-008 is amended to name `TensorView` as the owner.
  - `TensorStorageFactory.toTensorData` / `fromRawBytes` become `TensorView.ofBytes(Storage.Heap.wrap(bytes, mutable = false), shape, format)`; from a tensor, `tensor.data.view`.
  - `JvmFileBackedResolver` becomes `PlatformStorage.mapFile(path, offset, length)` or a reader's `loadTensorViewMapped`; for raw mapped bytes, `JvmMappedMemoryChunk.open(file, offset, length)`.
  - `KvCacheStore.readKeyStorage` / `readValueStorage` become `keyWindow` / `valueWindow` (views over the cache) or `readKeys` / `readValues` (decoded floats). The removed functions returned decoded floats labelled with the cache's encoding, which no reader could interpret correctly for a compressed cache.
  - `MemoryTracker.record(name, storage)` becomes `record(name, view)`; `storage.describe()` becomes `view.describe()`.
  Kept in `sk.ainet.lang.tensor.storage`, because the new model and the KV cache use them: `TensorEncoding`, `MemoryDomain`, `PackedBlockStorage`, `Placement` / `DeviceKind` / `Requirement` (KV cache configuration), `Ownership` and `StorageMemoryReport` (the tracker's report), the KV cache stores and the trackers.
- **`loadTensorStorage` and `loadTensorStorageMapped`** (`skainet-io-gguf`, `skainet-io-safetensors`, SKEEP-003, #1507): the reader functions that returned the old `TensorStorage` descriptor are removed. **Migration:** `loadTensorStorage(x)` becomes `loadTensorView(x)`; read `view.format.dtype`, `view.format.encoding`, `view.shape` and `view.storage.sizeBytes` where the code read `dtype`, `encoding`, `shape` and `physicalBytes`. `loadTensorStorageMapped(x, path)` becomes `loadTensorViewMapped(x, path)`, which maps the range (the old function only described it) and whose storage the caller closes. Code that only needs the byte range, for example to build a `ConstantSource.FileRange`, takes `tensor.absoluteDataOffset` and the tensor's byte size from the tensor info and never maps.
- **`DispatchMode` and `-Dskainet.dispatch.registry=false`** (`skainet-backend-api`, SKEEP-003 §5.1, #1507): the switch that sent the generic matmul to the legacy per-element loop is removed; the registry path was the default since it landed. `KernelPacks.install(provider)` lost its default argument: call `install()` for the best provider, `install(provider)` for one.
- **`SlicedTensorView`, the old `sk.ainet.lang.tensor.TensorView` marker and the machinery around them** (`skainet-lang-core`, SKEEP-003 §4.6, #1502): `IndexMapper`, `SliceIndexMapper`, `NCHWIndexMapper`, `MaterializationStrategy` with its copy and lazy implementations, the `materialize` / `canMaterialize` / `estimateMaterializationCost` / `copyMaterialize` / `realizeAlias` extensions, `batchMaterialize`, `isContiguous` / `analyzeContiguity` on views, `TensorViewStrategy` and its two implementations, `isContiguousSlice`, `NCHWSlicePattern` and `detectNCHWSlicePattern`. None had a caller outside its own file. For an independent copy of a slice use `sliceCopy { }`; a view of a tensor's bytes is `tensor.view()` in `sk.ainet.lang.memory`.
- **Per-format source factories** (`createRandomAccessSource` in `skainet-io-gguf` and `skainet-io-safetensors`, `createOnnxRandomAccessSource` in `skainet-io-onnx`; SKEEP-003, #1502): the three deprecated copies are removed. Call `sk.ainet.io.openRandomAccessSource(filePath)` from `skainet-io-core`, which they forwarded to.
- **`BufferHandle.Aliased`** (`skainet-lang-core`, SKEEP-003, #1502): the byte-range alias handle, deprecated since 0.49.0 and never produced by production code, is removed with `BufferHandleFactory.slice`, `Ownership.ALIASED`, `TensorStorage.isAlias`, `StorageMemoryReport.isAlias` and `AggregateMemoryReport.aliasedCount`. A byte range of another buffer is `Storage.slice(offsetBytes, lengthBytes)` in `sk.ainet.lang.memory`.
- **Storage-layer leftovers with no callers** (SKEEP-003, #1502): `StorageAwareSafeTensorsLoader` (`skainet-io-safetensors`; call `StreamingSafeTensorsReader.loadTensorStorage` / `loadTensorStorageMapped`, which it only wrapped), `MappedGgufWeights.mappedStorage` (`skainet-io-gguf`; use `mappedFloatTensor`, `packedBytes`, or `StreamingGGUFReader.loadTensorStorageMapped`) and the deprecated `TensorStorageFactory.borrowFloatArray` (use `fromFloatArray`).
- **`LogicalDType`** (`skainet-lang-core`, SKEEP-003 decision 13, #1502): the storage-side dtype enum, deprecated since 0.49.0, is removed together with `DType.toLogicalDType()`, `LogicalDType.fromDType` / `toDType`, the `logicalType` properties and the `LogicalDType` overloads of `TensorStorageFactory.fromRawBytes` / `fromRawBytesOwned` / `fileBacked` and `PackedBlockStorage.toTensorStorage`. `TensorStorage` and `StorageMemoryReport` hold a `DType` as their constructor property `dtype`; replace `logicalType = LogicalDType.FLOAT32` with `dtype = FP32`. `StorageMemoryReport.toString()` prints the dtype's name (`Float32`) where it printed the enum constant.

### Fixed

- **`ops.matmul` with a ternary right-hand weight no longer throws** (`skainet-backend-cpu`, #1507): a `Ternary2BitTensorData` operand is one block over the whole tensor, so its view has no transposed view, and `matmul` failed with `IllegalStateException: this view's blocks span rows`. The dispatcher now takes the decoded copy in that case, scale included.

## [0.64.0] - 2026-11-11

Headline: **every differentiable op has a backward rule, and mixed precision is finished: it trains, exports without
redundant casts and is checked by the compiler** (see *Added*). `scaledDotProductAttention` gets its adjoint, so
attention layers train and the ops matrix Backward column reads 60/60. `TensorOps.convert` is differentiable, so the
layers behind `dense(64, dtype = BF16) { }` / `stage("head", dtype = FP16) { }` train too; `CastFoldingPass` folds
the casts between adjacent boundaries that change no value, and a boundary's dtype travels with the traced graph as a
`DTypePolicy.Prefer` that `DTypeConstraintResolutionPass` checks. SKEEP-008 is implemented. The generic
`dense<T>()` / `stage<T>()` overloads and the `MixedPrecision*` scaffold, deprecated in 0.63.0, are removed.

### Added

- **A mixed-precision layer's dtype is a checked preference** (`skainet-compile-dag`, `skainet-compile-opt`, `skainet-lang-core`, #1495): a tracing context marks every op recorded inside a `PrecisionBoundary` with `DTypePolicy.Prefer(innerType)` and the boundary's name as graph-node metadata (`PRECISION_BOUNDARY_METADATA_KEY`); the boundary's own casts are not marked. `DTypeConstraintResolutionPass` checks that preference against the node's floating-point inputs, so a region retyped by a later pass, for example `DtypeForwardPropagationPass(targetFloatDtype = "BF16")` on an FP16 stage, is reported as a diagnostic instead of passing silently. `PrecisionBoundary.innerType` / `outerType` are public. Graphs traced without boundaries are unchanged.
- **`CastFoldingPass`** (`skainet-compile-opt`, #1494): folds dtype casts that change no value. A cast that follows an exact widening (FP16 or BF16 to FP32, any of them to FP64) reads from the original tensor, so the `bf16 -> f32 -> f16` between two adjacent mixed-precision boundaries exports as one `stablehlo.convert` and `f16 -> f32 -> f16` as none; a cast to the dtype its input already has is removed. A narrowing round trip (`f32 -> bf16 -> f32`) and integer casts are left alone. The pass is part of the default, aggressive and LLM pipelines of `GraphOptimizationPipeline`.
- **`ComputeGraphExecutor` runs `convert` / `cast` / `to` nodes** (`skainet-compile-dag`, #1494): the target is the node's output dtype; a graph traced from a mixed-precision network can now be executed.
- **Training through a mixed-precision boundary** (`skainet-lang-core`, `skainet-compile-dag`, SKEEP-008 phase A3, #1433): `TensorOps.convert` is a `@Diff` op. Its backward rule treats the cast as the identity and casts the upstream gradient back to the source dtype, so a gradient entering an FP16 / BF16 region is rounded to that format and the layers behind `dense(dtype = …)` / `stage(id, dtype = …)` train; a cast from or to an integer dtype has no gradient. `MixedPrecisionBackwardTest` checks the rule, a finite-difference gradient through FP16 boundaries, parity with the all-FP32 network, and an SGD run. The inference-only notes are gone; the ops matrix Backward column reads 60/60.
- **SKEEP-008 acceptance tests** (`skainet-lang-core`, `skainet-backend-cpu`, #1433): `repackTo(Dense(4))` is checked bit-exact for Q5_0, Q5_1, Q5_K, Q6_K and `BITNET_B1_58` too, and one FP32 network with both a BF16 `dense` and an FP16 `stage` runs against the FP32 reference.
- **Mixed-precision export test** (`skainet-compile-hlo`, SKEEP-008 phase A2, #1433): `MixedPrecisionExportTest` traces an FP32 network with one BF16 `dense` and one FP16 `stage` and pins the result: one `convert` pair per boundary in the graph, inner layers typed in the narrow dtype, and `stablehlo.convert` `f32 -> bf16`, `bf16 -> f32`, `f32 -> f16`, `f16 -> f32` in the exported module.
- **`scaledDotProductAttention` backward** (`skainet-compile-dag`, #1384): the attention adjoint (dQ, dK, dV and the dense mask's gradient) replaces the stub that returned `null`, so attention layers train. It honours `scale`, `causal`, sliding `window` / `rightContext`, `keyLengths` and the dense mask, recomputes the probabilities instead of storing them, and reduces grouped-query heads into their shared K/V. Masked scores get exactly zero gradient. `SdpaBackwardTest` checks every option against finite differences and three cases against PyTorch autograd; `stubbedBackwardOpNames` is empty and the coverage matrix's Backward column is complete. `TransformerBlockBackwardTest` checks all 204 parameter entries of a pre-norm Transformer block (embeddings, RMSNorm, two-head causal attention, gated GELU feed-forward) against central finite differences.

### Changed

- **Dependencies**: Gradle wrapper 9.9.0 (#1488), Dokka Gradle plugin 2.3.0 (#1486), json-schema-validator 3.0.9 (#1487), `actions/setup-java` 6.2.0 (#1485), CodeQL upload-sarif 4.39.3 (#1484).

### Removed

- **`dense<TLayer>()`, `stage<TStage>()` and the mixed-precision scaffold** (`skainet-lang-core`, SKEEP-008 phase A4, #1433): the generic overloads of `NeuralNetworkDsl`, deprecated at `ERROR` level in 0.63.0, are gone; use `dense(outputDimension, dtype = FP16) { }` / `stage(id, dtype = FP16) { }`. `MixedPrecisionModule`, `InternalMixedPrecisionModule` and `MixedPrecisionTensorOps`, deprecated in 0.63.0 and never implemented, are removed, together with `MixedPrecisionException`, which only they could throw. A third-party `NeuralNetworkDsl` implementation drops its three overrides.

### Fixed

- **Embedding lookup on a packed Q8_0 table** (`skainet-lang-core`, `skainet-backend-cpu`): `Q8_0BlockTensorData` implements `RowDequantSource`, so `ops.gather` decodes `code * scale` for the rows it touches. Before, a Q8_0 embedding table (for example `token_embd.weight` of a GGUF BERT model) kept packed and wired into an FP32 network failed in `gather` with `ClassCastException: Byte cannot be cast to Float`, so callers had to expand the whole table to FP32 first. `dequantRow` needs the canonical layout (row-major blocks along the last axis) and refuses a weight relayouted for the packed matmul kernels.
- **`DTypeConstraintResolutionPass` no longer disconnects the nodes it resolves** (`skainet-compile-opt`, #1495): the pass marked a policy-carrying node by removing and re-adding it, which dropped every edge connected to that node, so a `dag { … dtypePolicy(…) }` graph left the pass with those nodes unwired. It now rebuilds the graph with the edges intact, and reports no change on an already resolved graph, so a multi-iteration pipeline converges.
- **A same-dtype `PrecisionBoundary` leaves no cast in a trace** (`skainet-lang-core`, SKEEP-008 phase A2, #1433): `stage("body", dtype = FP32)` inside an FP32 network called `convert`, which returns its input on the CPU backend but is still recorded by the tracing wrapper, so the exported module carried two `stablehlo.convert` `f32 -> f32`. The boundary now passes a tensor of the target dtype through without calling `convert`.
- **`concat` backward with inputs of different sizes** (`skainet-compile-dag`, #1490): the rule split the upstream gradient by one input's size and picked chunk `offset / size`, which only lines up when every input has the same extent along the concat axis; other shapes got another input's slice, or `null`, without an error. Each input now receives its own `narrow` of the upstream at the offset the forward gave it, for any sizes and a negative `dim`.
- **`squeeze` backward with no axis** (`skainet-compile-dag`, #1490): `squeeze(x)` removes every size-1 axis, but the backward unsqueezed dim 0 alone, so `x: [1, 3, 1]` got a `[1, 3]` gradient. The gradient is now the upstream reshaped to the input's shape.

## [0.63.0] - 2026-11-06

Headline: **block-quantized weights reach an NPU through StableHLO, and the engine gains mixed precision, explicit
re-encoding, `convTranspose2d` and a working ONNX import path** (see *Added*). With `PackedConstantHandling.KEEP_PACKED`
and `BlockQuantMatmulFusionPass`, a Q8_0 / Q4_0 `Linear` exports as the dequantize-then-`batch_matmul` chain that
Torq 2.3.0 compiles to its `mixed_quant_matmul` kernel: the full FunctionGemma 270M decode step (127 projections) runs
on an SL2610 NPU in one dispatch at 162 ms per step, picking the same next token as the f32 reference. A layer can run
in another dtype through `PrecisionBoundary` (`dense(64, dtype = BF16) { }`), storages re-encode with `repackTo` /
`requantizeTo`, and ONNX graphs with `ConvTranspose`, `LeakyRelu`, `Silu`, `Clip`, `BatchNormalization` and `Pad`
import as executable ops. The generic `dense<T>()` / `stage<T>()` overloads, which could only ever throw, are now
deprecated at `ERROR` level.

### Added

- **Block-quantized weights through StableHLO export** (`skainet-compile-dag`, `skainet-compile-opt`, `skainet-compile-hlo`): `PackedConstantHandling.KEEP_PACKED` keeps a packed weight as its storage instead of failing or dequantizing; `BlockQuantMatmulFusionPass` folds a Q8_0 / Q4_0 weight used as `x · Wᵀ` into a `block_quant_matmul` node; `BlockQuantMatmulConverter` (registered in every converter set) emits it as `(sitofp(codes) - zp) * scale` over `[nB, 32, N]` `i8` / `i4` codes with `bf16` scales, then `linalg.batch_matmul`, all constants inline. A packed weight left unfolded fails the export. On an SL2610, Torq 2.3.0 with `--iree-input-type=stablehlo-torq` compiles the emitted Q8_0 and Q4_0 projections to its `mixed_quant_matmul` kernel and matches the dequantized weight (cosine 0.999996); `TorqBlockQuantGoldenTest` checks the match when `SKAINET_TORQ_COMPILE` names the compiler. `HloGenerator.generate` takes `packedConstants`.
- **StableHLO-phase target passes** (`skainet-compile-opt`, `skainet-compile-hlo`): `TargetOptimizer.stableHloPasses()` and `TargetOptimizers.registerStableHloPasses(target) { … }` / `stableHloPassesFor(target)` wire the `STABLE_HLO` phase. A `StableHloPass` rewrites the emitted module's text into valid StableHLO; `toStableHlo(graph, …, passes = …)` and `StableHloModule.applyPasses(passes)` apply them in order. The existing `toStableHlo` signatures are unchanged.
- **TOSA preparation passes** (`sk.ainet.compile.hlo.tosa`): `DivideByBroadcastPass` (a divide by a broadcast becomes a multiply by the broadcast reciprocal, or by `rsqrt` for a `sqrt`) and `RankTwoWeightMatmulPass` (`[1, M, K] · [K, N]` as a rank-2 dot) shape a module for StableHLO's own `--stablehlo-prepare-for-tosa --stablehlo-legalize-to-tosa`; `TosaFinish` translates what that legalization leaves (`broadcast_in_dim`, `rsqrt`, batched attention `dot_general`s) and throws `TosaFinishException` on anything else. Moonshine v2 tiny streaming encoder (64 frames) on an SL2610 with the Torq NPU's `tosa-torq` input: one dispatch per call, golden transcripts identical to the recipe-side rewrite they replace.
- **Mixed precision per layer** (`skainet-lang-core`, SKEEP-008 phase A1, #1469): `PrecisionBoundary` (`sk.ainet.lang.nn`) wraps a module built in another dtype and casts in and out with `TensorOps.convert` (free when the dtypes match, recorded by the tracing wrappers, lowered to `stablehlo.convert`); the DSL takes the dtype as a value, `dense(64, dtype = BF16) { }` and `stage("head", dtype = FP16) { }`. Inference only for now. Explanation article `explanation/mixed-precision.adoc`.
- **Lossless `repackTo` and explicit lossy `requantizeTo`** (`skainet-lang-core`, SKEEP-008 phase B1, #1470): `TensorStorage.repackTo` decodes any packed encoding with a dequantizer, and narrow dense FP16 / BF16, to `Dense(4)` bit-exactly instead of throwing; `TensorStorage.requantizeTo` is the visible lossy call, accepting exactly `Requantizers.supported`. `TensorStorageFactory.toTensorData` decodes Q4_0, Q5_0, Q5_1, Q5_K, Q6_K, `BITNET_PLANES` and `BITNET_B1_58` too.
- **`convTranspose2d`** (`skainet-lang-core`, `skainet-backend-cpu`, `skainet-compile-dag`, `skainet-compile-hlo`, #1464): an abstract `@Diff` op with PyTorch `conv_transpose2d` semantics (weight `[C_in, C_out/groups, kH, kW]`, groups, dilation, output padding), a validated CPU scatter-add kernel, input / weight / bias backward, and the StableHLO lowering as a `stablehlo.convolution` with `lhs_dilate = stride` over the spatially reversed kernel. `TransposedConv2d` works end to end.
- **ONNX import executes more graphs** (`skainet-io-onnx`, `skainet-compile-dag`, #1466, #1468): `LeakyRelu`, `Silu`, `Clip`, `BatchNormalization` (inference mode), `Pad` (constant, zero, spatial) and `ConvTranspose` (1D / 2D, `auto_pad=NOTSET`, symmetric pads) map to real operations instead of placeholders that threw on execution; forms that cannot be mapped faithfully keep the placeholder and still fail loudly. `ComputeGraphExecutor` dispatches `leakyRelu`, `clamp`, `pad2d`, `batchNorm`, `convTranspose1d` and `convTranspose2d`, and binds `onnx_initializer` nodes by id or tensor name.
- **Streaming `OnnxModelReader`** (`skainet-io-onnx`, #1465): `OnnxModelReader.open(source)` / `open(filePath)` reads the metadata and an index of every initializer, and `loadTensor(name)` reads and decodes one tensor lazily (`FLOAT`, `INT32`, `INT64`); unsupported dtypes, `external_data` and size mismatches fail instead of returning padded data. It replaces the no-arg constructor, which could only throw.
- **`GroupNormalization` forward pass** (`skainet-lang-core`, #1463): per-group biased mean and variance in f32 with `eps`, per-channel affine broadcast, matching `torch.nn.GroupNorm`; `groupNorm {}` no longer crashes on the first forward.
- **`Tensor.sliceCopy {}`** (`skainet-lang-core`, #1467): builds the slice like `sliceView {}` and materializes an independent copy instead of throwing `NotImplementedError`.
- **Precision, recall and F1 metrics** (`skainet-lang-core`, #1458, #1460, #1461, #1462): `Precision`, `Recall` and `F1Score` with `precision()` / `binaryPrecision()`, `recall()` / `binaryRecall()` and `f1Score()` / `binaryF1Score()`, the `Averaging` strategy (`BINARY`, `MACRO`, `MICRO`) and a shared confusion-matrix accumulator; zero denominators give 0.0.

### Changed

- **Dependencies**: Ktor client 3.6.1 (#1472), kotlinx-io 0.9.2 (#1474), JMH plugin 0.7.4 (#1473), AGP 9.5.1 (#1457, #1482), logback 1.6.6 (#1456), asciidoctor PDF 5.1.0 (#1452), CodeQL upload-sarif 4.39.2 (#1453, #1481).

### Deprecated

- **`dense<TLayer>()` and `stage<TStage>()`** (`skainet-lang-core`, #1469): the generic overloads could never work (an interface method's type parameter cannot be `reified`) and are now `@Deprecated(level = ERROR)`; use `dense(outputDimension, dtype = FP16) { }` / `stage(id, dtype = FP16) { }`.

### Removed

- The unused `TensorDefineDslImpl.create()` stub (`skainet-lang-core`, #1471).

### Fixed

- **Block-quant export reads loader-backed weights** (`skainet-compile-hlo`): `BlockQuantMatmulConverter` read Q8_0 / Q4_0 blocks only from heap `packedData`, so a weight from the GGUF loader (`BufferPackedTensorData`, whose `packedData` throws) failed the export. It now reads the ggml blocks through the weight's packed view, which works for both.
- **StableHLO export maps `Int4` to `i4` and fails on a dtype without an element type** (`skainet-compile-hlo`): `TypeMapper.mapDType` turned every name it did not know, `Int4` and `Ternary` among them, into `f32`, so a typed `Int4` or `Ternary` tensor exported as a module whose types disagreed with its data. `Int4`/`I4` now map to `i4`; an unset dtype (`""`, `unknown`, what the DSL records when none is given) stays `f32`; any other unknown name throws `IllegalArgumentException` naming the dtype. Quantized weights are unaffected: they reach the emitter as dense tensors with a storage encoding.
- **Tokenizer `Split` regex follows Unicode on the JVM** (`skainet-frontend-text`, #1477): the pattern compiles with `UNICODE_CHARACTER_CLASS`, so `\w`, `\s` and friends match non-ASCII characters as Hugging Face tokenizers do; a no-break space split wrongly before and gave wrong token ids (found on LFM2.5-350M).
- **`randn` never returns `Inf` / `NaN`** (`skainet-lang-core`, #1455): Box-Muller draws `u1` from (0, 1] instead of [0, 1), so `ln(u1)` stays finite, and the transform stays in double precision until the final cast.

## [0.62.4] - 2026-10-25

Headline: **the arm64 release — the JVM on macOS sends its dense FP32 products to Accelerate, and the native dense
FP32 kernels get register tiles on AArch64** (#1449, #1450, see *Changed*). `JvmBlas` never reached a BLAS (framework
looked up by its bare name, heap arrays passed to a downcall, both failures swallowed); it now resolves `cblas_sgemm`
from `skainet.cpu.blas.library`, the Accelerate framework by path, or the common Linux sonames, and `A · B` on heap or
segment operands and `x · Wᵀ` on a resident dense weight go to it above a small-work floor, on by default on macOS
only. `skainet_fp32_matmul` on AArch64 runs an 8 × 8 tile of lane-indexed FMAs over a packed panel in a 256-deep
k-block and `skainet_fp32_matmul_wt` a four-by-three tile, bit-identical across slices and threads, verified on Apple
silicon by the macOS CI leg; no arm64 numbers were measured for this release.

### Changed

- **Dense FP32 kernels get register tiles on AArch64** (`skainet-backend-native-cpu`, Apple silicon, Android arm64, Linux arm64): the NEON bodies of `skainet_fp32_matmul` and `skainet_fp32_matmul_wt` were the x86 story of a week ago — an outer-product loop that loaded and stored a row of C for every row of A, and a single four-lane chain per `x · Wᵀ` output that left most of a core's FMA pipes idle. The plain SGEMM now runs an 8 × 8 tile in sixteen `float32x4` accumulators with lane-indexed FMAs over a packed 8-column panel of B in a 256-deep k-block (4 × 8 and 1 × 8 tiles for the rows left over, a zero-padded panel and C stripe for the columns left over), and `x · Wᵀ` a tile of four weight rows by three activation rows in twelve chains. Every output takes its fused steps in ascending `p` whichever tile holds it, so sliced, threaded and whole calls stay bit-identical to each other; against the previous NEON numbers an output moves within rounding. Two Kotlin/Native tests run the tails and the block independence through cinterop on every native target, so the macOS CI leg exercises the lane on Apple silicon. No numbers from this change's author: measured on an arm64 host it is not — see the pull request for how to run the bench.
- **Dense FP32 products on the JVM go to the platform BLAS where one is on, and on macOS it is on by default** (`skainet-backend-cpu`): `JvmBlas` never reached a BLAS before — it looked a framework up by its bare name, which `dlopen` cannot resolve, and passed heap arrays to a downcall, which JDK 21 rejects — so the `skainet.cpu.blas.enabled` switch was a no-op. It now resolves `cblas_sgemm` from `skainet.cpu.blas.library` / `SKAINET_CPU_BLAS_LIBRARY`, the Accelerate framework by path on macOS, or the common Linux sonames, and has an off-heap face. Three products use it when `blasEnabled` is true and the product is above a small-work floor: `A · B` on heap arrays (staged off-heap, as the native heap kernel does), `A · B` on two segment-backed operands (read in place), and the direct `x · Wᵀ` on a resident dense weight (`sgemm` with the weight transposed, no copy of it). On macOS the default is now on — Accelerate's SGEMM runs on the matrix units of Apple silicon and threads itself, several times the NEON kernel's throughput — and `-Dskainet.cpu.blas.enabled=false` restores the bundled kernels; elsewhere the default stays off. Results move within rounding against the bundled kernels, as they already do between lanes.

## [0.62.3] - 2026-10-25

Headline: **opening a tokenizer GGUF and building its tokenizer is several times cheaper, and the dense FP32 `A · B`
product uses AVX2/FMA on x86-64** (#1446, #1447, #1445, see *Changed*). `StreamingGGUFReader` read the metadata one
value at a time (one `readAt` per primitive, one `FileChannel` read each on a file source); it now decodes from 64 KB
blocks, with `fields` unchanged. `TextFrontEnds.fromGguf` copied the ~262k-entry token, token-type and score lists
three to four times per build; it now takes each once, with token ids identical on 26,803 texts. Gemma-3 tokenizer
GGUF on a 32-bit ARM Android device (debuggable app): file-source parse 23.3 → 1.2 s, read + build on the first load
in a process 8.4–11.2 → 6.0–6.4 s; JVM file-source parse 1,002 → 21–45 ms. The native `skainet_fp32_matmul` gets a
6 × 16 register-tiled AVX2/FMA lane selected at runtime (63 × 1024 × 1024: 21 → 281 GFLOP/s on a six-core laptop),
and its heap face no longer zeroes the rest of a sub-block caller's output buffer.

### Changed

- **Dense FP32 SGEMM uses AVX2/FMA on x86-64** (`skainet-backend-native-cpu`): `skainet_fp32_matmul`, the kernel behind every `A · B` product the JVM hands to the native lane (a weight stored `[in, out]`, attention scores and values, training), had register-tiled bodies for wasm SIMD128 only; the x86-64 library is built for baseline x86-64, so the kernel ran a scalar/SSE2 outer-product loop without FMA that loaded and stored a row of C for every row of A. Hosts with AVX2 and FMA now select, through the cached `cpuid` probe the `x · Wᵀ` kernel introduced, a lane compiled per function for that target: a 6 × 16 tile of C in twelve eight-lane FMA accumulators over a 256-deep k-block, each sixteen-column panel of B packed once so a power-of-two `n` no longer maps every row of the panel to one L1 set, 2 × 16 and 1 × 16 tiles for the rows left over and a lane-masked stripe for the columns left over. Every output takes one fused multiply-add per `p` in ascending `p` whichever tile holds it, so sliced, threaded and whole calls stay bit-identical to each other; against the previous x86 numbers an output moves within rounding, as the NEON and wasm lanes already do. Machines without AVX2, and every other architecture, run the previous code. Measured single call on a six-core laptop, develop → this change: 63 × 1024 × 1024 21 → 281 GFLOP/s, 1024³ 48 → 311, 512³ 59 → 358, 192 × 192 × 64 (one thread) 18 → 99.
- **`StreamingGGUFReader` parses the metadata through a buffered cursor** (`skainet-io-gguf`): the header, KV and tensor-info sections used one `RandomAccessSource.readAt` per value (a fresh byte array each, and on `JvmRandomAccessSource`/`AndroidRandomAccessSource` one `FileChannel` read each), plus a `Pair` and a boxed offset per array element. A tokenizer GGUF has arrays of ~262k strings, floats and ints, so that was over a million source calls. The reader now pulls the source in 64 KB blocks and decodes values from the block; the large arrays are decoded block by block straight into pre-sized lists. `fields` is unchanged: same keys and order, same value and element classes (`UInt` for UINT32, `Float` for FLOAT32, …), still plain lists. A truncated file or an array count larger than the file now fails with an `IllegalArgumentException` before allocating. Gemma-3 tokenizer GGUF (262k tokens), JVM: file source 1,002 → 21–45 ms, in-memory 55 → 21–34 ms; interpreter-only JVM (`-Xint`): file 13.9 s → 0.5 s, in-memory 1.4 → 0.5 s; on a 32-bit ARM Android device (debuggable app): file source 23.3 → 1.2 s, in-memory 2.0 → 1.15 s warm and 4.0–4.7 → 3.0 s on the first parse in a process.
- **A GGUF SentencePiece tokenizer is built in one pass over the vocabulary** (`skainet-frontend-text`, `skainet-frontend-core`): `TextFrontEnds.fromGguf` derived the token list, the token types and the special-token map three to four times per build, each a full copy of the ~262k-entry lists, and copied the scores twice. They are now taken once and passed on; the token list is used without a copy when it holds only strings, the scores go straight into a `FloatArray`, and `ArrayVocabulary` fills its map with one operation per piece (first occurrence still wins). Public API unchanged. Token ids are identical to the previous build on 26,803 texts (`GgufTokenizerIdParityTest`, env-gated). Gemma-3 tokenizer: `-Xint` JVM 1,211 → 276 ms; 32-bit ARM Android device (debuggable app): 4.5–5.4 → 3.0–3.3 s on the first build in a process, 2.6–2.8 → 1.4–1.7 s warm.

### Fixed

- **`NativeFp32MatmulKernel` no longer zeroes the rest of a sub-block caller's output buffer** (`skainet-backend-native-cpu`): the heap face of `skainet_fp32_matmul` stages C off-heap and copied the whole staged reach back, so an `out` with an offset or a stride wider than `n` — the sub-block case the `Fp32MatmulKernel` strides exist for — had everything before the offset and the padding between its rows overwritten with zeros. Only the `m × n` block is copied back now.

## [0.62.2] - 2026-10-24

Headline: **the dense FP32 `x · Wᵀ` product on the JVM native lane uses every core and, on x86-64, AVX2/FMA**
(#1441, #1442, see *Changed*). The kernel behind every resident dense weight ran on the compile-time C row pool
(four threads) with an SSE2 loop that re-read the weight once per activation row. It now splits the weight's rows
across the context `Schedule` (SKEEP-005) and, on hosts with AVX2 and FMA, runs an eight-lane register-tiled lane
selected at runtime; threaded, sliced and single calls stay bit-identical to each other. Measured on a six-core
laptop: a single 63 × 1024 × 1024 call goes from 29.6 to 131.7 GFLOP/s, and a ModernBERT-large encoder request in
the LayaMoE example from 13.0 s to 6.4 s with unchanged answers. Also in this release: added-token matching in the
text front-end is indexed by first character and length (#1443: Gemma's 6,400 added tokens, 2.0 ms → 36 µs per
encode), `CoroutineSchedule.forRange` no longer hands a body an empty, inverted range, and the Gradle wrapper
(9.8.2) and `kotlinx-serialization-json` (1.12.0) are bumped.

### Changed

- **Dense FP32 `x · Wᵀ` on the JVM native lane runs under the context schedule** (`skainet-backend-cpu`, SKEEP-005): `DefaultCpuOpsJvm` used to hand the whole product to `skainet_fp32_matmul_wt` in one call and leave threading to the C row pool, which is sized at compile time (four threads) and re-reads the weight for every activation row, so an encoder or prefill pass on a twelve-core host ran on about three cores at the shared cache's bandwidth. A product with several activation rows now splits the weight's rows across the `Schedule` — up to `parallelism` native calls over disjoint column slices, each slice narrow enough for a core's own cache — so `DirectCpuExecutionContext()` (the hardware schedule) uses every core and `withSchedule(Schedule.Sequential)` runs the old single call. Results are bit-identical either way: every output stays the same contiguous dot product in the same order. A single-row product (a decode step) is unchanged, as is a weight in a confined arena, which stays on the calling thread.
- **Dense FP32 `x · Wᵀ` uses AVX2/FMA on x86-64** (`skainet-backend-native-cpu`): `skainet_fp32_matmul_wt` had SIMD bodies for wasm and NEON only; the x86-64 library is built for baseline x86-64, so the kernel behind the JVM's resident dense weights (SKEEP-007) ran a scalar/SSE2 loop and re-read the weight once per activation row. Hosts with AVX2 and FMA now select, once per call through a cached `cpuid` probe, a lane compiled per function for that target: eight-lane FMA chains over a tile of four weight rows and two activation rows, so the weight streams from memory once per call. Every tile variant reduces an output in the same order, so threaded, sliced (`Schedule`) and single calls stay bit-identical to each other; against the previous x86 numbers an output moves within rounding, as the NEON and wasm lanes already do. Machines without AVX2, and every other architecture, run the previous code. Measured single call, m=63 n=1024 k=1024 on a 6-core laptop: see the pull request.

### Fixed

- **Added-token matching no longer scans every added token at every position** (`skainet-frontend-text`, `AddedTokenMatcher` behind `SpecialTokenSplitter` and the inline matchers). Gemma's GGUF declares ~6,400 added tokens; a 70-character chat turn cost ~450k region compares per `encode`. Candidates are now indexed by first character and length (one map lookup per distinct length). Gemma-3 270M fine-tune vocab, JVM: 2.0 ms → 36 µs per chat-turn encode, ids unchanged; on a 32-bit ARM Android device the same encode took 36–166 ms.
- **`CoroutineSchedule.forRange` could call its body with an empty, inverted range** (`skainet-backend-cpu`): the chunk length is rounded up, so for some `n` and task counts the last chunk started past `n` (63 elements on 12 tasks: chunks of 6, the twelfth at 66..63). The engine's own bodies loop over the range and did nothing for it; a body that passes the range length to a kernel saw a negative size. The task count now follows the chunk length, and every range is non-empty and covers `[0, n)` as the `Schedule` contract states.

## [0.62.1] - 2026-10-21

Headline: **the native Q8_0 / Q4_0 / Q5_0 / Q5_1 kernel bindings no longer zero the earlier rows of a
multi-row product** (#1436, see *Fixed*). The defect was in the JVM FFM lane since those bindings exist: a
single-row product (a decode step) was right, every multi-row one kept only its last row, which made any
quantize-at-load encoder on the JVM with `skainet-backend-native-cpu` on the classpath — Laya on Q8_0 — answer
with uniform probabilities. CI never saw it because its classpath has no native provider; the LayaMoE example
did. Fix releases carry what develop holds: also the YOLO move-out below, the StableHLO softmax axis fixes, the
*Flexibility at every compile stage* explanation page (#1432) and the SKEEP-008 draft, *Precision and encoding
conversion* (#1434, tracking #1433).

Also in this release: **model-specific detector code leaves core; the reusable detection pieces stay.**

### Added

- **`Letterbox`** (`skainet-data-media`, `sk.ainet.data.media`): aspect-preserving fit into a square canvas without a platform image. `Letterbox.fit(width, height, targetSize)` computes the scale and offsets, `fillNchw(rgb888, padValue = 114)` letterboxes packed RGB888 bytes into a planar `[3, size, size]` float array in `[0, 1]` (bilinear), `toSource(box)` maps a canvas box back to source pixels, clamped.
- **`BoundingBox`, `ScoredBox`, `nonMaxSuppression`** (`skainet-data-media`): pixel boxes with `iou`, `fromCenter`, and greedy, class-aware-by-default NMS with `maxDetections`.

### Fixed

- **StableHLO `softmax` over a non-last axis** (`skainet-compile-hlo`): the converter read the axis from `parameters["axis"]`, the tape records it as `dim`, so every exported `softmax(t, dim)` reduced over the last axis. It now reads `dim` (`axis` still accepted).
- **StableHLO `logSoftmax`**: recorded as `softmax` with `log = true`, it was exported as a plain softmax; it now lowers to `x - max - log(sum(exp(x - max)))`.

### Removed

- **`skainet-model-yolo`**: the YOLOv8 graph, config and decoder move to their cartridge blueprint (`detection-yolov8-iree` in SKaiNET-cartridge-blueprints), which owns the model end to end. The 0.58.0–0.60.0 artifacts stay on Maven Central. Its letterbox metadata and NMS are replaced by `Letterbox` and `nonMaxSuppression` above.
- **`yolo.class_names`, `yolo.names`, `yolo.num_classes`, `yolo.input_size`** are no longer read by `GgufModelMetadata`; the `general.*` and `model.*` keys are.

### Deprecated

- **`ModelArchitecture.YOLO`**: nothing in core maps to it any more; removed in the next minor release.
### Fixed

- **Multi-row activations through the native Q8_0 / Q4_0 / Q5_0 / Q5_1 kernels returned zeros for every row but the last.** The FFM bindings of these four kernels staged a zero-filled output segment of `outputOffset + outputDim` floats and copied the whole reach back from index 0, so when `DefaultCpuOpsJvm` serves a `[rows, in] × packed [out, in]ᵀ` product row by row into one array, each call wiped the rows computed before it. A single-row product (a decode step) was right, which is why the GGUF decode paths never showed it; the token rows of an encoder on the quantize-at-load lane (Laya on Q8_0 with `skainet-backend-native-cpu` on the classpath) came back uniform. The bindings now copy back exactly the slice they produced, like the K-quant bindings always did. `NativeQ8CanonicalWeightTransposedReproTest` covers every packed format for 1, 7 and 50 rows against the dequant ground truth, with the native provider alone and with the default registry, and the SPI contract that a call at an output offset writes only its own row.

## [0.62.0] - 2026-10-21

Headline: **JVM ↔ Kotlin/Wasm parity for compute and IO.** In 0.61 the SIMD128 sidecar served the
packed matmuls only; everything else in a browser ran as single-threaded scalar Kotlin, and the IO
layer had gaps the JVM does not have. This release gives the wasm tier every kernel the JVM has —
explicit SIMD128 bodies for every matmul format, BF16/FP16, the ternary kernels, elementwise,
activation and reduction kernels, fused softmax, normalisation and banded attention, convolutions as
im2col + GEMM — keeps activations resident in the sidecar between ops, and closes the IO gaps:
`Long` Blob sources with worker-side blocking reads, sharded SafeTensors from Blobs,
`PlannerProfile.BROWSER`, a browser `MemoryProbe`, and `skainet-data-source` on Kotlin/JS and
Kotlin/Wasm. Parity runs in both directions: the JVM gains the direct `x · Wᵀ` kernel and the fused
softmax, normalisation and attention kernels through FFM, every new C kernel is one source for every
native build, and the `engine-*` benchmarks run with identical shapes on both tiers. Every remaining
difference between the tiers is a documented N/A with its reason (no file system, no `mmap`, no
Kotlin threads, no ServiceLoader, 2 GB arrays) in `how-to/io-readers.adoc` and the kernel support
matrix. On the JVM side, four allocation and threading fixes from the BitNet decode profile (#1357)
land as well.

Version note: every API addition is additive (`KernelProvider` accessors with `null` defaults,
`FusedNormOps`, `TensorOps.convTranspose2d` with a throwing default, new constructors beside the
old ones). `skainet-data-source` now publishes `-js` and `-wasm-js` variants; it has no native
target yet. SKaiNET-transformers and the web samples follow on this release (`WasmSimd.install()`
is still the one call that turns the browser tier on).

### Added

- **Operator coverage matrix from real data** (#1370): `@NotImplemented` takes `reason` and `issue`, wins over `@InProgress` and over a detected override, and is read on methods of `@Backend` classes; the docs processor also runs in `skainet-backend-cpu`, so the cpu column of `ops-status-matrix.adoc` reflects the backend (66/67) instead of `—`. New *StableHLO* and *Backward* columns from jvmTest dumps of the converter registry and the tape's dispatch table, an *NN layers* table over every concrete `nn` `Module`, ❌ cells linking their tracking issue, notes rendered (they were always empty). Tracking parents: #1371 (`TransposedConv2d` / `convTranspose2d`), #1379 (`GroupNormalization` forward), #1384 (SDPA backward), #1389 (StableHLO converter coverage).
- **`TensorOps.convTranspose2d`** (throwing default) so `TransposedConv2d.forward` has an op to call; `TransposedConv2d` and `GroupNormalization` carry `@NotImplemented` with their issues instead of a bare `NotImplementedError` / `TODO()`.
- **`./gradlew checkUnmarkedStubs`** and the `stub-markers` CI leg: production code may not contain `NotImplementedError` / `TODO(` outside a marked declaration or `config/stub-allowlist.txt` (`path|count|issue`); the docs workflow regenerates the operator matrix and fails when the committed pages are stale.

- **BF16 and FP16 matmul on the wasm tier**: `WasmKernelProvider` now binds the sidecar's `skainet_bf16_matmul` / `skainet_fp16_matmul` exports (`WasmBf16MatmulKernel`, `WasmFp16MatmulKernel`), so 16-bit dense weights no longer fall to the scalar kernels in a browser; a contiguous weight stays resident in the sidecar after its first call.
- **`WasmSimd.features()` / `WasmKernels.features()`**: mode, SIMD128, threads, cross-origin isolation, logical cores and resident weight bytes — the wasm counterpart of the JVM provider banner. `WasmSimd.install()` prints one `[SKaiNET] Using SIMD128 sidecar kernels (…)` line like the JVM factory does.
- **`KernelStrictness` is common code** (was JVM-only): `KernelStrictness.overrideEnabled` is the programmatic switch on every target; the JVM and Android still read `-Dskainet.strict.kernels`. `KernelDispatch` fails fast before the decoding reference fallback and `DefaultCpuOps.matmul` before the generic per-element loop, so strict mode means the same thing on every tier.
- **Kernel support matrix**: a `Float16` row, BF16/FP16 in the wasm column, Q6_K corrected to `native-ffm` on the JVM (the provider has had the kernel; the declared tier had not), and a third table, *Resident serving*, naming the sidecar-resident weights that stand in for mapped serving on JS/WASM. `KernelSupportMatrixTest` now gates the declared Panama and FFM tiers against what the providers expose.
- **Explicit SIMD128 bodies for every sidecar matmul kernel**: Q4_K, Q5_K, Q6_K, Q5_0 and Q5_1 join Q8_0 and Q4_0 with hand-written `__wasm_simd128__` paths (the K-quant int8 dots on `i32x4.dot_i16x8_s`, the Q5 fifth-bit plane via a byte swizzle); the dense FP32 GEMM gets a 4×8 register-blocked, k-blocked micro-kernel; BF16 and FP16 widen eight weights per step. BF16 and FP16 also gain NEON bodies (none existed on any tier). Results stay bit-identical in accumulation order to the portable bodies.
- **Threaded dense kernels**: `skainet_fp32_matmul`, `skainet_bf16_matmul` and `skainet_fp16_matmul` now split the output over the shared row-thread pool like the packed kernels do (the GEMM over the longer side of `C`, the 16-bit kernels over columns) — the mt sidecar's pthreads in a browser, the native pool on the JVM.
- **`WasmCpuOps.matmul`**: a dense 2-D `A · B` on heap FP32 operands runs the sidecar GEMM; the common `[k, n]` loop no longer serves that shape on wasm (it was the only dense path that never reached the sidecar).
- **Ternary kernels on the wasm tier**: the sidecar now exports `skainet_ternary_f32_gemv`, `skainet_ternary_lmhead_stage1` and `skainet_bitnet_gemv_tq2_0`, and `WasmTernaryKernelPack` (installed by `WasmSimd.install()`) registers them under the same `KernelDispatch` keys the JVM FFM and Android JNI ternary packs serve — exact FP32 × `BitNet-b1.58`, the fused multi-plane `BitNet-planes` lm_head and int8 × `TQ2_0`. A BitNet weight in a browser previously went to the decoding reference kernel. The portable branch of `skainet_ternary_f32.c` (MSVC and Emscripten) now holds the vendored kernel's 256-entry decode table as a compile-time constant with a SIMD128 body and threads over output rows through the shared row pool; `bitnet_gemv` gains a SIMD128 block body and the same row threading on every tier.
- **Direct `x · Wᵀ` on the JVM**: `Fp32MatmulWtKernel` / `KernelProvider.matmulFp32Wt()` (and the JVM-only `Fp32MemSegMatmulWtKernel` / `MemSegKernelProvider.matmulFp32WtMemSeg()`) expose `skainet_fp32_matmul_wt`, which the wasm sidecar has served since 0.61.0 and the JVM never bound. `NativeKernelProvider` carries it; `DefaultCpuOpsJvm.matmulWeightTransposed` multiplies a dense `[out, in]` FP32 weight in place through it — a segment-backed weight where it lies, a heap weight after one resident off-heap copy — instead of transposing the weight once into `[k, n]` and caching the copy. The wasm provider exposes the same accessor (`WasmFp32MatmulWtKernel`), and `KernelProvider.supports("matmul_wt", …)` reports it.
- **Kernel support matrix, fourth table** *Kernel packs (view dispatch)*: the ternary formats and the direct `x · Wᵀ` per platform, which the `matmul` accessors the first table introspects do not cover.
- **`engine-fp32-linear`** in `jvm-cpu-publish` and `wasm-bench`: a `Linear` layer's `x · Wᵀ` (16 tokens, 768 → 3072) through `ctx.ops.matmulWeightTransposed`; on the JVM `--provider panama` measures the cached-transpose path and `--provider ffm` the direct kernel.
- **Resident activations on the wasm tier**: `PlatformStorage.offHeapAllocator` (Kotlin/Wasm) binds `MemoryDomain.HOST_OFFHEAP` to a backend's memory; `WasmSimd.install()` binds it to the SIMD128 sidecar's linear memory (`WasmLinearStorage : Storage.OffHeap`, `WasmLinearTensorData : FloatArrayTensorData`), so `StorageCapabilities.current()` reports off-heap support in a browser and a `ForwardScope` frees sidecar activations at `reset()`. `WasmCpuOps` now keeps the outputs of `matmul`/`matmulWeightTransposed` resident and runs `add`/`subtract`/`multiply`/`divide`, `relu`/`sigmoid`/`silu`/`gelu`/`erf`/`tanh` and `sum`/`mean` in the sidecar on resident operands (transcendentals also on heap ones), reading a tensor back to the Kotlin heap only when something outside the sidecar needs it. Ambient outputs are freed when their tensor is collected (`FinalizationRegistry`); `WasmSimd.residentBudgetBytes` bounds what stays resident and `WasmCpuOps.toResident()` uploads an input once. New shared C kernels `skainet_f32_binary` / `skainet_f32_unary` / `skainet_f32_reduce_all` / `skainet_f32_reduce_axis` (SIMD128 and NEON bodies, row-pool threading) are in every native build as well.
- **`wasm-bench`**: a `laya.chain` case (`x · Wᵀ`, GELU, multiply, bias add, sum, end to end) and `operands=resident` variants of `engine-elementwise-add` and `engine-reductions-sum`.
- **Fused softmax, normalisations and attention on both tiers**: new shared C kernels `skainet_f32_softmax_rows`, `skainet_f32_layer_norm`, `skainet_f32_rms_norm` and `skainet_f32_sdpa` (`f32_fused.c`, SIMD128 and NEON bodies, row-pool threading) — one pass each where the ops layer ran several allocating scalar passes. `skainet_f32_sdpa` carries the full `scaledDotProductAttention` contract: grouped-query heads, `causal`, the sliding window with `rightContext`, per-batch `keyLengths` and the dense additive mask with its trailing-aligned broadcast. New SPI faces `Fp32SoftmaxKernel` / `Fp32NormKernel` / `Fp32AttentionKernel` behind `KernelProvider.softmaxFp32()` / `normFp32()` / `attentionFp32()` (reported by `supports("softmax" | "layer_norm" | "rms_norm" | "sdpa", ["Float32"])`), served by `NativeKernelProvider` (FFM) and `WasmKernelProvider`. On the JVM, `DefaultCpuOpsJvm` now routes `softmax`/`logSoftmax` over the last dimension (from 1024 elements) and `scaledDotProductAttention` to the native kernels when the FFM provider is loaded, replacing the scalar per-head loop; on wasmJs `WasmCpuOps` runs them in the sidecar with the outputs resident.
- **`FusedNormOps`** (`skainet-lang-core`): an optional interface an op set may implement beside `TensorOps` — `layerNorm` / `rmsNorm` over the trailing dimensions — which `LayerNormalization` consults for FP32 input before its decomposed chain. `DefaultCpuOpsJvm` (native kernel loaded) and `WasmCpuOps` implement it; recording and differentiating op sets never see it, so recorded graphs and gradients are unchanged.
- **`engine-softmax`, `engine-layer-norm`, `engine-sdpa`** in `jvm-cpu-publish` and `wasm-bench` (`--provider ffm` measures the fused kernels on the JVM, `panama`/`scalar` the common paths); the kernel support matrix's *Kernel packs* table gains rows for the three fused ops.
- **Native library no longer references libmvec**: GCC with `-ffast-math` vectorised the `expf`/`tanhf`/`erf` loops of `f32_ops.c` (and the new softmax) into glibc libmvec calls the shared library is not linked against — the symbol resolves lazily, so the first JVM call into such a kernel terminated the process (exit 127, no crash log). The transcendentals in element loops now go through opaque scalar wrappers in `skainet_simd.h`; `libskainet_kernels.so` has no `_ZGV*` reference left and stays loadable on glibc builds without libmvec.
- **Browser IO parity** (`skainet-io-core`, Kotlin/Wasm): `JsBlobRandomAccessSource` addresses a `Blob` with `Long` positions (a shard over 2 GB opens and reads), moves bytes into Kotlin in 4 MB bulk stages through linear memory instead of one interop call per byte, and serves blocking reads beyond the preloaded window from the Blob itself inside a Web Worker through `FileReaderSync` (`supportsSyncReads`, `openSync`, `hasFileReaderSync()`); on the main thread such a read throws with the explanation instead of blocking. The Kotlin/JS variant gets the same `Long` addressing and a copy-free `ByteArray` view.
- **Sharded SafeTensors without a file system**: `ShardedSafeTensorsParametersLoader(indexJson, shardSource)` and `StreamingShardedSafeTensorsReader.openFromIndexContent` / `openFromParsedIndex` take the index as text and a (suspending) provider that opens each shard by file name — a `Blob` per shard in a browser, `ByteArrayRandomAccessSource` over fetched bytes — with `withPolicy` for the new form. Every shard is now opened exactly once on both forms, and a failed open closes what was already opened.
- **`PlannerProfile.BROWSER`** (and `Budget.RESERVE_BROWSER`, `PlannerProfile.BROWSER_AVAILABLE_BYTES`): the tab profile — 256 MB reserved, dense weights quantized to `Q8_0` at load, KV auto-quantized past 80 %, nothing mapped. `PlannerProfile.forDevice()` returns it on Kotlin/JS and Kotlin/Wasm; `skainet-plan --profile browser`.
- **`MemoryProbe` in a browser**: on Kotlin/Wasm `rssBytes()` is the JavaScript heap in use (Chromium's `performance.memory`), the module's linear memory and the bytes the installed `OffHeapAllocator` holds (`OffHeapAllocator.heldBytes()`, which the SIMD128 sidecar reports as its resident weights and activations), with `linearMemoryBytes()` / `jsHeapUsedBytes()` / `jsHeapLimitBytes()` / `offHeapBytes()` beside it; Kotlin/JS reports the JavaScript heap. Fault counters stay `null`, as before.
- **IO docs**: `how-to/io-readers.adoc` gains the browser section (Blob sources, worker-side loads, sharded checkpoints from Blobs) and a per-target table naming every remaining difference with its reason (no file system, no `mmap`, no Kotlin threads, 2 GB arrays).
- **Convolutions on the wasm tier**: `conv1d` / `conv2d` / `conv3d` on dense FP32 run as im2col + GEMM in the SIMD128 sidecar (`WasmCpuOps`), with stride, padding, dilation and groups (depthwise included), the weight resident after its first call and the output resident — the JVM's im2col + Vector API path had no counterpart in a browser, where a convolution was the common per-element loop. The new shared C kernel `skainet_f32_conv` (`f32_conv.c`, in every native build) gathers the receptive fields patch-major, threaded over patches through the row pool, and multiplies them against the weight rows with the existing `skainet_fp32_matmul_wt` SIMD128 / NEON dot kernel. `engine-conv2d` joins `jvm-cpu-publish` and `wasm-bench`; the kernel support matrix's *Kernel packs* table gains the row.
- **`skainet-data-source` on Kotlin/JS and Kotlin/Wasm** (was JVM-only): `WebDataSourceResolver` resolves HTTP(S) and Hugging Face URIs over the browser's `fetch` (`KtorRemoteDataSourceFetcher` on the Ktor JS engine, the same name and contract as the JVM's CIO fetcher) with the common cache policies, checksum verification and token handling; remote artifacts are cached in memory for the life of the resolver (`InMemoryDataSourceArtifactStore`, new in common code, also the store for tests), a `file:` URI resolves to bytes the page registered under that path (a file picker, a drop) and fails otherwise, and the token comes from the request or the resolver — a tab has no file system and no environment. `Sha256DataSourceChecksum` is a SHA-256 in common Kotlin, byte-identical to `MessageDigest` (tested), for targets without a synchronous platform digest.
- **`wasm-bench` runs the `engine-*` scenarios** of the JVM publish harness (`engine-fp32-gemm`, `engine-kernel-matmul`, `engine-bf16-matmul`, `engine-q8-matmul`, `engine-q4-gemm`, `engine-ternary-f32-gemv`, `engine-elementwise-add`, `engine-reductions-sum/mean`) with identical shapes and metrics on every tier it measures, so the JVM and wasm numbers sit in one table.

### Changed

- **Ternary FP32 GEMV on the shared row pool** (#1359): the `BITNET_B1_58` projection drove the vendored kernel's own create-and-join threads on every call (about 210 per BitNet 2B4T decode step); the adapter now slices the rows over `skainet_run_rows`, the vendored file stays byte-identical, results are bit-identical. BitNet 2B4T decode on four Cortex-A78C cores: 1.90 → 2.26 tok/s.
- **Elementwise Vector API paths are intrinsified** (#1360): the shared `binaryFloat` / `unaryFloat` helpers are `inline` (one monomorphic loop per op instead of a megamorphic lambda) and the species is a static final; the Vector API's Java fallback, 61 % of all allocation in the decode profile, is gone from the allocation sites. `relu` on 1 × 2560: 31 KB → 10.5 KB per call. Output unchanged.
- **`split` on dense FP32** (#1361) copies contiguous runs instead of building every element through `get(*indices)` (two `IntArray` copies and a boxed value each); `RoPE.applyRoPESplitHalfFull` no longer shows in the decode allocation profile.
- **`MmapFloatTensorData.copyToFloatArray()`** (#1362) is one bulk `FloatBuffer` read instead of a per-element walk; the mapped RMS-norm gains that `eagerFusedRmsNorm` copies every forward cost about 10 GB per 45 s of decode before.
- 35 stale `@InProgress("cpu", …)` markers on implemented `DefaultCpuOps` methods and the placeholder `@InProgress("Metal", …)` in `VoidTensorOps` are removed (#1370).
- Internal: the classification helpers of `Accuracy` (argmax, shape validation, target dispatch, sample traversal) live in `ClassificationSupport`, shared by the upcoming precision, recall and F1 metrics (#1429, #1222).
- Toolchain: Kotlin 2.4.21, kotest 6.2.6, Gradle 9.8.1.

## [0.61.0] - 2026-10-16

Headline: **the browser lane (SKEEP-007): packed SIMD128 kernels, quantize-at-load, and no more
reference-kernel fallbacks on wasm.** Every SKaiNET browser build used to run scalar Kotlin on one
thread and sent canonical GGUF weights to the per-element decoding reference kernel. This release
reorders the packed-weight paths so the scalar packed kernels serve every target (Tier 0), ships the
engine's own C kernels as a SIMD128 sidecar for wasmJs with pthreads on cross-origin-isolated pages
(Tier 1, `skainet-backend-wasm-simd`), and teaches the SafeTensors and GGUF loaders to quantize dense
weights at load (Tier 2), so Hugging Face checkpoints can be served packed on every target. Measured
on Node: Laya's Q8_0 matmuls move from 0.72 GFLOPS to 27 GFLOPS with four threads, one 22-layer
decision from about 29 s to about 1.2 s.

Version note: the SKEEP-006 compatibility aliases scheduled for removal in 0.61 are removed (see
*Removed*). SKaiNET-transformers follows with the Laya consumer of quantize-at-load and the browser
pack.

### Removed

- **The SKEEP-006 compatibility surface**, an error since 0.60 as scheduled: the `sk.ainet.io.tokenizer.*` aliases (`Tokenizer`, `QwenByteLevelBpeTokenizer`, `SentencePieceTokenizer`, `SpecialTokenSplitter`, `TekkenTokenizer`, `ByteToUnicode`), `sk.ainet.io.model.ModelFormat`, `sk.ainet.io.weights.NameMap` / `RoleTableNameMap` / `TransformerNameMaps`, and in `skainet-io-gguf` the `sk.ainet.io.gguf.registry` package (`ModelArchitecture.fromGguf`, `ModelLoaderRegistry`, `ModelLoaderDescriptor`, `LlamaLoaderDescriptor`, `Gemma3nLoaderDescriptor`). The homes are `sk.ainet.frontend.text`, `sk.ainet.frontend.tokenizer` and `sk.ainet.model`; `TokenizerFactory` and `UnsupportedTokenizerException` stay in `sk.ainet.io.tokenizer` for Java callers, and `sk.ainet.io.weights.asWeightNameResolver` stays.

### Added

- **SKEEP-007 "The browser lane"** (`docs/modules/skeep/pages/007-browser-lane.adoc`): the design record for making inference in a browser usable and quick — common-code fixes now, a SIMD128 sidecar kernel pack with pthreads and quantize-at-load for SafeTensors as the next pull requests, WebGPU as a later proposal.
- **`ByteArrayRandomAccessSource`** (`skainet-io-core`, `sk.ainet.io`): the engine's in-memory `RandomAccessSource`, single array or equal-sized chunks for files above the 2 GB array limit. Every web sample had written its own.
- **`NarrowFloatDenseTensorData` is a `RowDequantSource`**: FP16 and BF16 tables serve rows on demand, so a 16-bit token-embedding table loaded `KEEP_NATIVE` is read row by row by `ops.gather` instead of being widened to FP32 at load.
- **`skainet-backend-wasm-simd` (SKEEP-007 Tier 1): the browser kernel pack.** The engine's own C kernels (`skainet-backend-native-cpu/native/src`) compiled by Emscripten into a SIMD128 sidecar module — single-threaded (`skainet_kernels_st`) and pthreads (`skainet_kernels_mt`, for cross-origin-isolated pages and Node). `WasmSimd.install()` loads it, registers `WasmKernelProvider` (dense FP32 GEMM and the feed-order packed kernels, priority 50) and `WasmSimdKernelPack` (row-major Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1 kernels keyed like the JVM FFM pack), and makes every `DirectCpuExecutionContext` built afterwards use `WasmCpuOps`, which routes dense `x · Wᵀ` through the new `skainet_fp32_matmul_wt` kernel. Weights are uploaded into the sidecar once per weight and stay resident; activations cross per call through Kotlin's linear memory, no interop call per element. Without `install()` the engine runs the scalar lane as before. Explicit `__wasm_simd128__` bodies for the Q8_0 and Q4_0 block dot products; `skainet_fp32_matmul_wt` joins the native library for every tier.
- **`WasmCpuOpsOverride`** (`skainet-backend-cpu`, wasmJs): the one hook a kernel pack has into context construction on a target without `ServiceLoader`.
- **Quantize-at-load (SKEEP-007 Tier 2).** `Q8_0Quantizer` (`skainet-lang-core`, ggml-faithful, beside the existing `Q4_0Quantizer`) and the `Requantizers` registry (Q8_0, Q4_0, BITNET_PLANES). `SafeTensorsParametersLoader` and `ShardedSafeTensorsParametersLoader` take `weightForm` / `weightFormFor`: `EncodingRequest.RequantizeTo(Q8_0)` turns every rank-2 float matrix whose rows block into packed Q8_0 at load (vectors, norms and non-blocking rows stay dense), with `KERNEL_FEED` honoured; a request no quantizer can serve is refused at construction. `PlannerProfile.quantizeDenseTo` lets a profile ask `WeightFormResolver` for it on dense sources when a kernel can feed the encoding. Every Hugging Face checkpoint can now be served packed on every target; before, only GGUF files could.
- **`skainet-quantize`** (`skainet-apps/skainet-tensor-tools`, `./gradlew :skainet-apps:skainet-tensor-tools:quantize --args=...`): SafeTensors → GGUF with the weight matrices quantized offline (Q8_0 or Q4_0), tensor names kept, `--keep` prefixes written dense as F16 — for downloads that should not carry F16 weights.
- **`skainet-backends/benchmarks/wasm-bench`**: a Kotlin/Wasm executable that times the matmul shapes of the shipped models and prints `[SKAINET_PERF_WASM]` lines — the baseline for the following tiers.

### Changed

- **`matmulWeightTransposed` on a canonical packed weight** (every GGUF weight) now prefers, in order: an exact kernel for the row-major view, the one-time cached relayout into kernel feed order that the scalar packed kernels on every target read, and only then the decoding reference kernel. On JS, wasm and Kotlin/Native without the cinterop pack this replaces a ~1000× slower per-element decode on every call; the JVM overrides the path and is unaffected.
- **`matmulWeightTransposed` on a dense heap FP32 `[out, in]` weight** computes the product straight from the weight's rows (4 × 4 tiles, one sequential accumulator per output, bit-identical to the transpose-then-`matmul` result) on tiers without a vectorised `[k, n]` kernel, instead of making and caching a transposed copy of every weight. `DefaultCpuOpsBase.preferDirectWeightTransposed()` is the hook; the JVM and Apple ops keep their cached transpose.
- **GGUF `RequantizeTo`** accepts every encoding in `Requantizers` (was `BITNET_PLANES` only, #1150); freshly quantized Q8_0/Q4_0 honour `KERNEL_FEED`.
- **`JsBlobRandomAccessSource`** no longer logs every read to the console. (The byte-by-byte `ArrayBuffer` conversion stays: Kotlin/Wasm 2.4 has no typed-array adapter; SKEEP-007 Tier 1 replaces it with the sidecar's linear-memory bridge.)

## [0.60.0] - 2026-10-15

Headline: **key-padding lengths and window metadata for attention (#1343).**
`scaledDotProductAttention` takes `keyLengths`, `window` and `rightContext`; padding, the
sliding-window band and `causal` are rules over positions defined once in `AttentionMask` and
shared by the CPU kernel, the recorded graph and the StableHLO export. The recorded node carries
the rules as metadata (`maskKind`, `window`, `rightContext`, the lengths as an operand), the
export lowers them to one `iota`/`compare`/`select` keep mask, and the composite seam of 0.59 is
n-ary so a target that keeps attention fused receives `stablehlo.composite "skainet.sdpa"` with
the rules as attributes.

Version note: SKaiNET-transformers follows on this release with padded batches for the BERT and
Laya encoders. The SKEEP-006 compatibility aliases move to `DeprecationLevel.ERROR` as scheduled
in 0.59 (see *Deprecated*) and are removed in 0.61.

### Added

- **Key-padding lengths and window metadata for `scaledDotProductAttention`** (#1343, part 1): `scaledDotProductAttention(query, key, value, mask, scale, causal, keyLengths: Tensor<DType, *>? = null, window: Int = 0, rightContext: Int = 0)`. Padding (`keyLengths`, a `[batch]` integer tensor), the sliding-window band (`window`/`rightContext`, the `MultiHeadAttention` formula) and `causal` are *rules over positions* defined once in `AttentionMask` (`keyRange`, `attends`, `additive`, `MASKED = -1e30`), shared by the CPU kernel, the recorded graph and the StableHLO lowering. The CPU kernel computes scores only inside each row's attended key range — bit-identical to the dense `-1e30` mask on the attended keys, finite on a fully padded row — and a padded batch equals the unpadded single passes. The dense additive `mask` stays the generic fallback and is added on top of the rules.
- **Mask rules as op metadata**: `RecordingExecution` and the KSP tracer record `parameters["maskKind" | "window" | "rightContext"]` (`maskKind` = `none | causal | slidingWindow | keyPadding | combined`, `AttentionMask.kindOf`) with `keyLengths` as the last operand after the optional dense mask; `ScaledDotProductAttentionOperation.operandLayout` resolves the layout for `ComputeGraphExecutor` and the converter. DIRECT vs OPTIMIZED parity on a padded batch within 1e-6.
- **StableHLO lowering of the rules** (`SdpaLowering`, the single emitter-based builder behind `AttentionOperationsConverter`): `causal`, the window band and `keyLengths` become one `i1` keep mask from `stablehlo.iota`/`compare`/`and` and a `select 0 / -1e30` added to the scores, so no `[batch, 1, Sq, Sk]` constant or graph input enters the module; `keyLengths` is a plain `[batch] i32` input. The builder reads every shape from the operand MLIR types, which is what the `skainet.sdpa` composite decomposition function (part 2) needs. `TensorOps.scaledDotProductAttention` carries `@Lowering(composite = "skainet.sdpa")`.

- **`skainet.sdpa` composite** (#1343, part 2): the composite seam of 0.59 is n-ary — `HloDecomposition.emit(e, operands, operandTypes, resultType, params)`, `LoweringSpec.lower(context, emitter, operands, operandTypes, resultType, params)`, `ConversionContext.emitComposite` with one `%argN` per operand — and `SdpaLowering.spec` emits `stablehlo.composite "skainet.sdpa" %q, %k, %v[, %mask][, %keyLengths] {composite_attributes = {scale, causal, window, rightContext, maskKind}, decomposition = @…, version = 1 : i32}` when a target's `OpGranularityPolicy` keeps `scaleddotproductattention` fused. The private decomposition function is built by the same `SdpaLowering.emit` as the inline form (tested equal modulo SSA names).

### Changed

- `HloDecomposition` is n-ary: implementations written against the unary 0.59 signature move to `HloDecomposition.unary { e, x, type, params -> … }`; `LoweringSpec.lower` keeps a unary overload.
- `TensorOps.scaledDotProductAttention` gained `keyLengths`, `window` and `rightContext`: implementors of the interface must update the override (callers are source-compatible through the defaults). The generated `GraphDsl` (`skainet-lang-dag`) now types optional tensor operands (`mask`, `bias`, `keyLengths`) as `GraphValue<*>? = null` instead of mandatory positionals.
- StableHLO SDPA export: the causal diagonal now carries the `Sk − Sq` offset the CPU kernel uses (a KV-cache decode step attends to its whole cache; `Sq == Sk` emission is unchanged); a dense mask and `causal = true` now apply together, as on the CPU, instead of the mask silently replacing the rule; positional/padding rules on a dynamic key length return a conversion failure instead of invalid `iota` IR (a dense mask still exports on the dynamic path).

### Deprecated

- **The SKEEP-006 compatibility surface moves to `DeprecationLevel.ERROR`** (scheduled in 0.59: ERROR in 0.60, removed in 0.61): the `sk.ainet.io.tokenizer.*` aliases (`Tokenizer`, `QwenByteLevelBpeTokenizer`, `SentencePieceTokenizer`, `SpecialTokenSplitter`, `TekkenTokenizer`, `ByteToUnicode`), `sk.ainet.io.model.ModelFormat`, `sk.ainet.io.weights.NameMap` / `RoleTableNameMap` / `TransformerNameMaps`, and in `skainet-io-gguf` `ModelArchitecture.fromGguf`, `ModelLoaderRegistry`, `LlamaLoaderDescriptor` and `Gemma3nLoaderDescriptor`. Sources that still name them stop compiling; every `@Deprecated` carries its `ReplaceWith` to the new home (`sk.ainet.frontend.text`, `sk.ainet.frontend.tokenizer`, `sk.ainet.model`). `TokenizerFactory` and `UnsupportedTokenizerException` stay real classes in `sk.ainet.io.tokenizer` for Java callers; `TransformerNameMaps.Gguf.forArchitecture` stays at WARNING.

### Fixed

- `DefaultCpuOps.scaledDotProductAttention` indexed a dense mask with `i % size`, which read batch row 0 for every batch: a `[batch, 1, Sq, Sk]` mask with `batch > 1` was silently wrong. The mask is now broadcast trailing-aligned (`[b | 1, H | nKV | 1, Sq | 1, Sk | 1]`, the StableHLO rule); the shapes that worked before index identically.

## [0.59.0] - 2026-10-14

Headline: **exact GELU and lowering metadata (#1342).** `erf` becomes a first-class op and `gelu`
carries its form (`approximate: Boolean = true`) as op metadata, so DIRECT execution, the compiled
graph and the StableHLO export make the same numeric choice. On the export side a `LoweringSpec` per
fused-able op emits a `stablehlo.composite` when a target keeps the op fused and the inline
decomposition otherwise, an explicit legalization pass replaces the silent exact→tanh substitution,
and `@Lowering` records each op's lowering in the operator matrix.

Version note: SKaiNET-transformers follows on this release; its Laya adapter replaces the host-side
exact GELU with `gelu(approximate = false)`. The io-core deprecation aliases introduced in 0.58 stay
at WARNING in this release; their schedule moves by one minor (ERROR in 0.60, removed in 0.61) to
match the SKaiNET-transformers schedule.

### Added

- **`TensorOps.erf` and exact GELU** (#1342): `gelu(tensor, approximate: Boolean = true)` keeps the tanh form as the default and selects the exact `0.5·x·(1 + erf(x/√2))` with `approximate = false`, the form BERT-class encoders and the Laya decision models were trained with (the two differ by up to 4.7e-4 near |x| ≈ 2.7). CPU: Abramowitz–Stegun 7.1.26 erf evaluated in double (|err| < 1.5e-7) with a JVM Vector API lane kernel; `GELU(approximate)` module, `network {}` `gelu(approximate)`, Java `TensorJavaOps.gelu(a, approximate)` / `erf(a)` and `SequentialModelBuilder.gelu(approximate)`; exact backward rule and `erfBackward`.
- **GELU carries its form as op metadata**: the flag is recorded as `parameters["approximate"]` on the graph node (`GeluOperation`, `ErfOperation`), read by `ComputeGraphExecutor`, the backward rule and the StableHLO converter, so the compiled path cannot silently diverge from eager execution. StableHLO lowers `erf` to `chlo.erf` and exact GELU to `0.5·x·(1 + chlo.erf(x·√½))`; one `GeluLowering` builder emits both forms.
- **Composite emission behind `OpGranularityPolicy`** (#1342 part 2): a `LoweringSpec` per fused-able op (`skainet.gelu`, `skainet.erf`) and `ConversionContext.emitComposite` emit `stablehlo.composite "<name>" {composite_attributes, decomposition = @fn, version}` plus one private decomposition function per (op, attributes, type) when a target's policy keeps the op fused; otherwise the same builder emits the decomposition inline. Helper functions go to a module trailer after the entry function so existing text tooling keeps finding `@main` first. First consumer of `OpGranularityPolicy.keepFused`.
- **`GeluApproximationLegalizationPass`** (`skainet-compile-opt`): targets without any erf lowering rewrite `gelu(approximate = false)` to the tanh form explicitly, recording `legalizedFrom` and `maxAbsError = 4.8e-4` on the node and a `GELU_APPROX_LEGALIZED` diagnostic, instead of a silent default. Registered per target through `TargetOptimizers.registerDagPasses`.
- **`@Lowering` annotation** and a *Lowering* column in the generated operator coverage matrix (`composite · decompose · native`); `operators.json` carries the field.

### Changed

- `TensorOps.gelu` gained the `approximate` parameter: implementors of the interface must update the override (callers are source-compatible through the default). The legacy recording decorator now records `gelu`/`erf` as graph operations instead of delegating them unrecorded.

### Fixed

- `DefaultCpuOps.gelu` printed a literal `${tensor.dtype}` in its unsupported-dtype message.

## [0.58.0] - 2026-10-12

Headline: **input front ends and model identity (SKEEP-006).** Tokenizers leave `skainet-io-core`
for three new modules with one front-end contract across modalities, families become string
identities with descriptors in an immutable registry, and `tokenizer.json` support grows to
Metaspace BPE, Unigram and WordPiece with a golden corpus recorded against the Hugging Face
`tokenizers` library. Every 0.57 call site keeps compiling through deprecated aliases.

Version note: SKaiNET-transformers 0.58.0 follows on this engine release and resolves every
tokenizer through the engine; the two stay on one version line.

### Added

- **Input front ends and model identity (SKEEP-006, draft).** Three new modules:
  `skainet-model-identity` (`ModelIdentity`, `CheckpointView`, `ModelFamilyDescriptor`, the
  immutable `ModelFamilyRegistry`; `ModelFormat`, `NameMap`, `RoleTableNameMap` and
  `TransformerNameMaps` moved here), `skainet-frontend-core` (`FrontEnd<I, O>`, `FrontEndSpec`,
  the text contract `Tokenizer` / `Vocabulary` / `SpecialTokens` / `Encoding` / `BatchTokenizer` /
  `TextFrontEnd`, the audio and image contracts, multimodal composition, `FrontEndProvider`,
  `FrontEndResolver`) and `skainet-frontend-text` (every tokenizer algorithm plus the
  `TextFrontEnds` provider and static entry points). All three carry binary-compatibility dumps
  from the start; `skainet-io-core` gains its first dump.
- **Tokenizer coverage.** `tokenizer.json` files with `model.type: BPE` and a Metaspace
  pre-tokenizer or byte fallback (Llama 2, TinyLlama, mmBERT) encode and decode through the new
  `MetaspaceBpeTokenizer` (#912 decode, #1326 encode); `Unigram` files use the Viterbi lattice
  (`UnigramTokenizer`, T5 / ALBERT / Gemma exports); `WordPiece` files and `vocab.txt` are
  supported (`WordPieceTokenizer`, with `encodeWithMetadata` for BERT-class encoders); Tekken is
  reachable from the resolver; `tokenizer_config.json` is read for bos/eos/pad/unk names, the
  add-bos/add-eos flags and the chat template. A golden corpus recorded with the Hugging Face
  `tokenizers` library (0.23.3) over GPT-2, Qwen2.5, TinyLlama, T5, BERT and the two public Laya
  tokenizers guards exact id parity, including special tokens, emoji, CJK, decomposed characters
  and leading/trailing whitespace.
- `GgufCheckpointView` (`skainet-io-gguf`) and `HfDirectoryCheckpointView` (`skainet-io-safetensors`):
  the per-format `CheckpointView` implementations the resolver consumes.

### Fixed

- `tokenizer.json` added tokens keep their `lstrip` / `rstrip` / `single_word` flags through `SpecialTokenSplitter`, so the whitespace before an `lstrip` token such as the ModernBERT / mmBERT `<mask>` belongs to the special token as in the reference library (SKEEP-006, #1324 corpus).
- **`tokenizer.json` parity for byte-level BPE** (#1321): the array form of `model.merges`
  written by every `tokenizers` release since 0.20 loads (#1323); every `added_tokens` entry is
  matched atomically and counted in `vocabSize`, special or not (#1324); the `normalizer` block
  (`NFC`, `Replace`, `Prepend`, `Sequence`, `Lowercase`, `BertNormalizer`, …) is applied and
  unknown normalizer types fail loudly instead of being skipped (#1325); `Split` regex
  pre-tokenizers (Qwen) are honoured.

### Changed

- **`sk.ainet.io.tokenizer.*`, `sk.ainet.io.model.ModelFormat`, `sk.ainet.io.weights.NameMap` /
  `RoleTableNameMap` / `TransformerNameMaps` are deprecated aliases** (WARNING; ERROR in 0.59,
  removed in 0.60) of their new homes. `TokenizerFactory` stays a real object forwarding to the
  resolver — its `@JvmStatic fromGguf` / `fromTokenizerJson` keep their signatures and
  `UnsupportedTokenizerException` now extends `UnsupportedFrontEndException`. `WordPiece` and
  `Unigram` sources that threw `UnsupportedTokenizerException` at 0.57 now load.
- `Tokenizer.encode(text)` and `decode(ids)` keep their 0.57 meaning (no bos/eos added, specials
  rendered); the new `encode(text, addSpecialTokens)` and `decode(ids, skipSpecialTokens)`
  overloads apply the checkpoint's policy. `vocabSize` counts added tokens above `model.vocab`
  (ModernBERT: 50368, not 50280). `TekkenTokenizer.vocabSize` is the total id space (specials
  included); the vocab-only count is `vocabTokenCount`. `SentencePieceTokenizer.decode(ids,
  stripLeadingSpace)` is renamed `decodeRaw(ids, stripLeadingSpace)` because the contract's
  `decode(ids, skipSpecialTokens)` has the same JVM signature.
- `ModelArchitecture.fromGguf`, `TransformerNameMaps.Gguf.forArchitecture` and
  `ModelLoaderRegistry` (plus its two descriptors) are deprecated in favour of
  `ModelFamilyRegistry`; `StreamingGGUFReader.nameMap()` resolves through the registry.

## [0.57.0] - 2026-09-24

Headline: **grouped-query KV-cache graphs export with an attention mask, and the toolchain moves to
Kotlin 2.4.20.** The StableHLO attention converter now emits valid IR for an explicit mask under
grouped-query attention and onto a dynamic key length, the shape of a chunked-prefill graph over a
KV cache. Static graphs emit exactly what they did in 0.56.0.

Version note: SKaiNET-transformers 0.57.0 follows on this engine release, keeping the two on one
version line.

### Fixed

- **SDPA StableHLO export: explicit masks under grouped-query attention and onto a dynamic key
  length** (#1302). A per-head mask `[b, H, Sq, Sk]` under GQA was broadcast onto the grouped
  scores `[b, nKV, nRep, Sq, Sk]`, mapping `H` onto `nKV` (invalid IR even when static); it is now
  reshaped into `[nKV, nRep]` in Q's own head order (`dynamic_reshape` when a dim is dynamic). A
  mask that differs from a dynamic scores shape (the `?` key length of KV-cache chunk graphs) got a
  static `broadcast_in_dim` to a dynamic type, which every backend rejects, with or without GQA; it
  now uses `dynamic_broadcast_in_dim` with `known_expanding_dimensions` /
  `known_nonexpanding_dimensions`, the form IREE 3.11 lowers. Static graphs are unchanged. Note:
  IREE 3.11 does not lower `dynamic_reshape`, so for IREE prefer a head-shared `[b, 1, Sq, ?]` mask
  when the key length is dynamic.
- **`skainet-data-source` exports kotlinx-io as `api`** (#1295). `DataSourceArtifact.openSource()` /
  `copyTo()`, `DataSourceRemoteContent` and `DataSourceArtifactStore` expose `kotlinx.io.Source` and
  `Sink`, but kotlinx-io was an implementation dependency (runtime scope in the published POM), so
  consumers failed with "Cannot access class kotlinx.io.Source" unless they declared it themselves.

### Changed

- **Kotlin 2.4.20** (#1304; supersedes #1271, #1272, #1273), with the Kotlin/JS `yarn.lock`
  regenerated for the newer JS toolchain.
- **Security pins**: the `webpack` pin is dropped. Kotlin 2.4.20's Gradle plugin requests webpack
  5.108.1, already past 5.104.1, the first release clearing GHSA-8fgc-7cc6-rx7x and
  GHSA-38r7-794h-5758, so the pin only held the bundler behind the version the plugin is tested
  with. All other npm pins are unchanged.
- **Dependencies**: AGP 9.4.1 (#1299), Ktor client 3.6.0 (#1296), kctfork 0.14.0 (#1300).
- **CI**: the publish workflow gains a manual dry run (`workflow_dispatch`): the full release
  pipeline into Maven Local, never given the Maven Central credentials (#1294). `GITFLOW.adoc`
  documents the dry-run and green-before-tag gates. Action bumps: `actions/deploy-pages` 5.0.1
  (#1263), `android-actions/setup-android` 4.0.4 (#1298), `github/codeql-action/upload-sarif`
  4.38.1 (#1297).

## [0.56.0] - 2026-09-20

Headline: **grouped-query attention is native to the engine, and the compiled leg of SKEEP-005 lands —
structure at compile time, cores at run time.** `scaledDotProductAttention` takes K/V with their own head
count, so model code no longer tiles K/V up to the query heads before attention — not eagerly, not on
the tape, and not in the exported StableHLO. Graph execution contexts now run under the schedule of the
ops they wrap.

Version note: 0.55.0 is skipped so the engine and SKaiNET-transformers share a version line again
(transformers 0.55.0 was a transformers-only release against engine 0.54.0).

### Added

- **SKEEP-005 phase 2 — the compiled leg: structure at compile time, cores at run time.**
  Grouped-query attention is native to `scaledDotProductAttention` (K/V `[b, nKV, Sk, hd]`, query
  head `h` reads K/V head `h / (H / nKV)`; bit-identical when `nKV == H`, and to the old tiled
  form otherwise) and lowers to StableHLO with the head groups as a batching dimension — no
  broadcast or concatenate of K/V. `ScheduleAnnotationPass` stamps structural defaults
  (`parallel_dims = [batch, heads]` on every attention) and flags an explicit `parallelism` as
  advisory; defaults can never carry a core count; `HloGenerator.corePasses(target)` exposes the
  core passes. New `ScheduledOps` seam: `DefaultCpuOps*` report and rebuild their schedule, and
  `DefaultGraphExecutionContext` answers `schedule`/`withSchedule` from the ops it wraps, so the
  JVM `ComputeGraphExecutor` runs under the caller's schedule. Key decision and diagram in SKEEP-005.

### Changed

- **SDPA shape validation follows the grouped-query contract**: Q heads must be a positive multiple of
  the K/V head count (K and V must still agree). Callers that tiled K/V upstream keep working unchanged.
- **Security pins**: `fast-uri` 3.1.6, `qs` 6.16.0 and `js-yaml` 4.3.2 (GHSA-2883-xcg3-v3hh) in the
  JS/Wasm build-tooling graph.
- **Docs toolchain installed with `npm ci`**: the docs image declares its Antora inputs in
  `docs/.docker/package.json` with a committed `package-lock.json` (every transitive package pinned by
  integrity hash, `js-yaml` overridden to 4.3.2); the docs preview job no longer downloads an unpinned
  npm package.
- Dependency bumps: kotest 6.2.5, kotlinx-benchmark 0.5.0, binary-compatibility-validator.

## [0.54.0] - 2026-09-06

Headline: **every `ExecutionContext` gets a `Schedule` — and the CI run that exercised it found a
real deadlock.** `sk.ainet.context.schedule.Schedule` splits *what* an op computes from *how its
independent chunks spread across cores*: `scaledDotProductAttention` is the first scheduled op,
`parallelChunks` no longer hides a `runBlocking(Dispatchers.Default)` island, and a JVM
`CoroutineSchedule` spreads chunks across a shared pool. Turning it on deadlocked
`skainet-backend-cpu:jvmTest` on CI's 4-vCPU runner for three of the last four `test (jvm)` runs —
not the OOM a first pass assumed, but a `coroutineScope` waiting on children the pool had no thread
left to run. A region is now a shared chunk queue instead: whatever the pool is doing, the caller
can always finish its own region alone. Also in this release: `SafeTensorsParametersLoader`'s
`tensorFilter` reaches parity with the sharded loader, and the `sk.ainet.lang.memory` API drops its
`ExperimentalMemoryApi` opt-in gate now that SKEEP-003's M0–M2 have shipped.

### Added

- **Schedules — the compute-level algorithm/schedule split (SKEEP-005)**
  ([#1259](https://github.com/SKaiNET-developers/SKaiNET/issues/1259) registries not safe for concurrent reads,
  [#1260](https://github.com/SKaiNET-developers/SKaiNET/issues/1260) `parallelChunks` `runBlocking` island): a dependency-free
  `sk.ainet.context.schedule.Schedule` on every `ExecutionContext` (`ctx.schedule`,
  `ctx.withSchedule(s) { … }`, `ScheduledExecutionContext`), a JVM `CoroutineSchedule` built on
  structured concurrency (caller runs the first chunk, nested regions inline, `dedicated()` pool),
  and the first scheduled op — `scaledDotProductAttention` runs its `(batch, head)` units on the
  context's schedule, bit-identical to the sequential loop. `parallelChunks` no longer hides a
  `runBlocking(Dispatchers.Default)` island: it delegates to the ops' schedule, so
  `DirectCpuExecutionContext(schedule = Schedule.Sequential)` makes every kernel single-threaded
  and the JVM default (`CoroutineSchedule.hardware()`) spreads them across cores. Unhonoured
  requests are visible as `TraceEvent.ScheduleDowngraded`; regions as `TraceEvent.ScheduleRegion`.
  Compile lane: `dag { schedule(parallel("heads")) { … } }` stamps a `ScheduleHint` that
  `ScheduleAnnotationPass` validates per op and `StableHloConverter` emits as the
  `skainet.schedule` module attribute beside `skainet.tensor_layouts`. Registries
  (`KernelDispatch`, `KernelRegistry`) are now safe for concurrent reads. Found on the way and
  reported, not fixed here: [#1261](https://github.com/SKaiNET-developers/SKaiNET/issues/1261)
  (Panama matmul's first call differs by an ULP until the JIT intrinsifies `reduceLanes`). Docs: SKEEP-005,
  "Algorithm and schedule", "Schedule getting started" (executable sample).
- **`tensorFilter` on the single-file `SafeTensorsParametersLoader`**
  ([#1256](https://github.com/SKaiNET-developers/SKaiNET/issues/1256)): parity with the sharded
  loader — an optional predicate over the tensor headers; filtered-out tensors are neither read
  nor delivered and do not count toward progress. Lets a family load selectively from a
  checkpoint that also carries tensors the requested dtype cannot accept (int64 index tables,
  custom quantized payloads) instead of failing on the first unmapped one. Threaded through
  `withPolicy`.

### Changed

- **`ExperimentalMemoryApi` opt-in gate removed** (SKEEP-003): the `sk.ainet.lang.memory` API
  (`Storage`, `Scope`, `Format`, `Layout`, `TensorView`, `WeightForm`, `WeightByteOrder`, …) no
  longer requires `@OptIn(ExperimentalMemoryApi::class)` to use. The annotation's own message —
  "usable, but may change until milestone M1 is complete" — was stale: M0/M1/M2 all shipped
  complete in 0.49.0. `ExperimentalMemoryApi` is deleted along with every `@OptIn`/
  `@ExperimentalMemoryApi` annotation referencing it.

### Fixed

- **`CoroutineSchedule` deadlock when a region is entered from its own pool**
  ([#1262](https://github.com/SKaiNET-developers/SKaiNET/issues/1262),
  [#1264](https://github.com/SKaiNET-developers/SKaiNET/issues/1264),
  [#1266](https://github.com/SKaiNET-developers/SKaiNET/pull/1266)): `CoroutineSchedule.forRange`
  ran a region as `runBlocking { coroutineScope { launch(Dispatchers.Default) … } }`, and a
  `coroutineScope` waits for every child — including ones the pool never got a thread for. Once
  every `Dispatchers.Default` worker was itself inside a region (routine on a 4-vCPU CI runner;
  never reproduced on a many-core laptop), nobody was left to run the children and the JVM parked
  forever — the intermittent `test (jvm)` timeout that #1264's "force fully serial" fix mistook for
  an OOM hang. A region is now a shared chunk queue: `tasks - 1` helpers dispatch to the pool, the
  caller runs chunk 0 and then drains the queue itself, and waits only for chunks a thread has
  already claimed — a caller can always finish its own region alone, whatever the pool is doing.
  Contract unchanged (first failure wins, nested regions run inline, writes happen-before return);
  public API unchanged.

## [0.53.0] - 2026-09-02

Headline: **the export pipeline emits billion-parameter models.** Tracing a 4.5B-parameter
Gemma 3n E2B through the DSL → tape → StableHLO path could not finish on a 48 GB host
([#1247](https://github.com/SKaiNET-developers/SKaiNET/issues/1247)): shape-only tracing
materialized real zero buffers, constant extraction copied every weight while the originals
stayed live, and when the converter did fail it said so in MLIR comments and exited 0 — so the
first broken node cascaded through a thousand more and still produced a "module". Each of those
is closed, and the last one turned out to hide a fourth: the tied embedding is exactly one byte
larger than a JVM array can hold, which no amount of widening could fix — external constants now
travel as the aliased float array they already are. The same repro that OOMed a 46 GB heap now
exports the full model in under a minute with zero failure comments, and the sharded SafeTensors
loader the transformers families kept re-implementing lives in the engine.

### Added

- **`ShardedSafeTensorsParametersLoader` — the sharded-index SafeTensors loader**
  ([#1246](https://github.com/SKaiNET-developers/SKaiNET/issues/1246),
  [#1252](https://github.com/SKaiNET-developers/SKaiNET/pull/1252)): a `ParametersLoader` over
  `model.safetensors.index.json`, riding `StreamingShardedSafeTensorsReader.openFromIndex` with the
  single-file loader's BF16/FP16 policies (`withPolicy` parity), a fail-fast dtype pre-scan before
  any tensor is delivered, and a `tensorFilter` hook so size guards and name allowlists stay
  family-side while every dtype decision stays in the engine. The dtype dispatch and dequant
  helpers moved into a shared internal `SafeTensorsMaterializer`, so both loaders materialize
  identically (parity-tested). Downstream: SKaiNET-transformers' hand-rolled per-family SafeTensors
  loaders can collapse onto it.
- **`BufferHandle.Floats` — array-free path for ≥2 GiB constants**
  ([#1247](https://github.com/SKaiNET-developers/SKaiNET/issues/1247)): external FP32 constants
  now ride the aliased `FloatArray` end-to-end (graph → `ExternalParameterRef` → `.irpa`), never
  serializing to a single `ByteArray` — the gemma3n tied embedding (262144x2048 FP32 =
  `Int.MAX_VALUE` + 1 bytes) structurally cannot exist as one byte buffer. `IrpaWriter` streams
  the values little-endian in 64 MiB chunks; `DefaultBufferResolver` reads through a chunked byte
  view. Constant element counts fold in `Long`, and an oversized single-buffer serialization now
  throws `ConstantTooLargeException` with the remediation instead of the
  `NegativeArraySizeException` that was previously mistaken for a registry miss.

### Changed

- **Void tracing allocates nothing**
  ([#1247](https://github.com/SKaiNET-developers/SKaiNET/issues/1247),
  [#1249](https://github.com/SKaiNET-developers/SKaiNET/pull/1249)): `VoidTensorOps` recorded every
  shape-propagation op into a real dense zero buffer, allocated twice and retained by the trace —
  ~9 GB of zeros across a 30-layer Gemma 3n E2B trace. Static-shape void results are now lazy
  placeholders (readers still see zeros; unread ops allocate nothing), `ShapeOnlyTensorData` is
  public for consumers that hand-roll shape-only data, and `matmulWeightTransposed` no longer
  constructs the transposed intermediate. A 4096×4096 traced op stack tracks 0 bytes.
- **Graph constants alias live weights; packed params fail loudly**
  ([#1247](https://github.com/SKaiNET-developers/SKaiNET/issues/1247)): `TraceToGraphBuilder` no
  longer copies every frozen float weight into the graph — the constant's `initial_value` aliases
  the live buffer (read-only contract), halving weight residency during export. BF16/FP16 dense
  weights widen to one FP32 copy. A frozen parameter with packed storage (Q4_K, Q8_0, ternary, …)
  now throws `PackedConstantException` instead of silently becoming a function argument and
  producing an unservable module; `PackedConstantHandling.DEQUANTIZE` (threaded through
  `toComputeGraph`) opts into dense FP32 extraction instead.
- **StableHLO conversion fails loudly by default**
  ([#1247](https://github.com/SKaiNET-developers/SKaiNET/issues/1247)): converter failures were
  MLIR comments — a graph whose first node failed to lower could cascade through every downstream
  node and still "succeed" with an empty `return` and exit 0. `StableHloConverter` and every
  `StableHloConverterFactory` entry point now take a `ConversionErrorPolicy` (default `STRICT`):
  an unconvertible node throws `HloConversionException`, and an operand whose producer was never
  converted throws `MissingOperandException` instead of being silently dropped and shifting later
  operands into earlier positions. `ConversionErrorPolicy.LENIENT` restores the historical
  comment-and-continue behavior for callers that inspect partially-converted modules.

### Fixed

- **`clamp` lowers to StableHLO**
  ([#1247](https://github.com/SKaiNET-developers/SKaiNET/issues/1247)): the traced
  `clamp(x, minVal, maxVal)` op had no converter at all — the first gap the strict gemma3n export
  surfaced once failures stopped being comments. Lowers to `stablehlo.clamp` with splat bounds.
- **`indexSelect` is now routable in the StableHLO gather converter**
  ([#1247](https://github.com/SKaiNET-developers/SKaiNET/issues/1247)): the KSP tracing wrapper
  emits `indexSelect`, but the registry only knew `index_select`, so traced index-select nodes
  (e.g. Gemma per-layer embeddings) could not lower. Both spellings route to the gather lowering.
- **`StableHloConverterFactory.createBasic` registers `NeuralNetOperationsConverter`**
  ([#1247](https://github.com/SKaiNET-developers/SKaiNET/issues/1247)): parity with
  `createExtended` — a traced model with conv/pool/norm nodes no longer fails to lower via the
  basic factory, with registration order preserving existing op-name precedence.

## [0.52.0] - 2026-09-01

Headline: **the engine stops silently running on the scalar floor.** A downstream Gemma 4 port
was generating garbage at roughly 0.04 tok/s, and the investigation
([#1220](https://github.com/SKaiNET-developers/SKaiNET/issues/1220)) found the cause split across
both repositories — but the engine's share of it was one theme repeated: a fast path that exists,
is compiled in, and never gets used, with nothing saying so. `KernelDispatch` was never populated
in production at all, so every matmul fell back to the decoding reference kernel; dense FP32
weights in mapped or off-heap storage missed the kernel that serves them and dequantized instead;
and the fallback itself was routed to a no-op trace sink, which is why a ~1000x degradation could
sit in a release undetected. Those are closed, and the dispatcher now installs itself on first use
rather than trusting every entry point to remember — ternary/BitNet packs included,
so the discovery set covers every format the backends ship kernels for. Alongside that, Android's native targets now
run the whole dependency chain, not just its first two modules.

### Added

- **`ViewKernelPack` SPI and self-healing dispatch**
  ([#1220](https://github.com/SKaiNET-developers/SKaiNET/issues/1220),
  [#1221](https://github.com/SKaiNET-developers/SKaiNET/pull/1221)): `KernelDispatch` populates
  itself on first use via `ensureInstalled()`, backed by a new `ViewKernelPack` service interface
  with `installPlatformKernelPacks()` actuals per platform — ServiceLoader-based on JVM and
  Android, explicit on Kotlin/Native, which has no ServiceLoader. Applications no longer have to
  call an install routine at startup and no longer silently lose every kernel when they forget.
  The two backends ship discovery metadata: `FfmRowMajorKernelPackFactory`
  (`skainet-backend-native-cpu`) and `JniMappedKernelPackFactory` (`skainet-backend-jni-cpu`).
- **`androidNativeArm32`/`androidNativeArm64` across the downstream chain**
  ([#1239](https://github.com/SKaiNET-developers/SKaiNET/pull/1239)): `skainet-io-gguf`,
  `skainet-lang-dag`, `skainet-compile-dag`, `skainet-compile-opt`, `skainet-backend-api`,
  `skainet-backend-cpu`, plus `skainet-lang-models` and `skainet-compile-json` to close the target
  set over test compilations. Only `skainet-io-core` and friends had these targets before, so a
  consumer building for an Android device could not resolve the rest of what it needed.
  `skainet-io-core`'s 64-bit split source set has no counterpart here: none of these modules has
  posix-typed code, so arm32's `Int`-width `ssize_t`/`size_t` does not reach them.
- **Mapped-serving encodings derived from kernel registrations**
  ([#1193](https://github.com/SKaiNET-developers/SKaiNET/issues/1193),
  [#1215](https://github.com/SKaiNET-developers/SKaiNET/pull/1215)):
  `KernelDispatch.mappedServableEncodings()` reports which encodings a `MappedCapableKernel`
  actually serves right now, replacing a hand-kept list that could drift from the registry it
  described.
- **`gemma4` in the model registries**
  ([#1221](https://github.com/SKaiNET-developers/SKaiNET/pull/1221)): `TokenizerFactory` accepts
  the architecture and `ModelArchitecture.ggufIdMap` maps `"gemma4"` to `GEMMA`, so a Gemma 4 GGUF
  loads through the engine's own routes instead of throwing.
- **Dense FP32 GEMV path in the Panama kernel**
  ([#1221](https://github.com/SKaiNET-developers/SKaiNET/pull/1221)): `PanamaVectorMatmulKernel`
  gains `gemvRows()` for the m ≤ 8 shapes a decode step actually issues — 16.7x at m=1 over the
  general blocked path, which was written for prefill-sized work.

### Fixed

- **Ternary kernel packs join the self-healing dispatch SPI**
  ([#1240](https://github.com/SKaiNET-developers/SKaiNET/issues/1240),
  [#1241](https://github.com/SKaiNET-developers/SKaiNET/pull/1241)): the `ServiceLoader`
  service files now list `FfmTernaryKernelPackFactory` (JVM jar) and
  `JniTernaryKernelPackFactory` (Android AAR), so `KernelDispatch.ensureInstalled()` wires the
  exact FP32×`BITNET_B1_58` LUT gemv and the fused `BITNET_PLANES` lm_head with no bootstrap
  call — without this, a consumer loading ternary weights silently got the int8-requantize or
  decoding-reference path (~120× slower per the #1141 bench) unless it called
  `NativeTernaryF32GemvKernel.install()` / `NativeTernaryLmheadKernel.install()` explicitly:
  the exact failure mode this release's self-healing dispatch exists to eliminate, closed for
  the ternary formats in the same release. Kotlin/Native still installs explicitly (no
  `ServiceLoader` there); the ternary tutorial's install table says which targets are automatic.

- **Dense FP32 weights in mapped or off-heap storage fell back to dequantization**
  ([#1218](https://github.com/SKaiNET-developers/SKaiNET/pull/1218)): the kernel that serves them
  only recognised `Heap`, so a memory-mapped model — the whole point of mapped staging — took the
  slow path. Now served from any storage kind.
- **The reference-kernel fallback was invisible**
  ([#1221](https://github.com/SKaiNET-developers/SKaiNET/pull/1221)): `DefaultCpuOps` hardcoded
  `NoopTraceSink` at both dispatch sites, so falling back to the decoding reference kernel emitted
  nothing. `KernelDispatch` gains a `defaultSink` and warns once, loudly, the first time it
  happens.
- **`SpecialTokenSplitter` lost word boundaries when decoding token by token**
  ([#1221](https://github.com/SKaiNET-developers/SKaiNET/pull/1221)): it did not override
  `decodeToken`, so streaming consumers of any SentencePiece GGUF with special tokens saw spaces
  disappear from the output. Also fixes `token_type` parsing, which discarded `UInt`-typed GGUF
  metadata and could silently drop a model's special tokens.
- **`ar`/`ranlib` selection for the aarch64 cross build on macOS hosts**
  ([#1209](https://github.com/SKaiNET-developers/SKaiNET/pull/1209)): the build picked the host's
  Mach-O tools for an ELF target, producing archives the linker rejected.

### Performance

- **Small-shape FP32 matmul** ([#1221](https://github.com/SKaiNET-developers/SKaiNET/pull/1221)):
  a direct-loop path under `SMALL_FP32_MATMUL_WORK` skips blocking overhead that costs more than it
  saves at decode sizes, and `transposedDenseWeight()` caches the transpose instead of rebuilding
  it per call. Measured end to end on a downstream Gemma 4 port: ~2.3x on both decode and prefill.

### Docs

- Kernel-selection explanation page, covering the two registries and how a weight reaches a kernel
  ([#1221](https://github.com/SKaiNET-developers/SKaiNET/pull/1221)).
- Architecture reference gains its missing building blocks — kernel dispatch, ternary, AOT
  conversion ([#1216](https://github.com/SKaiNET-developers/SKaiNET/pull/1216)).
- DARC/SKEEP onboarding, issue taxonomy and an `F1Score` worked example for contributors
  ([#1238](https://github.com/SKaiNET-developers/SKaiNET/pull/1238)).
- `GITFLOW.adoc` reconciled with the `main` branch reset, documenting the release sequence actually
  used from 0.51.0 onward ([#1213](https://github.com/SKaiNET-developers/SKaiNET/pull/1213)).
- Why the `GROUP_128`/`GROUP_64` native decode kernel was closed
  ([#1205](https://github.com/SKaiNET-developers/SKaiNET/issues/1205),
  [#1214](https://github.com/SKaiNET-developers/SKaiNET/pull/1214)).

### Dependencies

- `github/codeql-action/upload-sarif` 4.37.8 → 4.37.9
  ([#1236](https://github.com/SKaiNET-developers/SKaiNET/pull/1236)).

## [0.51.0] - 2026-08-29

Headline: **ternary/BitNet weights join the memory-mapped weight story 0.50.0 started for every
other quant format.** 0.50.0 shipped mapped staging for every GGML block format but left ternary
(`BITNET_B1_58`) heap-staging, flagged then as needing the work tracked in
[#1198](https://github.com/SKaiNET-developers/SKaiNET/issues/1198). That work is done: off-heap
storage removes the Android ART heap-cap OOM risk a repacked ternary weight used to carry, and a
`SEQUENTIAL`-layout (NeoGPU-converted) GGUF now gets a true zero-copy mmap load with no repack at
all. A new AOT converter lets a build that owns its model pipeline pay that repack cost once,
offline, instead of on every load — its IREE-facing counterpart lives in a new home,
[SKaiNET-IREE-tools](https://github.com/SKaiNET-developers/SKaiNET-IREE-tools), on the
architectural grounds that compiled-target-specific conversion belongs beside the compiler
toolchain it targets, not inside core (see [#1207](https://github.com/SKaiNET-developers/SKaiNET/issues/1207)).

### Added

- **Off-heap storage for packed ternary/quantized weights**
  ([#1202](https://github.com/SKaiNET-developers/SKaiNET/issues/1202),
  [#1206](https://github.com/SKaiNET-developers/SKaiNET/pull/1206)): `Storage` gains
  `copyInto`/`copyFrom` bulk byte primitives implemented for every concrete storage kind (`Heap`,
  `SegmentStorage`, `MappedFileStorage`, `DirectBufferStorage`, `MappedBufferStorage`,
  `NativeMallocStorage`, `NativeMappedStorage`). `PackedBlockStorage` gains a `packedStorage`
  property (default: wraps `packedData` in `Storage.Heap`, so every existing quantized format is
  unaffected); `packedView` reads from it instead of always re-wrapping the raw array.
  `BitNetB158TensorData` gains a `Storage`-backed constructor/`fromStorage()` factory — the
  per-element accessors lazily snapshot off-heap storage only if actually touched, so inference
  through the GEMV kernels never materializes a heap copy. `StreamingGgufParametersLoader`
  allocates off-heap for repacked I2_S payloads at or above `PlannerProfile.OFF_HEAP_THRESHOLD`
  (256 KB) instead of a permanent `ByteArray`.
- **Zero-copy native gemv for off-heap ternary weights**
  ([#1202](https://github.com/SKaiNET-developers/SKaiNET/issues/1202),
  [#1206](https://github.com/SKaiNET-developers/SKaiNET/pull/1206)): `TernaryF32GemvNative` gains
  `gemvPackedStorage()`, letting the JVM/FFM face hand a `SegmentStorage`'s `MemorySegment`
  straight to the native downcall — the weight is never copied, not even once, where the
  previous `gemvPacked` path re-copied the *entire* weight matrix into a fresh arena on every
  row of every call, independent of storage kind. `NativeTernaryF32ViewKernel` now dispatches on
  the weight's storage kind instead of only accepting `Storage.Heap`, so an off-heap ternary
  weight keeps the fast NEON/FFM path instead of silently falling back to the slow reference
  kernel.
- **Zero-copy mmap for `SEQUENTIAL`-layout I2_S tensors**
  ([#1203](https://github.com/SKaiNET-developers/SKaiNET/issues/1203),
  [#1208](https://github.com/SKaiNET-developers/SKaiNET/pull/1208)): `I2sRepack.toSequentialPayload`
  no longer copies a `SEQUENTIAL` buffer that's already exactly the target payload (the common
  NeoGPU-converted case). More significantly, the loader's mmap-eligibility branch — previously
  keyed on a hardcoded encoding whitelist that didn't include `I2_S` — now maps a `SEQUENTIAL`
  I2_S tensor directly off the file whenever its trailing bytes are provably the real scale (no
  companion `<name>_scale` tensor overriding them), giving it the same zero-copy path Q4_K/Q8_0/etc.
  already had. `GROUP_128`/`GROUP_64` payloads and companion-scored `SEQUENTIAL` files correctly
  keep repacking.
- **`I2sAotConverter`: AOT GGUF → GGUF conversion for I2_S**
  ([#1207](https://github.com/SKaiNET-developers/SKaiNET/issues/1207),
  [#1210](https://github.com/SKaiNET-developers/SKaiNET/pull/1210)): reads an arbitrary GGUF,
  repacks I2_S tensors into `SEQUENTIAL`+trailer order ahead of time, drops the now-redundant
  companion scale tensor, and passes every other tensor and all KV metadata through unchanged —
  the converted file always takes the new zero-copy mmap path above, with no on-device cost at
  all. `GgufTensorEntry` (the writer's tensor-entry type) gains a `rawBytes` passthrough mode to
  support this without going through the element-indexed `TensorFlatten` path.
- **GGUF I2_S → `.irpa` conversion** (IREE-facing counterpart, in
  [SKaiNET-IREE-tools#1](https://github.com/SKaiNET-developers/SKaiNET-IREE-tools/pull/1), not
  this repo): a standalone Python tool producing an IREE parameter archive directly from a
  GGUF's ternary tensors, for `iree-compile --iree-opt-import-parameters=`.

### Fixed

- **Scoped dense-FP32 activations silently fell out of the quantized matmul chooser**
  ([#1211](https://github.com/SKaiNET-developers/SKaiNET/pull/1211)): `chooseQuantizedMatmul2D`
  accepted only `FloatArrayTensorData`/`MemorySegmentBackedData` activations; a
  `ScopedExecutionContext` forward's slab-backed `StorageFloatTensorData` fell through to
  `matmulGeneric`, whose per-element `get()` on a `Q8MemorySegmentTensorData` weight returns the
  raw quantization byte, not the value — silently wrong logits (the #993 class of bug). Any dense
  activation (`encoding == null`) is now accepted via its own offset-aware `copyToFloatArray()`.

## [0.50.0] - 2026-08-28

Headline: **model size on Android is now a page-cache question, not a heap question — and decode is
2.5× faster.** Quantized weights are served straight from the memory-mapped GGUF file (zero copies,
zero relayout), the packed matmul kernels thread across cores, and a 1.0 GB Qwen2.5-1.5B Q4_K_M —
which OOM'd at load under the 256 MB ART cap in 0.49.0 — loads in ~0.4 s with 566 KB of weight heap
and decodes at 61–66 ms/step with zero steady-state page faults (Pixel 8a, measured by the M2-A5
harness). The same file-order kernels serve heap-staged weights too, closing a measured 48,771 ms/step
silent-fallback trap for mixed-quant models — and fallbacks are never silent again.

### Added

- **Packed-tensor mapped staging** ([#1189](https://github.com/SKaiNET-developers/SKaiNET/issues/1189),
  [#1190](https://github.com/SKaiNET-developers/SKaiNET/pull/1190)): under
  `WeightForm(residency = MAPPED)` every GGML block format (Q4_K, Q6_K, Q5_K, Q8_0, Q4_0, Q5_0, Q5_1 —
  [#1192](https://github.com/SKaiNET-developers/SKaiNET/issues/1192)) is served from file-backed pages:
  `BufferPackedTensorData` over `MappedBufferStorage`/`DirectBufferStorage`, row-major (`_rm`) C kernels
  that read canonical GGUF file order (no prepack, no relayout copy), reached via JNI direct-buffer
  entries on Android and FFM `MemorySegment.ofBuffer` on the JVM
  ([#1191](https://github.com/SKaiNET-developers/SKaiNET/issues/1191)). Ternary (`BITNET_B1_58`) still
  heap-stages — its load-time repack needs the sidecar cache tracked in
  [#1198](https://github.com/SKaiNET-developers/SKaiNET/issues/1198).
- **Threaded packed matmuls** ([#1195](https://github.com/SKaiNET-developers/SKaiNET/issues/1195),
  [#1196](https://github.com/SKaiNET-developers/SKaiNET/pull/1196)): a spin-then-park worker pool with
  guided row-grains, engaged at `outputDim ≥ 512`. The design is measurement-driven and the failed
  variants are documented in the PR: per-call `pthread_create` cost 994 ms/step against deep-idle
  cores, and every *sleeping* pool lost to one pegged big core because sub-millisecond bursts never
  build scheduler utilization — the ~1 ms spin before parking (the same trick llama.cpp uses) is what
  unlocks big cores at full clocks. 153 → 61 ms/step on the 1.5B; results are bit-identical to
  single-threaded (disjoint row ranges, unchanged per-row accumulation order).
- **Storage-polymorphic row-major dispatch, and no silent fallbacks**
  ([#1193](https://github.com/SKaiNET-developers/SKaiNET/issues/1193),
  [#1197](https://github.com/SKaiNET-developers/SKaiNET/pull/1197)): one kernel per format serves
  `BLOCKED_ROW_MAJOR` weights from mapped, direct **or heap** storage — an un-prepacked heap canonical
  weight used to fall to the decoding reference kernel silently (measured: 48,771 ms/step on
  SmolLM2-135M, whose non-256-multiple dims made llama.cpp's quantizer emit mostly Q8_0; now 33 ms/step,
  the fastest configuration measured). `ViewKernel` gained a sink-aware `run` overload and every packed
  bridge announces a reference fallback as a `KernelRun` trace event with the reason; the M2-A5 harness
  prints the count.
- **The plan tells the truth about mapped weights**
  ([#1190](https://github.com/SKaiNET-developers/SKaiNET/pull/1190)): `MemoryPlan.budgetedBytes`
  charges mapped-servable weights against device RAM/page cache instead of the heap budget
  (`fits`, suggestions and `PlannerProfile`'s KV auto-quantization follow), rendered as its own
  `mapped (page cache, evictable — not heap)` line. `AllocationResolver.servesFromMapping` is the one
  predicate the resolver, the plan and the loader share, gated by
  `StorageCapabilities.mappedServableEncodings`, so they cannot tell different stories; `planInput`
  takes the `WeightForm` the load will use.
- **Kernel-support matrix: mapped serving section** — the generated matrix now shows, per platform,
  which formats serve from a mapping (all seven on Android `native-jni-direct` and JVM `ffm-rowmajor`;
  empty cells are the documented gaps).
- **"The DSL is compute"** ([#1194](https://github.com/SKaiNET-developers/SKaiNET/pull/1194)):
  the architecture principle behind all of the above as a teachable explanation page — network
  definitions describe computation only; memory intent lives in `WeightForm` at the load boundary,
  priced by the plan, honored-or-visibly-rejected by resolvers, with runtime dispatch holding no
  memory policy.

### Changed

- Cross-order kernel results (row-major vs feed-order) are **numerically equivalent, not bit-exact**:
  under `-O3 -ffast-math` compilers may contract float accumulation differently per loop shape
  (measured 2 ULP on clang/arm64, more under MSVC auto-vectorization). Integer-dot formats (Q4_K, Q6_K)
  currently match exactly, but only threaded-vs-single-threaded identity is contractual. The parity
  suites encode this.
- The M2-A5 measurement harness gained `residency=heap|mapped` and reports mapped vs heap weight bytes
  and the packed-kernel fallback count.

### Third-party

- The vendored NeoGPU ternary NEON kernel
  (`skainet-backends/skainet-backend-native-cpu/native/src/vendor/neogpu/hs_ml_ternary_neon.c`,
  © 2024 NeoGPU Contributors, MIT, byte-identical to upstream
  [anjaustin/neogpu](https://github.com/anjaustin/neogpu) @ `0846b24`) ships unchanged in this release;
  REUSE metadata and `META-INF/THIRD-PARTY-NOTICES.md` in the published artifacts carry the attribution
  ([#1166](https://github.com/SKaiNET-developers/SKaiNET/issues/1166)).

## [0.49.0] - 2026-08-26

Headline: **the SKEEP-003 memory & storage architecture, complete — from accepted proposal to shipped system.**
One storage model (`Storage` / `Scope` / `Format` / `Layout` / `TensorView`), resolver-owned decisions
(what form a weight takes, where its bytes live — never decided by the model author), scope-recycled eager
execution (flat-memory decode), and a compile lane that carries what the runtime decides into the exported
MLIR and `.irpa`. The version jump (0.40.1 → 0.49.0, ~100 merged PRs) is deliberate: this is the release
downstream repositories (SKaiNET-transformers, the IREE conformity pipeline) should build on, and it
removes every façade the architecture replaced. See **Breaking changes** below for the migration map.

### Breaking changes

- **The three legacy loader axes are gone** ([#1159](https://github.com/SKaiNET-developers/SKaiNET/issues/1159)):
  `QuantPolicy`, `StagingPolicy` and `WeightOrientation` are deleted. The loader takes one
  `WeightForm(encoding, order, shape, residency)` (uniform `weightForm` or per-tensor `weightFormFor`);
  migration: `DEQUANTIZE_TO_FP32` → `EncodingRequest.DequantizeTo(FP32)`, `StagingPolicy.MAPPED` →
  `WeightForm(residency = WeightResidency.MAPPED)`, `WeightOrientation.OUT_IN` → `WeightShapeOrientation.OUT_IN`.
  `AndroidGguf.loader` takes a `WeightForm` (default mapped residency).
- **The dead placement machinery is gone** ([#1142](https://github.com/SKaiNET-developers/SKaiNET/issues/1142)):
  `@Place`/`@Weights` (declared, retained, read by nothing), `sk.ainet.lang.tensor.storage.MemoryPlanner`,
  `StorageSpec`, and `Placement.residency`/`Residency`. Lifetime is `ScopeKind`; weight staging is
  `WeightForm.WeightResidency`; placement is decided by `AllocationResolver` (see Added). `Placement`
  itself stays (KV-cache stores carry it); `@KvCache`/`@KvCacheBypass` moved to `KvCacheAnnotations.kt`.
- **The `skainet.tensor_encodings` module attribute is gone**
  ([#1179](https://github.com/SKaiNET-developers/SKaiNET/issues/1179)): replaced by the machine-readable
  `skainet.tensor_layouts` (`{kind, block_elems, block_bytes, bits, block_order}`); nothing outside this
  repository read the old names dictionary.
- `LogicalDType` is deprecated end to end in favour of `DType`
  ([#1014](https://github.com/SKaiNET-developers/SKaiNET/issues/1014)); removal at the next major.

### Added

- **The memory model (SKEEP-003 M0 "know before you load" / M1 "flat decode" / M2 "1.58-bit on a 2 GB board")**
  ([#1001](https://github.com/SKaiNET-developers/SKaiNET/issues/1001),
  [#1002](https://github.com/SKaiNET-developers/SKaiNET/issues/1002),
  [#1003](https://github.com/SKaiNET-developers/SKaiNET/issues/1003); slices #1004–#1042):
  `Storage` (Heap/OffHeap/Mapped, ownership + liveness — a use-after-free is a loud
  `StorageClosedException`), `Scope` (`ModelScope`/`ForwardScope` slab with `reset()`),
  `Format(dtype, encoding)`, `Layout` (strides/offset/block geometry), `TensorView` with `prepack()` as
  the visible relayout and `materialize()` as the single copy point; `TraceSink` events (allocations,
  scope resets, adapter insertions); `MemoryPlan`/`MemoryPlans` header-only planning with budgets,
  suggestions and a plan-vs-actual check; the `skainet-plan` CLI; `PlannerProfile` (`MOBILE_2GB` with
  automatic KV quantization — and `strict`, so a missing kernel refuses instead of silently costing
  several times the weight, [#1128](https://github.com/SKaiNET-developers/SKaiNET/pull/1128));
  Android mmap loading + device fit checks; KV cache preallocated in model scope with declared formats;
  kernel dispatch on declared formats (`KernelKey`, registry-backed capabilities); the decode harness
  and M2 acceptance runs.
- **Weight forms — one resolved decision instead of three caller flags**
  ([#1109](https://github.com/SKaiNET-developers/SKaiNET/issues/1109) arc, #1114–#1120):
  `WeightForm` (encoding × byte order × shape × residency) resolved by `WeightFormResolver` from
  *what the file holds × the profile × what the backend's kernels can feed*; the loader honours it,
  the plan prices it (a resolved dequantization shows in the table, not at the OOM), conversions are
  traced, and packed weights can load directly in kernel-feed order
  ([#1120](https://github.com/SKaiNET-developers/SKaiNET/issues/1120)).
- **Placement is resolver-owned** ([#1133](https://github.com/SKaiNET-developers/SKaiNET/issues/1133) →
  #1142–#1144): `AllocationResolver.resolve(weight, profile, platform)` decides memory domain and scope
  (mapping requires: the form asks, the platform can, the bytes are the file's bytes);
  `AllocationResolver.explain()` renders every decision with its reason pre-load; `ResolvedGguf` wires
  plan → load with the documented user-wins precedence (per-tensor `weightFormFor` > uniform
  `weightForm` > resolver).
- **Scope-recycled eager execution** ([#1135](https://github.com/SKaiNET-developers/SKaiNET/issues/1135) →
  #1145/#1146/#1173): `ExecutionContext.memoryScope` is consulted by tensor creation *and* op outputs
  (`TensorDataFactory.adoptFloatArray`, `ScopedTensorDataFactory`), so
  `ctx.forwardScope(slabFloats) { … }` gives steady-state decode that allocates zero new slab bytes per
  step; the FP32 fast paths and the JVM Panama vector kernels are offset-aware, so slab-backed tensors
  keep SIMD speed.
- **Model-footprint analysis for GGUF, safetensors and ONNX**
  ([#1169](https://github.com/SKaiNET-developers/SKaiNET/issues/1169)): header-only `planInput` for all
  three formats (ONNX `external_data` sidecars priced correctly — multi-GB models no longer report ~0
  bytes; sizes `Long`-safe), and `PlannerProfile.EDGE` for embedded devices where the budget *is* the
  usable RAM. "Will it fit in ~2.1 GB?" is answered in seconds, without reading a tensor payload.
- **The compile lane carries what the runtime decides**
  ([#1147](https://github.com/SKaiNET-developers/SKaiNET/issues/1147) → #1178/#1179/#1180):
  `TensorRef` carries tensor identity (`TraceSession.identify`, registered from
  `trainableParameters()`), the encoding *object* (block size intact) and packed block order across the
  trace→graph boundary; the emitted module header declares structural facts per tensor
  (`skainet.tensor_layouts`); `ExternalParameterRef` declares block order to the `.irpa` consumer;
  `HloGenerator.generate(target = …)` runs the optimizer pipeline on the production path with
  `LayoutAssignmentPass` (rank-2 packed weights get kernel-feed order; the tape's carried facts are
  never overridden), and the `ResolvedComputeGraph` seams surface exactly the decisions made.
- **BitNet / ternary compute track** (#1033, #1040/#1041, #1136–#1141, #1150):
  ternary encodings (`TQ1_0`/`TQ2_0`, `BITNET_B1_58`, `BITNET_PLANES` multi-plane packing), i2s GGUF
  import, the vendored NeoGPU ternary f32 NEON kernel (MIT, verbatim) exposed through FFM, JNI and
  Kotlin/Native including a fused lm_head kernel, requant adapters, NEON BitNet packing, and ternary
  benchmarks + getting-started docs.
- **Iris dataset provider** ([#1044](https://github.com/SKaiNET-developers/SKaiNET/issues/1044),
  [#1101](https://github.com/SKaiNET-developers/SKaiNET/pull/1101), contributed by @AjithGoveas):
  the embedded 150-row dataset used by the new Android classifier tutorial.
- Sliding-window KV SDPA ([#1036](https://github.com/SKaiNET-developers/SKaiNET/issues/1036)) and
  KV formats declared by the store ([#1077](https://github.com/SKaiNET-developers/SKaiNET/issues/1077)).

### Fixed

- Packed block order end to end: feed-order bytes in a type claiming canonical order decoded to
  plausible garbage ([#1124](https://github.com/SKaiNET-developers/SKaiNET/issues/1124),
  [#1126](https://github.com/SKaiNET-developers/SKaiNET/pull/1126)); `TensorData` now declares its
  `BlockOrder` and every reader agrees on the same bytes.
- Packed ternary weights reach dispatch through the Wᵀ marker — ANY packed block storage routes through
  the marker path ([#1136](https://github.com/SKaiNET-developers/SKaiNET/issues/1136),
  [#1181](https://github.com/SKaiNET-developers/SKaiNET/pull/1181)).
- M2 acceptance page-fault flake ([#1107](https://github.com/SKaiNET-developers/SKaiNET/pull/1107));
  safetensors dtype mapper no longer prints a WARNING into stdout mid-parse (#1169).

### CI & process

- `apiCheck` has its own named PR leg (`test (api-compatibility)`) instead of hiding inside
  golden-parity ([#1176](https://github.com/SKaiNET-developers/SKaiNET/pull/1176)), after a stale dump
  reached `develop` unnoticed ([#1174](https://github.com/SKaiNET-developers/SKaiNET/pull/1174));
  branch protection on `develop` now requires the full `build-job` aggregator, admins included.
- Android per-target API dumps dropped (jvm + klib only,
  [#1111](https://github.com/SKaiNET-developers/SKaiNET/pull/1111)).

### Docs

- The memory model as built: `explanation/memory-model.adoc`, `explanation/packed-weight-layout.adoc`
  ([#1106](https://github.com/SKaiNET-developers/SKaiNET/pull/1106) — design drafts under
  `docs/design/` retired in favour of Antora pages), `explanation/virtual-tensors.adoc` (the ML
  Drift-style split, with diagrams), and SKEEP-003a (`skeep/003a-placement-and-planning-resolution.adoc`)
  recording the P7/P8 resolutions.
- Tutorials whose code cannot rot: the Android classifier getting-started and the ternary
  getting-started, with snippets compiled *and executed* in CI by `skainet-docs-samples` (the Iris
  training loop asserts held-out accuracy ≥ 0.80).
- SKEEP-003 accepted ([#932](https://github.com/SKaiNET-developers/SKaiNET/issues/932)) with its
  thirteen design decisions; how-to: plan a model's memory before loading it, including the
  embedded-device (`edge`) verdict.

## [0.40.1] - 2026-08-12

Headline: **correctness hotfix — silently wrong output, not a crash.** `DefaultCpuOps.transpose()` for packed quantized weights (Q4_0/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K) performed a shape-only relabel instead of a real block-grid byte permutation whenever a row spanned more than one quant block (`blocksPerInputDim > 1` — true of virtually every real model). `ops.matmul(x, ops.transpose(W))` fed the packed-quant kernels bytes in the wrong order across all three kernel tiers — scalar, Panama-vector, and native (FFM/JNI) — silently producing wrong numbers, sometimes all-zero output, with no exception raised. Upgrading is strongly recommended for anyone using packed-quantized weights with `ops.transpose()`.

### Fixed

- **Packed-quant `transpose()` silently corrupted matmul output**
  ([#968](https://github.com/SKaiNET-developers/SKaiNET/issues/968),
  [#969](https://github.com/SKaiNET-developers/SKaiNET/pull/969))
  — `DefaultCpuOps.transpose()` swapped the tensor's shape metadata without
  physically reordering the underlying `packedData` bytes, on the assumption
  that the packed-quant matmul kernels index those bytes block-major
  regardless of layout. That assumption only holds when there is a single
  quant block per row (`blocksPerInputDim == 1`); for any wider row the
  canonical (row-major) and kernel-native block orderings are literal
  transposes of the `(outputDim, blocksPerInputDim)` block grid and do not
  coincide, so a freshly-loaded weight run through `ops.transpose()` fed the
  scalar, Panama-vector, and native (FFM/JNI) kernel tiers alike bytes in the
  wrong order — for all seven packed formats (Q4_0/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K).
  `transpose()` now performs a real `O(bytes)` block-grid permutation
  (`transposePackedBlocks`); a misaligned packed tensor (`inputDim` not a
  multiple of the format's block size) now throws `IllegalArgumentException`
  instead of silently truncating a partial trailing block.
  `DefaultCpuOpsJvm`'s separate, independently-buggy shape-swap-only
  interception for `Q4_KTensorData` is removed, falling through to the
  shared corrected implementation. Caught by a new ground-truth regression
  test (`NativeLazyTransposeGroundTruthReproTest`) that dequants each packed
  format's canonical and kernel-native byte layouts independently and checks
  both the classic (`transpose` + matmul) and pre-transposed paths against
  that ground truth, per format — the kind of test the original "same bytes,
  new shape" optimization lacked.

## [0.40.0] - 2026-08-11

Headline: **big models fit on real devices, and SKaiNET reaches iOS/macOS
natively.** Off-heap/mmap tensor storage lets Android load models beyond the
hard ART heap cap by paging weight bytes from mapped files instead of the
managed heap, and a compounding GGUF dequantization bug that transiently
needed >12 GB heap for a 1.1B Q4_K_M model is fixed down to a ~1.05x-of-dense
floor. Q5_0/Q5_1 packed matmul reaches the native tier (FFM, Kotlin/Native,
JNI) for the first time, and `skainet-backend-native-cpu` now publishes
iOS/macOS Kotlin/Native targets whose single Apple arm64 archive dispatches
FEAT_DotProd at runtime — one build serves A12 through M-series.

### Added

- **Off-heap / mmap tensor storage on Android**
  ([#921](https://github.com/SKaiNET-developers/SKaiNET/issues/921), SKEEP-002/SKEEP-003
  slice): the java.nio memory-mapped storage that existed jvmMain-only is now shared
  source between the JVM and Android compilations (`FileChannel.map` is API 1 — no JNI):
  `MmapFloatTensorData`/`MmapTensorSource` (skainet-lang-core), `JvmMappedMemoryChunk`,
  `MappedRandomAccessSource` and the `BufferHandle.FileBacked` resolver
  `JvmFileBackedResolver` (skainet-io-core). New `MappedGgufWeights` (skainet-io-gguf,
  JVM+Android) opens a GGUF once, maps it read-only, and serves dense F32 tensors as
  zero-heap mapped views, any tensor as a `FileBacked` `TensorStorage` descriptor, and
  packed payloads as heap bytes for the existing kernels. Weight bytes live in file-backed
  pages the OS pages in/out — outside the hard ART heap cap that limited practical model
  size on Android. Verified host-side (no device required): a 640 MB dense model loads and
  reads through mapped views with **1.4 MB** of managed-heap allocation (0.0022x of the
  dense size; per-thread allocation counters), and the Android compilation is exercised by
  new `androidHostTest` suites (96 MB payload, ~240 KB used-heap growth). Files over 2 GB
  are rejected fast (single-region mapping); windowed mapping is a follow-up under
  SKEEP-003's IO pipeline improvement.
- **Native Q5_0 / Q5_1 packed matmul kernels (FFM, Kotlin/Native, JNI).** 0.39.0 shipped
  packed GGUF *loading* for Q5_0/Q5_1 plus scalar + Panama kernels, but the native tier had
  no Q5_x kernels — on the JVM the registry cascaded to Panama (50), and on Kotlin/Native and
  Android the formats ran on the priority-0 scalar floor. New `skainet_q5_0_matmul` /
  `skainet_q5_1_matmul` C kernels (plain NEON, no dotprod/i8mm requirement — runs on every
  AArch64 core) expand the `qh` high-bit plane with a per-lane `vtstq_u8` bit test and fold
  the dequant algebraically (`d*(dot - 16*Σx)` for Q5_0, `d*dot + m*Σx` for Q5_1) so the
  per-block input sum hoists out of the output-row loop. Wired into all three consumers:
  the FFM `NativeKernelProvider` (JVM), the cinterop `NativeKnKernelProvider`
  (Kotlin/Native), and the Android JNI bridge (`JniKernels.q50Matmul`/`q51Matmul` +
  `JniKernelProvider`), each with parity tests against the scalar references. Unblocks the
  packed Q5_1 path for `functiongemma-270m` "Q5_K_M" checkpoints (whose attention/FFN
  weights are Q5_1) under `NATIVE_OPTIMIZED` — see SKaiNET-transformers#170. (#708)
- **`skainet-backend-native-cpu` publishes Apple Kotlin/Native targets** — `iosArm64`,
  `iosSimulatorArm64`, and `macosArm64` klibs with the Mach-O kernel static archive embedded
  via cinterop, exactly like the Linux pair ([#959](https://github.com/SKaiNET-developers/SKaiNET/issues/959),
  iOS kernel track of [#920](https://github.com/SKaiNET-developers/SKaiNET/issues/920)).
  Archives are built by new Apple CMake lanes on a macOS host (platform SDKs, no `-march` —
  the #958 runtime FEAT_DotProd dispatch serves A12 through M-series from one device archive)
  or injected in CI via `-PskainetKernelsIosArm64Dir` / `-PskainetKernelsIosSimulatorArm64Dir` /
  `-PskainetKernelsMacosArm64Dir`. The shared nativeTest parity suites now also run as
  `macosArm64Test` (native) and `iosSimulatorArm64Test` (simulator) on the macos-14 PR lane.
  On non-macOS hosts the Apple task family is disabled (ubuntu CI unaffected). Registration
  on K/N remains manual via `installNativeKernels()` — Apple consumers call it once at startup,
  same as Linux.

### Fixed

- **GGUF `DEQUANTIZE_TO_FP32` no longer over-allocates**
  ([#782](https://github.com/SKaiNET-developers/SKaiNET/issues/782)): loading a 1.1B Q4_K_M
  transiently needed >12 GB heap against a ~4.4 GB dense-FP32 floor. Three compounding causes,
  all in `skainet-io-gguf`: (1) the legacy `GGUFReader` eagerly materialized **every** tensor
  payload as a boxed `List<Any>` at parse time — measured at **41x** the payload size in
  allocations (~26 GB for a 637 MB file); payloads are now constant-space lazy views that
  decode elements on access (same `List<Any>` API, same contents). (2) every dense tensor paid
  a full-size defensive `copyOf` in the tensor factory on top of the dequant intermediate —
  `StreamingGgufParametersLoader` now wraps its loader-owned arrays zero-copy
  (`ctx.wrapFloatArray`). (3) the K-quant kernels allocated per-block `copyOfRange` scratch —
  they now index the source buffer directly, so a full-tensor dequant allocates exactly the
  destination `FloatArray`. `StreamingGgufParametersLoader` also gains an optional
  `quantPolicy` parameter: `DEQUANTIZE_TO_FP32` streams each quantized tensor block-by-block
  straight into its destination array (peak transient per tensor = the packed source bytes;
  measured: eager FP32 load of a synthetic multi-tensor model allocates 1.38x the FP32 total
  vs 2.1-2.3x for the historical copy chain, with peak live ≈ 1.05x). The default
  (`NATIVE_OPTIMIZED`) keeps the loader's historical packed-block behavior bit-for-bit; a
  parity test pins the dequant path to the packed accessors bit-exactly across all seven
  supported quant formats.

### Performance

- **Apple arm64 runtime FEAT_DotProd dispatch for the Q4_K/Q6_K C kernels**
  (`skainet-backend-native-cpu`, [#958](https://github.com/SKaiNET-developers/SKaiNET/issues/958),
  part of the iOS kernel track of [#920](https://github.com/SKaiNET-developers/SKaiNET/issues/920)).
  Apple builds now compile at the SDK-default arm64 baseline — a Kotlin/Native klib embeds
  exactly one static archive, and Apple A12 (iPhone XS/XR, still iOS-supported) lacks
  FEAT_DotProd while A13+/M-series have it — with the dotprod hot bodies compiled twice
  (baseline + `target("dotprod")`-attributed) and selected once per matmul via a cached
  `sysctlbyname("hw.optional.arm.FEAT_DotProd")` probe. Non-Apple builds keep the compile-time
  `-march` guard as the only mechanism; Linux codegen is unchanged (qemu parity green, `sdot`
  verified in the cross archive). The existing macOS FFM dylib moves from TU-level dotprod to
  baseline+dispatch — runtime-equivalent on every Apple Silicon Mac. iOS builds are static-only
  (`SKAINET_STATIC_ONLY`, auto-on for `CMAKE_SYSTEM_NAME=iOS`).

### CI

- **Releases embed the Apple kernel archives** ([#959](https://github.com/SKaiNET-developers/SKaiNET/issues/959)):
  publish.yml's macos leg builds the three Mach-O static archives (with an `nm`/`objdump`
  `sdot` assertion guarding the #958 dispatch body against clang's silent unknown-feature
  ignore), uploads them fail-loud, and the publish job verifies and injects them via the
  `-PskainetKernels{IosArm64,IosSimulatorArm64,MacosArm64}Dir` properties — the same
  verified-artifact-or-fail contract as the Linux ELF archives.

### Documentation

- **Kernel support matrix gains the `native-cinterop` tier** (Native·linux + Native·apple,
  the 7 packed-quant formats) — the Native·linux column was under-reported as `scalar`
  before; both native columns now reflect `NativeKnKernelProvider`
  ([#959](https://github.com/SKaiNET-developers/SKaiNET/issues/959)). The eager-backends
  mindmap and the `installNativeKernels()` KDoc document the manual-registration contract
  and the Apple A12 dispatch fallback.

## [0.39.1] - 2026-08-11

Headline: **eager overhead off the JVM is gone.** The eager CPU ops gain
primitive FP32 fast paths, removing the per-element allocation/boxing overhead
that dominated on-device LLM decode (83% of end-to-end time on a Pixel 8a even
with NEON matmul), and `DirectCpuExecutionContext.ops` is cached instead of
rebuilt per access. The README now points LLM users to SKaiNET-transformers.

### Documentation

- **README points LLM users to SKaiNET-transformers**
  ([#923](https://github.com/SKaiNET-developers/SKaiNET/issues/923)): a callout under
  "Start in 5 minutes" says plainly that LLM inference lives in the
  SKaiNET-transformers repository — this repo is the engine underneath — and names
  the `sk.ainet.transformers` artifacts and BOM to depend on.

### Performance

- **Primitive FP32 fast paths for the eager CPU ops** (`skainet-backend-cpu`,
  [#949](https://github.com/SKaiNET-developers/SKaiNET/issues/949)). The generic paths in
  `DefaultCpuOps` paid, per element: two `IntArray` allocations for broadcast index mapping, a
  vararg-spread boxed `data.get`, a KClass `when (dtype)` comparison, and a boxed lambda
  round-trip. On ART that overhead dominated LLM decode — 83% of end-to-end SmolLM2-135M decode
  on a Pixel 8a was non-matmul overhead even with the NEON backend doing every matmul. The hot
  ops now run flat primitive loops over the dense `FloatArray` buffer (falling back to the
  generic path for other dtypes/layouts): binary/scalar arithmetic (incl. last-dim bias
  broadcast, mirroring the JVM vector path's coverage), the activation family
  (relu/sigmoid/silu/gelu/…), unary math (sqrt/exp/log/sin/cos/tanh/pow/…), softmax and
  logSoftmax along the last dim (also removing an O(n²)-per-slice max/denominator recompute),
  sum/mean reductions, concat (block copy), and reshape/flatten (buffer copy). Benefits every
  non-JVM target — Android, Kotlin/Native, JS/Wasm; the JVM ops class keeps its Panama/FFM
  specializations on top.
- **`DirectCpuExecutionContext.ops` is cached.** The getter previously constructed a fresh ops
  instance on every access, re-running per-instance lazy kernel resolution in the eager hot
  loop ([#949](https://github.com/SKaiNET-developers/SKaiNET/issues/949)).

## [0.39.0] - 2026-08-10

Headline: **on-device AI on Android becomes real.** A JNI NEON kernel backend
(`skainet-backend-jni-cpu`) brings hand-tuned ARM matmul to Android — where the
FFM provider can never run — measured at ~24 tok/s SmolLM2-135M Q8_0 decode on a
Pixel 8a versus ~3.8 scalar (6.4x), clearing the on-device usability bar. The
release also hardens the GGUF load path on Android (streaming instead of
full-file heap loads), makes published Kotlin/Native kernel klibs linkable, and
lands a batch of tensor-storage correctness fixes.

### CI

- **Release workflow publishes the `skainet-backend-jni-cpu` AAR.** `./gradlew publish` now
  includes the Android JNI kernel module, whose AAR carries NDK-cross-built `.so`s; the publish
  job gains Android SDK + a pinned NDK setup so the native build succeeds on the release runner
  (previously the release would ship no JNI artifact, or fail). The NDK version is pinned in
  `gradle/libs.versions.toml` (`android-ndk`) and referenced by the module's `ndkVersion` and the
  workflow, so local and CI builds are reproducible. (#946)

### Added

- **NEON body for the Q4_0 matmul kernel.** `skainet_q4_0_matmul` was the only priority
  quant format without a SIMD path (scalar C only, while q8_0/q4k/q5k/q6k had NEON).
  It now unpacks the split-layout nibbles with `vand`/`vshr`, re-centres in the signed
  int8 domain, and widens to f32 FMA lanes — plain NEON with no dotprod/i8mm requirement,
  so it runs on every AArch64 core, and the same block-outer/row-inner loop order as
  q8_0 (sequential weight reads; per-row accumulation order unchanged). Verified: 27/27
  kernel tests green under qemu-aarch64 (cross-built `-march=armv8.2-a+fp16+dotprod`,
  K/N-bundled gcc 8.3), `fmla` confirmed in the archive's disassembly; a new
  Kotlin/Native Q4_0 parity test closes the gap where the aarch64 lane had no Q4_0
  coverage at all. Part of the mobile-kernels effort (#920).
- **`skainet-backend-jni-cpu`: Android JNI bridge for the native NEON kernels.** ART has no
  `java.lang.foreign`, so the priority-100 FFM provider can never run on Android — until now
  Android inference ran on the priority-0 scalar floor. The new AAR ships the same C kernel
  sources via NDK/CMake with thin JNI shims (`GetPrimitiveArrayCritical`, zero-copy pins) and
  a priority-100 `JniKernelProvider` discovered via `ServiceLoader` (which ART supports; the
  Android ops factory now installs discovered providers exactly like the JVM does). Two `.so`
  tiers are built from the same sources and selected at load time from `/proc/cpuinfo`:
  baseline `armv8-a` (NEON, runs on every arm64 core — 0 dot-product instructions, verified by
  disassembly) and `armv8.2-a+fp16+dotprod` (enables the `vdotq_s32` q4k/q6k paths — would
  SIGILL on Cortex-A53-class cores, hence the gate). Q8_0/Q4_0/Q4_K/Q5_K/Q6_K bridged;
  16 KB-page-aligned `.so`s (Android 15+); consumer R8 rules keep the ServiceLoader entry in
  release builds. On-device parity tests included (`androidTest`, vs the scalar references).
  Part of the mobile-kernels effort (#920).

### Fixed

- **GGUF tensors report their real encodings and sizes in `TensorStorage`.**
  `StreamingGGUFReader` mapped only Q4_K/Q8_0 to dedicated `TensorEncoding`s; Q4_0, Q5_0,
  Q5_1, Q5_K and Q6_K — all of which have encoding objects and CPU kernels — fell through to
  `Opaque(name, 0)`, whose zero byte count short-circuits `TensorStorage.physicalBytes` and
  silently corrupted every memory report and compression ratio. All seven quant formats now
  map to their encodings, and genuinely unknown types carry the tensor's real byte count in
  `Opaque`. (#928)
- **Memory-copy diagnostics attribute copies to their source.** `MemoryTracker.recordCopy`
  discarded the `sourceName` every instrumented call site passes; reports now carry a
  per-source breakdown (`copiesBySource: Map<String, CopySourceStat>`, included in the
  report's text form, sorted by volume). `ActiveMemoryTracker.current` is now `@Volatile`
  with an honest thread-safety contract in its docs; making the tracker per-execution-context
  instead of a process-wide hook is part of the SKEEP-003 storage-model discussion. (#931)
- **`TensorStorageFactory` ownership labels are now truthful.** `borrowFloatArray` re-encoded
  the floats into a private byte copy and labeled it `Borrowed` despite its "(zero-copy)" doc —
  it is now deprecated (delegating to `fromFloatArray`) and honestly returns `Owned`;
  `fromTensorData`'s doc claimed "borrowed (not copied)" while its dense branches copy — the
  contract is now documented per branch (packed Q4_K/Q8_0 genuinely borrow zero-copy, dense
  arrays convert to owned bytes) and pinned by ownership + mutation-visibility tests. (#927)
- **`TensorStorage` transfer API can materialize its own placements.** `copyMaterialize()`
  threw for `Aliased` handles (now resolved directly, producing an independent owned copy of
  the slice) and for `FileBacked` — meaning `copyToHost()` could not bring `MMAP_WEIGHTS`
  storage to the heap, the one transfer the storage layer was designed around. Both methods
  gain a `BufferResolver` overload that reads file-backed regions through a configured
  resolver; `DeviceResident` remains unsupported with an error that says why. (#929)
- **Published Kotlin/Native klibs for `skainet-backend-native-cpu` now carry their machine
  code.** The static kernel archive was attached via project-local `linkerOpts`, which does
  not travel with a published klib — downstream K/N consumers of the `-linuxx64`/`-linuxarm64`
  artifacts could not link (unresolved `skainet_*` symbols). The archive is now EMBEDDED into
  the cinterop klib (`-staticLibrary`/`-libraryPath`), conditional on a correct-architecture
  ELF archive being available; bindings-only builds (e.g. macOS dev hosts) warn loudly instead
  of staying silent. The release workflow's ubuntu leg now also cross-builds and uploads both
  linux static archives, and the macOS publish job injects them, so released klibs embed real
  code. In-repo K/N test binaries link purely from the embedded klib — the consumer-link
  scenario is what the test suite now exercises. (#941)
- **`TensorData.copyToFloatArray()` default implementation works for rank >= 2.** It used to
  iterate a single flat index into the vararg `get`, tripping every implementation's
  one-index-per-dimension arity check — a latent trap for any implementation that didn't
  override it. The default now unravels flat positions into per-dimension indices (row-major);
  a contract test exercises the default at ranks 1–3. (#930)
- **Streaming GGUF loads fail fast on unsupported tensor types instead of silently skipping them.**
  `StreamingGgufParametersLoader` used to emit a `SKIP` progress string for any tensor type outside
  its `when` and deliver a model with silently missing weights — the failure then surfaced far away
  in the forward pass (the load-time half of the Q4_1 report in
  [#654](https://github.com/SKaiNET-developers/SKaiNET/issues/654)). An eager pre-scan of the tensor
  directory now throws `IllegalArgumentException` before any tensor is delivered, naming every
  offending tensor, its type (including raw values for unknown types), and the supported set; the
  per-tensor `else` is a hard error guarding against drift from the new
  `SUPPORTED_TENSOR_TYPES` companion set. **Behavior change:** files that previously "loaded" with
  skipped tensors now fail at load — the legacy `GgufParametersLoader` already behaved this way.
  Q4_0 / Q5_0 / Q5_1 — which had packed `TensorData` and matmul kernels but were missing from the
  loader — now load as packed blocks instead of being skipped. Closes
  [#919](https://github.com/SKaiNET-developers/SKaiNET/issues/919).
- **Random file access on Android: streaming model loads instead of full-file heap loads.**
  `createRandomAccessSource` unconditionally returned `null` on Android in `skainet-io-gguf`,
  `skainet-io-safetensors` and `skainet-io-onnx`, forcing every load through the legacy
  materialise-the-whole-file path — on a real device a 138 MiB GGUF then OOMs the ART heap
  (capped at 256/512 MB) before tensors are even built. A new `AndroidRandomAccessSource` in
  `skainet-io-core` (androidMain, positional `FileChannel` reads — thread-safe, API 1+) now backs
  all three actuals, making `StreamingGGUFReader`/streaming loaders reachable on Android; this
  also un-breaks `TokenizerFactory.fromGguf`, which needs `StreamingGGUFReader.fields`. Android
  host-side unit tests (`withHostTest {}`, a first in the repo) cover the read contract including
  concurrent positional reads. Closes [#922](https://github.com/SKaiNET-developers/SKaiNET/issues/922).

## [0.38.0] - 2026-07-30

### Added

- **Narrow-float (BF16 + FP16) weights kept packed.** A shared `NarrowFloatCodec` layer
  (`Bf16Codec`/`Fp16Codec`) plus `NarrowFloatDenseTensorData`/`Fp16DenseTensorData` let SafeTensors F16
  and GGUF F16/BF16 weights load `KEEP_NATIVE` — two bytes per element at rest instead of widening to
  FP32 at load. `DefaultCpuOpsJvm` dispatches to format-specific matmul kernels by codec, so the packed
  weight reaches the kernel rather than a widened copy. Narrow floats are a *storage* width only:
  kernels widen to f32 lanes, accumulate in f32, and narrow on store.
- **Native (FFM) FP16 matmul kernel.** `skainet_fp16_matmul` joins the existing BF16 kernel in
  `skainet-backend-native-cpu`, wired through `NativeKernelProvider.matmulFp16()`. Until now the
  provider carried `matmulBf16` but no FP16 counterpart, so BF16 resolved to the native kernel at
  priority 100 while FP16 silently cascaded to the JVM Panama kernel at 50 — which read as a slow
  kernel and was a missing one. `KernelProvider.supports` gains the matching `"Float16"` arm, absent
  while every other matmul dtype was present.

- **First-class dynamic dimensions (`Dim`).** A new `sk.ainet.lang.tensor.Dim` vocabulary makes "dynamic
  extent" explicit instead of an overloaded `-1`: `Dim.DYNAMIC` is a reserved sentinel (`Int.MIN_VALUE`)
  **distinct from reshape's `-1` = infer**, with the dynamic-aware shape arithmetic (`concat`, `compatible`,
  `render`, `isDynamic`/`isStatic`) centralized in one place rather than scattered `extent < 0` guards.
  `Shape` gains `hasDynamic()`, `isDynamic(axis)`, `dynamicAxes`, and its `volume` now throws on a dynamic
  shape (an unknown extent has no materializable element count) instead of returning a corrupt product.
  The slice/range DSL is dynamic-aware too: `all()` over a dynamic axis is a valid symbolic full-axis, and
  reshape passes a dynamic target through unchanged. The `skainet-compile-hlo` emitter now shares this one
  sentinel (`TypeMapper.DYNAMIC_DIM` aliases `Dim.DYNAMIC`), so tracer and emitter agree by construction.
- **Dynamic-shape-safe StableHLO emission (streaming KV-cache decode).** The `skainet-compile-hlo`
  emitter now renders a `-1` tensor extent as an MLIR `?` (dynamic) dimension and emits op forms that
  `iree-compile` accepts under a dynamic dim, so a single compiled vmfb serves every autoregressive
  decode step (growing KV cache) instead of one fixed cache length. A new `TypeMapper.DYNAMIC_DIM = -1`
  marker plus a `List<Int>.hasDynamic()` predicate gate the dynamic paths, so every static graph is
  emitted byte-for-byte unchanged. Verified: one dynamic SDPA vmfb runs at key lengths 3 and 17, and
  the full FunctionGemma `with_past` decode graph (real weights, dynamic `1x{nKV}x?x256` cache)
  self-compiles from the DSL to a CPU vmfb — a graph that could not be compiled before.
- **Dynamic-shape-safe trace finalization.** `TraceToGraphBuilder.extractFloatArray` no longer probes
  `Tensor.volume` for non-dense data, so a dynamic-shaped graph input (e.g. a `?` KV-cache tensor) is left
  as an input instead of tripping the (correctly) throwing `volume` on an unknown extent. This lets a decode
  graph with dynamic caches finalize to a `ComputeGraph` and compile — verified with the real Moonshine v2
  `with_past` decoder (dynamic self *and* cross caches, `1x8x?x40`) self-compiling from the DSL to a vmfb.
- **Allocation-free shape-only tracing (`VoidTensorOps`).** The trace-time op set now propagates shapes
  through a `ShapeOnlyTensorData` that carries a `Shape` but allocates no backing buffer, so a dynamic
  (`-1`) extent flows through a whole decode trace instead of throwing `NegativeArraySizeException` when
  a real buffer of negative size is allocated. This is what lets a real KV-cache seq dim be traced as
  dynamic end-to-end (rather than via a sentinel-dimension + post-emit text substitution).

### Changed

- **SDPA scale folded into Q.** `AttentionOperationsConverter` now applies the attention scale as a
  scalar constant multiplied into Q *before* the QK `dot_general` (`(q·s)@kᵀ ≡ scores·s`, exact),
  instead of a dense splat constant sized to the full scores shape. This drops a scores-sized constant
  from every attention graph and, crucially, avoids an invalid dynamic-shape splat when the key/cache
  dim is `?`.
- **Softmax broadcasts are dynamic-shape-safe.** When the softmax/scores shape carries a dynamic dim,
  `AttentionOperationsConverter` and `ActivationOperationsConverter` broadcast the reduced max/sum with
  `stablehlo.dynamic_broadcast_in_dim` (runtime shape operand built via `get_dimension_size` +
  `concatenate`) instead of a static `broadcast_in_dim`. Static graphs keep the explicit
  `broadcast_in_dim` unchanged.
- **Identity reshapes/slices are elided.** `ShapeOperationsConverter` returns the operand SSA value with
  no emitted op when a reshape's input and result types are identical, or a `slice`/`narrow` covers the
  full extent of every axis (the KV-cache "cache-as-output-sink" and full-cache head-expansion patterns).
  Besides being a no-op, this is the only valid lowering on a dynamic axis — a static `stablehlo.slice`
  cannot express a full-extent bound on a `?` dim (its limit would be the `-1` extent, e.g. `0:-1:1`).
- **Concatenate propagates dynamic extents.** Both the trace-time shape inference
  (`VoidTensorOps.calculateConcatShape`) and the emitter (`ShapeOperationsConverter` concat) now keep the
  concatenated axis dynamic when any operand's extent there is dynamic, instead of numerically summing it
  (which turned a growing cache `? ++ 1` into a bogus static `0`).
- **Narrow-float weights transpose for free.** `NarrowFloatInputMajorTensorData` stores a rank-2 narrow
  weight input-major, so the `[out, in]` → `[in, out]` transpose that `Linear.onForward` performs on
  every call is a zero-copy reinterpretation of the same buffer. Projections are stored `[out, in]` but
  the narrow matmul dispatch needs `[in, out]`, and transposing a row-major narrow tensor previously
  walked it elementwise through boxed `get()` and widened to FP32 — 4.4 s for a 4096x11008 projection,
  per weight, per token, which made `KEEP_NATIVE` slower than not using it. A row-major narrow buffer
  deliberately still takes the generic path: swapping its shape would silently yield a different matrix
  rather than the transpose.
- **Native narrow-float kernels read the weight once per matmul.** Both the BF16 and FP16 kernels tile
  the `j` dimension at `m > 1` and widen each weight row once per tile, instead of walking the whole
  weight matrix once per row of the input. Accumulation into any output element stays `p` ascending, so
  results are bit-identical to the previous formulation. At `m == 1` both keep the straight pass — there
  is nothing to amortize and tiling costs ~15% there.
- **`Fp16Codec.decode` is straight-line.** The subnormal arm no longer renormalizes in a data-dependent
  loop; binary16 subnormals are `mant * 2⁻²⁴` with both factors exact in FP32, so one multiply lets the
  hardware renormalize. A NaN now decodes **quiet**, matching `encode` (which already never emitted a
  signaling binary16 NaN) and the hardware conversion the JVM kernel uses. This changes 1022 patterns —
  the signaling NaNs — and nothing else; without it the JVM and every other target would disagree on
  them.

### Fixed

- **FP16 matmul was 2–18x slower than the FP32 SGEMM it replaces.** The cause was dispatch, not
  arithmetic: `NativeKernelProvider` had no `matmulFp16()`, so FP16 fell through to the JVM kernel while
  BF16 ran natively. Head to head the two JVM kernels are within ~15% of each other. FP16 is now
  1.5–1.7x *faster* than FP32.
- **CI and supply-chain hardening.** Least-privilege permissions on the build workflow, the docs MathJax
  npm install pinned by version, and a `logback-classic` bump.

### Performance

Measured on an i7-9750H (AVX2), OpenJDK 21, median ms per call, `4096x11008` projection:

| | batch 1 | batch 16 |
|---|---|---|
| FP32 SGEMM | 108.7 | 271.1 |
| BF16 | 57.4 | 143.5 |
| FP16 | 71.2 | 159.3 |

Both narrow formats now beat the FP32 SGEMM — BF16 by 1.8–1.9x, FP16 by 1.5–1.7x. Note these kernels
are compute-bound on the FMA chain at batch 16, not bandwidth-bound: cutting weight traffic 16x bought
only 9–19%, so the next win is a blocked microkernel or `bfdot`/`bfmmla` on ARMv8.6-A+, not more layout
work.

## [0.37.0] - 2026-07-25

### Added

- **`Lstm` layer.** Single-layer, batch-first LSTM mirroring `Gru`'s unroll-at-trace-time design and
  built from existing primitives only (matmul/narrow/sigmoid/tanh/multiply) — no new `TensorOps` op,
  and it traces to StableHLO with no dedicated converter. Gate order `i,f,g,o` and dual biases match
  `torch.nn.LSTM`. Adds `LstmState(h, c)` with an explicit caller-owned `step(xt, state, ctx)` API —
  required by transducer prediction networks (RNN-T/TDT) and exactly the shape that lowers to a
  fixed-shape single-step StableHLO graph — plus an `initialState(batch, ctx, dtype)` helper. (PR #824)
- **Learning-rate schedules and mutable optimizer `lr`.** `AdamOptimizer` and `SgdOptimizer` expose
  `lr` as a public `var`, so training loops can adjust it between steps without recreating the
  optimizer and losing the moment estimates. A stateless `LrSchedule` fun interface plus a
  `linearWarmupCosineDecay` factory cover the GPT-style pretraining recipe: linear ramp from
  `initialLr` to `peakLr` over the warmup steps, then cosine decay to `minLr`. (PR #866, issue #865)
- **BREAKING (Java callers): optional bias in `Linear`.** `initBias` is now nullable with a `null`
  default, creating a bias-less projection (`y = x W^T`) — the equivalent of PyTorch's
  `nn.Linear(bias=False)`, needed for GPT-style `qkv_bias=false` projections and weight-tied output
  heads. A bias-less layer registers only its weight parameter, so parameter counts and checkpoints
  match architectures defined without bias. Adds a `biasOrNull()` helper next to the throwing
  `bias()` accessor. **The `@JvmOverloads` overload set changes:** the 4-arg
  `(in, out, weights, bias)` convenience overload is replaced by `(in, out, weights)`, so Java code
  binding the 4-arg overload fails to compile (and breaks binary compatibility) until it moves to the
  full constructor. Kotlin callers bind the full constructor and are unaffected. (PR #870)
- **`Linear` is `open`.** Adapter-style layers (LoRA and similar) can subclass it and augment
  `onForward` or `params` while reusing the base projection. No behavior change — the override points
  were already open via `Module`. (PR #875)
- **`androidNative` targets for the IO modules.** `skainet-io-core` gains `androidNativeArm64` and
  `androidNativeArm32` (via a 64-bit-only `native64Main` source set), and `skainet-io-safetensors`
  gains the `androidNative` target set; the latter also drops unused `compile-core`/`compile-dag`
  dependencies. (PRs #836, #842, #845)
- **OpenSSF Scorecard workflow and badge.** (PR #814)

### Changed

- **`Dropout` now actually drops.** It was an identity placeholder in both phases; it now applies
  inverted dropout under a training-phase context — each element is zeroed with probability `p` and
  survivors are scaled by `1/(1-p)`, so the expected activation is preserved and inference needs no
  rescaling. The mask is a constant tensor combined with an element-wise multiply, so gradients flow
  to surviving inputs without a dedicated autograd rule; an injectable `Random` enables reproducible
  masks. Models that relied on `Dropout` being a no-op will see different (correct) training-time
  activations. (PR #867, issue #861)
- **Toolchain and dependency bumps.** Kotlin 2.4.10 (JVM plugin and `kotlinx.serialization` plugin
  aligned), AGP 9.3.1, Shadow 9.6.1, Kover 0.9.9, JUnit Jupiter 6.1.2, and Logback 1.6.0. No public
  API or behavior changes. (PRs #818, #819, #820, #826, #829, #840, #856, #873, #874, #811)
- **Supply-chain hardening of CI and the docs image.** All GitHub Actions across every workflow are
  now pinned to commit hashes, and the documentation `Dockerfile` pins its base image by digest and
  its npm packages (Antora CLI, site-generator, lunr-extension, mermaid-cli, asciidoctor-kroki) to
  exact versions from the npm registry, making documentation builds reproducible. (PRs #816, #821,
  #827, #830, #831, #832, #834, #837, #838, #846, #848, #868)
- **CI `allTests` split into parallel per-target jobs**, ending the recurring out-of-memory flakes on
  the combined job. (PR #854)
- **Docs deployment publishes on release**, and fork PRs no longer fail on the comment step. (PR #850)

### Fixed

- **`scaledDotProductAttention` silently discarded the attention pattern at its default scale.** The
  op's `scale` parameter defaults to `0f`, documented as meaning `1/sqrt(headDim)`, but the CPU
  backend applied it literally — every score was multiplied by zero, so the softmax collapsed to a
  uniform average. The CPU kernel now resolves `scale == 0f` to `1/sqrt(headDim)`. Any model calling
  SDPA without an explicit scale was producing attention-free output. (PR #880, issue #860)
- **Three autograd bugs that silently froze or crashed training.** (PR #877, issues #862, #863, #864)
  - `CrossEntropyLoss`: the index-target path built its result host-side via
    `tensorDataFactory` + `fromData`, detaching the tape so no gradient reached the predictions, and
    the soft-target path only recorded when targets lived on the recording context. Both now compute
    the NLL with differentiable ops dispatched through the predictions' ops (a constant one-hot for
    the index path), keeping the tape connected.
  - `softmax`/`logSoftmax` backward: a negative `dim` (e.g. `softmax(dim = -1)`) was passed straight
    to `broadcastToInput`, which reserves `-1` as a no-unsqueeze sentinel, so the reduced axis was
    never re-expanded and backward crashed for rank ≥ 3. The dim is now normalized.
  - `varianceBackward`: the reduced mean and upstream kept the reduced shape, so the
    subtract/multiply could not broadcast for rank ≥ 2, and `N` used the total volume instead of the
    axis size. Both are now expanded over the reduced axis and `N` is the axis size.
- **`argMax` traced through the `dag {}` builder emitted invalid StableHLO.**
  `GraphDsl.inferDagOutputSpecs` had no `argMax` case, so it echoed operand-0's shape and dtype; the
  converter then faithfully emitted an integer literal for an `f32` tensor (rejected by
  `iree-compile`) and a reduce whose result kept the reduced dim. The builder now infers a reduced
  shape with an `Int32` index dtype, matching the `VoidTensorOps` path that was already correct —
  which is why only the raw `dag {}` path broke. (PR #878, issue #876)
- **Legacy `tokenizer.json` files without `model.type` failed to load.** Files such as
  `openai-community/gpt2` omit the field; `TokenizerFactory.fromTokenizerJson` now infers the type
  from structure — a `merges` list is unique to BPE — and routes them to
  `QwenByteLevelBpeTokenizer` instead of throwing. (PR #879, issue #858)
- **CPU `gather` threw on multi-dimensional indices.** An `[N, L]` index tensor needs one coordinate
  per dimension for a flat `data[i]` access; indices are now read in row-major order via the
  contiguous buffer, falling back to unravel. (PR #879, issue #859)

## [0.36.0] - 2026-07-11

### Added

- **REUSE / SPDX license-compliance setup.** Added `REUSE.toml` and the `LICENSES/` directory, a
  `reuse-compliance` CI workflow (running on `main` and `develop`), and a REUSE status badge in the
  README, making the repository machine-verifiable against the [REUSE](https://reuse.software/)
  specification. (PRs #806, #807, #808)

### Changed

- **Kotlin 2.4.0 toolchain.** The build now targets Kotlin 2.4.0 (up from 2.3.21), with the
  supporting toolchain aligned to match: KSP 2.3.10 and Dokka 2.2.0 (Dokka 2.1.0 is incompatible
  with the Kotlin 2.4.0 Gradle plugin). No public API or behavior changes — this is a compiler and
  build-toolchain upgrade. (PRs #658, #659, #660)
- **`skainet-data` module POM coordinates and names aligned with module names.** Data-module POM
  `artifactId`s and display names now match their Gradle module names, removing the previous
  mismatches. (PR #793)

### Fixed

- **`ComputeGraphExecutor` replayed `permute` as a plain transpose, dropping the recorded axes.**
  The builtin dispatch grouped `permute` with `transpose`/`transpose2d`, so a traced
  `permute(t, axes)` executed as a last-two-dims swap — only coincidentally correct for rank-2.
  Any rank-3 permutation (e.g. multi-head attention's heads/sequence swap `[1, 0, 2]` in a
  full-sequence encoder or prefill trace) silently produced the wrong layout; single-token decode
  paths never hit it, which is why generation workloads didn't surface the bug. `permute` now
  replays with its recorded `axes` (the same `List<Int>` convention `permuteBackward` and the
  StableHLO converter already parse), falling back to the legacy transpose behavior for older
  traces without axes. Surfaced by the BERT DSL-path encoder work in SKaiNET-transformers, which
  carries a temporary `LLMFusedOpHandlers` override to be removed once this fix ships.

## [0.35.0] - 2026-07-08

### Added

- **`argMax(tensor, dim)` tensor op.** Index of the maximum value along a dimension, with ties
  resolved to the **lowest** index (numpy/greedy); the reduced dimension is removed (no keepdim).
  Non-differentiable by design (index selection). Like `scaledDotProductAttention`, it stays a
  single op and is lowered at the **StableHLO stage** rather than needing a new primitive:
  `ArgMaxOperationsConverter` composes `iota` + reduce-`maximum` + `broadcast_in_dim` + `compare EQ`
  + `select` + reduce-`minimum` (the same `stablehlo` primitives the causal-mask code already
  emits) — so no variadic reducer region and no new DSL ops. The eager CPU kernel is a scalar
  reduction-to-index. Indices are `i32` in the compiled StableHLO; the **eager** path materializes
  them as index-valued floats in the input dtype so the result is a portable `Tensor<T, V>` (an i32
  payload inside a float tensor is unreadable on Kotlin/Native + Wasm). Unblocks folding an LLM's
  `logits → token-ids` argmax tail into the DSL trace instead of a post-hoc MLIR rewrite. (PR #800)

- **BREAKING (coordinates): `skainet-data-simple` now publishes under its module name.** The artifactId
  changes from the mismatched `sk.ainet.core:skainet-data-basic` to `sk.ainet.core:skainet-data-simple`;
  update your dependency declarations when upgrading past 0.34.0 (BOM consumers only need the new
  artifactId). `skainet-data-transform` also gets a distinct POM name ("skainet data transforms" — it
  previously duplicated the datasets module's name); its coordinates are unchanged.

## [0.34.0] - 2026-07-05

### Added

- **New module `sk.ainet.core:skainet-data-source` — URI-backed data sources.** One declarative way to
  get raw data into SKaiNET from `file://`, `https://`, and Hugging Face (`hf://owner/repo/path` and
  `hf+https://…`) URIs: `DataSource` contracts + `DataSourceUriParser`, a `DefaultDataSourceResolver`
  (JVM: `JvmDataSourceResolver` with artifact materialization/caching via `CachePolicy`), streaming of
  source artifacts with kotlinx-io, and parameterizable Hugging Face auth (token provider — no
  hard-coded credentials). (PRs #784, #785)
- **Raw dataset parsers + suspendable data pipeline DSL.** `DataFormatParser` implementations for CSV,
  TSV, JSON arrays/objects, and JSON Lines (`.jsonl` / `.ndjson`) produce schema-carrying `RawDataset`s;
  `rawDataset { from(…); format(…); cachePolicy(…) }` builds a dataset straight from a source URI, and
  `dataPipeline<T>()` chains named, schema-aware `dataTransformer` stages as a suspend pipeline.
  See the new [data sources getting-started tutorial](docs/modules/ROOT/pages/tutorials/data-sources-getting-started.adoc). (PR #785)
- **Dataset operation views and richer batches (`skainet-data-api`).** `Dataset` gains deterministic
  seeded `shuffle(seed)`, `split(ratio, seed, stratified)` (label-stratified splitting), `filter` /
  index-based views, optional `inputShape`/`outputShape` metadata, and batch/epoch `Flow`s. `DataBatch`
  now carries sample `indices` and a `metadata` map, and supports `slice(range)` over the leading batch
  dimension. All additions have defaults — existing `Dataset` implementations keep compiling; the bundled
  MNIST / Fashion-MNIST / CIFAR-10 loaders support indexed (non-contiguous) batches, are routed through
  the source layer, and unsupported platform targets now fail with a clear
  `DatasetLoaderUnsupportedTargetException`. (PR #785)
- **bf16-native DSL → StableHLO export path.** A model authored in bf16 in the NN DSL now exports
  StableHLO whose weights reach the matmuls as bf16 (required by NPUs that reject fp32 weights). Adds
  `DtypeForwardPropagationPass` (unifies the graph's float dtype end-to-end, coercing float sources when
  `targetFloatDtype` is set), a width-matched `-inf` bit pattern for softmax/attention max-reduce
  identities, valid `stablehlo.convert` function-form emission, and BF16 support in
  `DenseTensorDataFactory.zeros/placeholder`. Verified: a DSL-authored bf16 Moonshine encoder traces to
  all-bf16 StableHLO and compiles to an aarch64 llvm-cpu vmfb. (PRs #788, #791)
- **Pluggable per-phase, per-target compile optimization (`skainet-compile-opt`).** The seam that keeps
  hardware knowledge out of the agnostic compiler core: `CompilePhase { TAPE, DAG, STABLE_HLO }`,
  `TargetOptimizer` (per-phase pass provider), the `TargetOptimizers` registry, and
  `dagPipelineFor(target, corePasses)`. The StableHLO emitter additionally accepts an optional target id
  and `OpGranularityPolicy` (+ `FusedOpAllowList`) so per-target fused-vs-decomposed emission decisions
  are possible; everything defaults to the previous behavior — emission is byte-identical when unused. (PR #791)
- **`KernelProfile` diagnostics (`skainet-backend-cpu`).** Always-on accumulating profiler over the three
  `DefaultCpuOps.matmul` dispatch paths (quant-NEON / fp32-scalar / generic), read via
  `KernelProfile.report()` — used to localize on-device decode cost.
- **Contributor Covenant 3.0 Code of Conduct**, with GitHub private vulnerability reporting as the
  contact channel. (PR #790)

### Performance

- **Native CPU K-quant matmul: 2.07× Q4_K on Cortex-A55.** Two levers, validated against the Panama
  reference and on-board: (1) block-outer / output-row-inner loop order so block-major weight bytes are
  read strictly sequentially (the dominant win on in-order cores — the old order made every weight read
  a cold cache miss), applied to Q4_K, Q5_K, Q6_K, and Q8_0; (2) ggml-style fused Q8 activation
  quantization + int8 dot path (`vdotq_s32` on dotprod targets, scalar fallback otherwise) for Q4_K and
  Q6_K. TinyLlama Q4_K_M on-board decode improved 1.50× end-to-end. Note: the fused int8 path is
  deliberately lossy (activation quantization, ~1–3% worst-case on uniform-random fixtures); parity
  tests gate on aggregate `RMS(error)/RMS(signal) < 0.03` instead of bit-exactness. (PR #787)
- **NEON kernels verified on real aarch64.** Shared `nativeTest` suite now runs the matmul parity tests
  on linuxX64 and linuxArm64 (cross-built binary under the bundled qemu-aarch64, overridable to a real
  board); all fp32/q4k/q5k/q6k/q8_0 kernels pass on QEMU and on a physical Cortex-A55, with objdump
  confirming genuine SIMD (`udot`/`sdot`/`fmla`), not the scalar fallback. (PR #786)

### Fixed

- **LayerNorm normalization computed in f32 regardless of model dtype.** A bf16 variance (sum of many
  bf16 squares) loses enough precision that `sqrt(var + eps)` can produce NaN, and some accelerator
  backends miscompile the low-precision decomposed reduce. Mean/variance/std/divide are now upcast to
  f32 (standard PyTorch/JAX practice); the gamma/beta affine stays in the model dtype. No-op for f32
  models. (PR #791)
- **Rank-0 tensor types emit as `tensor<elem>`.** The StableHLO type mapper unconditionally inserted the
  `x` shape separator, so scalars produced the malformed `tensor<xbf16>` that `iree-compile` rejects. (PR #791)
- **Green `./gradlew build` on macOS hosts.** Refreshed lagging binary-compatibility API dumps (additive
  only) and gated the linuxX64/linuxArm64 Kotlin/Native test-link/run tasks off non-Linux hosts (the
  CMake host build emits Mach-O objects that cannot cross-link into a Linux ELF); klib compilation and
  publishing untouched, the native NEON parity suite still runs on Linux CI / QEMU / hardware. (PR #789)

### Docs

- **Antora docs image consolidated to the offline `markup-antora` build.** One image shared across the
  SKaiNET docs projects: offline Mermaid rendering to inline SVG at build time (no Kroki, no network),
  content-hash diagram caching, rootless-safe, with a build-time Mermaid smoke test. (PR #781)
- Data source URIs and the data loader APIs documented, including a new
  `data-sources-getting-started` tutorial; README reworked to frame StableHLO/MLIR as one of several
  sibling code-generation backends (next to Arduino/C99 and Minerva) lowering the same `ComputeGraph`. (PR #776)

### Dependencies

- Gradle wrapper 9.6.0 → 9.6.1, logback-classic 1.5.36 → 1.5.37, JUnit Jupiter 6.1.0 → 6.1.1,
  kotlinx-io-core 0.9.0 → 0.9.1. (PRs #777–#780)

## [0.33.0] - 2026-06-29

### Added

- **GRU layer (`sk.ainet.lang.nn.Gru`).** SKaiNET's first recurrent layer (issue #217): single-layer,
  unidirectional, batch-first `[B, S, D] -> [B, S, H]`, PyTorch gate order (reset, update, new). Built
  by composing existing primitives (matmul/add/sigmoid/tanh/narrow/concat) **unrolled over the static
  sequence length at trace time** — StableHLO has no loop construct, so any recurrence must unroll. It
  runs eagerly, is trainable through the standard tape, and exports to StableHLO with no dedicated
  converter. Also adds a `gru(hiddenSize) { … }` network-DSL builder. (PR #772)
- **`upsample2d` Bilinear + StableHLO export.** Adds the Bilinear forward (PyTorch coord map, 4-neighbour
  blend) and its autodiff backward, and a traceable StableHLO lowering for **both** Nearest and Bilinear
  (scale is static at trace time, so everything lowers to fixed reshape/broadcast/`dot_general` — no
  runtime index math, no `custom_call`). Unblocks export of resize/FPN-style paths. (PR #771)
- **Seven newly-differentiable ops.** `cos`, `sin`, `tril`, `gather`, `indexSelect`, `unfold`,
  `convTranspose1d` now carry `@Diff` and have backward rules (with finite-difference parity tests):
  trig for RoPE, `gather` for embedding lookup, `tril` for causal masks, the rest structural. (PR #774)
- **KSP-generated autodiff-coverage guard.** The tracing-wrapper processor now emits
  `DifferentiableTensorOpsRules.ruleNames` (the authoritative `@Diff` op set); a unit test asserts the
  execution tape's dispatch covers it, so a differentiable op can no longer ship with a backward rule
  that is never wired. `operators.json` now records `isDifferentiable` (+ optional `diffRuleName`),
  schema-validated. (PR #774)

### Fixed

- **Silent gradient drop for `elu`, `leakyRelu`, `permute`.** These were `@Diff` and had correct
  backward formulas, but had no arm in the execution tape's trace dispatch, so their gradients fell
  through to `null` and were silently discarded. Now wired (and guarded by the coverage test above);
  `permuteBackward` also fixed to decode its `axes` attribute as the traced `List<Int>`. (PR #774)
- **`layerNorm` / `rmsNorm` / `batchNorm` lower to real `stablehlo.reduce`.** The norm converters
  previously emitted non-compilable `reduce_mean` / `reduce_variance` `custom_call`s (export-only); they
  now decompose to real `stablehlo.reduce`, so all three compile and run on stock IREE (llvm-cpu). (PR #769)

### Changed

- **BREAKING: `TensorOps.sin`, `TensorOps.cos`, `TensorOps.convTranspose1d` are now abstract.** They
  previously had default `throw NotImplementedError(...)` bodies; they are abstract so the tracing
  wrapper records them (and they become differentiable/exportable). Any type implementing `TensorOps`
  directly must now override them — both bundled backends (`DefaultCpuOpsBase`, `VoidTensorOps`) already
  do. (PR #774)

## [0.32.4] - 2026-06-26

### Fixed

- **Streaming detokenization preserves word-boundary spaces (`Tokenizer.decodeToken`).** A generation
  loop that decodes one token at a time (`decode(tokenId)`) ran words together (`"the process"` →
  `"theprocess"`): the single-token path delegated to the sequence-level
  `SentencePieceTokenizer.decode(IntArray)`, whose `addSpacePrefix` leading-space strip is only
  correct once per sequence. Adds `Tokenizer.decodeToken(id)` (default = `decode(intArrayOf(id))`) and
  a `SentencePieceTokenizer` override that decodes a single token without the leading strip (llama.cpp
  `token_to_piece` semantics), plus a `decode(ids, stripLeadingSpace)` overload. Every streaming
  consumer now reconstructs spacing correctly.

## [0.32.3] - 2026-06-25

### Added

- **Graph-output pruning for export (`ComputeGraph.prunedToOutputs`).** A traced decoder surfaces
  every leaf tensor (e.g. per-layer intermediates) as a graph output, so a StableHLO/IREE export
  returns the logits plus dozens of dangling tensors — extra `func` returns and dead op subgraphs.
  Adds `OutputDesignatedGraph` (skainet-compile-dag) to override the output set by node id, and
  `ComputeGraph.prunedToOutputs(outputNodeIds)` (skainet-compile-opt) which designates those outputs
  and runs `DeadCodeEliminationPass` so only the nodes feeding them survive. Exporters can now keep
  just the logits. Adds `GraphPruningTest` (commonTest).

### Changed

- **SDPA causal mask uses a large finite fill (`-1e30`) instead of `-inf`.** The attention HLO
  converter's causal path emitted `dense<0xFF800000>` (`-inf`) for the masked-fill select; it now
  emits `-1.000000e+30`, matching `MultiHeadAttention.buildSlidingCausalMask` and avoiding a `-inf`
  splat in the IR (numerically equivalent after softmax). (`AttentionOperationsConverter`)

## [0.32.2] - 2026-06-24

### Added

- **`ExecutionContext.isRecording`.** A default-`false` `isRecording` on the lang-core
  `ExecutionContext` interface, overridden by `GraphExecutionContext` (`currentTape?.isRecording`).
  Lets modules with an eager fast-path that bypasses `ops.*` (e.g. RoPE's raw-array INTERLEAVED
  rotation) detect tracing and emit a graph-traceable `ctx.ops.*` path — so they export to StableHLO
  while keeping the fast path for eager inference — without depending on the compile-dag module.
  Backward-compatible (existing `ExecutionContext` implementations inherit the default). (PR #757)

### Changed

- **Docs:** Antora docs version-currency (dependency snippets → current release) and broken-link
  fixes across all pages (`.md` `link:` → `xref:`, dead `tensorflow.org/xla` → `openxla.org`, dead
  `rfc.md`/`bench-prd.md` references, `ainet-sk` → `SKaiNET-developers`). (PR #758)
- **Dependency:** `ch.qos.logback:logback-classic` 1.5.34 → 1.5.35. (PR #756)

## [0.32.1] - 2026-06-23

### Fixed

- **GroupNorm now compiles on stock IREE.** The 0.32.0 GroupNorm converter lowered mean/variance
  with `stablehlo.custom_call @reduce_mean` / `@reduce_variance` (mirroring LayerNorm), which
  `iree-compile` cannot lower — so a `groupNorm` module exported but failed to compile. It now emits
  real `stablehlo.reduce` (add region) + `divide`, computing variance as `E[x²] − E[x]²` (population,
  ddof=0), exactly like the `sum` / `mean` / `variance` converters. Verified end-to-end through the
  `skainet-iree-conformance` harness: `iree-compile` + `iree-run-module` + numpy validate → PASS
  (`max_abs_err = 1.2e-7`). `GroupNormConverterTest` asserts real reductions and no `custom_call`.
  (PR #754)

## [0.32.0] - 2026-06-22

### Added

- **GroupNorm StableHLO converter.** `NeuralNetOperationsConverter` now lowers `groupNorm`
  (and the `groupNormalization` / `GroupNormalization` / `group_norm` aliases) to real
  `stablehlo.*` ops instead of falling through to the "operation not supported" path. The
  lowering mirrors the LayerNorm/RMSNorm decomposition: reshape `(N, C, *spatial)` to
  `(N, G, M)`, per-group `mean` / `variance`, normalize, reshape back, and apply the optional
  per-channel `scale` / `offset`. Adds `GroupNormConverterTest` (commonTest). (PR #752)
- **SKEEP proposals docs module.** (PR #750)
- **Quantization-process explanation doc** (weights, activations, calibration). (PR #747)

### Changed

- **Dependency bumps:** `com.vanniktech.maven.publish` → 0.37.0 (PR #748),
  `com.networknt:json-schema-validator` → 3.0.5 (PR #749), kotest → 6.2.1 (PR #744),
  Gradle wrapper → 9.6.0 (PR #745), `actions/checkout` → 7 (PR #743).

## [0.31.2] - 2026-06-18

### Added

- **`RowDequantSource` + `ops.gather` row-dequant path.** Adds `RowDequantSource` (a `TensorData` marker,
  `dequantRow(rowIdx): FloatArray`) to `skainet-lang-core`, and teaches `DefaultCpuOps.gather` to use it:
  when the gathered table implements `RowDequantSource`, only the rows actually touched are dequantised
  (each unique row once, cached) instead of the generic element path — which calls `get()` (unsupported on
  such tensors) and would otherwise force a full FP32 materialise of the table. The table declares logical
  dtype `FP32`, so `gather` returns FP32 with no typing change. This lets a packed/oversized embedding (a
  Q-quantised `token_embd`) stay packed and be looked up via `ops.gather` directly — generalising the
  per-row-dequant trick out of the model layer. Adds `GatherRowDequantTest` (commonTest). (PR #741)

## [0.31.0] - 2026-06-15

### Fixed

- **`ops.transpose` now lazily handles every packed matmul dtype.** The CPU backend's 2-D transpose rewraps the packed bytes with a flipped shape (a metadata-only "lazy transpose") for the K-series (Q4_K/Q5_K/Q6_K) and Q5_0/Q5_1, but **Q8_0 and Q4_0 fell through to the generic FP32 path**, which cast the Byte-backed buffer to Float and threw `ClassCastException`. Added the `Q8_0TensorData` and `Q4_0TensorData` cases so a packed Q8_0/Q4_0 matmul weight (e.g. a model's tied Q8_0 `lm_head`) survives `linearProject`'s `matmul(x, ops.transpose(W))` and dispatches to its packed kernel instead of crashing — `ops.transpose` now covers the full `chooseQuantizedMatmulHeap` dispatch set (Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q8_0/Q4_0). Adds `transpose_preserves_every_packed_quant_type` (commonTest, jvm + linuxX64) as a regression guard. (PR #736, #737)

### Changed

- **Bumped `com.networknt:json-schema-validator` to 3.0.4.** (PR #733)

## [0.30.0] - 2026-06-13

### Added

- **First-class Q5_K packed matmul.** New `TensorEncoding.Q5_K`, `Q5_KTensorData` / `Q5_KBlockTensorData` (256-element / 176-byte super-blocks with the `qh` 5th-bit plane), and a `Q5KMatmulKernel` SPI. Implementations: scalar reference (commonMain → Kotlin/Native, JS, Wasm), JVM Panama Vector, and native-C (FFM). Wired into `DefaultCpuOps` packed-quant matmul dispatch + lazy transpose, registered via `KernelRegistry`, and added to the GGUF `StreamingGgufParametersLoader` (Q5_K + Q6_K packed branches). Q5_K weights stay packed and dequantize inside the matmul, matching the existing Q4_K/Q6_K path. (PR #734)
- **ARM NEON kernels for the native CPU backend.** Hand-written NEON paths for `fp32`, `q8_0`, `q4k`, and `q5k` matmul (shared `skainet_simd.h`), behind `#if __ARM_NEON` so x86 keeps its `-O3 -ffast-math` auto-vectorized scalar path. The native CMake build adds an aarch64 branch (`-march=armv8.2-a+fp16+dotprod`; no `+i8mm` — Cortex-A55 lacks it) and an opt-in `-PcrossArm64` cross-compile with a toolchain file. (PR #734)
- **Kotlin/Native consumption of the C kernels via cinterop.** `skainet-backend-native-cpu` now builds a static archive (`libskainet_kernels.a`) alongside the shared lib and adds `linuxX64` + `linuxArm64` targets with a cinterop `.def`, shared `nativeMain` `NativeKn*MatmulKernel` wrappers, and a `NativeKnKernelProvider` (+ `installNativeKernels()`). On-device Kotlin/Native binaries can now reach the same hand-tuned C/NEON kernels the JVM uses via FFM. (PR #734)

## [0.29.1] - 2026-06-09

### Fixed

- **`sk.ainet.core:skainet-compile-minerva` is now published to Maven Central.** The new Minerva export module (shipped in 0.29.0) applies the publish plugin and was auto-included in the BOM, but it lacked the per-module `gradle.properties` (`POM_ARTIFACT_ID` / `POM_NAME`) that every other published module carries, so its publication had no POM name and never made it to Maven Central. Added the module's `gradle.properties`; the artifact now publishes alongside the rest of the engine.

## [0.29.0] - 2026-06-09

### Added

- **Minerva secure-MCU export module.** A new export pipeline that takes a SKaiNET model all the way to a secure microcontroller project bundle, built up in phases:
  - **Shared graph-export contracts.** A backend-agnostic export contract layer (`feat(export)`), with a StableHLO graph-export adapter that exposes the existing HLO path through those contracts. (#697, #698, #702)
  - **Module API scaffold.** The Minerva export module's public API surface. (#700)
  - **Phase-one graph-compatibility validation.** Validates that a graph is exportable before any lowering work begins. (#701)
  - **IR lowering + npz compiler input.** Compatible graphs lower to Minerva IR (#704) and emit an `.npz` compiler input (#706).
  - **Compiler packager + host verification.** A packager flow that drives libminerva packaging, plus a host-verification flow and runtime-verification profile that prove the exported bundle on the host before it ships. (#706, #712, #714, #716, #717, #721, #725)
  - **Manifest fingerprinting.** Generated manifest artifacts are fingerprinted so bundle contents are tamper-evident. (#724)
  - **Runnable sample + examples + docs.** A runnable sample task and runner, secure MCU export examples, an ONNX export workflow, getting-started / explanation pages, and model-source guidance. (#707, #712, #719, #725)
- **Packed-quant matmul kernels with Kotlin/Native parity.** Q5_0, Q5_1, Q4_K, and Q6_K gain matmul support across the provider stack:
  - **commonMain scalar kernels + SPI** for Q5_1/Q5_0/Q4_K/Q6_K, giving Kotlin/Native parity with the JVM path. (#710, #711)
  - **Packed-quant matmul dispatch in `DefaultCpuOpsBase`** so the packed-quant path is selected on Native, not just JVM. (#709, #711)
  - **Panama Vector (JVM SIMD) kernels** for Q5_1/Q5_0 (#709) and Q6_K, with Q6_K routed via the `KernelRegistry`. (#715, #720)
  - **Packed Q5_1/Q5_0 matmul kernels + lazy transpose** on the CPU backend. (#709)

### Changed

- **Kernel × platform support matrix is auto-generated and CI-gated.** The kernel/platform support matrix is now rendered through the build-logic → Antora pipeline (the same pipeline as the ops docs) from a CI-gated source, so it can't drift from the code. (#716, #724)

### Docs

- Refreshed the architecture kernel-provider section (native FFM ships; link matrix). (#726)
- Eager-execution backends & kernels mindmap, refreshed after Panama Q6_K. (#720, #723)

### Tests

- Hardened CI browser tests against launch flakiness under `allTests` (Karma) and raised the Mocha timeout 10s → 60s for the micrograd demo. (#703, #705)

### Dependencies

- Bumped `io.github.optimumcode:json-schema-validator` to 0.5.5. (#713)

## [0.28.1] - 2026-06-06

### Fixed

- **DAG-DSL StableHLO export now compiles end-to-end with IREE for the full conformance suite (7/7 models, 27/27 ops).** Shape-changing ops declared a result/return type inferred from operand-0 instead of the op's real output, so `iree-compile` rejected the modules (*"inferred shape … is incompatible with return type"*). `DagBuilder.inferDagOutputSpecs` now computes the correct output spec for:
  - **`reshape`/`view`** — reads the target shape from the op's `newShape` parameter (a `Shape`, which the converter's `as? List<Int>` had missed). (#673, PR #674)
  - **`matmul`/`dot`/`mm`/`bmm`** — `(…, M, K) @ (…, K, N) → (…, M, N)` instead of echoing operand-0. (#673, PR #674)
  - **`concatenate`** — the corrected summed-axis extent propagates to the consumers and the `func.func` return type, not just the op line. (#673, PR #674)
  - **`conv1d`** — windowed `(N, Cout, Lout)`; `conv2d` already inferred via `Conv2dOperation`, but `conv1d` was a `GenericOperation`. (#675, PR #676)
  - **`gather`** — `table[:axis] ⊕ indices.shape ⊕ table[axis+1:]`. (#675, PR #676)
  - **`maxpool2d`/`avgpool2d`** — windowed `(N, C, Hout, Wout)`. (#675, PR #676)
  - **`flatten`** — collapses `[startDim..endDim]` while preserving the leading batch dim (it was collapsing everything to rank-1, breaking the dense layer in mnist-cnn). (#675, PR #676)
- **`reduce_window` is emitted in IREE's parseable generic region form.** Pooling previously used the pretty `… applies <op> over window …` form, which IREE rejects (*"has no custom assembly form"*). Now emits `"stablehlo.reduce_window"(…) ({ ^bb0(…): … })` with full NCHW-rank window attributes; average pooling's divisor is splatted to the output type (was a scalar-vs-tensor mismatch). (#675, PR #676)
- **`MlirValidator` understands region block arguments.** It now registers `^bb0(%a, %b)` block-argument SSA definitions and every `%x =` result on a line, so single-line region ops (e.g. `reduce_window`) validate. (PR #676)

### Changed

- Regenerated the JVM binary-compatibility baselines (`apiDump`) to match the public API exposed since 0.27.0 (`AttentionOperationsConverter`, multi-output port helpers, `KClass` dtype constructors).

## [0.28.0] - 2026-06-06

### Fixed

- **`reshape` whose target shape lives only in an operation parameter now lowers.** `ShapeOperationsConverter.convertReshape` previously depended on a declared output `TensorSpec`; a graph that carried the target only in the op's `outputShape` / `shape` / `newShape` parameter produced an empty/untyped module. It now reads the parameter and synthesizes a typed `stablehlo.reshape` result. (Issue #666, PR #670)
- **Multi-input `concatenate` sums the operands' extents on the concatenated axis.** `convertConcat` echoed operand-0's extent into the result type, so e.g. concatenating `1×1×8×8 + 1×4×8×8 + 1×1×8×8` on dim 1 emitted `tensor<1x1x8x8xf32>` instead of `tensor<1x6x8x8xf32>`. The result type now sums the axis across all operands. (Issue #667, PR #670)
- **StableHLO DSL export for constants and reductions.** DAG constants are inlined (baked) into the emitted module rather than externalized as function arguments, and a reduction drops the reduced dimension. (Issue #663, PR #664)
- **`HloGenerator` forward-pass tracing records ops.** The sample input is bound to the tape execution context and external inputs are synthesized (`toComputeGraph(synthesizeExternalInputs = true, …)`), so tracing a `Model` emits real StableHLO ops instead of a structure-only module. (Issue #668)

### Added

- **Non-JVM image runtime support.** Image and data-transform modules are scoped to their supported KMP targets, with a non-JVM image runtime implementation so the image/data-transform APIs build honestly across targets. (PR #671)

## [0.27.0] - 2026-06-04

### Added

- **Full gemma3 network lowers to StableHLO with zero gaps.** A batch of new core converters closes every remaining op gap on the Kotlin DSL → MLIR StableHLO path, so a complete gemma3 graph traces and lowers end-to-end (verified by `GemmaTraceTest` over the composite build: 140 nodes → 255 lines, 0 unsupported, 0 arity errors):
  - **`scaledDotProductAttention` converter** (`AttentionOperationsConverter`) — lowers the atomic SDPA op to the standard StableHLO subgraph: `scores = Q·Kᵀ` (`dot_general`, contract `head_dim`), `* scale` (arg or `1/sqrt(head_dim)`), numerically stable softmax over key length, `out = attn·V`. Batched `[..,S,D]` with all leading dims as batching dims. SDPA is a core `TensorOps` op, so its converter lives in core.
  - **Causal mask for SDPA** — when the node's `causal` attr is set, emits an additive `-inf` mask before softmax (`iota`/`compare GE`/`select`) so each query attends only to keys at or before it. Validated EXACT against a NumPy causal reference and accepted by `iree-compile`.
  - **Explicit SDPA mask operand** — `AttentionOperationsConverter` now consumes `operands[3]` (the additive mask), broadcasting it trailing-aligned to the scores shape before softmax. Fixes gemma sliding-window layers (`causal=false` + explicit causal+window mask) that previously exported unmasked and attended to future tokens. (PR #661)
  - **`permute` + `narrow` converters** — `permute` registered as an arbitrary-axis alias routed to the existing transpose path; `narrow` slicing support.
  - **Multi-output converter support + `split` converter** — per-`(nodeId, outputPort)` SSA naming in `ConversionContext`, operand resolution that walks incoming edges by `destinationInputIndex` and resolves each by the edge's `sourceOutputIndex`, and `split`/`chunk` lowering to N `stablehlo.slice` ops each registered on its own output port (lowers the RoPE `split` gap).
- **Boxing-free `FloatArray` weight externalization for `.irpa` baking.** `finalize()` now stores resolved weights as the primitive `FloatArray` instead of `.toList()` (boxing a real LLM weight — e.g. a 262153×640 embedding → ~2.7 GB `List<Float>` — OOMed the trace). `ConstantOperationsConverter` externalizes `FloatArray` directly (`floatArrayToLittleEndianBytes` + `tryMaterializeExternalFloats`, inlining small/`InlineAlways` tensors via `asList()`), and `IrpaWriter` writes byte ranges in one shot. With this, the real Gemma-270M function bakes: 1 func arg (tokens) + 360 weights externalized to `util.global #flow.parameter.named`.
- **DSL prescribes element dtype for placeholder weights.** The DSL can now specify the element dtype for placeholder weights during tracing.
- **Numerical validation harness for SDPA lowering.** Dumps a small `scaledDotProductAttention` StableHLO graph; `iree-compile` + `iree-run-module` output matches a NumPy reference exactly to 5 decimals, confirming the attention converter is numerically correct, not just structurally valid.

### Fixed

- **IREE-valid StableHLO syntax — full gemma3 compiles to `vmfb`.** Aligned converter emission to what `iree-compile`'s StableHLO parser accepts (verified by compiling the full gemma3 graph end-to-end): `gather` uses the generic MLIR form, `slice`/`narrow`/`split` use the canonical bracket form via a shared `sliceLine()` helper, `concatenate` emits the full functional type, and batch matmul derives batch dims as `min(lhsRank,rhsRank)-2` (fixes 3D-activation @ 2D-weight Linear projections). Result: SKaiNET gemma3 DSL → StableHLO → `iree-compile` (llvm-cpu; +neon aarch64) → `vmfb` for both host x64 and aarch64 targets.
- **`VoidTensorOps.gather` output shape for multi-dim indices.** The void/tracing gather collapsed the gathered axis to `indices.shape[0]`, so a `[vocab,emb]` table with `[batch,seq]` indices traced to `[batch,emb]` instead of `[batch,seq,emb]` (breaking the embedding's downstream reshape during weight-free tracing). Now replaces the axis with the full indices shape, matching `DefaultCpuOps.gather`, unblocking tracing of full transformer (gemma3) graphs.

## [0.26.0] - 2026-05-30

### Added

- **Q4_0 promoted to a first-class quantized format.** The older GGML 4-bit format (18 bytes / 32 elements) was previously a JVM/MemSegment-only, GGUF-only side-path; it is now wired across the full provider stack mirroring Q8_0 / Q4_K:
  - commonMain heap `Q4_0TensorData` / `Q4_0BlockTensorData` (+ `TensorEncoding.Q4_0`) so any loader can produce it and non-JVM targets can use it.
  - `Q4_0MatmulKernel` SPI + `KernelProvider.matmulQ4_0()`, with **scalar** (commonMain), **Panama Vector** (JVM SIMD), and **native FFM** (`skainet_q4_0_matmul`) implementations selected via `KernelRegistry.bestAvailable()` (native → Panama → scalar). `DefaultCpuOpsJvm.chooseQuantizedMatmul` gains an `is Q4_0TensorData` branch.
  - `Q4_0Quantizer` (FP32 → Q4_0) — the produce side was missing, so dense weights from any source (SafeTensors / JSON / in-memory) can now be quantized to canonical ggml Q4_0 without going through GGUF.
  - All Q4_0 paths use the canonical ggml **split** nibble layout (low nibbles → elements 0..15, high → 16..31, `(code - 8) * d`). (PRs #648, #649, #650, #651)
- **`tanh` as a first-class `TensorOps` activation primitive.** Promotes `tanh` from a default `NotImplementedError` stub to a fully wired `@Diff @ActivationDsl` primitive, eliminating the `2*sigmoid(2x)-1` polyfill that downstream consumers were forced to re-derive. Wires the standard six-layer pattern: `TensorOps` interface, `TanhOperation` class, `Tensor.tanh()` extension, CPU backend, recording decorator, and autograd backward (`1 - output^2`). A Karpathy micrograd `demo.ipynb` port lands as an end-to-end training test (moons dataset, `[2,16,16,1]` tanh-MLP, MSE + SGD, held-out accuracy) exercising the primitive through the full DSL + training stack. (Issue #630, PR #631)
- **CPU tensor `convert` op.** Implements the dtype-conversion operation on the CPU backend. (PR #636)

### Changed

- **Recording decorator uses the current recording-stop API internally.** Aligns the internal call site with the current recording API surface. (PR #640)

### Fixed

- **Q4_0 MemSegment matmul layout.** The pre-existing JVM MemSegment Q4_0 kernel (`JvmQuantizedVectorKernels.dotQ4_0BlockMemSeg`) and `Q4MemorySegmentTensorData` used an *interleaved* nibble layout that did not match real GGUF Q4_0 weights (a latent correctness bug; the path was unverified and had no in-repo callers). Reconciled to the canonical split layout so it now agrees with the heap type, the SPI kernels, and `DequantOps.dequantQ4_0FromBytes`. (PR #649)

### Tests

- **Ignored common tests made portable across KMP targets** via the shared `@Ignore` annotation, so the same skip applies consistently on every platform. (PR #638)
- **Ignored-test clarity and BatchNorm coverage.** Clarifies why each ignored test is ignored and enables previously-disabled BatchNorm coverage. (PR #634)

### Build

- **Gradle build-hygiene warnings fixed.** (PR #633)

### CI

- **Feature-PR workflow trigger scope narrowed** to avoid duplicate workflow runs on feature PRs. (PR #645)

### API

- **Resynced binary-compatibility-validator baselines** to current source (the committed `.api` dumps had drifted). (PR #647)

## [0.25.0] - 2026-05-25

### Added

- **BF16 matmul end-to-end.** New `Bf16TensorData` + `Bf16DenseTensorData` (PR #610), opt-in SafeTensors loader policy to keep BF16 native through the loader chain (PR #612), and `DefaultCpuOpsJvm` BF16 dispatch wired against `Bf16TensorData` (PR #614). The matmul kernel itself ships as `Bf16MatmulKernel` with scalar, Panama, and native implementations registered with the `KernelRegistry` SPI (PR #605).
- **Q8_0 matmul end-to-end.** `Q8_0MatmulKernel` with scalar, Panama, and native implementations (PR #606); `DefaultCpuOpsJvm.chooseQuantizedMatmul` now resolves through the `KernelRegistry` SPI so the best-available Q8_0 kernel wins automatically (PR #608).
- **Autograd completeness for `pow`, `log`, and conv/pool/upsample/split.** New `pow` / `powScalar` ops plus a `PowSpecializationPass` (Tier A of #617), `log` / `log2` / `log10` ops (Tier B), backward formulas filled in for `pow` / `log` with the matching dispatch arms (Tier C partial), and the remaining conv / pool / upsample / split backward formulas (Tier C). End-to-end CNN training-step test (Tier D) pins the contract. (PR #618)
- **Hybrid adaptive DSL with optional dtype constraints — RFC implementation.** `DTypeConstraintResolutionPass` registered in the pipeline (W7), a `dtypePolicy(...)` extension on `DagBuilder` (W6), `StreamingGgufParametersLoader.withPolicy(DTypePolicy)` (W0c), a typed `ResolvedComputeGraph` view (W8), and a `toStableHlo(ResolvedComputeGraph)` overload (W9). (Issue #615, PR #616)
- **`@DarcValidated` annotation for operator documentation.** New `sk.ainet.lang.ops.DarcValidated` annotation in `skainet-lang-ksp-annotations`; the KSP `OperatorDocProcessor` threads its values through `operators.json`, and the doc generator renders a `✅ / ⚠ / ✖` badge above each function's signature plus a `Validated` column on the operator coverage matrix. `matmul` is annotated as the worked example. The Antora `Contributing` section gains a dedicated `darc-workflow.adoc` page that defines the workflow and the criteria for setting the annotation; `.github/ISSUE_TEMPLATE/darc_feature_request.md` was aligned (`DEFINE` → `DOCUMENT`, `CONTRIBUTE` → `CODE`). (Issue #627, PR #628)
- **SentencePiece special-token splitter.** New `SpecialTokenSplitter` decorator in `skainet-io-core` plus fixes for SentencePiece HF JSON gaps that previously misrouted control tokens. (PR #595)

### Changed

- **`operator-doc-schema-v1.json` widened to match what the processor actually emits.** Added the `composite` modality, the `inherited` backend status, `version: "unknown"` (mirroring the existing `commit` handling), and the `description` note type. The optional `validated` / `validatedBy` / `validatedOn` / `validatedCommit` / `referencesChecked` fields were added in support of `@DarcValidated`. `validateOperatorSchema` goes from `0/4 valid` to `4/4 valid`. (PR #628)

### Fixed

- **`getInputNodes` ordering.** Now ordered by `destinationInputIndex` so DAG consumers see operands in the right slot. (Issue #620, PR #622)

### Documentation

- **DARC workflow contributor page** (`contributing/darc-workflow.adoc`) — authoritative in-repo definition of Document / Assess / Research / Code, with the operator-doc specialisation. The Antora docs site is now declared the authoritative source over the GitHub wiki. (PR #628)
- **SIMD kernels deep-dive + arc42 architecture page.** How FP32 and quantized Panama Vector kernels are built; how to read the matmul benchmark; the priority-100 native FFM provider plan. (PR #623)
- **Nav split: Using SKaiNET vs Contributing.** The left nav now separates the consumer-facing Tutorials / How-to / Reference / Explanation tree from the maintainer-facing Contributing tree, and Java-specific pages are annotated. (PR #619)
- **Canonical five-minute start path.** New tutorial path that gets a reader from zero to a working SKaiNET call in five minutes; deliberately Kotlin-first to match the framework's primary surface. (PR #624, plus follow-up "keep the start path Kotlin-first")
- **Architecture goal in the README.** Single paragraph stating what SKaiNET is optimising for, so readers landing on the README know the framework's centre of gravity. (PR #625)
- **`native-ffm-plan.adoc` removed from the published docs.** The page read as a PRD/issue, not user-facing reference; content is preserved as an untracked draft for promotion to a real issue. The nine incoming xrefs across six pages were surgically rewritten. (PR #628)

### Dependencies

- Bump `androidGradlePlugin` to 9.2.1 (PR #597).
- Bump `org.jetbrains.kotlinx:kotlinx-benchmark-runtime` to 0.4.17 (PR #599).
- Bump `org.jetbrains.kotlinx:kotlinx-coroutines-core` to 1.11.0 (PR #600).
- Bump Gradle wrapper to 9.5.1 (PR #601).
- Bump `io.ktor:ktor-client-core` to 3.5.0 (PR #602).
- Bump `org.junit.jupiter:junit-jupiter` to 6.1.0 (PR #621).

## [0.23.0] - 2026-05-02

### Added

- **`TensorDataFactory.placeholder(shape, dtype)`** — returns a `TensorData` whose underlying primitive array materializes lazily on first read, instead of allocating a `FloatArray(shape.volume)` eagerly. The default interface implementation falls back to `zeros`, preserving behavior for any custom factory; `DenseTensorDataFactory` overrides with `LazyZeroFloatArrayTensorData` / `LazyZeroIntArrayTensorData`. `ExecutionContext.placeholder(...)` exposes the same path at the `Tensor` level. (PR #588)
- **`PosixPreadRandomAccessSource` for Kotlin/Native** — new public class in `skainet-io-core`'s `nativeMain` source set wrapping POSIX `pread(2)`. `pread` is positional and atomic, so concurrent reads from different positions are safe without locking. Companion `open(path)` returns `null` on open/stat failure to match the JVM `JvmRandomAccessSource.open(...)` behaviour, letting callers cleanly fall back to the legacy sequential reader if needed. Covers `macosArm64`, `linuxX64`, `linuxArm64`, `iosArm64`, `iosSimulatorArm64` — every target in the default `nativeMain` source set on this module. 11 `nativeTest` cases pin the contract (size, partial reads, offset/length variants, EOF/argument validation, idempotent close, missing-file null return). (PR #591)

### Fixed

- **Kotlin/Native consumers couldn't load GGUFs larger than ~2 GiB** — `sk.ainet.io.gguf.createRandomAccessSource(filePath)` on the native target was a placeholder `actual fun … = null`, forcing every K/N caller (`StreamingGGUFReader.open(...)` via the gguf-specific factory, every `*NetworkLoader.fromGguf(...)` path, `LlamaWeightLoader`) to fall through to the legacy reader, which slurps the entire file into a single `ByteArray`. Kotlin arrays cap at `Int.MAX_VALUE` bytes (~2 GiB), so any GGUF over ~1.9 GiB threw `IllegalStateException: Can't create an array of size 2147483648`. Practical impact: macOS / Linux / iOS native builds couldn't open Q8 models above ~1B parameters or Q4 models above ~3B — the JVM target had no such cap because `JvmRandomAccessSource` was already implemented. The `skainet-io-gguf` factory's native actual now delegates to the new `PosixPreadRandomAccessSource` (see *Added* above) and returns the same `null` sentinel on open/stat failure, so existing fall-back code paths remain valid. Verified on macOS arm64 against `Qwen3-1.7B-Q8_0.gguf` (~1.8 GiB), which previously OOMed at construction time. (Issue #589, PR #591)
- **DSL eagerly allocated zero tensors for every Linear / Conv1d / Conv2d, OOMing real-model loaders** — `NetworkBuilder.kt`'s `createLinear`, `DenseImpl`, `Conv1dImpl`, and `Conv2dImpl` paths called `tensorDataFactory.zeros<T, V>(shape, kClass)` eagerly to satisfy each module's constructor whenever the user had not provided initial weights or bias. Downstream loaders always build the network first and only then substitute weights via `WeightMapper.applyWeights`, so the eager zeros were always immediately discarded — but they determined the JVM's peak heap footprint. For `unsloth/Apertus-8B-Instruct-2509-GGUF` (Q4_K_S, 4.7 GB on disk) that was ~27 GB of FP32 zeros allocated and thrown away. Switched every eager-init call site to the new `placeholder(...)` API; the lazy fires only if a caller actually reads the tensor, which never happens on the substitution path because `parameter.value =` swaps the entire `Tensor`. Verified against the real Apertus-8B Q4_K_S GGUF: `ApertusNetworkLoader.fromGguf().load<FP32, Float>(ctx)` now succeeds in 12 GB heap (previously OOMed at 12 GB), constructs all 35 top-level modules in 13 s. Same fix benefits Gemma / Llama / Qwen / Voxtral DSL paths transparently. (Issue #587, PR #588)

## [0.22.2] - 2026-05-02

### Fixed

- **`skainet-bom` published at the wrong Maven coordinates** — the umbrella BOM was being emitted as `sk.ainet.core:skainet-bom` because the engine-wide `GROUP=sk.ainet.core` from the root `gradle.properties` clobbered the per-module `group = "sk.ainet"` override picked up by `vanniktech.maven.publish`. Downstream BOMs (e.g. `sk.ainet.transformers:skainet-transformers-bom`) import this with `<groupId>sk.ainet</groupId>`, so they were unresolvable from a fresh `mavenCentral()`-only project. Fix uses vanniktech's explicit `mavenPublishing { coordinates("sk.ainet", "skainet-bom", VERSION_NAME) }` so the BOM publishes at `sk.ainet:skainet-bom:0.22.2`. `validate-published-poms.sh` extended to assert the BOM landed at the expected path so the regression cannot ship again. (Issue #584)
- **`GgufModelMetadata` silently dropped `UInt`/`ULong` numeric fields** — modern GGUFs (recent llama.cpp converters) store dimensions and counts as `uint32`, which the reader preserves as Kotlin `UInt`. Kotlin's unsigned types do **not** extend `kotlin.Number`, so the previous private `(value as? Number)?.toInt()` helper returned `null` for every `UInt`/`ULong` field. Result: `contextLength`, `embeddingLength`, `layerCount`, `headCount`, `vocabSize` (fallback), `bosTokenId`, and `eosTokenId` all came back `null` on real-world GGUFs and downstream loaders fell back to defaults (e.g. `blockCount=0` → zero-layer transformer). New public file `GgufFieldAccessors.kt` exposes `Map<String, Any?>` extensions (`getInt`/`getLong`/`getString`/`getIntList`/`getStringList`) covering every signed and unsigned integer type the reader can emit, plus the matching primitive arrays for the list variant. `GgufModelMetadata.from()` now routes through these public accessors; the buggy private helpers are deleted. New `GgufModelMetadataUnsignedTest` pins the contract. Non-breaking — only adds public API and fixes existing methods to return correct values. (Issue #585)

## [0.22.1] - 2026-04-30

### Added

- **`StreamingShardedSafeTensorsReader.loadTensorStorageMapped`** — by-name and by-`ShardedTensorInfo` overloads that mirror the existing single-file `StreamingSafeTensorsReader.loadTensorStorageMapped(tensor, filePath)`. Both return a `TensorStorage` whose `BufferHandle.FileBacked` references the resolved shard file's tensor byte range, enabling zero-copy / memory-mapped reads of tensors that exceed the 2 GB JVM `ByteArray` limit. The new methods delegate internally to the per-shard reader; callers don't need to know which physical shard contains a given tensor. Unblocks downstream consumers (e.g. SKaiNET-transformers' Gemma 4 PLE token-embedding table at ~4.7 GB BF16 on E2B) that previously rolled their own `FileChannel.map`. (PR #582)

## [0.22.0] - 2026-04-30

### Added

#### Native (FFM) CPU kernel provider — M5 milestone closed

This release closes milestone M5 of the JVM inference performance roadmap with a priority-100 native kernel provider that wraps a bundled C shared library via Java's Foreign Function & Memory API. Plugs into the existing `KernelProvider` SPI so `KernelRegistry.bestAvailable()` automatically routes Q4_K and FP32 matmul through native when the lib loads, falling back cleanly to the priority-50 Panama Vector kernels otherwise.

- **`skainet-backend-native-cpu` module** — new JVM-only KMP module wrapping a CMake-built shared library (`libskainet_kernels.{so,dylib,dll}`). Bundled into the JAR resources at `native/<os>-<arch>/`, extracted at runtime to a process-scoped temp dir, loaded via `System.load`, and accessed via `Linker.nativeLinker().downcallHandle(...)`. ServiceLoader auto-registers `NativeKernelProviderFactory` via `META-INF/services/sk.ainet.backend.api.kernel.KernelProvider`. (PR #571)
- **Native Q4_K matmul** — single-source scalar C kernel (`-O3 -ffast-math -funroll-loops`); the inner 32-iteration loop auto-vectorizes cleanly into `vfmadd231ps` (AVX2) / `fmla` (NEON). Mirrors `PanamaVectorQ4KMatmulKernel` byte-for-byte on the canonical ggml super-block layout (256 elements / 144 bytes, FP16 d/dMin, 12-byte `get_scale_min_k4` packed sub-scales, 128 bytes of strided 4-bit codes, lazy-`dmin` accumulation). Microbench (Linux x86_64, JDK 21.0.10): **5.87× / 4.71× / 4.17× faster than Panama Vector at 1024² / 2048² / 4096² Q4_K matmul shapes** — single-threaded native beating Panama's `parallelChunks` multi-threaded path on every measured shape. Numerical parity vs Panama within `1e-4` relative tolerance. (PR #572)
- **`Q4KMemSegMatmulKernel` SPI sibling + zero-copy native variant** — JVM-only sibling kernel interface in `skainet-backend-api/jvmMain` taking weights as `MemorySegment` instead of `ByteArray`, plus a JVM-only `MemSegKernelProvider` provider interface that providers can implement alongside `KernelProvider` for the smart-cast lookup pattern at the call site. Reuses the same C symbol as the heap-input kernel — the bytes just don't round-trip through the JVM heap. **+20% wall-clock at 4096²** vs the heap-copy path (9 MB weight transfer eliminated); noise-level at smaller shapes. Bit-identical output to the heap variant. (PR #573)
- **Cross-arch CI matrix** — new `.github/workflows/native-cpu-multiarch.yml` builds and tests the native module on `ubuntu-latest`, `macos-14` (Apple Silicon), and `windows-latest` for every push/PR that touches the native module. Catches portability regressions (linker, alignment, compiler-specific syntax) at PR time rather than after release. C portability tightened: `SKAINET_RESTRICT` macro maps to `__restrict__` on GCC/Clang and `__restrict` on MSVC; CMake grows an MSVC compile-flag branch (`/O2 /fp:fast /W3`) alongside the existing GCC/Clang one. Linux ARM64 was attempted but Kotlin/Native plugin 2.3.21 doesn't support `linux aarch64` as a HOST target ("Unknown host target") — left out for now. (PRs #574, #577)
- **Native FP32 SGEMM** — row-major `C(m,n) = A(m,k) * B(k,n)` with stride support, i-p-j outer-product order so the inner `c[j] += a*b[j]` loop streams two contiguous arrays and auto-vectorizes into FMA. Wired into the existing `matmulFp32()` SPI accessor. Microbench at 256³ / 512³ / 1024³: **1.77× / 1.58× / 1.55× faster than `PanamaVectorMatmulKernel`**. The narrower margin vs Q4_K reflects Panama's already-polished FP32 path (tile-blocking + B-pack + `parallelChunks`); native still wins on every measured shape. Numerical parity within `1e-5 * k` relative tolerance. (PR #575)
- **Multi-arch fat JAR publishing** — `.github/workflows/publish.yml` extended to a two-phase flow: a matrix `build-native` job builds `libskainet_kernels` on each supported host (linux-x86_64, macos-arm64, windows-x86_64), and the `publish` job downloads all three artifacts, stages them into the native module's resources tree, and publishes with every supported arch bundled. Consumers on any of the three arches get a working native path out of the box — no manual side-loading.

#### Module + publishing infrastructure

- **`skainet-backend-native-cpu` registered in BOM** — `skainet-bom` now constrains the new module alongside `skainet-backend-api` and `skainet-backend-cpu`. Consumers depending on the BOM get a constrained version without a separate pin. (PR #576)
- **Publishing config wired** — `vanniktech.mavenPublish` plugin + per-module `gradle.properties` (POM_ARTIFACT_ID + POM_NAME) on the new module. Composite-build consumers (e.g. SKaiNET-transformers via `includeBuild`) substitute the published coordinates with the local project ref through the same path every other SKaiNET module uses. (PR #576)

### Documentation

- **`NativeKernelProvider` consumption kdoc** — covers two gotchas downstream consumers hit on first wiring: (1) the module is JVM-only (FFM has no Native/JS/Wasm equivalents) so KMP consumers must add the dep to `jvmMain.dependencies`, never `commonMain`; (2) `com.gradleup.shadow:9.4.x` `mergeServiceFiles()` silently drops the `NativeKernelProviderFactory` entry when both `skainet-backend-cpu` and `skainet-backend-native-cpu` are on a shadow JAR's classpath — workaround pointer to the `kllama-cli` `doLast` fix in SKaiNET-transformers PR #88. (PR #579)
- **`docs/.../perf/native-ffm-plan.adoc`** — design baseline for the native FFM provider (recovered from the 0.21.0-cycle PRD that was dropped from the repo root and rehomed as asciidoc). Documents module layout, FFM binding pattern, staged delivery, success metrics, and risks.

### Limitations

- **Linux ARM64 native lib is not in the published JAR.** Kotlin/Native plugin 2.3.21 doesn't support `linux aarch64` as a HOST target on the runners GitHub provides, so the cross-arch CI matrix excludes it. Linux ARM64 consumers (Raspberry Pi, AWS Graviton) cleanly fall back to the priority-50 Panama Vector provider — no functional regression, just no native speedup. Re-add when either the Kotlin/Native plugin gains the host or a self-hosted ARM64 runner is wired in.
- **Shadow-jar consumers** using `com.gradleup.shadow:9.4.x` still need a `doLast` workaround to merge the `META-INF/services/sk.ainet.backend.api.kernel.KernelProvider` entries — see SKaiNET-transformers PR #88's `kllama-cli`/`skainet-cli` fix for the canonical implementation. Spring Boot apps consuming via Maven (BOOT-INF/lib/) are unaffected.

## [0.21.0] - 2026-04-28

### Added

#### CPU kernel SPI (M5 — JVM Vector half complete)

This release lands the JVM Vector half of milestone M5 from the JVM inference performance roadmap — a pluggable kernel SPI parallel to `BackendProvider`, plus a Panama Vector provider that matches or beats the prior production path on every shape we measure. A native (FFM) priority-100 provider closing the milestone metric is deferred.

- **`KernelProvider` SPI** — `skainet-backend-api` now exposes a `KernelProvider` interface with `name`, `priority`, `isAvailable()`, and per-kernel accessors (`matmulFp32()`, `matmulQ4K()`). `KernelRegistry` does priority-ordered `bestAvailable()` lookup; a JVM-only `KernelServiceLoader.installAll()` auto-discovers providers via `META-INF/services/sk.ainet.backend.api.kernel.KernelProvider`. Manual `register(...)` still works for tests and non-JVM platforms. (PRs #554, #559)
- **`Fp32MatmulKernel` + `PanamaVectorMatmulKernel`** — JDK Vector API implementation using `FloatVector.SPECIES_PREFERRED` + `fma` + `reduceLanes`, cache-blocked with 8×8×128 tiles. `KernelMatmulBench` measures **8.61× / 8.62× / 10.83×** speedup over scalar at 256/512/1024 (JDK 21.0.10, M-series macOS). Within JMH noise of — and often slightly faster than — the prior `JvmVectorKernels.matmulFloatBlocked` production path, so routing introduced no regression. (PRs #557, #558, #560)
- **Production matmul routes through `KernelRegistry`** — `DefaultCpuOpsJvm.matmul` now resolves the FP32 kernel via `KernelRegistry.bestAvailable()` instead of calling `JvmVectorKernels.matmulFloat*` directly. Production `MatmulBench` numbers post-routing match pre-routing within JMH noise. (PR #561)
- **`Q4KMatmulKernel` SPI + SIMD-fused Panama implementation** — Sibling kernel interface in `skainet-backend-api/commonMain`, `KernelProvider.matmulQ4K()` accessor (default-`null` for backwards compat). `PanamaVectorQ4KMatmulKernel` fuses Q4_K dequant inline with the FMA accumulator: a single `ByteVector` load feeds both lo and hi sub-block accumulators per qs slab via AND/LSHR nibble extract → `castShape(B2F)` → FMA, with the lazy-`dmin` correction (`acc += scale·codeSum − offset·inputSum` once per sub-block). `QuantizedMatmulBench` measures 0.07/0.15/0.46 ms at 1024×1024 / 4096×1024 / 4096×4096 (≈30/55/73 GFLOPS — same throughput regime as the FP32 SIMD kernel, meaning fused dequant adds essentially zero cost on top of the FMA). `DefaultCpuOpsJvm.chooseQuantizedMatmul`'s `Q4_KTensorData` branch routes through the SPI with a fall-through to the legacy kernel when no provider resolves. (PR #562)
- **Q4_K MemSeg SIMD** — Same fused-pipeline algorithm applied inline to `JvmQuantizedVectorKernels.matmulF32Q4_KMemSeg` (the path mmap'd weights take). `ByteVector.fromMemorySegment` instead of `ByteVector.fromArray` — no heap copy. (PR #563)
- **Q6_K SIMD dequant** — `dequantQ6_KBlock` replaces its scalar 32-iteration loop with a `ByteVector`-based ql + qh extraction pipeline: per `floatStep`-wide chunk of `l`, loads ql + qh slices, assembles `q1..q4 = (ql nibble) | ((qh slice) << 4) − 32` per lane, multiplies by per-sub-block `d·scale`, stores to four 32-element regions of the scratch FloatArray. (PR #564)
- **Q4_0 partial SIMD** — `dotQ4_0BlockMemSeg` two-stage pattern: scalar byte-pair unpack into a caller-supplied scratch FloatArray (16 byte loads, two nibbles each — half the byte traffic) followed by a `FloatVector` FMA reduction. Closes the last fully-scalar quantized kernel; every quantized format in `JvmQuantizedVectorKernels` (Q4_0, Q4_K, Q4_K MemSeg, Q6_K, Q8_0) is now SIMD'd to some degree. (PR #565)

#### Other

- **`ScratchPool` SPI** — Runtime workspace allocation for transient tensor scratch buffers. Per-runtime size-classed slabs, scoped acquire/release. Closes the framework-side primitive for milestone M1 of the JVM perf roadmap. (PR #550)
- **`TensorOps.permute(axes)`** — Arbitrary-axis permutation (generalizes the existing `transpose` to N-D). (PR #552)

### Fixed

- **Q4_K / Q5_K canonical ggml layout + FP32 MemSeg arena leak** — `Q4_KTensorData` and Q5_K dequant now apply the canonical ggml layout (super-block scale + per-sub-block scaleIdx/minIdx via `get_scale_min_k4` mixing, strided 4-bit codes layout). `MemorySegmentTensorDataFactory` uses `Arena.ofAuto()` for per-op outputs so the matmul / transpose output segments are GC-reclaimable; the prior `ofConfined()` builds leaked tens of MB per matmul, which over a 35-layer Gemma 4 forward pass exhausted the JVM direct-memory cap. Liveness-based freeing of intermediate tensors in `ComputeGraphExecutor`. (PR #556)

## [0.20.0] - 2026-04-24

### Added

#### Quantized matmul (Q4_K / Q6_K on CPU)
- **Q6_K Native Matmul**: New `Q6_KTensorData` / `Q6_KBlockTensorData` in `skainet-lang-core` stores 210-byte ggml Q6_K blocks verbatim (128 `ql` + 64 `qh` + 16 scales + 2 f16 `d`), row-major by default, with a `dequantizeBlock` path matching the `DequantOps` reference line-for-line. `DefaultCpuOpsJvm.chooseQuantizedMatmul` dispatches to a new `JvmQuantizedVectorKernels.matmulQ6_KVec` SIMD kernel (Kotlin Vector API, same `floatSpecies` as the Q4_K / Q8_0 kernels) using a dequant-one-block-to-scratch-then-SIMD-dot pattern. New `TensorEncoding.Q6_K` variant. Unblocks running Gemma 4 E2B Q4_K_M (and any mostly-Q4_K + Q6_K checkpoint) through the DSL path without a ~12 GB FP32 dequant blow-up at load.
- **Q4_K Lazy Shape-Swap Transpose**: `DefaultCpuOpsJvm.transpose(Q4_KTensorData)` now returns a new `Q4_KBlockTensorData` wrapping the *same* packed byte array with swapped shape — mirroring the existing Q4/Q8 MemorySegment lazy-transpose path. `matmulQ4_KVec`'s input-block-major layout produces correct values under the swapped shape without any physical data reordering, so `linearProject(x, W)` can run `matmul(x, transpose(Q4_K_W))` without round-tripping through FP32. Validated at the DSL level by `GemmaDslQ4KTest` in the transformers repo (Δ logits = 4.29e-6 vs the FP32 baseline).
- **Q6_K Lazy Transpose**: Same shape-swap specialization extended to `Q6_KTensorData`, enabling the same DSL path for Q6_K weights.
- **Lazy-Transpose Invariant Tests**: New `QuantizedMemSegMatmulTest` cases pin the two load-bearing properties of the Q4_K and Q6_K transpose specializations — (1) shape is swapped; (2) `packedData` is the SAME byte-array reference, not a copy — so the path cannot silently regress to the generic element-wise transpose (which would `ClassCastException` on packed nibbles).

#### StableHLO → IREE compilation
- **SDPA Recording + StableHLO Emission**: `scaledDotProductAttention` is now recorded by `RecordingExecution` (was silently delegating without recording, like `conv1d` before #532) and lowered to StableHLO by `NeuralNetOperationsConverter`. The decomposition is `dot_general(Q, K.T)` (batching dims `[0,1]`, contracting dims `[3]×[3]`) → scale → optional mask → softmax (max-subtract-exp-sum-div) → `dot_general(weights, V)` (contracting dims `[3]×[2]`). New `ScaledDotProductAttentionOperation` in `TensorOperations` with output-shape inference (output shape = query shape). New `SdpaHloExportTest` verifies tape → graph → MLIR with `dot_general`; `TapeAttentionPermuteBugTest` pins a regression around raw array permute producing zero constants. `ShapeOperationsConverter.concatenate` input-type annotation fix. (#543)

### Fixed
- **SDPA Q/K/V Shape Validation**: `scaledDotProductAttention` previously required only rank-4 inputs, so a mismatch in `head_dim` (e.g. Q=512 vs K=256, as seen in real Gemma 4 E2B where mixed-head-dim layers share a KV cache) surfaced as an `ArrayIndexOutOfBoundsException` buried 2000+ lines deep in the dot-product loop. Added `require()` preconditions on matching batch, head count, Q/K head_dim, Q/V head_dim, and K/V `seqKV`, each with a message naming the offending dimensions. New `SDPAShapeValidationTest` (5 cases, `commonTest`) pins the contract.

### Dependencies
- Kotlin: 2.3.20 → 2.3.21 (including JVM toolchain and `plugin.serialization`).
- Android Gradle Plugin: 9.1.1 → 9.2.0.
- `io.ktor:ktor-client-core`: 3.4.2 → 3.4.3.

## [0.19.1] - 2026-04-21

### Fixed

- **Broken POM for `skainet-backend-cpu`**: The 0.19.0 POM for `sk.ainet.core:skainet-backend-cpu-*` declared a runtime dependency on `sk.ainet:skainet-backend-api-jvm:unspecified` — wrong group coordinate and no valid version, because `skainet-backend-api` was not configured to publish and the root `allprojects { group = "sk.ainet" }` disagreed with the `GROUP=sk.ainet.core` used by vanniktech's maven publish plugin. Consumers pulling 0.19.0 hit unresolved-dependency errors. Fixed by:
  - Applying `vanniktech.mavenPublish` and setting `POM_ARTIFACT_ID=skainet-backend-api` on `skainet-backend-api` so it is actually published alongside the BOM entry that already referenced it.
  - Aligning `allprojects { group = "sk.ainet.core" }` with the `GROUP` property and pinning `version` from `VERSION_NAME` so `project(...)` coordinates in generated POMs are consistent.
- **CI guard**: New `verify-published-poms` job publishes to the local Maven repository and fails the build if any generated `.pom` contains `<version>unspecified</version>` or references a project-local group outside `sk.ainet.core`, preventing a regression of this class of coordinate bug.

## [0.19.0] - 2026-04-20

### Added

#### Tokenizers
- **Qwen / GPT-2 Byte-Level BPE Tokenizer**: `QwenByteLevelBpeTokenizer` implements the full GPT-2-style pipeline — byte-to-unicode mapping, GPT-2 pretokenization regex, merge-rank BPE, and atomic special-token splitting. Builds from either GGUF metadata (`fromGgufFields`) or a HuggingFace `tokenizer.json` (`fromTokenizerJson`). Verified against Qwen2.5-0.5B reference token IDs from HuggingFace `transformers`. (#463)
- **LLaMA / SentencePiece Tokenizer**: `SentencePieceTokenizer` implements the llama.cpp SPM pipeline — whitespace escape (`▁`), code-point symbol split, **score-priority** BPE (the SPM rule, opposite of the merge-rank rule used for GPT-2 BPE), and `<0xNN>` byte fallback for unknown characters. Builds from GGUF (`tokenizer.ggml.model == "llama"`) and HuggingFace `tokenizer.json` (`model.type == "Unigram"`). Verified against TinyLlama-1.1B reference token IDs from HuggingFace `transformers`. (#464)
- **`TokenizerFactory` with Per-Architecture Dispatch**: Tokenizer selection is now **per-architecture, not per file format**. `TokenizerFactory.fromGguf(fields)` and `.fromTokenizerJson(json)` inspect `tokenizer.ggml.model` / `model.type` and dispatch to the right implementation — Qwen/GPT-2 → byte-level BPE, LLaMA/Gemma/TinyLlama → SentencePiece — regardless of whether weights come from GGUF or SafeTensors. (#463)
- **`Tokenizer` Interface**: Common surface implemented by `TekkenTokenizer`, `QwenByteLevelBpeTokenizer`, and `SentencePieceTokenizer` (`encode`, `decode`, `vocabSize`, `bosTokenId`, `eosTokenId`).
- **GGUF Tokenizer Metadata**: `GgufModelMetadata` now exposes `tokenizerModel`, `tokenizerTokens`, `tokenizerMerges`, `tokenizerTokenTypes`, `bosTokenId`, and `eosTokenId` so callers can build a tokenizer without re-parsing the raw field map.

#### StableHLO → IREE compilation
- **Whisper Encoder E2E**: Whisper encoder now compiles end-to-end via SKaiNET → StableHLO → IREE.
- **Real StableHLO Lowerings**: `softmax`, `layerNorm`, and `rmsnorm` now lower to real StableHLO ops (reductions, `broadcast_in_dim`, standard ops) instead of `custom_call` stubs. (#467, #479, #480)
- **New Op Converters**: `gather` / `embedding`, and `concat` / `slice` / `cast` StableHLO converters. (#483, #489)
- **Activation Alias**: `silu` / `SiLU` registered as an alias for `swish` in `ActivationOperationsConverter`. (#484)
- **`ConstantMaterializationPolicy`**: Seam for externalizing large weight tensors out of the StableHLO module (enables `.irpa` externalization). (#524)
- **Splat Constant Folding**: Uniform-value tensor constants collapsed to `dense<v>` splat instead of fully materialized arrays. (#522)
- **SSA Value Type Tracking**: Tracks SSA value types so `reshape` emits the operand's declared type, producing valid MLIR. (#521)
- **Tensor Encoding in Output**: `tensor_encoding` comments in StableHLO output and a top-level `skainet.tensor_encodings` module attribute. (#473, #477)

#### IREE `.irpa` weight files
- **`skainet-io-iree-params` Module**: New module with `IrpaWriter` for writing IREE Parameter Archive (`.irpa`) files. Accepts `FileBacked` handles via mmap on JVM / Android for zero-copy weight export. (#523, #525, #528, #529)

#### Backend API
- **`skainet-backend-api` Module**: New module cleanly separating backend contracts; CPU backend now depends on it. (#468)
- **`TensorEncoding` Metadata**: Accessor for `TensorSpec.metadata` and propagation through `TraceToGraphBuilder.finalize`, keeping quantization encoding visible end-to-end. (#469)

#### Java API (0.19.0 surface polish)
- Annotated `StableHloConverterFactory` and `TokenizerFactory` for idiomatic Java call sites. (#400)
- Renamed `TensorSpecEncoding.kt` class for Java callers. (#400)
- Added `skainet-backend-api` to the BOM. (#400)
- New `ReleaseApiJavaTest` covering the 0.19.0 Java surface. (#400)

#### Docs (Antora migration)
- **Antora + Diátaxis**: Migrated docs to Antora with Divio / Diátaxis layout (tutorials, how-tos, reference, explanation). (#494)
- **`skainet-docs-ui` v1.1.1**: Adopted the new theme with Diátaxis card-grid landing page. (#501)
- **Operator Coverage Matrix**: Emit cross-backend Operator Coverage Matrix generated from `TensorOps` surface scan. (#494, #511)
- **Ops Docs**: KDoc `@param` extraction, real version stamps, LaTeX rendering, fixed partials, and dropped void backend. (#511, #513)
- **Dokka API Bundle**: Wired into the Antora site build. (#494)
- **Local Mermaid**: Drop kroki, render Mermaid locally via `mmdc`. (#496)

#### Platform targets
- **`androidNativeArm32`**: Added across core modules. (#503)

### Fixed
- **Byte-Level BPE Broken for Qwen/GPT-2 Models**: Previously there was no GPT-2-style byte-level BPE tokenizer in the repo, and `GgufModelMetadata` ignored `tokenizer.ggml.merges` entirely — so any Qwen / GPT-2 / Mistral-Nemo model encoded text into garbage tokens (byte-level chars instead of merged vocab IDs), blocking chat mode and tool calling. The new `QwenByteLevelBpeTokenizer` + `TokenizerFactory` dispatch fix the issue for both GGUF and SafeTensors sources. (#463)
- **No SentencePiece Path for LLaMA-Family GGUF Models**: `TokenizerFactory` previously threw `UnsupportedTokenizerException` for `tokenizer.ggml.model == "llama"`, leaving LLaMA / TinyLlama / Gemma / Mistral-v0.1 GGUFs untokenizable. The new `SentencePieceTokenizer` closes that gap. (#464)
- **GGUF UInt Fields Silently Dropped**: GGUF UINT32 fields (e.g. `tokenizer.ggml.bos_token_id`) arrive from `StreamingGGUFReader` as `kotlin.UInt`, which is a value class — *not* a subclass of `kotlin.Number` — so a plain `as? Number` cast was returning null. The new `toIntFlexible` helper handles every signed and unsigned numeric type GGUF can produce, restoring the BOS/EOS/UNK ids on the tokenizer builders.
- **Graph Conv Output Shape Inference**: `conv1d` / `conv2d` / `conv3d` operations in graph inference previously produced placeholder output shapes, breaking downstream shape-dependent passes. Graph ops now compute real output shapes. (#536, #537)
- **Conv1d/Conv3d Not Recorded**: `conv1d` and `conv3d` were not routed through the recording decorator, so they disappeared from traced computation graphs. (#532, #533)
- **Static Conv1d HLO Shape Crash**: Conv1d StableHLO lowering crashed when trace attributes were missing; now falls back to `TensorRef` shape / dtype. (#530, #531)
- **Flatten Hardcoded to MNIST Shape**: `NetworkBuilder.flatten()` returned a hardcoded `lastDimension = 1568` (the MNIST CNN value); any other architecture — e.g. a 64-channel CNN over 32×32 inputs — crashed with `ArrayIndexOutOfBoundsException` in the following `dense()` layer. The DSL now tracks per-sample shape through a new `input(IntArray)` overload, `conv1d` / `conv2d` / `conv3d`, `maxPool2d`, `avgPool2d`, and `upsample2d`, reusing the `ConvShapeUtils` arithmetic introduced in #537; `flatten()` reads the tracked shape and honors `startDim` / `endDim`, and `Conv*` layers can auto-infer `inChannels` from the declared input. (#535, #538)
- **StableHLO `transpose` / `dot_general` MLIR Emission**: Fixed malformed MLIR produced by `stablehlo.transpose` and `stablehlo.dot_general` that blocked IREE compilation. (#520)
- **WasmJS / JS / Native Compile**: Replaced JVM-only `putIfAbsent` with a common-stdlib idiom. (#485)
- **Antora Container**: `HOME=/tmp` so Chromium crashpad can launch during Mermaid rendering in CI. (#534)
- **`bundleDokkaIntoSite` CI Permission Failure**: Fixed docs pipeline permission error. (#496)
- **Pandoc Artifacts in Docs**: Stripped pandoc anchors and demoted heading levels in migrated pages. (#496)

### Changed
- **`compile-hlo` Dependencies**: Dropped vestigial `skainet-backend-cpu` dependency from `compile-hlo` jvmMain. (#472)
- **Moved-LLM Docs**: Replaced relocated LLM pages with redirect stubs pointing at the standalone repo. (#499)
- **Maven Group / Version Refs**: Bumped stale version references and fixed Maven group coordinates. (#499)

### Removed
- Stale `TURBOQUANT_ISSUES.md` tracker at the repo root. (#490)

### Dependencies
- agp: 9.1.0 → 9.1.1.
- com.networknt:json-schema-validator: 3.0.1 → 3.0.2.
- org.jetbrains.kotlinx:kotlinx-serialization-json: bumped to 1.11.0.
- actions/checkout: 4 → 6.
- actions/upload-pages-artifact: 3 → 5.
- actions/cache: 4 → 5.
- actions/setup-java: 4 → 5.
- actions/deploy-pages: 4 → 5.
- actions/github-script: 8 → 9.
- docker/build-push-action: 5 → 7.
- docker/setup-buildx-action: 3 → 4.

## [0.18.0] - 2026-04-08

### Added
- **TurboQuant KV-Cache Compression**: Runtime KV-cache compression for LLM inference using rotation-based quantization (Google Research TurboQuant paper). Supports PolarOnly and PolarPlusQjl variants with 2/3/4/8-bit encoding.
  - `TurboQuantCodec`: End-to-end encode/decode pipeline (random rotation, scalar quantization, QJL residual, bit-packing).
  - `TurboQuantKvCacheStore`: Compressed KV cache with per-head TurboQuant blocks and asymmetric K/V policies.
  - `TurboQuantPresets`: Named presets — `safe-lowbit` (Q8_0-K + TQ4-V), `balanced` (TQ4/TQ4), `experimental-max` (TQ3/TQ3).
  - `KvCacheStore.turboQuant("balanced", ...)`: One-line factory for skainet-transformers integration.
  - `CompressedKvAttention`: SDPA bridge with FULL_TILE and RAW_STORAGE dequant strategies.
  - `@KvCache` and `@KvCacheBypass` DSL annotations for declarative KV cache configuration.
  - `KvCacheAnnotationResolver`: Resolve annotations to cache instances.
  - `TurboQuantUsage`: Documented integration guide with compilable examples.
- **Memory Architecture Hardening**: First-class storage and placement abstractions for zero-copy, quantization-preserving tensor management.
  - `TensorStorage`: Runtime descriptor replacing ad-hoc array passing (logical type, physical encoding, buffer ownership, placement).
  - `TensorEncoding`: Sealed hierarchy — `Dense`, `Q4_K`, `Q8_0`, `TernaryPacked`, `TurboQuantPolar`, `TurboQuantPolarQjl`, `Opaque`.
  - `BufferHandle`: Five ownership modes — `Owned`, `Borrowed`, `Aliased`, `FileBacked`, `DeviceResident`.
  - `Placement`: Device/memory-domain intent with fallback policies (`CPU_HEAP`, `MMAP_WEIGHTS`, `GPU_PREFERRED`).
  - `LogicalDType`: Semantic numeric types separate from physical encoding.
  - `PackedBlockStorage`: Unified contract for all packed quantized formats.
  - `MemoryPlanner`, `MemoryTracker`, `ActiveMemoryTracker`: Placement resolution and copy diagnostics.
- **KV-Cache Subsystem**: `KvCacheStore` interface with append-by-token writes, layer/head addressing, eviction, and `DefaultKvCacheStore` (dense FP32 baseline).
- **Quantization-Preserving Loaders**: `StreamingGGUFReader` and `StreamingSafeTensorsReader` produce `TensorStorage` with `FileBacked` or `Borrowed` handles (no forced densification).
  - `StorageAwareSafeTensorsLoader`: Zero-copy file-backed SafeTensors loading.
  - Completed `Quants.kt` port: `byteShapeToQuantShape`, `quantByteSize`, `isBlockQuantized`, `validateQuantizedBytes`.
- **Tekken Tokenizer**: Mistral Tekken (tiktoken-based BPE) tokenizer support.
- **CPU SIMD TurboQuant Kernels**: `JvmTurboQuantKernels` with Java Vector API acceleration for abs-max, quantize, dequantize, and Walsh-Hadamard butterfly.
- **JMH Benchmarks**: TurboQuant encode/decode throughput, bit-packing, rotation, and KV cache append/read benchmarks (`TurboQuantBenchmarks.kt`).
- **Storage Benchmarks**: Dequantization throughput (Q4_K, Q8_0, Ternary), buffer accessor, and TensorData bridge benchmarks (`StorageBenchmarks.kt`).
- **New Ops**: `sin`, `cos`, `tanh`, `convTranspose1d`.
- **New Layers**: `TransposedConv1d`, `Snake` activation, `LayerScale`.

### Changed
- **Streaming GGUF as Default**: `StreamingGGUFReader` is now the recommended GGUF loading path (memory-efficient, supports quantized types).
- **DSL Annotations**: Extended `PlacementAnnotations.kt` with `@KvCache(preset=...)` and `@KvCacheBypass` for TurboQuant configuration.

### Fixed
- **Int Overflow for Large Tensors**: Fixed `StreamingTensorInfo.nBytes` and `StreamingSafeTensorInfo.sizeInBytes` from `Int` to `Long`, preventing silent overflow for tensors > 2 GB. Fixes loading of Gemma 4 E4B and future large models. (#452)
- **Legacy GGUFReader Overflow Guard**: Added explicit overflow check with actionable error message for tensors > 2 GB in the legacy eager loader.

### Dependencies
- io.github.kotest:kotest: 6.1.9 → 6.1.11.
- com.squareup:kotlinpoet: 2.2.0 → 2.3.0.

## [0.17.0] - 2026-03-25

### Added
- **Core Engine Focus**: Refactored the repository to focus on the core `ComputeGraph` framework, compiler, and backends.
- **Standalone Ecosystem**: Extracted high-level LLM and transformer implementations to dedicated repositories ([SKaiNET-LLM](https://github.com/SKaiNET-developers/SKaiNET-LLM) and [SKaiNET-transformers](https://github.com/SKaiNET-developers/SKaiNET-transformers)).
- **LLM-as-DSL**: High-level DSL for defining and running LLM architectures within the core `ComputeGraph` framework.
- **ComputeGraphExecutor**: New optimized executor with support for fusion passes and trace-to-DAG bridging.
- **SDPA & Gather**: Implementation of Scaled Dot-Product Attention (SDPA) and `gather`/`indexSelect` ops across backends.
- **EmbeddingAdapter**: Streamlined embedding layer integration for transformer models.

### Changed
- **Optimized LLM execution**: Integrated fusion passes for faster inference on supported backends.
- **Improved Tensor API**: Refined `Tensor` interface and updated `ComputeGraphExecutor` for better type safety and performance.
- **Dependency Cleanups**: Removed stale references to LLM and transformer code already moved to the standalone `skainet-transformers` repository.

### Fixed
- **Embedding Padding**: Fixed `paddingIdx` handling in embedding layers.
- **Concatenation**: Resolved rank-specific issues in tensor concatenation (rank > 1).
- **Compilation**: Fixed various build and compilation errors after module migrations.

## [0.16.0] - 2026-03-08

### Added
- **Deduplicated LLM infrastructure**: unified `KvCache`, `softmax`, `RoPE`, and `sampling` logic across modules for improved maintainability.
- **Updated skainet-bom**: Refactored the Bill of Materials (BOM) to use local `project()` references for better build consistency.

### Changed
- **LLM Module Extraction**: Extracted and moved core LLM modules to the standalone [SKaiNET-LLM](https://github.com/SKaiNET-developers/SKaiNET-LLM) repository to reduce core codebase footprint.
- **Transformer Code Cleanup**: Removed redundant code that has been moved to the [SKaiNET-transformers](https://github.com/SKaiNET-developers/SKaiNET-transformers) repository.

### Fixed
- **Dependency Graph**: Resolved inverted dependency issues in the LLM infrastructure.

## [0.15.3] - 2026-03-07

### Added
- **System Prompt Support (Java)**: Added `systemPrompt` support to `KLlamaJava` and `KLlamaSession` for prepending system instructions to conversations.
- **Model Module Extraction**: Extracted model-specific code into dedicated `skainet-models` modules for better separation of concerns and maintainability.
- **Enhanced Smoke Tests**: Refactored `smoke-test.sh` to support multiple runners via JSON configuration and improved LLM loading verification.

### Fixed
- **Whisper HLO Generation**: Fixed StableHLO MLIR generation for Whisper models.
- **Compilation**: Fixed various Kotlin/JVM compilation errors.

## [0.14.0] - 2026-03-03

### Added
- **First-Class Java 21+ Support**: Complete Java API surface with `SKaiNET` entry point, `TensorJavaOps`, builder-pattern model definition (`SequentialModelBuilder`), `KLlamaJava`/`KBertJava` facades, `JavaAgentLoop` for tool-calling agents, and `TrainingLoop` builder.
- **Maven BOM**: New `sk.ainet:skainet-bom` artifact for one-line version management across all modules.
- **Java Documentation**: Added [Getting Started](docs/java-getting-started.md), [LLM Inference](docs/java-llm-inference.md), and [Model Training](docs/java-model-training.md) guides.
- **Java 25 Performance Documentation**: Added documentation for JVM CPU backend performance advantages.
- **WasmWasi Target**: Added `wasmWasi` target support across all KMP modules.
- **StableHLO MLIR Streaming API**: New `HloGenerator` public API with generic Model + Tensor interface and streaming MLIR output.
- **ReductionOperationsConverter**: Added support for reduction operations in StableHLO export.
- **JVM Performance (Jlama Techniques)**: MemorySegment-based tensors, SIMD GEMM kernels, paged KV cache, batch attention for prompt prefill, fused QKV projections, and cached quantized weights.
- **Native RandomAccessSource**: POSIX `pread()`-based source for memory-efficient GGUF parsing.
- **MemorySegment Weight Conversion**: New `NATIVE_OPTIMIZED` quant policy and `MemSegWeightConverter` pipeline with Arena lifecycle management.
- **Lazy Transpose**: Added lazy transpose for Q4/Q8 MemorySegment tensors and MemSeg FP32 transpose.
- **Java CLI App**: New Java-based KLlama CLI application.

### Changed
- **Android KMP Plugin Migration**: Migrated Android subprojects to `androidMultiplatformLibrary` plugin for AGP 9 compatibility.
- **Refactored Model Loading**: Extracted shared dequantization, registry, tensor naming, and decoder runtime into reusable components.
- **JDK Requirement Relaxed**: Allow JDK >= 21 instead of requiring exactly JDK 21.
- **Gradle Upgrade**: Updated to Gradle 9.3.1.
- **Kotlin Upgrade**: Bumped Kotlin from 2.2.21 to 2.3.10.
- **Kotlin Compile Testing**: Replaced abandoned `kotlin-compile-testing` with `kctfork` for Kotlin 2.3.0 compatibility.

### Fixed
- **StableHLO MLIR Export**: Fixed MLIR export to produce valid IREE-compilable output.
- **OOM in Dequantization Benchmark**: Fixed out-of-memory in `DEQUANTIZE_TO_FP32` E2E benchmark test.
- **Quantized MatMul**: Fixed block offset calculation in quantized matrix multiplication.
- **CI Stability**: Fixed AAPT2 daemon crashes and improved Android build stability.
- **Documentation CI**: Fixed workflow permissions for PR comments.
- **Deprecated API Usage**: Fixed `createTempDir()` deprecation in data-simple integration tests.

### Dependencies
- com.gradleup.shadow: 9.3.1 → 9.3.2.
- com.fasterxml.jackson.core:jackson-databind: 2.21.0 → 2.21.1.
- ch.qos.logback:logback-classic: 1.5.27 → 1.5.32.
- io.github.kotest:kotest: 6.1.3 → 6.1.4.
- org.jetbrains.kotlinx:kotlinx-io-core: 0.8.2 → 0.9.0.
- com.vanniktech.maven.publish: → 0.36.0.
- org.jetbrains.kotlinx.kover: → 0.9.7.
- actions/setup-node: 4 → 6.
- actions/upload-artifact: 6 → 7.
- actions/download-artifact: 7 → 8.
- junit-platform-launcher added for CI test execution.

### Contributors
Thank you to the following contributors for their work on this release:
- **Dhia Chemingui** ([@dhiaspaner](https://github.com/dhiaspaner)) — Android KMP plugin migration (#385, #386)

## [0.13.0] - 2026-02-12

### Added
- **Tool Calling**: Added support for tool calling in KLlama, including a new `skainet-kllama-agent` module.
- **Gemma 3n Support**: New `skainet-kgemma` module for Google's Gemma 3n E2B multimodal models.
- **Extended SafeTensors Support**: Added SafeTensors weight loading support for both KLlama CLI and Gemma models.
- **HuggingFace Tokenizer**: Initial support for HuggingFace-style tokenizers in Gemma models.

### Changed
- **Named Arguments**: Refactored various internal APIs to use named arguments for better optional parameter support.
- **System Prompt Handling**: Improved system prompt formatting and handling in agentic workflows.

## [0.12.0] - 2026-02-10

### Added
- **BERT Support**: Full support for BERT-based models with `SafeTensors` weight loading.
- **kbert-cli**: New CLI tool for running BERT inference, supporting text encoding and cosine similarity computation.
- **WordPiece Tokenizer**: Implementation of WordPiece tokenizer for BERT models.

## [0.11.0] - 2026-02-08

### Added
- **TinyFoA Support**: Implemented missing operators (`abs`, `sign`, `clamp`, `lt`, `ge`, `narrow`, `pad2d`, `unfold`) to support TinyFoA (AAAI 2025) training pipeline for memory-efficient on-device learning.
- **Multi-platform KLlama**: Added macOS target support for the KLlama runtime.
- **Custom Backends Documentation**: Added detailed guide and examples for injecting custom backends into KLlama.

### Fixed
- Improved robustness of TinyFoA operations with comprehensive unit tests.

## [0.10.1] - 2026-02-01

### Added
- **Benchmarking DSL**: New `BenchmarkDsl` and `BenchmarkRunner` for measuring model performance and latency.
- **Execution Observers**: Added `ExecutionObserver` API with `LatencyExecutionObserver` and `MemorySnapshotObserver` for profiling.
- **New Layers**: Added `RMSNormalization` layer support.
- **KLlama Enhancements**: Improved weight loading and initial support for GPU-accelerated attention (experimental).

### Changed
- Refactored `ExecutionContext` to support execution observers and better phase management.
- Updated KLlama runtime with improved ingestion and benchmarking utilities.

## [0.9.2] - 2026-01-27

### Added
- **Generative AI Section**: New README section with simple code for GGUF text generation.
- **Tokenizer Strategies**: Automatic detection of tokenizer type (SentencePiece, BPE, WordPiece) from GGUF metadata.
- **Improved Token Decoding**: Support for multi-byte UTF-8 character decoding from byte tokens.

### Changed
- **Llama Runtime**: Rewritten `matmulNoBias` for better performance and support for row-major weights.
- **GGUF Loading**: Improved dequantization for Q2_K, Q4_K, Q5_K, and Q6_K formats matching llama.cpp logic.

### Fixed
- **GGUF Storage Order**: Fixed critical bug with column-major storage in GGUF files by implementing proper transposition during loading.
- **Llama Attention**: Fixed missing attention output projection (wo) in the runtime.
- **Tokenizer**: Fixed BOS token handling and multi-byte character reconstruction.

## [0.9.1] - 2026-01-26

### Added
- **SafeTensors Support**: Initial implementation of `skainet-io-safetensors` for reading SafeTensors format.
- **Generalized I/O & Weight Mapping**:
    - New `WeightMapper` and `WeightLoader` APIs for unified model parameter loading across formats.
    - `LoadingProgress` API for tracking model loading state.
    - `GgufModelMetadata` and `OnnxModelMetadata` for better inspection of model files.
- **JVM Performance**: Enhanced `DefaultCpuOpsJvm` with `JvmVectorKernels` for SIMD-accelerated tensor operations using the Java Vector API.
- **Llama Enhancements**:
    - Added `GGUFTokenizer` for better text processing.
    - Improved `LlamaIngestion` and ingestion pipelines.

### Changed
- **Improved GGUF/ONNX Loading**: Robust weight loading and metadata parsing for GGUF and ONNX models.
- **Streamlined CLI**: Removed unfinished CLI samples and reorganized `skainet-tensor-tools`.
- **Documentation Cleanup**: Removed outdated technical docs and consolidated architecture information.

### Fixed
- Improved robustness of GGUF and ONNX streaming readers.
- Fixed various issues in WASM/JS weight parsing.

## [0.8.3] - 2026-01-18

### Changed
- Updated version to 0.8.3.

## [0.8.2] - 2026-01-18

### Added
- **KLlama (Llama 2 port)**: Initial version ported from `llama2-kmp`, supporting GGUF models.
- **GGUF Enhancements**:
    - Support for `mmap` for zero-copy GGUF tensor loading.
    - Embedded tokenizer support in GGUF.
    - New quantization formats: `Q8_0`, `Q4_K`, and BitNet/Ternary support (`TQ1_0`, `TQ2_0`).
    - Improved loading and bug fixes for quantization and mapping.
    - Added `int64` support for GGUF.
    - Improved GGUF metadata loading.
- **Streaming Support**: Added streaming support for GGUF and ONNX models.
- **Advanced Operations**:
    - New activations: `LeakyReLU`, `ELU`.
    - New pooling: `AvgPool2d`.
    - New convolutions: `Conv1d`, `Conv3d`.
- **Optimizers & Training**:
    - Added `Adam` and `AdamW` optimizers.
    - Comprehensive loss function library.
    - New `Metric` interface with `Accuracy` implementation.
    - KSP-based DSL generator for Network activations.
- **Data & Datasets**:
    - Support for `CIFAR-10` and `Fashion-MNIST` datasets.
    - New `Data Transform API` and `Image Transform DSL`.
- **Testing & Documentation**:
    - `skainet-test-groundtruth` module for validation against PyTorch.
    - Integration tests for quantized inference and `KvCache`.
    - Shadow JAR support for JVM fat JAR builds.
    - New documentation for testing architecture with Mermaid diagrams.
- **WASM/JS**: Initial version of a simple WASM/JS sample.

### Changed
- Simplified model support to **GGUF-only** (removed legacy Karpathy `.bin` format support).
- Improved KLlama loading and robustness.
- Updated roadmap with Phase 1 completion and multi-backend storage abstraction plans.
- Improved I/O system and overall robustness.

### Fixed
- Fixed various bugs in quantization and memory mapping.
- Resolved compilation errors and failing tests in CIFAR-10 support.
- Fixed KSP and TracingWrapperProcessor tests to match updated log messages.
- Fixed GGUF metadata loading issues.

## [0.8.1] - 2026-01-18
- Initial release of 0.8.x series.

## [0.7.1] - 2026-01-14

### Added
- **Sine Approximation CLI** (`skainet-sine-approx-cli`) as a new example application for training models.
- `TapeRecordingStrategy` to handle different recording behaviors for prediction and backpropagation.
- Comprehensive E2E tests for training sine wave approximations.
- New documentation: `autograd-basic.md` explaining the autograd engine.

### Changed
- Refined `Linear`, `Flatten`, `Input` modules and `relu` activation to better support gradient tracking and context propagation.
- Improved `DefaultExecutionTape` and `DefaultGraphExecutionContext` for more robust computation tracing.
- Optimized internal `OpSink` and `TraceSession` handling.

### Fixed
- Infinite loop error during backpropagation tracing by implementing specialized tape recording strategies.
- Context mismatch errors in backpropagation tracing.
- Broken testing in the sinus sample application.

## [0.7.0] - 2026-01-14

### Added
- Initial **Autograd** engine (`DefaultGradientTape`) for automatic differentiation and reverse-mode gradients.
- **Optimizer API** with `SgdOptimizer` implementation for training neural networks.
- **Loss functions** module including `MSELoss` and `CrossEntropyLoss` with configurable reductions (MEAN, SUM, NONE).
- **Training DSL** and helper utilities for building training loops (`trainStep`, `evaluateLoss`).
- Improved **Graph DSL** with better context propagation and support for recording computation traces.

### Changed
- Updated dependency versions and refined internal execution context APIs to support gradient tracking.
- Refactored `skainet-compile-dag` to support autograd and graph inversion.

## [0.6.0] - 2025-12-31

### Added
- StableHLO implementation and E2E CLI app for compiling models to CUDA via IREE.
- `ArduinoCodegen` for exporting models to standalone C99 code with static memory allocation, optimized for Arduino.
- KSP-based generation of `TracingOps` for automated recording pipeline updates.
- Initial implementation of `skainet-compile-hlo` for high-level optimization.

### Changed
- Improved CUDA backend strategy and IREE integration.
- Optimized long-running property tests for C code generation.
- Refactored `TracingTensorOps` to use execution context for code generation.

## [0.5.1] - 2025-12-26

### Added
- Common I/O abstraction with `ModelReader` and `TensorInfo` in `skainet-io-core` for unified model loading.
- Efficient memory handling with non-copying `slice` views in `MemoryChunk`.
- Unified `skainet-tensor-tools` CLI combining ONNX and GGUF utilities.
- `OnnxStatsCli` tool for analyzing ONNX model parameters and structure.

### Changed
- Migrated project to `SKaiNET-developers` organization; updated repository URLs and deployment configurations.
- Standardized artifact naming in documentation (e.g., `SKaiNET-lang-core`).
- Improved `GGUFReader` with better alignment parsing and tensor data handling.
- Optimized test infrastructure: increased heap size to 8GB for large model tests and added `ReadmeSnippetsTest` for documentation verification.

### Removed
- Legacy standalone applications and tools: `skainet-KGPChat`, `skainet-mnist`, and separate ONNX/GGUF tool modules.

## [0.5.0] - 2025-12-06

### Added
- ONNX import module (`skainet-io-onnx`) with pbandk-generated proto surface, loader utilities, and importer that maps ONNX graphs into SKaiNET compute graphs, plus doc and tests.
- CLI tooling: `skainet-onnx-tools` to export ONNX initializers to JSON and `skainet-onnx-detect` CLI to run YOLO detections from ONNX weights.
- YOLOv8 model upgrades: depth/width scaling, decoupled heads with DFL projection, class-name parsing, and detection helpers to align with ONNX exports.
- Image IO module now published with explicit API surface for bitmap <-> tensor conversions across platforms.

### Changed
- BatchNorm now reshapes stats for broadcasting and exercises JVM/native tests; CPU backend implements `sqrt` to support it.

### Dependencies
- Added pbandk runtime 0.16.0 for ONNX protobuf decoding.

## [0.4.0] - 2025-12-03

### Added
- Recording/tracing pipeline for tensor ops (RecordingExecution/TracingTensorOps) and compute-graph DAG under `sk.ainet.lang.graph`, including tape-to-graph conversion and GraphViz export helpers/tests.
- JSON export proof of concept via new `skainet-compile-json` module with serialization models, `exportJson` CLI, and tiny graph golden fixtures.
- Multiplatform image IO module to convert platform bitmaps <-> tensors and RGB byte arrays; includes macOS implementation fixes.
- Dedicated YOLOv8 model module (`skainet-models:skainet-model-yolo`) with graph assembly, config/pre/post-processing, and missing upsample/concat ops required by the model.
- NN DSL additions: multi-input `Functional` wrapper, new `Upsample2d`/Softmax helpers, scalar DSL builder plus tensor/number operator overloads, and extra tensor view/pprint utilities.

### Changed
- Graph DSL relocated into the lang namespace with refreshed default execution tape/graph context wiring; removed unused integration module scaffolding.
- Removed committed MNIST training assets; rely on download at runtime.
- Added scalar arithmetic support across backends and void ops to match new operator overloads.

### Fixed
- Corrected unsqueeze view handling and data DSL dtype reuse; stabilized tracing/JSON/tape tests.
- Fixed macOS image conversion path and cleaned duplicate files in the new IO/image pipeline.

### Dependencies
- io.ktor client 3.3.3 (from 3.3.2).
- logback-classic 1.5.21 (from 1.5.20).

## [0.3.0] - 2025-11-27

### Added
- Kolmogorov–Arnold Network (KAN/AKN) module and DSL support, including public factory and aliases for direct construction. Introduces `Akn`/`AknConfig` and `createAkn` mirroring DSL defaults.
- Example KAN models and graphs (e.g., Sine function examples and pretrained variant) with tests and Graphviz export.
- Additional NN DSL conveniences around initialization scopes (weights/basis/bias) and activation hooks used by KAN.

### Changed
- Minor API refinements in lang/nn DSL to better align with execution context usage for new KAN modules.

### Fixed
- Stabilized integration tests for KAN modules and examples.

### Performance
- Minor initialization performance tweaks for new modules.

### Docs
- Updated docs and samples to include KAN usage and references.



## [0.2.0] - 2025-11-16

### Added
- Initial support for model code sharing API (model definition, execution, loading). Implements #196, related to #169.
- Batch Normalization layer. Implements #193.
- Forward hooks and simple tape recording for NN. Implements #190, related to #104.
- Common traversal base for modules, with tests; Embedding implementation with dual value types; switched EEmbeddings to DualModule implementation.
- Dropout (initial implementation) and phase support (training/eval) in execution context so modules can behave differently by phase. Related to #5.
- `tril` op (initial version).
- MaxPool op with DSL support; Conv2D DSL support.
- Data API: initial version including MNIST data loader; JSON loading support (renamed loader classes from CSV to JSON) with tests. Implements #180, #181; related to #176, #179.
- GGUF model loading implementation (initial import and working version). Implements #178, #182; related to #176, #177.
- MatMul support in backends.
- Nested data blocks support in DSL (data block returns a tensor); contexts for creating and collecting tensors (returning last or all created tensors).
- JVM Ops using the Java Vector API (initial implementation) and SIMD Vector API acceleration.
- JMH benchmarks (JVM module) and additional benchmarks.
- Sample showing general tensor calculations (e.g., image color transformations).

### Changed
- NN DSL refactored to use `ExecutionContext`; added `ExecutionContext` parameter to `forward` functions.
- Models and data APIs improved; unified tensor value creation in DSL; moved tensor creation context for safer vector/matrix/tensor creation.
- Default CPU compute used for JS target.
- JS and WASM Kotlin targets aligned for library packaging.
- Gradle updated to 9.0.0; Android target namespaces fixed.

### Fixed
- Crash in schema validation task; added Kotlin compiler plugin configuration for expect/actual.
- Activation not applied in Dense layer (fixed).
- JVM target issues; fixed failing JVM tests; added regression tests; stabilized platform matching test (temporarily ignored) and additional general test fixes.
- Miscellaneous build-signing validation added to avoid CI failures.

### Performance
- SIMD/Java Vector API acceleration for JVM backend operations.

### Dependencies
- com.vanniktech.maven.publish: 0.34.0 → 0.35.0.
- io.ktor (android, cio, content-negotiation, core, darwin, js, logging): 3.3.1 → 3.3.2.
- com.fasterxml.jackson.core:jackson-databind: 2.15.2 → 2.20.0 → 2.20.1.

### Build & CI
- GitHub Actions: use Java 22.
- Bump actions/checkout from v4 to v5.
- Add Gradle local caches to .gitignore.
- Preparations for 0.2.0 release and ability to build local Maven version of the upcoming release.

### Docs
- Added hint/reference on normalization layer paper. Related to #192.


## [0.1.0] - 2025-10-31
- Initial public release of SKaiNET 0.1.0.
