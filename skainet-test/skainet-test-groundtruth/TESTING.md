# SKaiNET Ground Truth Testing Architecture

This document describes the testing infrastructure for validating SKaiNET tensor operations against PyTorch ground truth.

SKaiNET holds no reference script of its own: every reference value comes from a suite of
`skainet-ground-truth`. Section 6 describes the suites whose cases a test of another module
needs (as exported Kotlin), and the llama.cpp reference of the GGUF dequantizers.

## Overview

The ground truth testing system ensures that SKaiNET operations produce identical results to PyTorch. It consists of three projects working together:

```mermaid
graph TB
    subgraph "Python/Docker"
        GT[skainet-ground-truth<br/>PyTorch Test Cases]
        TRACER[gradienttracer<br/>Execution & Serialization]
        DOCKER[Docker Container]
    end

    subgraph "Kotlin/JVM"
        VALIDATOR[skainet-test-groundtruth<br/>Validation Module]
        SKAINET[SKaiNET<br/>Tensor Operations]
    end

    subgraph "Artifacts"
        GGUF[(GGUF Files<br/>Ground Truth Data)]
    end

    GT --> TRACER
    TRACER --> DOCKER
    DOCKER --> GGUF
    GGUF --> VALIDATOR
    VALIDATOR --> SKAINET

    style GGUF fill:#f9f,stroke:#333,stroke-width:2px
```

## Projects & Responsibilities

| Project | Language | Responsibility |
|---------|----------|----------------|
| **gradienttracer** | Python | Core framework: test discovery, execution, GGUF serialization |
| **skainet-ground-truth** | Python | Test case definitions organized by test suite |
| **skainet-test-groundtruth** | Kotlin | GGUF loading, validation, SKaiNET comparison |

## Data Flow

```mermaid
sequenceDiagram
    participant Dev as Developer
    participant Gradle as Gradle Build
    participant Docker as Docker Container
    participant PyTorch as PyTorch Runtime
    participant GGUF as GGUF Files
    participant Validator as GroundTruthValidator
    participant SKaiNET as SKaiNET Ops

    Dev->>Gradle: ./gradlew generateGroundTruth
    Gradle->>Docker: docker run skainet-ground-truth
    Docker->>PyTorch: Execute test cases

    loop For each @Executable function
        PyTorch->>PyTorch: Run operation (conv2d, relu, etc.)
        PyTorch->>GGUF: Serialize inputs + outputs
    end

    Docker-->>Gradle: Generation complete

    Dev->>Gradle: ./gradlew jvmTest
    Gradle->>Validator: Run validation tests

    loop For each GGUF file
        Validator->>GGUF: Load test case
        Validator->>SKaiNET: Execute same operation
        SKaiNET-->>Validator: Actual output
        Validator->>Validator: Compare with tolerance
    end

    Validator-->>Dev: Test results
```

## Component Architecture

### 1. Ground Truth Generation (Python)

```mermaid
flowchart LR
    subgraph "skainet-ground-truth/pytorch/src"
        TS1[TS-001/<br/>Convolution]
        TS2[TS-002/<br/>Slicing]
        TS3[TS-003/<br/>Flatten]
        TSN[TS-XXX/<br/>...]
    end

    subgraph "Test Suite Structure"
        UC1[UC-001.py]
        UC2[UC-002.py]
        UCN[UC-XXX.py]
    end

    subgraph "Test Function"
        EXEC["@Executable('description')<br/>def operation():<br/>  inputs = [...]<br/>  output = pytorch_op(...)<br/>  return inputs, output"]
    end

    TS1 --> UC1
    TS1 --> UC2
    UC1 --> EXEC
```

### 2. Execution & Serialization (gradienttracer)

```mermaid
flowchart TB
    subgraph "gt.exec (CLI)"
        CLI["gt src results"]
    end

    subgraph "gt.core"
        DISCOVER[iterate_and_execute<br/>Discover TS-XXX/UC-YYY.py]
        LOAD[load_module_from_file<br/>Dynamic import]
        FIND[find_executable_functions<br/>Find @Executable]
        EXECUTE[Execute function<br/>Get inputs & output]
    end

    subgraph "gt.pytorch.io.writer"
        CONVERT[Convert to F32<br/>Little Endian]
        WRITE[store_experiment_as_gguf<br/>Write GGUF file]
    end

    CLI --> DISCOVER
    DISCOVER --> LOAD
    LOAD --> FIND
    FIND --> EXECUTE
    EXECUTE --> CONVERT
    CONVERT --> WRITE
```

### 3. GGUF File Structure

```mermaid
graph TB
    subgraph "GGUF File Contents"
        META[Metadata]
        INPUTS[Input Tensors]
        OUTPUT[Result Tensor]
    end

    subgraph "Metadata Fields"
        DESC["general.description<br/>'Basic 2D Convolution'"]
        NAME["general.name<br/>'basic_2D_convolution'"]
    end

    subgraph "Tensor Data"
        IN0["input_0<br/>shape: [1,3,32,32]<br/>dtype: F32"]
        IN1["input_1 (weight)<br/>shape: [16,3,3,3]<br/>dtype: F32"]
        RES["result<br/>shape: [1,16,30,30]<br/>dtype: F32"]
    end

    META --> DESC
    META --> NAME
    INPUTS --> IN0
    INPUTS --> IN1
    OUTPUT --> RES
```

### 4. Validation (Kotlin)

```mermaid
flowchart TB
    subgraph "GroundTruthLoader"
        LOAD_GGUF[Load GGUF file]
        PARSE[Parse metadata & tensors]
        CREATE_TC[Create GroundTruthTestCase]
    end

    subgraph "OperationExecutor"
        MAP_OP[Map operation name<br/>to TensorOps method]
        CREATE_TENSOR[Create SKaiNET tensors<br/>from ground truth data]
        EXEC_OP[Execute operation]
    end

    subgraph "TensorAssertions"
        COMPARE[Compare output tensors]
        CHECK_SHAPE[Verify shapes match]
        CHECK_VALUES[Check values within tolerance]
    end

    subgraph "GroundTruthValidator"
        ORCHESTRATE[Orchestrate validation]
        REPORT[Generate report]
    end

    LOAD_GGUF --> PARSE
    PARSE --> CREATE_TC
    CREATE_TC --> MAP_OP
    MAP_OP --> CREATE_TENSOR
    CREATE_TENSOR --> EXEC_OP
    EXEC_OP --> COMPARE
    COMPARE --> CHECK_SHAPE
    CHECK_SHAPE --> CHECK_VALUES
    CHECK_VALUES --> REPORT
```

#### Gradients

A case can store gradients (`grad_result` and `grad_input_<i>`, see "Gradients" in
`skainet-ground-truth`'s `CONTRACT.md`). They belong to the loss `sum(result * grad_result)`.
`validate(testCase, validateGradients = true)` checks the backward pass of such a case:

1. the operation is recorded on the inputs; an input with a stored gradient requires one;
2. the backward pass starts from `grad_result`;
3. what arrives at each input is compared with `grad_input_<i>`, with the tolerance `GRADIENT`.

This needs a validator created with a `TrainingExecutionContext` whose tape computes gradients,
for example a `DefaultGraphExecutionContext` of `skainet-compile-dag` with a
`DefaultGradientTape` (see `gradientContext()` in `GradientValidationTest`). A case without
gradients is validated as before. Suites `TS-013` (scaled dot-product attention), `TS-018`
(activations), `TS-015` (global and 1D pooling), `TS-016` (the losses MSLE and MAPE), `TS-017` (zero
padding and cropping) and `TS-024` (the `where` cases; its condition is `input_0`, stored as 1 and 0, and has
no gradient) are checked this way. A loss case (`msle_loss`, `mape_loss`) has the predictions as `input_0`, the
targets as `input_1` and `op.reduction`; it needs an execution context, like `group_norm`. `GradientValidationTest` builds cases by hand and needs neither Docker nor generated
fixtures. Suite `TS-021` (softmax, log-softmax and cross-entropy where one
logit dominates) compares values of `1e-8` and smaller, so its test passes a relative tolerance of `1e-4` and an
absolute one of `1e-30` for the values and for the gradients (`validateAll(..., gradientTolerance = ...)`); a
`cross_entropy` case has the logits as `input_0`, the class indices as `input_1` and `op.reduction`. Suite `TS-022`
(distillation from teacher logits) has the student logits as `input_0`, the teacher logits as `input_1`,
`op.temperature` and `op.reduction`; its test compares each gradient with a relative `1e-4` plus `1e-6` of the
largest entry of that case, so a case with equal logits has to give exactly zero.

### 5. Cases that are not one tensor operation

A fixture whose `general.name` has a prefix is not run by `OperationExecutor`. It has its own
executor and its own method on `GroundTruthValidator`. The file layout is the same; only the
meaning of the tensors differs. Both conventions are defined in `skainet-ground-truth`'s
`CONTRACT.md`.

| Prefix | Case | Inputs | Result | Executor | Suite |
|--------|------|--------|--------|----------|-------|
| `metric.` | A metric fed batch by batch (SKEEP-009) | (predictions, targets) per batch | one value over all batches | `MetricExecutor`, `validateMetric` | `TS-008` |
| `optimizer.` | An optimizer given one gradient per step | the value, then one gradient per step | the value after every step | `OptimizerExecutor`, `validateOptimizer` | `TS-009` |

An optimizer case gives the gradients, so it tests the update rule alone: no model, no loss and
no autograd take part. `op.*` holds the arguments of the `torch.optim` constructor; an argument
the fixture does not write has PyTorch's default, which `OptimizerExecutor` states itself. Both
executors fail a case that names something they do not know (a metric, an optimizer or an
`op.*` key). `optimizer.laprop` is the one optimizer without a counterpart in `torch.optim`: its
reference is Algorithm 1 of the LaProp paper, written in the suite (`TS-009/laprop_reference.py`).

`MetricExecutorTest` and `OptimizerExecutorTest` build cases by hand and need neither Docker nor
generated fixtures.

### 6. Fixtures as Kotlin, for the tests of other modules

The harness of this module reads GGUF files, on the JVM, and only where the fixtures were
generated (Docker). A test in `commonTest` of another module runs on every target and in every
build. Such a test gets the cases of its suite as a Kotlin object, which is committed. The suite
stays the one source: the Kotlin file is exported from the fixtures, and a check fails when the
two differ.

| Suite | Reference | Exported to | Used by |
|-------|-----------|-------------|---------|
| `TS-010` transposed convolution | PyTorch | `ConvTranspose2dGroundTruth.kt` (`skainet-backend-cpu`, commonTest) | `ConvTranspose2dOpsTest`, every target |
| `TS-011` group normalization | PyTorch | `GroupNormGroundTruth.kt` (`skainet-backend-cpu`, commonTest) | `GroupNormalizationTest`, every target |
| `TS-018` activations | PyTorch | `ActivationsGroundTruth.kt` (`skainet-backend-cpu`, commonTest) | `ComposedActivationsTest`, every target |
| `TS-024` comparisons, logic and `where` | PyTorch | `BoolOpsGroundTruth.kt` (`skainet-backend-cpu`, commonTest) | `BoolOpsGroundTruthTest`, every target |
| `TS-025` 64-bit integers, stored as exact integers (`Tensor.longs`) | PyTorch | `Int64OpsGroundTruth.kt` (`skainet-backend-cpu`, commonTest) | `Int64OpsGroundTruthTest`, every target: `convert`; the other operations are named there as not yet checked (#1719) |
| `TS-015` global and 1D pooling | PyTorch | `PoolingGroundTruth.kt` (`skainet-backend-cpu`, commonTest) | `PoolingTest`, every target |
| `TS-016` MSLE and MAPE losses | PyTorch formulas, asserted against scikit-learn | `RegressionLossesGroundTruth.kt` (`skainet-backend-cpu`, commonTest) | `RegressionLossesTest`, every target |
| `TS-017` zero padding and cropping | PyTorch | `PadCropGroundTruth.kt` (`skainet-backend-cpu`, commonTest) | `PadCropTest`, every target |
| `TS-012` Silero VAD | ONNX Runtime | `SileroVadGroundTruth.kt` (`skainet-io-onnx`, jvmTest) | `SileroVadImportParityTest` |
| `TS-023` ONNX operators | ONNX Runtime | `OnnxOperatorsGroundTruth.kt` (`skainet-io-onnx`, jvmTest) | `OnnxOperatorsGroundTruthTest`: imports the model stored with each case |
| `TS-101` GGUF dequantization | llama.cpp | `GgufIqTables.kt` (commonMain), `GgufIqDequantReference.kt` and `GgufQuantDequantReference.kt` (commonTest) of `skainet-io-gguf` | the dequantizers themselves and their tests, every target |

`TS-010` and `TS-011` are also validated by this module's harness (`conv_transpose2d` and
`group_norm` in `OperationExecutor`). `group_norm` runs the `GroupNormalization` layer, so the
validator needs an execution context: `GroundTruthValidator(context)`.

The export list is in this module's `build.gradle.kts` (`groundTruthFixtureExports`). To add a
suite, add one line there. The exported object declares its own `Tensor` and `Case` classes, so
the module that holds it needs no dependency on this one.

```bash
# After a suite in the list changed: generate, export, commit the Kotlin files.
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:generateGroundTruth
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:exportGroundTruthFixtures

# What CI runs: fails when a committed file is not the export of its suite.
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:checkGroundTruthFixtures
```

The check compares numbers with a tolerance (`1e-6` absolute, `1e-5` relative), because the
reference rounds differently on another CPU, and everything else exactly.

#### The llama.cpp reference (`TS-101`)

The GGUF dequantizers are held to llama.cpp, not to PyTorch. The suite is in the `llamacpp`
module of `skainet-ground-truth`, which has its own runner and its own Docker image: a C
harness is linked against llama.cpp's own `ggml-quants.c` at a pinned commit, and every case is
decoded a second time with gguf-py. The contract is bit-exact (`Float.toRawBits()` equality, no
tolerance), and the generated fixtures are the same on arm64 and x86-64.

`DequantReferenceExporter` writes three Kotlin files into `skainet-io-gguf`. One of them,
`GgufIqTables.kt`, is production code: the constant tables the decoders index. The harness of
this module does not validate these cases itself: it would read the reference through the GGUF
reader whose decoders are under test.

```bash
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:buildDequantReferenceDocker
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:generateDequantFixtures
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:exportDequantReference

# What CI runs: exact comparison.
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:checkDequantReference
```

To move to another llama.cpp commit, change `LLAMA_CPP_COMMIT` in
`skainet-ground-truth/llamacpp/Dockerfile`, then run the three tasks above.

## Tolerance Configuration

Different operations require different tolerances due to floating-point precision:

```mermaid
graph LR
    subgraph "Tolerance Levels"
        STRICT["STRICT<br/>1e-6<br/>Basic arithmetic"]
        STANDARD["STANDARD<br/>1e-5<br/>Most operations"]
        RELAXED["RELAXED<br/>1e-4<br/>Transcendentals"]
        GRADIENT["GRADIENT<br/>1e-4<br/>Backprop"]
    end

    subgraph "Operations"
        ADD[add, subtract<br/>multiply, divide]
        CONV[conv2d, matmul]
        ACT[sigmoid, gelu<br/>softmax]
        GRAD[gradients]
    end

    ADD --> STRICT
    CONV --> STANDARD
    ACT --> RELAXED
    GRAD --> GRADIENT
```

## Test Suite Organization

```
skainet-ground-truth/pytorch/
├── Dockerfile              # Docker image definition
├── pyproject.toml          # Python dependencies
├── requirements.txt
├── src/
│   ├── TS-001/            # Convolution operations
│   │   ├── UC-001.py      # Basic conv2d
│   │   ├── UC-002.py      # Strided conv2d
│   │   └── ...
│   ├── TS-002/            # Slicing operations
│   ├── TS-003/            # Flatten operations
│   ├── TS-006/            # Broadcasting
│   ├── TS-007/            # Advanced slicing
│   ├── TS-008/            # Classification and regression metrics (metric cases)
│   ├── TS-009/            # Optimizers (optimizer cases)
│   ├── TS-010/            # Transposed convolution
│   ├── TS-011/            # Group normalization
│   ├── TS-012/            # Silero VAD against ONNX Runtime (model cases)
│   ├── TS-013/            # Attention, forward and backward (cases with gradients)
│   ├── TS-015/            # Global and 1D pooling, forward and backward (cases with gradients)
│   ├── TS-016/            # MSLE and MAPE losses, forward and backward (cases with gradients)
│   ├── TS-017/            # Zero padding and cropping, forward and backward (cases with gradients)
│   ├── TS-018/            # Activations, forward and backward (cases with gradients)
│   ├── TS-021/            # Softmax and cross-entropy where one logit dominates (cases with gradients)
│   ├── TS-022/            # Distillation from teacher logits (cases with gradients)
│   ├── TS-024/            # Comparisons, logic and where (where with gradients)
│   └── TS-025/            # 64-bit integers (tensors stored as I64 and I32)
└── results/               # Generated GGUF files (not in git)
    ├── TS-001/
    │   ├── TS_001_UC_001.basic_2D_convolution.gguf
    │   └── ...
    └── ...

skainet-ground-truth/llamacpp/   # llama.cpp reference, own runner and Docker image
├── Dockerfile              # pins the llama.cpp commit
├── llamaref/               # the runner: python -m llamaref src results
├── src/
│   └── TS-101/            # GGUF dequantization: harness.c, UC-001.py, UC-002.py
└── results/               # Generated GGUF files (not in git)
```

## Gradle Tasks

```mermaid
graph TB
    subgraph "Ground Truth Tasks"
        BUILD["buildGroundTruthDocker<br/>Build Docker image"]
        GENERATE["generateGroundTruth<br/>Run Docker, create GGUF"]
        CLEAN["cleanGroundTruth<br/>Delete GGUF files"]
        LIST["listGroundTruth<br/>Show available tests"]
    end

    subgraph "Test Tasks"
        TEST["jvmTest<br/>Run validation tests"]
    end

    BUILD --> GENERATE
    GENERATE --> TEST
```

### Usage

```bash
# The two Docker tasks need --no-configuration-cache.

# First time setup: build Docker image
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:buildGroundTruthDocker

# Generate ground truth GGUF files
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:generateGroundTruth

# Run validation tests
./gradlew :skainet-test:skainet-test-groundtruth:jvmTest

# List available test suites
./gradlew :skainet-test:skainet-test-groundtruth:listGroundTruth

# Clean generated files
./gradlew :skainet-test:skainet-test-groundtruth:cleanGroundTruth
```

## Quantizers against llama.cpp

Suite TS-102 of the `llamacpp` module holds the blocks llama.cpp's own `quantize_*` writes for
seven fixed signals, for every type a GGUF file can hold quantized. `checkQuantizeReference`
quantizes the same floats with SKaiNET and compares the bytes; no tolerance applies. It covers
the types SKaiNET has a quantizer for (Q4_0, Q8_0, TQ1_0, TQ2_0) and prints the others. A new
quantizer is added to `QuantizeReferenceCheck.QUANTIZERS` and is then held to the reference.

```bash
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:buildDequantReferenceDocker
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:generateDequantFixtures
./gradlew :skainet-test:skainet-test-groundtruth:checkQuantizeReference
```

## Reading SKaiNET's GGUF files back

The checks above go one way: a reference writes, SKaiNET reads. For `GGUFWriter` it is the
other way round. `writeGgufWriterSamples` writes GGUF files with tensors of rank 1 to 4 and an
`expected.json` into `build/gguf-writer-samples`. `checkGgufWriterReadback` hands that folder to
the `readback` command of skainet-ground-truth's `llamacpp` module, which opens every file with
`gguf-py` and with llama.cpp's own C reader and fails when a type, a shape or a value differs.

```bash
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:buildDequantReferenceDocker
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:checkGgufWriterReadback
```

`skainet-quantize` is checked the same way. `writeQuantizeCliSamples` writes a small checkpoint
as SafeTensors and, with the same values, as an F32 GGUF file. The tool then runs on the
SafeTensors file as its own process (`runQuantizeCli0` to `2`: Q8_0, Q4_0, and Q8_0 with
`--keep-f32`); this module does not depend on the tool. `checkQuantizeCliReadback` has
llama.cpp quantize the F32 file itself and fails unless the tool's output holds exactly those
bytes, tensor by tensor, with the right type and dimensions.

```bash
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:checkQuantizeCliReadback
```

## SafeTensors against the `safetensors` library

SafeTensors files are checked in both directions against the `safetensors` library, in the
image `buildGroundTruthDocker` builds (the `stref` commands of the `pytorch` module).

**SKaiNET writes, the reference reads.** `writeSafeTensorsWriterSamples` writes files with
`SafeTensorsWriter`: every dtype, a scalar, a tensor without elements, names and metadata that
need escaping. `checkSafeTensorsWriterReadback` opens them with the `safetensors` library and
with PyTorch and compares dtype, shape, bytes and metadata. The F16 tensor converted from FP32
must hold the half floats NumPy and PyTorch convert the same values to.

**The reference writes, SKaiNET reads.** `generateSafeTensorsReference` has `safetensors` write
files from PyTorch tensors and NumPy arrays, with a manifest of the bytes of every tensor.
`checkSafeTensorsReference` reads them with `StreamingSafeTensorsReader` and compares.

```bash
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:buildGroundTruthDocker
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:checkSafeTensorsWriterReadback
./gradlew --no-configuration-cache :skainet-test:skainet-test-groundtruth:checkSafeTensorsReference
```

Not compared: the conversion from FP32 to BF16. `SafeTensorsWriter.tensorBF16` truncates by
decision (`Bf16Codec`); PyTorch rounds to nearest, so about every second value is one step
apart. Only BF16 values that need no rounding are in the samples.

## Adding New Test Cases

### 1. Create Python Test (in skainet-ground-truth)

```python
# src/TS-001/UC-009.py
import torch
from gt.core import Executable

@Executable("Dilated Convolution with stride 2")
def dilated_conv_stride2():
    x = torch.randn(1, 3, 32, 32, requires_grad=True)
    conv = torch.nn.Conv2d(3, 16, kernel_size=3, stride=2, dilation=2)
    y = conv(x)
    return [x, conv.weight, conv.bias], y
```

### 2. Regenerate Ground Truth

```bash
./gradlew generateGroundTruth
```

### 3. Add Kotlin Validation (optional - for specific params)

```kotlin
@Test
fun `validate dilated conv with stride 2`() {
    val testCase = GroundTruthLoader.load("path/to/test.gguf")
    validator.assertValid(testCase, params = operationParams {
        stride(2)
        dilation(2)
    })
}
```

## Validation Report Format

```
============================================================
Validation Report: Basic 2D Convolution
============================================================
Operation: conv2d
Test Suite: TS-001
Use Case: UC-001
Source: results/TS-001/TS_001_UC_001.basic_2D_convolution.gguf

Forward Pass: PASSED
  Max absolute difference: 2.384185e-07
  Max relative difference: 1.192092e-06

Overall: PASSED
============================================================
```

## Error Handling

```mermaid
flowchart TB
    START[Start Validation] --> CHECK_AVAIL{Ground Truth<br/>Available?}

    CHECK_AVAIL -->|No| SKIP[Skip Test<br/>AssumptionViolatedException]
    CHECK_AVAIL -->|Yes| LOAD[Load GGUF]

    LOAD --> CHECK_OP{Operation<br/>Supported?}

    CHECK_OP -->|No| FAIL_OP[Fail: Unsupported<br/>Operation]
    CHECK_OP -->|Yes| EXECUTE[Execute in SKaiNET]

    EXECUTE --> COMPARE{Values<br/>Match?}

    COMPARE -->|Yes| PASS[PASS]
    COMPARE -->|No| FAIL_VAL[FAIL: Value Mismatch<br/>Show diff details]
```

## CI/CD Integration

```yaml
# .github/workflows/ground-truth.yml
name: Ground Truth Validation

on: [push, pull_request]

jobs:
  validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Set up Docker
        uses: docker/setup-buildx-action@v3

      - name: Build ground truth Docker image
        run: ./gradlew buildGroundTruthDocker

      - name: Generate ground truth
        run: ./gradlew generateGroundTruth

      - name: Run validation tests
        run: ./gradlew :skainet-test:skainet-test-groundtruth:jvmTest

      - name: Upload test reports
        uses: actions/upload-artifact@v4
        with:
          name: ground-truth-reports
          path: '**/build/reports/tests/**'
```

## Summary

The ground truth testing architecture provides:

1. **Isolation**: PyTorch runs in Docker, no Python setup needed in SKaiNET
2. **Reproducibility**: GGUF files capture exact tensor values
3. **Automation**: Gradle tasks handle Docker orchestration
4. **Flexibility**: Easy to add new test cases in Python
5. **Detailed Reporting**: Clear pass/fail with numerical differences
6. **CI-Ready**: Integrates with standard CI/CD pipelines
