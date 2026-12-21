package models

import kotlinx.serialization.Serializable

/**
 * One supported ONNX operator, emitted by `OnnxCoverageDumpTest` into `onnx-coverage.json` and
 * rendered into the ONNX column and table of `ops-status-matrix.adoc`.
 */
@Serializable
data class OnnxOperatorCoverage(
    val name: String,
    /** What a node needs to run; empty when every form runs. */
    val limits: String = "",
    /** Names of the compute-graph operations the operator was imported as. */
    val runsAs: List<String> = emptyList(),
    /** One-node models of ground truth suite TS-023 that check the operator. */
    val cases: Int = 0,
)
