package sk.ainet.docs.samples

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.nn.topology.assignTensorIds
import sk.ainet.lang.types.FP32

/** Default names, names of your own, and the ids they give. Used by the how-to page "Name the layers of a model". */
object LayerNames {
    private val context = DirectCpuExecutionContext()

    fun ids(): List<String> {
        // tag::model[]
        val model = sequential<FP32, Float>(context) {
            input(2)
            dense(4)                       // linear-1, after its position
            sequential { dense(4) }        // sequential-2, with linear-0 inside
            stage("head") {                // a name of your own
                dense(1, id = "score")
            }
        }
        val ids = model.assignTensorIds("model").tensors.keys.map { it.canonical }
        // end::model[]
        return ids
    }
}
