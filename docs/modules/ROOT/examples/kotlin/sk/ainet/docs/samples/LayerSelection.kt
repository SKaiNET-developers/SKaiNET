package sk.ainet.docs.samples

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.nn.hooks.forwardHooks
import sk.ainet.lang.nn.topology.select
import sk.ainet.lang.nn.topology.selectOrEmpty
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32

/** Finding layers by role and name. Used by the how-to page "Find layers in a model". */
object LayerSelection {
    private val context = DirectCpuExecutionContext()

    // tag::model[]
    fun model(): Module<FP32, Float> = sequential<FP32, Float>(context) {
        input(8)
        for (i in 0 until 3) {
            stage("block.$i", roles = setOf("block")) {     // a name says which, a role says what
                dense(8, id = "fc")
                layerNorm(intArrayOf(8), id = "norm")       // has the role "norm" by itself
            }
        }
        stage("head", roles = setOf("head")) {
            dense(2, id = "fc")
        }
    }
    // end::model[]

    fun selections(): List<List<String>> {
        val model = model()
        // tag::select[]
        val allNorms = model.select(".norm")                  // by role, at any depth
        val oneLayer = model.select("block.1/fc")             // by path
        val normsInBlocks = model.select(".block .norm")      // a role inside a role
        val firstBlockNorm = model.select(".block[0] .norm")  // the first block only
        val headLayer = model.select(".head fc")              // a name directly inside a role
        // end::select[]
        return listOf(allNorms, oneLayer, normsInBlocks, firstBlockNorm, headLayer).map { found -> found.map { it.path } }
    }

    fun kotlinDoesTheRest(): Int {
        val model = model()
        // tag::kotlin[]
        val weights = model.select(".block[0..1] fc")
            .flatMap { it.module.params }
            .sumOf { it.value.shape.volume }
        // end::kotlin[]
        return weights
    }

    fun nothingFound(): Pair<String, Int> {
        val model = model()
        // tag::error[]
        val message = runCatching { model.select(".block .nrm") }.exceptionOrNull()!!.message!!
        val none = model.selectOrEmpty(".block .nrm").size      // 0, and no error
        // end::error[]
        return message to none
    }

    fun observed(): List<String> {
        val model = model()
        // tag::hooks[]
        val seen = ArrayList<String>()
        val hooks = forwardHooks<FP32, Float> {
            observe(model.select(".block .norm")) { call -> seen += "${call.module.name} ${call.output.shape}" }
        }
        val run = DirectCpuExecutionContext(_hooks = hooks)
        model.forward(run.fromFloatArray(Shape(1, 8), FP32::class, FloatArray(8)), run)
        // end::hooks[]
        return seen
    }
}
