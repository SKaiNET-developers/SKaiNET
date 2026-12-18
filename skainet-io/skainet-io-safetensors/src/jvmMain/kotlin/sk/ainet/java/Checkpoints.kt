@file:JvmName("Checkpoints")

package sk.ainet.java

import sk.ainet.context.ExecutionContext
import sk.ainet.io.safetensors.loadCheckpoint
import sk.ainet.io.safetensors.saveCheckpoint
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.training.RestoreReport
import sk.ainet.lang.types.DType

/**
 * Training checkpoints as files, for Java (SKEEP-011). A checkpoint is one SafeTensors file with the weights,
 * the buffers of the layers, the optimizer state and the number of the last finished epoch.
 *
 * ```java
 * // save after every epoch
 * loop.fit(train, validation, 50, 0, 1, report -> Checkpoints.save("run.safetensors", loop, report.getEpoch()));
 *
 * // later, in a new process, with the same model and optimizer built again
 * int done = Checkpoints.restore("run.safetensors", loop).getEpoch();
 * loop.fit(train, validation, 50 - done, 0, done + 1, null);
 * ```
 */
public object Checkpoints {

    /**
     * Saves the run of [loop] after [epoch] as the file [path]. A file that is already there is replaced, and
     * only after the new one is completely written. The directory must exist.
     *
     * @param epoch the last finished epoch.
     * @throws IllegalArgumentException if a tensor can't be stored, for example because it is quantized.
     */
    @JvmStatic
    public fun save(path: String, loop: TrainingLoop, epoch: Int) {
        saveCheckpoint(path, loop.checkpoint(epoch))
    }

    /**
     * Puts the checkpoint in the file [path] into the model and the optimizer of [loop].
     *
     * @return the last finished epoch, and the optimizer settings that differ from the saved run.
     * @throws IllegalArgumentException if the file is damaged or does not fit. The message lists every
     *         problem, and the model and the optimizer are as before.
     */
    @JvmStatic
    public fun restore(path: String, loop: TrainingLoop): RestoreReport =
        loop.restore(loadCheckpoint(path, loop.context()))

    /**
     * Saves the weights and buffers of [model] as the file [path], without an optimizer.
     *
     * @param metadata whatever the program wants to keep with them.
     */
    @JvmStatic
    @JvmOverloads
    public fun saveWeights(path: String, model: Module<*, *>, metadata: Map<String, String> = emptyMap()) {
        @Suppress("UNCHECKED_CAST")
        sk.ainet.io.safetensors.saveWeights(path, model as Module<DType, Any?>, metadata)
    }

    /**
     * Puts the weights and buffers in the file [path] into [model]. The file can be one of [saveWeights] or of
     * [save]; the optimizer state in it is not read.
     *
     * @throws IllegalArgumentException if the file is damaged or does not fit [model], which is then unchanged.
     */
    @JvmStatic
    public fun loadWeights(path: String, model: Module<*, *>, ctx: ExecutionContext) {
        @Suppress("UNCHECKED_CAST")
        sk.ainet.io.safetensors.loadWeights(path, model as Module<DType, Any?>, ctx)
    }
}
