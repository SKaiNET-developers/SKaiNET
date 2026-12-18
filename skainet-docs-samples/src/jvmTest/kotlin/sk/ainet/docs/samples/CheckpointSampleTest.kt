package sk.ainet.docs.samples

import java.io.File
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** The claims of the how-to page "Save and resume a training run". */
class CheckpointSampleTest {

    private fun withFile(block: (String) -> Unit) {
        val directory = File.createTempFile("checkpoint", "").also { it.delete(); it.mkdir() }
        try {
            block(File(directory, "run.safetensors").path)
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun a_resumed_run_gives_the_same_reports_as_one_that_never_stopped() = withFile { file ->
        val uninterrupted = CheckpointSample.train(epochs = 20)

        val firstHalf = CheckpointSample.train(epochs = 10, file = file)
        val secondHalf = CheckpointSample.resume(file, lastEpoch = 20)

        assertEquals((11..20).toList(), secondHalf.map { it.epoch })
        assertEquals(uninterrupted.map { it.loss }, (firstHalf + secondHalf).map { it.loss })
        assertEquals(uninterrupted.map { it.validation?.loss }, (firstHalf + secondHalf).map { it.validation?.loss })
        assertTrue(CheckpointSample.resume(file, lastEpoch = 20).isEmpty(), "the file is at epoch 20 now")
        assertTrue(File(file).parentFile.list()!!.contentEquals(arrayOf("run.safetensors")), "no temporary file is left")
    }

    @Test
    fun an_epoch_that_was_cut_short_is_not_saved() = withFile { file ->
        assertEquals(2, CheckpointSample.stopInsideAnEpoch(file))
    }

    @Test
    fun the_best_epoch_is_what_the_file_holds() = withFile { file ->
        val (best, loaded) = CheckpointSample.keepTheBest(file)
        assertEquals(best, loaded)
    }

    @Test
    fun a_model_that_loaded_the_weights_gives_the_same_answers() = withFile { file ->
        val (trained, loaded) = CheckpointSample.share(file)
        assertContentEquals(trained, loaded)
    }
}
