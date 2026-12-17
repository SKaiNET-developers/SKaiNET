package sk.ainet.docs.samples

import kotlin.test.Test
import kotlin.test.assertEquals

class LayerNamesSampleTest {
    @Test
    fun theIdsAreThoseOnThePage() {
        assertEquals(
            listOf("model.linear-1", "model.sequential-2.linear-0", "model.head.score").flatMap { listOf("$it.weight", "$it.bias") },
            LayerNames.ids(),
        )
    }
}
