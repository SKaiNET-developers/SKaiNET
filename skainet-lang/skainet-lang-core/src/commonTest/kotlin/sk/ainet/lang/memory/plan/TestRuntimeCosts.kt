package sk.ainet.lang.memory.plan

/**
 * A cost model for planner tests: a cache that grows with the context and a fixed scratch buffer.
 * It stands for whatever an architecture library supplies; the planner does not know what the
 * bytes are for.
 */
internal class CacheAndScratch(
    private val cacheBytesPerToken: Long,
    private val scratchBytes: Long,
    private val label: String = "dense",
    private val cheaperVariant: RuntimeCostAlternative? = null,
) : RuntimeCostModel {
    override fun costs(ctx: Int): List<RuntimeCost> = listOf(
        RuntimeCost("cache", "$label @ ctx $ctx", cacheBytesPerToken * ctx, CostScope.MODEL),
        RuntimeCost("scratch", "one pass", scratchBytes, CostScope.STEP),
    )

    override fun cheaper(): RuntimeCostAlternative? = cheaperVariant

    companion object {
        /** A dense cache that offers a variant a quarter its size, behind the hint `--cache compressed`. */
        fun denseWithCompressedVariant(cacheBytesPerToken: Long, scratchBytes: Long): CacheAndScratch = CacheAndScratch(
            cacheBytesPerToken, scratchBytes,
            cheaperVariant = RuntimeCostAlternative(
                "compressed cache", "--cache compressed",
                CacheAndScratch(cacheBytesPerToken / 4, scratchBytes, label = "compressed"),
            ),
        )
    }
}
