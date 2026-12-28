package sk.ainet.data.mnist

/**
 * Common entry points for obtaining MNIST datasets across platforms.
 *
 * Provides a tiny factory to get the platform-specific MNISTLoader and
 * convenience suspend functions to download and parse the train/test sets.
 *
 * **In a browser** (Kotlin/JS and Kotlin/Wasm) the default addresses do not work: their server
 * sends no `Access-Control-Allow-Origin` header, so the page may not read the files. Serve the
 * four files with your page and pass their addresses:
 *
 * ```kotlin
 * val origin = window.location.origin
 * val config = MNISTLoaderConfig(
 *     trainImagesUri = "$origin/mnist/${MNISTConstants.TRAIN_IMAGES_FILENAME}",
 *     trainLabelsUri = "$origin/mnist/${MNISTConstants.TRAIN_LABELS_FILENAME}",
 *     testImagesUri = "$origin/mnist/${MNISTConstants.TEST_IMAGES_FILENAME}",
 *     testLabelsUri = "$origin/mnist/${MNISTConstants.TEST_LABELS_FILENAME}",
 * )
 * val train = MNIST.loadTrain(config)
 * ```
 */
public object MNIST {
    /**
     * Create a platform-specific MNISTLoader using the provided config.
     */
    public fun loader(config: MNISTLoaderConfig = MNISTLoaderConfig()): MNISTLoader = createMNISTLoader(config)

    /**
     * Download (with caching if supported) and return the MNIST training dataset.
     */
    public suspend fun loadTrain(config: MNISTLoaderConfig = MNISTLoaderConfig()): MNISTDataset =
        loader(config).loadTrainingData()

    /**
     * Download (with caching if supported) and return the MNIST test dataset.
     */
    public suspend fun loadTest(config: MNISTLoaderConfig = MNISTLoaderConfig()): MNISTDataset =
        loader(config).loadTestData()
}

/**
 * Expect/actual factory function implemented per platform that returns the concrete
 * MNISTLoader implementation (e.g., MNISTLoaderJvm, MNISTLoaderAndroid, ...).
 */
public expect fun createMNISTLoader(config: MNISTLoaderConfig): MNISTLoader
