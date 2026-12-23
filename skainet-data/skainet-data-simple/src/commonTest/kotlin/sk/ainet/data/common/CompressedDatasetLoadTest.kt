package sk.ainet.data.common

import kotlinx.coroutines.test.runTest
import kotlinx.io.buffered
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem
import kotlinx.io.files.SystemTemporaryDirectory
import kotlinx.io.write
import sk.ainet.data.cifar10.CIFAR10LoaderConfig
import sk.ainet.data.cifar10.createCIFAR10Loader
import sk.ainet.data.cifar10.CommonCifar10Batches
import sk.ainet.data.fashionmnist.FashionMNISTLoaderConfig
import sk.ainet.data.fashionmnist.createFashionMNISTLoader
import sk.ainet.data.mnist.MNISTLoaderConfig
import sk.ainet.data.mnist.MNISTLoaderFactory
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * The public loaders with compressed files, on every target that has files (#1424): the loader
 * of the target is taken from its factory and given `file://` URIs of a small `.gz` pair and a
 * small `.tar.gz`. In a browser there is no file to read and the cases return early.
 */
class CompressedDatasetLoadTest {

    private fun canUseFiles(): Boolean = try {
        val probe = Path(SystemTemporaryDirectory, "skainet-probe-${Random.nextInt().toUInt()}")
        SystemFileSystem.sink(probe).close()
        SystemFileSystem.delete(probe)
        true
    } catch (_: Throwable) {
        false
    }

    private class Workspace {
        val root = Path(SystemTemporaryDirectory, "skainet-datasets-${Random.nextInt().toUInt()}")
        val cache = Path(root, "cache")

        init {
            SystemFileSystem.createDirectories(root)
        }

        fun file(name: String, hex: String): String = file(name, ArchiveFixtures.bytes(hex))

        fun file(name: String, content: ByteArray): String {
            val path = Path(root, name)
            SystemFileSystem.sink(path).buffered().use { it.write(content) }
            return "file://$path"
        }

        fun delete(path: Path = root) {
            if (SystemFileSystem.metadataOrNull(path)?.isDirectory == true) SystemFileSystem.list(path).forEach { delete(it) }
            SystemFileSystem.delete(path, mustExist = false)
        }
    }

    @Test
    fun mnist_is_loaded_from_gzip_files() = runTest {
        if (!canUseFiles()) return@runTest
        val work = Workspace()
        try {
            val images = work.file("train-images-idx3-ubyte.gz", DatasetFixtures.IDX_IMAGES_GZ)
            val labels = work.file("train-labels-idx1-ubyte.gz", DatasetFixtures.IDX_LABELS_GZ)
            val loader = MNISTLoaderFactory.create(
                MNISTLoaderConfig(cacheDir = work.cache.toString(), trainImagesUri = images, trainLabelsUri = labels)
            )
            val data = loader.loadTrainingData()
            assertEquals(DatasetFixtures.LABELS, data.images.map { it.label })
            for ((i, image) in data.images.withIndex()) {
                assertEquals(784, image.image.size)
                for (j in 0 until 784) assertEquals(DatasetFixtures.pixel(i, j), image.image[j], "image $i pixel $j")
            }
        } finally {
            work.delete()
        }
    }

    @Test
    fun fashion_mnist_is_loaded_from_gzip_files() = runTest {
        if (!canUseFiles()) return@runTest
        val work = Workspace()
        try {
            val loader = createFashionMNISTLoader(
                FashionMNISTLoaderConfig(
                    cacheDir = work.cache.toString(),
                    testImagesUri = work.file("t10k-images-idx3-ubyte.gz", DatasetFixtures.IDX_IMAGES_GZ),
                    testLabelsUri = work.file("t10k-labels-idx1-ubyte.gz", DatasetFixtures.IDX_LABELS_GZ),
                )
            )
            val data = loader.loadTestData()
            assertEquals(DatasetFixtures.LABELS, data.images.map { it.label })
            assertEquals(DatasetFixtures.pixel(3, 84), data.images[3].image[84])
        } finally {
            work.delete()
        }
    }

    @Test
    fun cifar10_is_loaded_from_a_tar_gz_archive() = runTest {
        if (!canUseFiles()) return@runTest
        val work = Workspace()
        try {
            val archive = work.file("cifar-10-binary.tar.gz", DatasetFixtures.CIFAR10_TAR_GZ)
            val loader = createCIFAR10Loader(CIFAR10LoaderConfig(cacheDir = work.cache.toString(), archiveUri = archive))
            val training = loader.loadTrainingData()
            assertEquals(15, training.images.size, "5 batches of 3 images")
            for (k in 0 until 5) for (i in 0 until 3) {
                val image = training.images[k * 3 + i]
                assertEquals(DatasetFixtures.cifarLabel(k, i), image.label, "batch $k image $i")
                for (j in 0 until 3072 step 97) assertEquals(DatasetFixtures.cifarPixel(k, i, j), image.image[j], "batch $k image $i byte $j")
            }
            val test = loader.loadTestData()
            assertEquals(listOf<Byte>(5, 6, 7), test.images.map { it.label })
        } finally {
            work.delete()
        }
    }

    @Test
    fun the_common_cifar10_reader_keeps_the_batches_on_disk_and_reads_them_without_the_archive() = runTest {
        if (!canUseFiles()) return@runTest
        val work = Workspace()
        try {
            val archive = work.file("cifar-10-binary.tar.gz", DatasetFixtures.CIFAR10_TAR_GZ)
            val config = CIFAR10LoaderConfig(cacheDir = work.cache.toString(), archiveUri = archive)
            val first = CommonCifar10Batches(config).batch("data_batch_2.bin")
            assertEquals(3 * 3073, first.size)
            assertEquals(DatasetFixtures.cifarLabel(1, 0), first[0])
            assertTrue(SystemFileSystem.exists(Path(work.cache, "cifar-10-batches-bin", "test_batch.bin")))

            // The archive is gone; a new reader has only the cache.
            SystemFileSystem.delete(Path(work.root, "cifar-10-binary.tar.gz"))
            val again = CommonCifar10Batches(config).batch("test_batch.bin")
            assertEquals(DatasetFixtures.cifarLabel(5, 2), again[2 * 3073])
        } finally {
            work.delete()
        }
    }

    @Test
    fun only_the_batch_files_of_the_archive_reach_the_cache() = runTest {
        if (!canUseFiles()) return@runTest
        val work = Workspace()
        try {
            val batch = ByteArray(3073) { 7 }
            val archive = work.file(
                "extra.tar.gz",
                ArchiveBuilders.gzipStored(
                    ArchiveBuilders.tar(
                        "cifar-10-batches-bin/data_batch_1.bin" to batch,
                        "cifar-10-batches-bin/other.bin" to byteArrayOf(1),
                        "cifar-10-batches-bin/readme.html" to byteArrayOf(2),
                    )
                ),
            )
            val batches = CommonCifar10Batches(CIFAR10LoaderConfig(cacheDir = work.cache.toString(), archiveUri = archive))
            assertEquals(batch.toList(), batches.batch("data_batch_1.bin").toList())
            val written = SystemFileSystem.list(Path(work.cache, "cifar-10-batches-bin")).map { it.name }
            assertEquals(listOf("data_batch_1.bin"), written)
        } finally {
            work.delete()
        }
    }

    @Test
    fun a_batch_file_that_is_in_the_archive_twice_is_refused_and_nothing_is_cached() = runTest {
        if (!canUseFiles()) return@runTest
        val work = Workspace()
        try {
            val archive = work.file(
                "twice.tar.gz",
                ArchiveBuilders.gzipStored(
                    ArchiveBuilders.tar(
                        "dir1/data_batch_1.bin" to ByteArray(3073) { 1 },
                        "dir2/data_batch_1.bin" to ByteArray(3073) { 2 },
                    )
                ),
            )
            val batches = CommonCifar10Batches(CIFAR10LoaderConfig(cacheDir = work.cache.toString(), archiveUri = archive))
            val error = assertFailsWith<DatasetArchiveFormatException> { batches.batch("data_batch_1.bin") }
            assertTrue(error.message!!.contains("data_batch_1.bin more than once"), error.message)
            assertTrue(!SystemFileSystem.exists(Path(work.cache, "cifar-10-batches-bin", "data_batch_1.bin")))
        } finally {
            work.delete()
        }
    }

    @Test
    fun the_decoded_size_of_a_dataset_file_is_limited() = runTest {
        if (!canUseFiles()) return@runTest
        val work = Workspace()
        try {
            val reader = CommonDatasetSourceReader(work.cache.toString(), useCache = false)
            val labels = work.file("labels.gz", DatasetFixtures.IDX_LABELS_GZ)
            assertEquals(13, reader.readGzipDecoded(labels, maxBytes = 13).size)
            assertFailsWith<DatasetArchiveFormatException> { reader.readGzipDecoded(labels, maxBytes = 12) }
        } finally {
            work.delete()
        }
    }

    @Test
    fun without_a_cache_the_common_readers_read_the_source_each_time() = runTest {
        if (!canUseFiles()) return@runTest
        val work = Workspace()
        try {
            val archive = work.file("cifar-10-binary.tar.gz", DatasetFixtures.CIFAR10_TAR_GZ)
            val batches = CommonCifar10Batches(CIFAR10LoaderConfig(cacheDir = work.cache.toString(), useCache = false, archiveUri = archive))
            assertEquals(3 * 3073, batches.batch("data_batch_1.bin").size)
            assertEquals(3 * 3073, batches.batch("data_batch_5.bin").size)
            assertTrue(!SystemFileSystem.exists(work.cache), "nothing is written when the cache is off")

            val reader = CommonDatasetSourceReader(work.cache.toString(), useCache = false)
            val labels = reader.readGzipDecoded(work.file("labels.gz", DatasetFixtures.IDX_LABELS_GZ))
            assertEquals(8 + 5, labels.size)
            // A plain path works like a file:// URI, and bytes that are not gzip come back unchanged.
            val plain = Path(work.root, "plain.bin").also { p -> SystemFileSystem.sink(p).buffered().use { it.write(byteArrayOf(1, 2, 3)) } }
            assertEquals(listOf<Byte>(1, 2, 3), reader.readGzipDecoded(plain.toString()).toList())
        } finally {
            work.delete()
        }
    }

    @Test
    fun cache_names_are_plain_file_names() {
        val name = CommonDatasetSourceReader.cacheName("https://example.org/a/../train-images-idx3-ubyte.gz?x=/../y")
        assertTrue(name.endsWith("-train-images-idx3-ubyte.gz"), name)
        for (uri in listOf("https://example.org/", "https://example.org/..", "https://example.org/a/%2e%2e%2f", "https://h/..\\..\\x")) {
            val n = CommonDatasetSourceReader.cacheName(uri)
            assertTrue('/' !in n && '\\' !in n && !n.startsWith('.') && n.isNotEmpty(), "$uri -> $n")
        }
    }
}
