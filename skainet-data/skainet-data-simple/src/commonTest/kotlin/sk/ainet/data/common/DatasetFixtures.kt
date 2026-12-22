package sk.ainet.data.common

/**
 * Small dataset files in the formats of the real ones, compressed with zlib 1.2.12 through Python:
 * an IDX image and label file with 5 images, and a CIFAR-10 archive with 3 images in each batch.
 * Generated; do not edit by hand.
 */
internal object DatasetFixtures {
    val IDX_IMAGES_GZ: String =
        "1f8b08000000000002ff6360e060666060600562193066e7139551d632b4b077f30d894eca2c28af6bed993c6be18af5dbf6" +
        "3290097c82a31233f2cb6a5bba27cd5cb07cddd63d874f5dbc71ffd9db2fbf9938c93573c6fc656bb7ec3e74f2c2f57b4fdf" +
        "7cfec5c8c12f26aba26d64e9e0ee174aae994f5e7ffa89cbffe49a69606ee78acbffe49a59d3dc351197ffc935f3c4f96b77" +
        "71f99f5c3345a4953471f99f5c3313d2f34a71f99f5c33d76cde751097ffc935132d990b88cba9ea185b397af887c5a6906b" +
        "265a328f49ce2aaca86feb9d327bd1ca0de49a89259b1f397de9e683e7efbefe21d74c2cd91cee7f72cdc492cde1fe27d74c" +
        "1cc51cd8ffe49a89a39803fb9f5c3371147360ff936b269e62fe08b966a225f3eca2ca86f6bea97316afdab8633fb966a225" +
        "f3edfb8e9eb97cebe18bf7dffeb270936b265a3267e612949057d335b176f20c0827d74c2cd91cee7f72cdc492cde1fe27d7" +
        "4c2cd91cee7f72cdc451cc81fd4fae99388a39b0ffc93513473107f63fb966a225f36367afdc7ef4f2c3f77fac3cc252e49a" +
        "8996cc852415d4f54c6d9cbd0223e2d3c835132d99c7a5e614573576f44f9bbb64f52672cdc492cde1fe27d74c2cd91cee7f" +
        "72cdc492cde1fe27d74c1cc51cd8ffe49a89a39803fb9f5c3371147360ff936b269e62fe18b966a225f3dc92eaa6ce09d3e7" +
        "2d05b5cdc835132d99ef3c70fcdcd53b8f5f7dfcf19f8d975c33b16473450d7d335b17efa04872cdc492cde1fe27d74c2cd9" +
        "1cee7f72cdc451cc81fd4fae99388a39b0ffc93513473107f63fb966e229e615f1e90300bd293305600f0000"

    val IDX_LABELS_GZ: String =
        "1f8b08000000000002ff6360e0606460606065676264600100ffe73e140d000000"

    val CIFAR10_TAR_GZ: String =
        "1f8b08000000000002ffedda594f13611886e1522828eefbae755f5b3a4c0b27c6bf4206a88104882963e2cfb70c9c58b146" +
        "5f6803df759f94f48483c924d793be1bdb5f8b412bebb4d68b7263abbfdf5adfde5baa9d6c9d612bdd6ef5396cf4f3f7bfb3" +
        "2c5fc96acd5e6d027ddf2f8b41b3594bb48de39effd1dfeddd7e59b4cb1fe5693fff2c1b79fedd6e2faf353b9effa9576c0f" +
        "beed147bfdc59abcff47efff6651166bd5176b597bf8c5a9beffcbcb9d4e3efafee7dd9ef7ff4c3413ac1e6c36d85cb046b0" +
        "f9600bc12e04bb186c31d8a56097835d097635d8b560d783dd087633d8ad60b783dd097637d8bd60f7833d08f630d8a3608f" +
        "833d09f634d8b360cd60cf83bd08f632d8ab60af83bd09f636d8bb60ef837d08f631d8a760ad60ed604bc166d89ffdd99ffd" +
        "d99ffdd99ffdd99ffdd93f09fb573fb7d4d99ffdd99ffdd99ffdd99ffdd99ffdd93f09fb1fde5bc9fddf9feeff96a775ffb7" +
        "e2fe6f22e77b66bfd96ff69bfd66bfd96ff69bfd66bfd96ff62730fb8faab33ffbb33ffbb33ffbb33ffbb33ffbb37f12f6af" +
        "9a657ff6677ff6677ff6677ff6677ff667ff24eceffecffddff8fbbf7c5af77fabeeff2651ddec37fbcd7eb3dfec37fbcd7e" +
        "b3dfec37fbcdfe0466ff5f7ffe637ff6677ff6677ff6677ff6677ff667fff364ffaa39f6677ff6677ff6677ff6677ff6677f" +
        "f64fc2feeeffdcff8dbfffeb4ee9feafd771ff378966cd7eb3dfec37fbcd7eb3dfec37fbcd7eb3dfec4f60f68ffefcc7feec" +
        "cffeeccffeeccffeeccffeeccffee7dafe550df6677ff6677ff6677ff6677ff6677ff64fc2feeeffdcff8dbfffeb4debfe2f" +
        "73ff3789e6cc7eb3dfec37fbcd7eb3dfec37fbcd7eb3dfec4f60f60fcb8635d89ffdd99ffdd99ffdd99ffdd99ffdd93f09fb" +
        "57cdb33ffbb33ffbb33ffbb33ffbb33ffbb37f12f6af7204e7feefd7fbbfb2bf5f1edeff9dc0f5df7fddff65abb9fbbf49d4" +
        "30fbcd7eb3dfec37fbcd7eb3dfec37fbcd7eb33f81d9ff6f3fffb13ffbb33ffbb33ffbb33ffbb33ffbb3ff19b77fd502fbb3" +
        "3ffbb33ffbb33ffbb33ffbb33ffb27617ff77feeff8eb9ff1bf48bcddd7e7babdcdd3989ff31fefeefa0d591fbbfbcd7e9ba" +
        "ff9b449f0f1ef2d2172f82244992244992244992244967b89f429c356e00180100"

    val LABELS: List<Byte> = listOf(7, 2, 1, 0, 4)

    /** Pixel j of image i, as the generator wrote it. */
    fun pixel(i: Int, j: Int): Byte = if ((j / 28 + i) % 3 == 0) ((i * 31 + j * 7) % 256).toByte() else 0

    /** Label and pixel j of image i in batch k of the archive (0..4 training, 5 test). */
    fun cifarLabel(k: Int, i: Int): Byte = ((k + i) % 10).toByte()
    fun cifarPixel(k: Int, i: Int, j: Int): Byte = (((k * 17 + i * 5 + j) / 64) % 256).toByte()
}
