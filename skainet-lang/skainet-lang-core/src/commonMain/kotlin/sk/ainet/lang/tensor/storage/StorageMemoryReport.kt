@file:Suppress("DEPRECATION")

package sk.ainet.lang.tensor.storage

import sk.ainet.InternalSkainetApi
import sk.ainet.lang.tensor.Shape

/**
 * Diagnostic snapshot of a single tensor's memory characteristics.
 *
 * Used for regression testing (assert no unexpected copies), on-device
 * memory budgeting, and debug reporting.
 */
@InternalSkainetApi
public data class StorageMemoryReport(
    val shape: Shape,
    val dtype: sk.ainet.lang.types.DType,
    val encoding: TensorEncoding,
    val ownership: Ownership,
    val placement: Placement,
    val logicalBytes: Long,
    val physicalBytes: Long,
    val isFileBacked: Boolean,
    val isMutable: Boolean
) {
    /** Compression ratio: logical / physical. >1 means the encoding is smaller than dense. */
    val compressionRatio: Double
        get() = if (physicalBytes > 0) logicalBytes.toDouble() / physicalBytes else 1.0

    override fun toString(): String = buildString {
        append("StorageMemoryReport(")
        append("shape=$shape, ")
        append("logical=${dtype.name}, ")
        append("encoding=${encoding.name}, ")
        append("ownership=$ownership, ")
        append("placement=${placement.device}/${placement.domain}, ")
        append("logicalBytes=$logicalBytes, ")
        append("physicalBytes=$physicalBytes, ")
        append("ratio=${((compressionRatio * 100).toLong() / 100.0)}, ")
        append("fileBacked=$isFileBacked, ")
        append("mutable=$isMutable")
        append(")")
    }
}

/**
 * How the bytes a report describes are held. A view reports [OWNED] when its storage was allocated
 * for it, [BORROWED] when someone else's array or storage is behind it, [FILE_BACKED] for a mapped
 * file and [DEVICE_RESIDENT] for device memory.
 */
@InternalSkainetApi
public enum class Ownership {
    OWNED,
    BORROWED,
    FILE_BACKED,
    DEVICE_RESIDENT
}
