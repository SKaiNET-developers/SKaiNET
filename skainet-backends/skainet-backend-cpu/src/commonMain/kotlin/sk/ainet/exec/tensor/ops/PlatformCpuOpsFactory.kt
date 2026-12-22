package sk.ainet.exec.tensor.ops

import sk.ainet.lang.tensor.data.TensorDataFactory
import sk.ainet.lang.tensor.ops.TensorOps

/** Ops constructor for this platform; the second argument is the [sk.ainet.context.schedule.Schedule] the ops run under (SKEEP-005). */
internal expect fun platformDefaultCpuOpsFactory(): (TensorDataFactory, sk.ainet.context.schedule.Schedule) -> TensorOps

/**
 * The schedule a `DirectCpuExecutionContext` runs under when none is given: core-count coroutines
 * on the JVM (today's matmul parallelism, now visible), [sk.ainet.context.schedule.Schedule.Sequential]
 * everywhere else.
 */
internal expect fun platformDefaultSchedule(): sk.ainet.context.schedule.Schedule

/**
 * [x] rounded to the nearest whole number, a half to the even neighbour, in the way that is
 * fastest on the platform (#1787). `kotlin.math.round` is one instruction on the JVM and a call
 * into the C library on native; on Wasm it is a routine that takes eight times as long as a
 * floor (1M floats: 5.1 ms against 0.6 ms), so the Wasm targets add and take away 2^52, which
 * rounds a double the same way in two additions (0.8 ms).
 */
internal expect fun roundHalfEven(x: Float): Float
