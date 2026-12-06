<div class="callout" markdown="1">
**本章概览**

- **第 4 步**使用 TMA 在全局内存（GMEM）与共享内存（SMEM）之间搬运分块（tile）。加载完成状态通过 mbarrier 追踪，而存储则使用异步提交与等待组（async commit and wait groups）。
- **第 5 步**将 A 和 B 缓冲区改造为双缓冲 SMEM 环形队列，并引入预取（prefetching）、阶段复用（stage reuse）与相位管理（phase management），建立起重叠 TMA 加载与 MMA 计算所需的缓冲结构。
- **第 6 步**加入分块调度器（tile scheduler），将内核转化为持久化内核（persistent kernel），使固定数量的 CTA 能够连续处理多个输出分块，同时提升 L2 缓存局部性。
</div>

上一章的内核以固定顺序处理每一个 K 分块：线程先将 A 和 B 拷贝到共享内存并等待所有写入完成，然后发射 MMA 并等待计算结束，之后才加载下一个分块。这种顺序易于理解且结果正确，但数据搬运与 Tensor Core 计算无法重叠。

本章延续前面构建的三个内核。第 4 步将线程驱动的 A、B 拷贝替换为 TMA；第 5 步提供两个共享内存阶段用于预取及后续重叠；第 6 步引入分块调度器，使驻留的 CTA 可以连续处理多个输出分块。到本章结束时，内核将具备异步分块搬运、可复用 SMEM 阶段以及持久化调度能力。下一章会把这些阶段分配给不同的 warp 角色，使其能够并发执行。

## 第 4 步：TMA 异步加载

第 1 步到第 3 步使用线程驱动的张量拷贝来搬运 A 和 B 分块：CTA 内的线程自行计算地址并执行对应的加载与存储指令。第 4 步切换到 TMA：只需由单个线程发射操作，其余的地址生成与分块传输工作均交由 TMA 引擎完成。从这里开始，示例均使用完整的 `M=N=K=4096` 问题规模。

> **第 4 步执行结构**
> - **作用域**：不变，单个 warpgroup。
> - **布局**：不变，沿用相同的 SMEM / TMEM / 寄存器分块布局。
> - **派发**：GMEM → SMEM 加载从同步的线程驱动张量拷贝迁移至 TMA 引擎。

### 发射 TMA 加载

首先对比第 3 步与第 4 步的代码。

**修改前（第 3 步）**：全部 128 个线程参与拷贝，随后通过 `cta_sync` 使共享内存写入对整个 CTA 可见：

```python
for copy_col in T.serial(BLK_K):
    Asmem[warp_id * 32 + lane_id, copy_col] = A[m_st + warp_id * 32 + lane_id, i * BLK_K + copy_col]
    Bsmem[warp_id * 32 + lane_id, copy_col] = B[n_st + warp_id * 32 + lane_id, i * BLK_K + copy_col]
T.ptx.fence.proxy.async_.shared__cta()
T.cuda.cta_sync()
```

**修改后（第 4 步）**：单个线程发射 TMA 加载，并由 mbarrier 追踪硬件传输何时完成：

```python
tid = warp_id * 32 + lane_id
if tid == 0:
    Tx.apply(
        T.ptx["cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"],
        Asmem[:, :], A[:, :], box=(BLK_M, BLK_K),
        coords=(m_st, i * BLK_K), swizzle=3, mbar=tma_bar.ptr_to([0]))
    Tx.apply(
        T.ptx["cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"],
        Bsmem[:, :], B[:, :], box=(BLK_N, BLK_K),
        coords=(n_st, i * BLK_K), swizzle=3, mbar=tma_bar.ptr_to([0]))
    T.ptx.mbarrier.arrive.expect_tx.shared__cta.b64(tma_bar.ptr_to([0]), byte_count)
T.cuda.mbarrier_wait(tma_bar.ptr_to([0]), phase)
```

`tid` 将 warp ID 与 lane ID 组合为 warpgroup 内的线程 ID，因此 `tid == 0` 精确选中唯一的一个线程。如果四个 warp 直接各自调用 `elect_sync()`，每个 warp 都会选出一个活跃 lane，从而导致四个线程重复发射 TMA 加载。当然也可以先用 `warp_id == 0` 保护再调用 `elect_sync()`；在这里直接使用 `tid == 0` 更加直观。

第 4 步在每次 TMA 加载之后仍然立即等待，因此加载与计算尚未重叠。这一步的变化在于将地址生成与分块搬运从 CTA 线程卸载到 TMA 引擎，减少了线程需要执行的拷贝指令数量。第 5 步将增加第二个 SMEM 阶段用于预取，而完整的角色级重叠将在第 7 步实现。

### TMA 加载与存储同步

发射 TMA 加载后，传输操作在 TMA 引擎上异步进行。`cta_sync()` 只能同步 CTA 内的线程，无法判断这项异步传输是否已经完成。因此，在 MMA 读取 SMEM 分块之前，必须通过 mbarrier 等待 TMA 加载结束。

下图以自上而下的时间线展示了这一交接过程。四条生命线分别代表发射线程（issuing thread）、TMA 引擎、mbarrier 以及消费数据的 MMA。图示采用了一个简化示例：A 和 B 分块各占 2048 字节，总传输量为 4096 字节。

![TMA 异步加载：同步流程](/assets/images/tma_sync_flow.svg)

图中的第 1 步和第 2 步发生在发射线程上。它先为 A 和 B 各启动一次 TMA 加载，随后执行 `arrive.expect_tx(4096)`。该操作向 mbarrier 报告一次线程到达，并登记尚待完成的 4096 字节异步传输量。此时待到达线程计数（pending arrival count）已归零，但待完成字节计数（pending byte count）仍为 4096，因此屏障尚未完成。

第 3 步由 TMA 引擎执行。随着 A 和 B 数据抵达 SMEM，硬件通过 `complete_tx` 扣减待完成字节计数。当两次传输均完成后，字节计数归零。随后在第 4 步，消费者的 `try_wait(phase)` 得以通过，第 5 步的 MMA 即可开始读取完整的 A 和 B 分块。

本节内核采用相同的协议，只是分块尺寸更大：A 和 B 各包含 `128×64` 个 fp16 元素，各占 16384 字节，因此 `arrive.expect_tx` 总共登记 32768 字节。

TMA 存储采用不同的完成机制。线程将结果写入 `Dsmem` 之后，`fence.proxy_async` 使每个线程的写入对异步代理（async proxy）可见。随后的第一个 `warpgroup_sync(10)` 确保 warpgroup 内全部 128 个线程均已完成写入和内存栅栏，然后才由 `tid == 0` 发射 TMA 存储；此后 TMA 引擎便可以异步读取完整的缓冲区。

`warpgroup_sync(10)` 会被降级（lower）为 `bar.sync 10, 128`。其中，`10` 选择 CTA 的 16 个命名屏障（named-barrier）槽位之一（编号范围为 0 到 15），`128` 是该内建函数传入的参与线程数。编号 10 本身并没有任何 TMA 专属含义，这个单 warpgroup 内核选用它，仅仅是因为没有其他活跃的命名屏障占用该槽位。命名屏障独立于上文用于追踪 TMA 加载的共享内存 mbarrier，并且每次同步完成后会自动重置，因此可以重复使用同一编号。

接着，`tid == 0` 线程发起从 `Dsmem` 到 GMEM 的异步拷贝，并调用 `T.ptx.cp.async_.bulk.commit_group()`，将其此前已发射但尚未提交的 TMA 存储归入一个批量异步组（bulk async group）。`T.ptx.cp.async_.bulk.wait_group.read(0)` 中的 `0` 表示不允许任何先前提交的异步组仍在读取其源缓冲区。`.read` 修饰符等待的是 TMA 引擎完成对 `Dsmem` 的读取——从而保证源缓冲区可以被安全复用——而并不等待所有 GMEM 写入全部对外可见。第二个 `warpgroup_sync(10)` 复用编号 10，拦住其余线程直到 `tid == 0` 线程等待存储读取完成。在此之前，`Dsmem` 不能被覆盖或复用。

### 完整内核

完整内核将 TMA 加载和存储整合进第 3 步的框架中，保持其余结构不变。导入语句与此前相同：

```python
import tvm_tirx
from tvm_tirx.script import tirx as T
from tvm_tirx.backend.cuda.script import tile as Tx
from tvm_tirx.tirx.layout import TileLayout, S
from tvm_tirx.backend.cuda.axis import TLane, TCol, tid_in_wg
from tvm_tirx.backend.cuda.lang import SMEMPool
from tvm_tirx.backend.cuda.layout import mma_shared_layout, SwizzleMode
```

内核被封装在 `hgemm_v4(M, N, K)` 中，这是我们全书沿用的模式：外层包装函数将与形状相关的常量及布局紧邻内核定义存放。

```python
def hgemm_v4(M, N, K):
    a_type = "float16"
    b_type = "float16"
    d_type = "float16"
    acc_type = "float32"

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K
    F16_SIZE = 2

    A_layout = mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))
    D_layout = mma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_N))

    @T.function
    def kernel(
        A: T.Tensor((M, K), a_type),
        B: T.Tensor((N, K), b_type),
        D: T.Tensor((M, N), d_type),
    ):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=[M // BLK_M, N // BLK_N], block=128))
        bx, by = (T.cuda.block_idx("x"), T.cuda.block_idx("y"))
        wg_id = T.cuda.warpgroup_id()
        warp_id = T.cuda.warp_in_warpgroup()
        lane_id = T.cuda.lane_id()

        # --- SMEM allocation (now includes Dsmem for TMA store) ---
        pool = SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        tma_bar = pool.alloc((1,), "uint64", align=8)
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout, align=1024)
        Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout, align=1024)
        Dsmem = pool.alloc((BLK_M, BLK_N), d_type, layout=D_layout, align=1024)
        pool.commit()

        # --- Barrier + TMEM init ---
        if warp_id == 0 and lane_id == 0:
            T.ptx.mbarrier.init.shared.b64(mma_bar.ptr_to([0]), 1)
            T.ptx.mbarrier.init.shared.b64(tma_bar.ptr_to([0]), 1)
        if warp_id == 0:
            T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                tmem_addr.ptr_to([0]), 512)

        T.ptx.fence.proxy.async_.shared__cta()
        T.ptx.fence.mbarrier_init.release.cluster()
        T.cuda.cta_sync()

        tmem = T.cuda.decl_tmem(tmem_addr[0], ty_args=[T.Tensor((128, 512), "float32", scope="tmem", layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))])

        m_st = T.meta_var(bx * BLK_M)
        n_st = T.meta_var(by * BLK_N)
        phase_tma: T.int32 = 0
        phase_mma: T.int32 = 0

        # --- Inline helpers ---
        @T.inline
        def tma_load(k_st):
            tma_config = T.meta_var({
                "mbar": tma_bar.ptr_to([0])
            })
            Tx.apply(
                T.ptx["cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"],
                Asmem[:, :], A[:, :],
                box=(BLK_M, BLK_K), coords=(m_st, k_st), swizzle=3, mbar=tma_config["mbar"])
            Tx.apply(
                T.ptx["cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"],
                Bsmem[:, :], B[:, :],
                box=(BLK_N, BLK_K), coords=(n_st, k_st), swizzle=3, mbar=tma_config["mbar"])
            T.ptx.mbarrier.arrive.expect_tx.shared.b64(
                tma_bar.ptr_to([0]),
                (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE
            )

        @T.inline
        def mma(accum):
            Tx.apply(
                T.ptx["tcgen05.mma.cta_group::1.kind::f16"],
                tmem.sub[:, :BLK_N].rearrange("(mr m) (nr n) -> mr nr m n", m=128, n=128),
                Asmem.sub[:, :].rearrange("(mr m) (kr k) -> mr kr m k", m=128, k=16),
                Bsmem.sub[:, :].rearrange("(nr n) (kr k) -> nr kr n k", n=128, k=16),
                instruction_shape=(128, 128, 16), accum=accum)
            T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(
                mma_bar.ptr_to([0]))

        # --- K-loop with TMA async ---
        tid = T.meta_var(warp_id * 32 + lane_id)
        for k in range(K_TILES):
            k_st = T.meta_var(k * BLK_K)

            # Single thread issues TMA load
            if tid == 0:
                tma_load(k_st)

            # Wait for TMA to finish; the mbarrier release carries SMEM
            # visibility to the subsequent MMA, so no extra fence is needed.
            T.cuda.mbarrier_wait(tma_bar.ptr_to([0]), phase_tma)

            # Single thread issues MMA
            if tid == 0:
                mma(accum=k != 0)

            # Wait for MMA to finish
            T.cuda.mbarrier_wait(mma_bar.ptr_to([0]), phase_mma)
            phase_tma ^= 1
            phase_mma ^= 1

        # --- TMA Store Writeback ---
        Dreg = T.alloc_local((BLK_N,), acc_type)
        Dreg_f16 = T.alloc_local((BLK_N,), d_type)
        Dreg_wg = Dreg.view(128, BLK_N,
                            layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))

        # Read TMEM -> registers (async; wait.ld then cta_sync to ensure read completes)
        T.ptx.tcgen05.fence__after_thread_sync()
        Tx.apply(
            T.ptx["tcgen05.ld.sync.aligned.32x32b.x128.b32"],
            Dreg_wg.sub[:, :].view(4, 32, 128),
            tmem.sub[:, :BLK_N].view(4, 32, 128), scope="warpgroup")
        T.ptx.tcgen05.wait__ld.sync.aligned()
        T.cuda.cta_sync()
        # Cast fp32 -> fp16
        for cast_col in T.unroll(128):
            Dreg_f16.sub[:][cast_col] = T.float16(Dreg.sub[:][cast_col])
        # Write registers -> Dsmem, flush, then sync
        for store_col in T.unroll(128):
            Dsmem.sub[warp_id * 32 + lane_id, 0:BLK_N][store_col] = Dreg_f16.sub[:][store_col]
        T.ptx.fence.proxy.async_.shared__cta()
        T.cuda.warpgroup_sync(10)
        # TMA store: Dsmem -> GMEM. One selected thread starts the store and drains the
        # store group before Dsmem is reused.
        if tid == 0:
            for store_half in T.unroll(2):
                Tx.apply(
                    T.ptx["cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"],
                    D[:, :], Dsmem.sub[:, :][:, store_half * 64:(store_half + 1) * 64],
                    box=(BLK_M, 64), coords=(m_st, n_st + store_half * 64), swizzle=3)
            T.ptx.cp.async_.bulk.commit_group()
            T.ptx.cp.async_.bulk.wait_group.read(0)
        T.cuda.warpgroup_sync(10)

        # --- Deallocate TMEM ---
        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tmem_addr[0], 512)

    return kernel
```

### 内核中的 TMA 配置

该内核的大部分逻辑直接继承自第 3 步。以下五项配置决定了 TMA 的行为：

- **TMA 操作**：`Tx.apply` 显式选择 TMA 加载指令；其 `mbar` 参数通过 `tma_bar` 汇报加载完成状态。

- **字节计数**：`(BLK_M * BLK_K + BLK_N * BLK_K) * 2` 为两个 fp16 操作数分块所加载的字节总数，`arrive.expect_tx(...)` 将该计数交给 mbarrier。

- **mbarrier 初始化**：`init(tma_bar.ptr_to([0]), 1)` 创建供 TMA 加载使用的完成屏障。

- **`@T.inline`**：`tma_load(...)` 和 `mma(...)` 是辅助函数，它们在编译期直接展开到内核体中，并可访问外层内核作用域内的变量。

- **TMA 存储同步**：尾声（epilogue）阶段先将 fp16 行数据写入 `Dsmem`。`T.ptx.fence.proxy.async_.shared__cta()` 与 `warpgroup_sync` 确保这些由线程写入的 SMEM 值对 TMA 存储通路就绪。随后，存储阶段使用 `T.ptx.cp.async_.bulk.commit_group()` 与 `T.ptx.cp.async_.bulk.wait_group.read(0)` 等待 TMA 引擎读完 `Dsmem`，以便安全复用该缓冲区。

此时数据搬运通路已经正确，但调度仍然是串行的：每次加载完全结束后对应的 MMA 才开始执行，两个引擎依然轮流工作。下一步保留 TMA 加载与存储通路，并引入可复用的 SMEM 阶段以支持预取。

## 第 5 步：软件流水线（PIPE_DEPTH=2）

第 4 步无法重叠加载与计算，因为 SMEM 中只存放了一对操作数分块。下一次加载没有独立的目标槽位；如果提前发起，就会覆盖当前 MMA 正在读取的数据。第 5 步通过对共享内存做双缓冲（double-buffering）来消除这种存储冲突。单 warpgroup 循环目前仍会等待每次 MMA 完成后再发射下一次 TMA 加载，但它现在拥有独立的缓冲阶段，可以在环形队列中预取和复用。

> **第 5 步执行结构**
> - **作用域**：不变，单个 warpgroup。
> - **布局**：单对 SMEM 分块扩展为深度为 `PIPE_DEPTH` 的环形缓冲区。
> - **派发**：不变，沿用 TMA 加载与 `tcgen05` MMA；本步加入预取与阶段复用，完整的加载/计算重叠将在第 7 步实现。

### 流水线走查

当 `PIPE_DEPTH=2` 时，内核分配两个 SMEM 阶段，使加载与 MMA 路径各自拥有独立的槽位。这种分离是实现数据搬运与计算重叠的前提条件，但当前的单 warpgroup 内核仍会先等 MMA 完成再发射下一次 TMA 加载。下图展示了双缓冲所能支撑的目标调度；第 7 步在将 TMA 与 MMA 分配给独立角色后即可达到这一调度。

![PIPE_DEPTH=2 时的目标调度](/assets/images/pipe_depth2.png)

启动阶段，两次 TMA 加载先填满两个槽位。随后主循环等待当前阶段就绪，对其执行 MMA，再将分块 `k + PIPE_DEPTH` 加载到刚刚释放出来的可复用阶段中。这就建立起了环形缓冲区并预取了前两个分块。

具体而言，代码相对第 4 步有四处变化：

1. `Asmem` 和 `Bsmem` 增加一个最外层的 `PIPE_DEPTH` 维度，使每个阶段拥有独立的 SMEM 存储空间。
2. `tma_bar` 变为数组，每个阶段对应一个 mbarrier。
3. 在主 K 循环开始前，内核预先加载前两个阶段。
4. 主 K 循环使用 `stage = k % PIPE_DEPTH`：等待当前阶段、在其上执行 MMA，然后复用该阶段去加载第 `k + PIPE_DEPTH` 个分块。

### 流水线机制

**1. 预取（Prefetch）**：在主循环开始之前，加载前 `PIPE_DEPTH` 个阶段，使首次迭代即可使用就绪数据：

```python
for s in range(min(PIPE_DEPTH, K_TILES)):
    tma_load(s, s * BLK_K)
```

**2. 主循环（Main loop）**：对每个 K 分块，等待其对应阶段完成、执行 MMA，然后复用已释放的阶段加载超前 `PIPE_DEPTH` 步的分块：

```python
stage = k % PIPE_DEPTH
wait(tma_bar[stage], phase_tma)
mma(stage, accum)
wait(mma_bar[0], phase_mma)
phase_mma ^= 1
tma_load(stage, next_k * BLK_K)
```

**3. 相位管理（Phase management）**：正如异步同步章节所述，mbarrier 每完成一轮同步就会翻转相位。两个局部相位变量的推进速率不同，因为一个追踪单个 MMA 累加器，另一个则追踪多个 SMEM 阶段。

所有 K 迭代共用 `mma_bar.ptr_to([0])` 来追踪同一个 TMEM 累加器，因此 `phase_mma` 每次迭代都会翻转。而 TMA 为每个 SMEM 阶段分配了独立屏障：只有当环形指针绕回同一阶段时，该阶段的屏障才进入新一轮，因此 `phase_tma` 在阶段索引到达环尾之后才翻转：

```python
if stage == PIPE_DEPTH - 1:
    phase_tma ^= 1
```

**流水线追踪练习**：取 `PIPE_DEPTH=2` 且 `K_TILES=5`，手动追踪主循环。对每个 `k`，记录 `stage`、传入等待函数的 `phase_tma` 和 `phase_mma` 的值，以及该次迭代是否发射了新的预取。`phase_tma` 在哪里翻转？为什么最后两次迭代不再发射预取？

### 完整内核

完整内核保留第 4 步的 TMA 加载与存储路径，并加入上述分阶段缓冲区与相位逻辑。导入语句不变：

```python
import tvm_tirx
from tvm_tirx.script import tirx as T
from tvm_tirx.backend.cuda.script import tile as Tx
from tvm_tirx.tirx.layout import TileLayout, S
from tvm_tirx.backend.cuda.axis import TLane, TCol, tid_in_wg
from tvm_tirx.backend.cuda.lang import SMEMPool
from tvm_tirx.backend.cuda.layout import mma_shared_layout, SwizzleMode
```

内核封装在 `hgemm_v5(M, N, K)` 中。常量 `PIPE_DEPTH=2` 设定了流水线阶段数（此处为 2，即精确的双缓冲）：

```python
PIPE_DEPTH = 2

def hgemm_v5(M, N, K):
    a_type = "float16"
    b_type = "float16"
    d_type = "float16"
    acc_type = "float32"
    F16_SIZE = 2
    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K

    # Double-buffered layouts: first dimension is pipeline stage
    A_layout = mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (PIPE_DEPTH, BLK_M, BLK_K))
    B_layout = mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = mma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (BLK_M, BLK_N))

    @T.function
    def kernel(
        A: T.Tensor((M, K), a_type),
        B: T.Tensor((N, K), b_type),
        D: T.Tensor((M, N), d_type),
    ):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=[M // BLK_M, N // BLK_N], block=128))
        bx, by = (T.cuda.block_idx("x"), T.cuda.block_idx("y"))
        wg_id = T.cuda.warpgroup_id()
        warp_id = T.cuda.warp_in_warpgroup()
        lane_id = T.cuda.lane_id()

        # --- SMEM allocation ---
        pool = SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        # Double-buffered TMA barriers (one per stage), single MMA barrier
        tma_bar = pool.alloc((PIPE_DEPTH,), "uint64", align=8)
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((PIPE_DEPTH, BLK_M, BLK_K), a_type, layout=A_layout, align=1024)
        Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout, align=1024)
        Dsmem = pool.alloc((BLK_M, BLK_N), d_type, layout=D_layout, align=1024)
        pool.commit()

        # Initialize barriers: PIPE_DEPTH for TMA, 1 for MMA
        if warp_id == 0:
            if lane_id == 0:
                T.ptx.mbarrier.init.shared.b64(mma_bar.ptr_to([0]), 1)
                for s in range(PIPE_DEPTH):
                    T.ptx.mbarrier.init.shared.b64(tma_bar.ptr_to([s]), 1)
        if warp_id == 0:
            T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                tmem_addr.ptr_to([0]), 512)

        T.ptx.fence.proxy.async_.shared__cta()
        T.ptx.fence.mbarrier_init.release.cluster()
        T.cuda.cta_sync()

        tmem = T.cuda.decl_tmem(tmem_addr[0], ty_args=[T.Tensor((128, 512), acc_type, scope="tmem", layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))])

        m_st = T.meta_var(bx * BLK_M)
        n_st = T.meta_var(by * BLK_N)
        phase_tma: T.int32 = 0
        phase_mma: T.int32 = 0

        @T.inline
        def tma_load(stage, k_offset):
            tma_config = T.meta_var({
                "mbar": tma_bar.ptr_to([stage])
            })
            transfer_tile = T.decl_tensor(Asmem.ptr_to([stage, 0, 0]), ty_args=[T.Tensor(
                (BLK_M, BLK_K), a_type, scope="shared.dyn", align=1024,
                layout=mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K)))])
            Tx.apply(
                T.ptx["cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"],
                transfer_tile[:, :], A[:, :],
                box=(BLK_M, BLK_K), coords=(m_st, k_offset), swizzle=3, mbar=tma_config["mbar"])
            transfer_tile = T.decl_tensor(Bsmem.ptr_to([stage, 0, 0]), ty_args=[T.Tensor(
                (BLK_N, BLK_K), b_type, scope="shared.dyn", align=1024,
                layout=mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K)))])
            Tx.apply(
                T.ptx["cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"],
                transfer_tile[:, :], B[:, :],
                box=(BLK_N, BLK_K), coords=(n_st, k_offset), swizzle=3, mbar=tma_config["mbar"])
            T.ptx.mbarrier.arrive.expect_tx.shared.b64(
                tma_bar.ptr_to([stage]),
                (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE)

        @T.inline
        def mma(stage, accum):
            mma_A = T.decl_tensor(Asmem.ptr_to([stage, 0, 0]), ty_args=[T.Tensor(
                (BLK_M, BLK_K), a_type, scope="shared.dyn", align=1024,
                layout=mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K)))])
            mma_B = T.decl_tensor(Bsmem.ptr_to([stage, 0, 0]), ty_args=[T.Tensor(
                (BLK_N, BLK_K), b_type, scope="shared.dyn", align=1024,
                layout=mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K)))])
            Tx.apply(
                T.ptx["tcgen05.mma.cta_group::1.kind::f16"],
                tmem.sub[:, :BLK_N].rearrange("(mr m) (nr n) -> mr nr m n", m=128, n=128),
                mma_A.rearrange("(mr m) (kr k) -> mr kr m k", m=128, k=16),
                mma_B.rearrange("(nr n) (kr k) -> nr kr n k", n=128, k=16),
                instruction_shape=(128, 128, 16), accum=accum)
            T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(
                mma_bar.ptr_to([0]))

        tid = T.meta_var(warp_id * 32 + lane_id)

        # === Prefetch: load first PIPE_DEPTH stages ===
        if tid == 0:
            for s in range(min(PIPE_DEPTH, K_TILES)):
                tma_load(s, s * BLK_K)

        # === Main loop ===
        for k in range(K_TILES):
            stage = k % PIPE_DEPTH

            # Wait for TMA to finish loading this stage
            T.cuda.mbarrier_wait(tma_bar.ptr_to([stage]), phase_tma)

            # MMA on this stage's data
            if tid == 0:
                mma(stage, accum=(k != 0))

            T.cuda.mbarrier_wait(mma_bar.ptr_to([0]), phase_mma)
            phase_mma ^= 1

            # Issue next prefetch load (k + PIPE_DEPTH)
            next_k = k + PIPE_DEPTH
            if next_k < K_TILES:
                if tid == 0:
                    tma_load(stage, next_k * BLK_K)

            # Flip TMA phase after the last stage, for the next ring traversal
            if stage == PIPE_DEPTH - 1:
                phase_tma ^= 1

        # === TMA Store Writeback: TMEM -> RF -> Dsmem -> TMA -> GMEM ===
        Dreg = T.alloc_local((BLK_N,), acc_type)
        Dreg_f16 = T.alloc_local((BLK_N,), d_type)
        Dreg_wg = Dreg.view(128, BLK_N,
                            layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))
        T.ptx.tcgen05.fence__after_thread_sync()
        Tx.apply(
            T.ptx["tcgen05.ld.sync.aligned.32x32b.x128.b32"],
            Dreg_wg.sub[:, :].view(4, 32, 128),
            tmem.sub[:, :BLK_N].view(4, 32, 128), scope="warpgroup")
        T.ptx.tcgen05.wait__ld.sync.aligned()
        T.cuda.cta_sync()
        for cast_col in T.unroll(128):
            Dreg_f16.sub[:][cast_col] = T.float16(Dreg.sub[:][cast_col])
        for store_col in T.unroll(128):
            Dsmem.sub[warp_id * 32 + lane_id, 0:BLK_N][store_col] = Dreg_f16.sub[:][store_col]
        T.ptx.fence.proxy.async_.shared__cta()
        T.cuda.warpgroup_sync(10)
        if tid == 0:
            for store_half in T.unroll(2):
                transfer_tile = T.decl_tensor(Dsmem.ptr_to([0, store_half * 64]), ty_args=[T.Tensor(
                    (BLK_M, 64), d_type, scope="shared.dyn", align=1024,
                    layout=mma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, 64)))])
                Tx.apply(
                    T.ptx["cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"],
                    D[:, :], transfer_tile[:, :],
                    box=(BLK_M, 64), coords=(m_st, n_st + store_half * 64), swizzle=3)
            T.ptx.cp.async_.bulk.commit_group()
            T.ptx.cp.async_.bulk.wait_group.read(0)
        T.cuda.warpgroup_sync(10)

        # Deallocate TMEM
        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tmem_addr[0], 512)

    return kernel
```

## 第 6 步：持久化内核与分块调度器

前面几步优化的是单个输出分块内部的执行方式；第 6 步则转向跨分块的调度策略。

第 5 步为每一个 $128\times128$ 的输出分块启动一个 CTA。因此，一个 $4096\times4096$ 的输出矩阵需要启动 1024 个 CTA。每个 CTA 都要执行一次独立的初始化流程，算完单个分块后便退出。

而持久化内核（persistent kernel）则改为启动固定数量的 CTA，让每个 CTA 顺序处理多个输出分块。这不仅将初始化开销分摊到多个分块上，还将分块分配权转移至内核内部，使调度器能够选择有助于提升操作数局部性的访问顺序。

> **第 6 步执行结构**
> - **作用域**：固定规模的持久化 CTA 池，每个 CTA 通过调度器循环处理多个输出分块。
> - **布局**：不变，沿用相同的单分块 SMEM / TMEM / 寄存器路径。
> - **派发**：不变。

### 持久化调度

持久化内核采用规模更小的一维网格（1D grid）。本示例设置 `SM_COUNT=148` 并启动 148 个持久化 CTA。每个 CTA 从调度器领取一个输出分块，完成计算后再请求下一个，直到所有分块处理完毕。`SM_COUNT` 决定了内核启动的持久化 CTA 总数；实际能同时驻留多少个 CTA 以及由哪些 SM 执行，仍由占用率（occupancy）与硬件调度决定——CTA 并不会被永久绑定到某个特定 SM 上。

由于单个 CTA 会连续处理多个分块，它只需一次性分配 TMEM、初始化屏障以及创建调度器状态。这些资源会一直保留，直到该 CTA 完成其全部被指派的工作。

调度器还会改变逻辑分块的编号顺序。`l2_group_size=8` 沿着 M 维度将 8 行连续的输出分块划为一组。在每个分组内，分块 ID 先沿这 8 行向下遍历完当前 N 分块列，然后再前进到下一列。这种排布让共享同一个 B 分块的工作在调度序列中紧邻排列，同时在较短时间窗口内重复访问同一组 A 分块。尽管各 CTA 依然独立搬运数据，且硬件可能以不同顺序调度执行它们，但这种编号方式提高了 L2 缓存复用的概率。

```python
bx = T.cuda.block_idx("x")  # 1D persistent grid

tile_scheduler = ClusterPersistentScheduler2D(
    "ts",
    num_m_tiles=M // BLK_M,
    num_n_tiles=N // BLK_N,
    l2_group_size=8,
    num_clusters=SM_COUNT
)
tile_scheduler.init(bx)
```

当一个 CTA 开始处理下一个输出分块时，它会复用同一组 TMA 和 MMA 屏障。因此，局部保存的相位奇偶性必须与每个屏障的当前状态保持一致。

在当前参数下，每个输出分块包含 64 次 K 迭代：`mma_bar` 被使用 64 次，两个 TMA 阶段屏障各被使用 32 次。由于这些使用次数全都是偶数，每个屏障在单个分块结束时都会回到初始奇偶状态，因此下一个分块可以直接把局部相位重置为零：

```python
while tile_scheduler.valid():
    phase_tma: T.int32 = 0
    phase_mma: T.int32 = 0
    ...
```

如果修改 `K`、`BLK_K` 或 `PIPE_DEPTH` 导致任意一个屏障在单个输出分块中经历奇数轮同步，那么其相位奇偶性就不能简单重置为零。下面的外层包装函数通过断言（assertion）限制了该实现所支持的参数组合。

### 完整内核

第 6 步保留第 5 步的分阶段 K 循环，并将其嵌套在遍历输出分块的外层循环内。唯一新增的依赖是分块调度器：

```python
import tvm_tirx
from tvm_tirx.script import tirx as T
from tvm_tirx.backend.cuda.script import tile as Tx
from tvm_tirx.tirx.layout import TileLayout, S
from tvm_tirx.backend.cuda.axis import TLane, TCol, tid_in_wg
from tvm_tirx.backend.cuda.lang import SMEMPool
from tvm_tirx.backend.cuda.layout import mma_shared_layout, SwizzleMode
from tvm_tirx.backend.cuda.lang.tile_scheduler import ClusterPersistentScheduler2D
```

启动网格现在包含 `SM_COUNT` 个 CTA，而不再是为每个 `(M, N)` 输出分块启动一个 CTA。`ClusterPersistentScheduler2D` 负责为这些持久化 CTA 分配分块：

```python
SM_COUNT = 148  # Number of SMs on NVIDIA B200 GPU
PIPE_DEPTH = 2

def hgemm_v6(M, N, K):
    a_type = "float16"
    b_type = "float16"
    d_type = "float16"
    acc_type = "float32"
    F16_SIZE = 2
    BLK_M, BLK_N, BLK_K = 128, 128, 64
    assert K % BLK_K == 0, "K must be divisible by BLK_K"
    K_TILES = K // BLK_K
    assert K_TILES % (2 * PIPE_DEPTH) == 0, (
        "K_TILES must be divisible by 2 * PIPE_DEPTH"
    )

    A_layout = mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (PIPE_DEPTH, BLK_M, BLK_K))
    B_layout = mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = mma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (BLK_M, BLK_N))

    @T.function
    def kernel(
        A: T.Tensor((M, K), a_type),
        B: T.Tensor((N, K), b_type),
        D: T.Tensor((M, N), d_type),
    ):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=[SM_COUNT], block=128))
        # 1D grid: one CTA per SM (not a 2D grid anymore!)
        bx = T.cuda.block_idx("x")
        wg_id = T.cuda.warpgroup_id()
        warp_id = T.cuda.warp_in_warpgroup()
        lane_id = T.cuda.lane_id()

        # --- SMEM allocation (same as Step 5) ---
        pool = SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        tma_bar = pool.alloc((PIPE_DEPTH,), "uint64", align=8)
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((PIPE_DEPTH, BLK_M, BLK_K), a_type, layout=A_layout, align=1024)
        Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout, align=1024)
        Dsmem = pool.alloc((BLK_M, BLK_N), d_type, layout=D_layout, align=1024)
        pool.commit()

        # --- Barrier + TMEM init (same as Step 5) ---
        if warp_id == 0 and lane_id == 0:
            T.ptx.mbarrier.init.shared.b64(mma_bar.ptr_to([0]), 1)
            for s in range(PIPE_DEPTH):
                T.ptx.mbarrier.init.shared.b64(tma_bar.ptr_to([s]), 1)
        if warp_id == 0:
            T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                tmem_addr.ptr_to([0]), 512)
        T.ptx.fence.proxy.async_.shared__cta()
        T.ptx.fence.mbarrier_init.release.cluster()
        T.cuda.cta_sync()

        tmem = T.cuda.decl_tmem(tmem_addr[0], ty_args=[T.Tensor((128, 512), acc_type, scope="tmem", layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))])

        # Tile scheduler: assigns tiles to CTAs in L2-friendly order
        tile_scheduler = ClusterPersistentScheduler2D(
            "ts",
            num_m_tiles=M // BLK_M,
            num_n_tiles=N // BLK_N,
            l2_group_size=8,
            num_clusters=SM_COUNT
        )
        tile_scheduler.init(bx)

        tid = T.meta_var(warp_id * 32 + lane_id)

        @T.inline
        def tma_load(stage, k_offset, m_st, n_st):
            tma_config = T.meta_var({
                "mbar": tma_bar.ptr_to([stage])
            })
            transfer_tile = T.decl_tensor(Asmem.ptr_to([stage, 0, 0]), ty_args=[T.Tensor(
                (BLK_M, BLK_K), a_type, scope="shared.dyn", align=1024,
                layout=mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K)))])
            Tx.apply(
                T.ptx["cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"],
                transfer_tile[:, :], A[:, :],
                box=(BLK_M, BLK_K), coords=(m_st, k_offset), swizzle=3, mbar=tma_config["mbar"])
            transfer_tile = T.decl_tensor(Bsmem.ptr_to([stage, 0, 0]), ty_args=[T.Tensor(
                (BLK_N, BLK_K), b_type, scope="shared.dyn", align=1024,
                layout=mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K)))])
            Tx.apply(
                T.ptx["cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"],
                transfer_tile[:, :], B[:, :],
                box=(BLK_N, BLK_K), coords=(n_st, k_offset), swizzle=3, mbar=tma_config["mbar"])
            T.ptx.mbarrier.arrive.expect_tx.shared.b64(
                tma_bar.ptr_to([stage]),
                (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE)

        @T.inline
        def mma(stage, accum):
            mma_A = T.decl_tensor(Asmem.ptr_to([stage, 0, 0]), ty_args=[T.Tensor(
                (BLK_M, BLK_K), a_type, scope="shared.dyn", align=1024,
                layout=mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K)))])
            mma_B = T.decl_tensor(Bsmem.ptr_to([stage, 0, 0]), ty_args=[T.Tensor(
                (BLK_N, BLK_K), b_type, scope="shared.dyn", align=1024,
                layout=mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K)))])
            Tx.apply(
                T.ptx["tcgen05.mma.cta_group::1.kind::f16"],
                tmem.sub[:, :BLK_N].rearrange("(mr m) (nr n) -> mr nr m n", m=128, n=128),
                mma_A.rearrange("(mr m) (kr k) -> mr kr m k", m=128, k=16),
                mma_B.rearrange("(nr n) (kr k) -> nr kr n k", n=128, k=16),
                instruction_shape=(128, 128, 16), accum=accum)
            T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(
                mma_bar.ptr_to([0]))

        # === Outer loop: iterate over tiles ===
        while tile_scheduler.valid():
            # Get current tile position from scheduler
            m_st = T.meta_var(tile_scheduler.m_idx * BLK_M)
            n_st = T.meta_var(tile_scheduler.n_idx * BLK_N)

            # === Inner loop: same pipeline as Step 5 ===
            phase_tma: T.int32 = 0
            phase_mma: T.int32 = 0

            # Prefetch first PIPE_DEPTH stages
            if tid == 0:
                for s in range(min(PIPE_DEPTH, K_TILES)):
                    tma_load(s, s * BLK_K, m_st, n_st)

            # Main K-loop
            for k in range(K_TILES):
                stage = k % PIPE_DEPTH
                T.cuda.mbarrier_wait(tma_bar.ptr_to([stage]), phase_tma)
                if tid == 0:
                    mma(stage, accum=(k != 0))
                T.cuda.mbarrier_wait(mma_bar.ptr_to([0]), phase_mma)
                phase_mma ^= 1
                next_k = k + PIPE_DEPTH
                if next_k < K_TILES:
                    if tid == 0:
                        tma_load(stage, next_k * BLK_K, m_st, n_st)
                if stage == PIPE_DEPTH - 1:
                    phase_tma ^= 1

            # === TMA Store Writeback: TMEM -> RF -> Dsmem -> TMA -> GMEM ===
            Dreg = T.alloc_local((BLK_N,), acc_type)
            Dreg_f16 = T.alloc_local((BLK_N,), d_type)
            Dreg_wg = Dreg.view(128, BLK_N,
                                layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))
            T.ptx.tcgen05.fence__after_thread_sync()
            Tx.apply(
                T.ptx["tcgen05.ld.sync.aligned.32x32b.x128.b32"],
                Dreg_wg.sub[:, :].view(4, 32, 128),
                tmem.sub[:, :BLK_N].view(4, 32, 128), scope="warpgroup")
            T.ptx.tcgen05.wait__ld.sync.aligned()
            T.cuda.cta_sync()
            for cast_col in T.unroll(128):
                Dreg_f16.sub[:][cast_col] = T.float16(Dreg.sub[:][cast_col])
            for store_col in T.unroll(128):
                Dsmem.sub[warp_id * 32 + lane_id, 0:BLK_N][store_col] = Dreg_f16.sub[:][store_col]
            T.ptx.fence.proxy.async_.shared__cta()
            T.cuda.warpgroup_sync(10)
            if tid == 0:
                for store_half in T.unroll(2):
                    transfer_tile = T.decl_tensor(Dsmem.ptr_to([0, store_half * 64]), ty_args=[T.Tensor(
                        (BLK_M, 64), d_type, scope="shared.dyn", align=1024,
                        layout=mma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, 64)))])
                    Tx.apply(
                        T.ptx["cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"],
                        D[:, :], transfer_tile[:, :],
                        box=(BLK_M, 64), coords=(m_st, n_st + store_half * 64), swizzle=3)
                T.ptx.cp.async_.bulk.commit_group()
                T.ptx.cp.async_.bulk.wait_group.read(0)
            T.cuda.warpgroup_sync(10)

            T.cuda.cta_sync()
            tile_scheduler.next_tile()  # Move to next tile

        # Deallocate TMEM
        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tmem_addr[0], 512)

    return kernel
```

## 练习

1. 在第 4 步中，`arrive.expect_tx` 使用的字节数为 `(BLK_M * BLK_K + BLK_N * BLK_K) * 2`。如果该字节计数偏小或偏大，mbarrier 会等待什么状态，分别会导致什么后果？
2. 在第 5 步中，为什么每个 SMEM 阶段都需要独立的 TMA 屏障，而不能让两个阶段共用同一个 `tma_bar`？
3. 在第 6 步中，当输出尺寸为 $4096 \times 4096$ 且 `BLK_M=BLK_N=128` 时，总共有多少个输出分块？在 `SM_COUNT=148` 的配置下，每个持久化 CTA 平均处理多少个分块？
