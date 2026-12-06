<div class="callout" markdown="1">
<strong>本章概览</strong>

- **第 7 步**：将 TMA 加载、MMA 计算与结果写回分配给不同的 Warp 角色，并使用四道屏障衔接数据就绪通知与缓冲区复用。
- **第 8 步**：利用跨两个 CTA 的协同 MMA 计算更大的输出 Tile，涵盖跨 CTA 操作数访问与屏障交接机制。
- **第 9 步**：引入第二个 MMA 消费者，使两组 A 分块共享同一份暂存的 B Tile。在本章的基准测试条件下，最终 Kernel 的性能追平了 cuBLAS 参考实现。
</div>

上一章（异步与流水线 GEMM）构建的流水线 GEMM 已经引入了 TMA、软件流水线和持久化调度，但整个 Kernel 依然只有一个 Warpgroup。它依次负责发起 TMA 加载、等待 A 和 B 的 Tile 就绪、发射 MMA 指令，并最终将结果写回全局内存。尽管这些操作在底层由不同的硬件单元执行，但它们的控制流与同步逻辑仍然集中在同一个 Warpgroup 内。

SMEM 环形缓冲区和预取结构虽然已经就位，但仍由单个 Warpgroup 掌控流水线的每一个阶段。当它在等待数据到达、发射 MMA 或执行写回时，无法独立地推进流水线的其他环节。要在数据搬运、矩阵计算与结果写回之间实现持续重叠，就必须将这些职责拆分给不同的 Warp。

本章通过三个步骤逐步扩大协作范围：第 7 步将 TMA、MMA 和写回划分给不同的 Warp 角色；第 8 步让两个 CTA 协同计算一个更大的输出 Tile；第 9 步再增加第二个 MMA 消费者。GEMM 本身的数学计算并未改变，本章的核心在于 Warp 与 CTA 如何切分工作，以及如何通过屏障安全地交接数据与硬件资源。

## 第 7 步：Warp 专业化

在单 Warpgroup Kernel 中，每个线程都沿相同的路径顺序执行加载、计算和写回。在数据加载期间 Tensor Core 无事可做，而在计算期间 TMA 引擎也可能处于空闲状态。Warp 专业化（Warp Specialization）将这些职责分配给不同的 Warp，并通过软件流水线在它们之间传递数据，从而使多个阶段得以并发推进。

> **第 7 步执行结构**
> - **协作范围（Scope）**：原本在单个 Warpgroup 中顺序执行的「加载 → MMA → 写回」路径，被拆分为三个并发角色（TMA 生产者、MMA 消费者与写回），并通过满/空屏障（full/empty barriers）相互衔接。
> - **内存布局（Layout）**：保持不变，沿用第 6 步的 SMEM 流水线阶段布局与 TMEM 累加器布局。
> - **指令派发（Dispatch）**：保持不变，继续使用 TMA 加载与 `tcgen05` MMA。

多阶段 SMEM 流水线与持久化调度器 `ClusterPersistentScheduler2D` 直接沿用自第 5 步和第 6 步。第 7 步改变的是这些任务在 Warp 之间的分工方式，以及各角色之间的同步协议。

### 从串行到并发

下图对比了 Warp 专业化前后的调度时间线。上半部分以第 4 步的串行时间线概括第 4 至第 6 步未专业化时的执行特征；下半部分展示了第 7 步的并发调度。

![Warp 专业化流水线时间轴](/assets/images/warp_specialization_timeline.png)

在上半部分中，相同的线程同时控制加载与 MMA，因此当一条路径在执行时，另一条路径很容易陷入空转。第 5 步和第 6 步虽然引入了双缓冲与持久化调度，但尚未将加载与计算拆分为独立的生产者和消费者角色。而在下半部分中，当 MMA 消费者正在计算当前 Tile 时，TMA 生产者可以并行预取下一个 Tile，同时写回路径也能独立推进。生产者 Warp 3 可以在消费者 Warp 0 仍在执行当前 MMA 时发射下一次加载。

图中将 SMEM 流水线的满状态与空状态标注为 `smem_pipe.full` 与 `smem_pipe.empty`。在下面的具体实现中，它们分别对应 `tma2mma` 与 `mma2tma`。

这两道屏障负责在加载与 MMA 之间交接 SMEM 缓冲区：

- **`tma2mma`**（TMA → MMA）：通知已加载到 SMEM 的数据已就绪，可供 MMA 消费。
- **`mma2tma`**（MMA → TMA）：通知 MMA 已完成对某个缓冲区的读取，TMA 可以复用该槽位执行下一次加载。

由于环形缓冲区的槽位复用顺序，图中 `mma2tma` 的箭头跨越了一个阶段。当 `PIPE_DEPTH=2` 时，`TMA Load k=0` 填充 stage 0，`TMA Load k=1` 填充 stage 1。当 `MMA Compute k=0` 完成对 stage 0 的读取后，下一个需要使用该槽位的操作是 `TMA Load k=2`，而不是 `k=1`。因此，`MMA Compute k=0` 发出的完成信号会释放 stage 0 以供 `TMA Load k=2` 使用。

### Warp 角色分配

在 `WG_NUMBER=2` 的配置下，Kernel 使用两个 Warpgroup，并将加载、计算与写回按如下方式分配：

| 角色 | 位置 | 职责 |
|---|---|---|
| **TMA 生产者（TMA Producer）** | Warpgroup 1，warp 3 | 持续通过 TMA 加载 A 和 B 的 Tile |
| **MMA 消费者（MMA Consumer）** | Warpgroup 1，warp 0 | 数据一经就绪立即执行 MMA |
| **写回（Writeback）** | Warpgroup 0（全部 Warp） | 读取 TMEM 累加结果并写回 GMEM |

### 四道屏障

三个并发角色通过四道屏障进行通信。前向路径「TMA → MMA → 写回」用于通告数据已就绪；反向路径「写回 → MMA → TMA」用于将受保护的缓冲区或硬件资源归还给前驱角色以便复用。屏障的命名遵循 `source2destination` 规则，例如 `tma2mma` 表示从 TMA 发往 MMA 的通知。

| 屏障 | 类型 | 方向 | 语义 |
|---|---|---|---|
| **tma2mma** | `TMABar` | TMA → MMA | 「SMEM 中的数据已就绪」 |
| **mma2tma** | `TCGen05Bar` | MMA → TMA | 「SMEM 缓冲区可复用」 |
| **mma2ld** | `TCGen05Bar` | MMA → Writeback | 「TMEM 中的结果已就绪」 |
| **ld2mma** | `MBarrier` | Writeback → MMA | 「TMEM 已释放，可供下一个 Tile 使用」 |

屏障的具体类型取决于其生产者上报完成状态的方式。**TMA 加载**使用 `TMABar`，这是一种带字节计数（byte counting）的 mbarrier，在数据传输结束后由 TMA 硬件自动更新。**TMA 存储**则由发起线程通过异步组（async group）进行追踪：`T.ptx.cp.async_.bulk.commit_group()` 提交该异步组，而 `T.ptx.cp.async_.bulk.wait_group.read(0)` 等待源 SMEM 可安全复用。**MMA 操作**使用 `TCGen05Bar`，在 MMA 完成时由 `tcgen05.commit` 指令负责更新屏障。

在第 7 步中，每次完成信号只需更新当前 CTA 内的屏障，因此相关调用使用 `cta_mask=0`。第 8 步将构建双 CTA 集群，并改用 `cta_mask=3`（二进制 `11`）以同时更新两个 CTA 中对应的屏障。

### PipelineState

上述四道屏障用于指示缓冲区何时可用，而 `PipelineState` 则负责记录某个角色当前正在使用哪一个流水线阶段（stage），以及应当等待该阶段的哪一个相位（phase）。手动维护这两个状态极易因差一错误（off-by-one error）导致 Kernel 死锁，因此 `PipelineState` 将它们封装在一起：

```python
tma_ps = PipelineState(PIPE_DEPTH, phase=1)   # Producer starts ready (phase=1)
# tma_ps.stage = current stage index
# tma_ps.phase = current phase (0 or 1)
tma_ps.advance()                          # Advance to next stage
```

初始 `phase` 决定了角色首次执行 `wait` 时是直接通过还是阻塞等待。流水线两端必须设置相反的初始状态：

- `phase=1`（生产者）：首次调用 `wait(phase=1)` 时检测到屏障处于初始 phase 0，于是立即通过。由于缓冲区初始为空，生产者可以直接开始填充数据。
- `phase=0`（消费者）：首次调用 `wait(phase=0)` 时检测到屏障处于 phase 0，于是阻塞等待。在生产者完成第一次加载之前，消费者无数据可用。

如果两端使用了相同的初始相位，Kernel 要么直接死锁，要么在数据尚未就绪时就提前继续执行。

### 使用 `warpgroup_sync` 同步写回 Warpgroup

在第 7 步中，Warpgroup 0 的全部 128 个线程共同执行写回。它们先将各自寄存器中的数值写入 `Dsmem`，等待完整的 Tile 写入完毕，再由单个线程发起 TMA 存储。这需要在 Warpgroup 0 内部执行同步，但在该分支内部绝不能调用 `cta_sync()`：因为另一个 Warpgroup 正在执行生产者和 MMA 消费者路径，永远不会到达此处。等待整个 CTA 只会导致死锁。

`warpgroup_sync(10)` 会被降级（lower）为如下 PTX 指令：

```text
bar.sync 10, 128
```

PTX 将这种通过 ID 指定的 CTA 内屏障称为命名屏障（named barrier）。其中，`10` 是屏障 ID，`128` 是需要到达的线程数。该机制与前文用于追踪异步操作完成的共享内存 `mbarrier` 对象截然不同：`bar.sync` 会阻塞执行它的线程，直到指定数量的线程全部抵达同一屏障 ID。

该指令本身并不会自动识别 Warpgroup。在这里它之所以能同步 Warpgroup 0，是因为只有这 128 个线程会进入这段代码，且它们全部使用 ID 10。第一次 `warpgroup_sync(10)` 确保 `Dsmem` 的数据已完整写入；第二次则确保被选中的线程已经等待 TMA 存储完成，之后其余线程才能继续处理下一个 Tile。

每个 CTA 提供 16 个此类屏障槽位，编号从 0 到 15。参与同一次同步的线程必须使用相同的 ID，而彼此独立的同步操作则必须使用不同的 ID。第 7 步只有一个写回 Warpgroup，因此使用 ID 10；第 9 步有两个写回 Warpgroup，便会调用 `warpgroup_sync(wg_id + 10)`，分别分配 ID 10 与 ID 11，避免两组的到达计数混在一起。

### 后处理（写回）

在第 7 步中，`BLK_N=128`，因此写回 Warpgroup 可以在一次遍历中将整个 TMEM Tile 读入寄存器并发起写回 TMA 存储。完整流程如下：

1. 通过 `mma2ld.wait(wb_ps.stage, wb_ps.phase)` 等待 MMA 完成，随后执行 `T.ptx.tcgen05.fence__after_thread_sync()`，以确保后续的 `tcgen05.ld` 严格排在跨线程完成通知之后。
2. 将 TMEM 读入寄存器。每个线程接收 128 个 fp32 数值；整个 Warpgroup 通过 `Tx.apply` 发射 `tcgen05.ld`，并调用 `T.ptx.tcgen05.wait__ld.sync.aligned()` 等待加载完成。
3. 让全部 128 个写回线程执行 `ld2mma.arrive(0)`，通告该 TMEM 区域已可供下一个 Tile 使用。未指定远端 rank 时，`arrive()` 作用于当前 CTA 的本地屏障，每个写回线程上报一次到达。第 8 步和第 9 步则会改用 `remote_view(0)`，使两个 CTA 都向 CTA 0 的屏障上报。
4. 在寄存器内将 fp32 转换为 fp16。
5. 将寄存器内容写入 `Dsmem`，接着执行 `T.ptx.fence.proxy.async_.shared__cta()` 与 `warpgroup_sync(10)`。
6. 通过 TMA 将 `Dsmem` 写回 GMEM，并配合 `T.ptx.cp.async_.bulk.commit_group()` 与 `T.ptx.cp.async_.bulk.wait_group.read(0)` 确保源 SMEM 可以安全复用。

这里的 mbarrier 等待与 `T.ptx.tcgen05.wait__ld.sync.aligned()` 等待的是不同的操作：前者确认 MMA 已经执行完毕，`T.ptx.tcgen05.fence__after_thread_sync()` 建立跨线程的 `tcgen05` 内存序约束，而后者确认异步的 TMEM 加载已经将结果写入目标寄存器。

### 完整 Kernel

第 7 步的完整 Kernel 整合了上述角色分工、四道屏障、`PipelineState` 与写回路径。它保留了第 6 步的持久化调度器，并将流水线深度设为 `PIPE_DEPTH=2`——这是实现加载与计算重叠所需的最小深度。更深的流水线能够隐藏更多访存延迟，但同时也会占用更多 SMEM。

```python
import tvm_tirx
from tvm_tirx.script import tirx as T
from tvm_tirx.backend.cuda.script import tile as Tx
from tvm_tirx.tirx.layout import TileLayout, S
from tvm_tirx.backend.cuda.axis import TLane, TCol, tid_in_wg
from tvm_tirx.backend.cuda.lang import SMEMPool
from tvm_tirx.backend.cuda.layout import mma_shared_layout, SwizzleMode
from tvm_tirx.backend.cuda.lang.pipeline import TMABar, TCGen05Bar, MBarrier, PipelineState
from tvm_tirx.backend.cuda.lang.tile_scheduler import ClusterPersistentScheduler2D

SM_COUNT = 148  # Number of SMs on NVIDIA B200 GPU
F16_SIZE = 2

def hgemm_v7(M, N, K):
    a_type = "float16"
    b_type = "float16"
    d_type = "float16"
    acc_type = "float32"

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K
    PIPE_DEPTH = 2
    WG_NUMBER = 2

    A_layout = mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_M, BLK_K))
    B_layout = mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = mma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_N))

    @T.function
    def kernel(
        A: T.Tensor((M, K), a_type),
        B: T.Tensor((N, K), b_type),
        D: T.Tensor((M, N), d_type),
    ):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=[SM_COUNT], block=WG_NUMBER * 128))
        bx = T.cuda.block_idx("x")
        wg_id = T.cuda.warpgroup_id()
        warp_id = T.cuda.warp_in_warpgroup()
        lane_id = T.cuda.lane_id()

        # --- Allocation ---
        pool = SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        tma2mma = TMABar(pool, PIPE_DEPTH)
        mma2tma = TCGen05Bar(pool, PIPE_DEPTH)
        mma2ld  = TCGen05Bar(pool, 1)
        ld2mma  = MBarrier(pool, 1)
        pool.move_base_to(1024)
        Asmem = pool.alloc((PIPE_DEPTH, BLK_M, BLK_K), a_type, layout=A_layout, align=1024)
        Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout, align=1024)
        Dsmem = pool.alloc((BLK_M, BLK_N), d_type, layout=D_layout, align=1024)

        # --- Barrier init ---
        tma2mma.init(1)
        mma2tma.init(1)
        mma2ld.init(1)
        ld2mma.init(128)   # all 128 Warpgroup 0 threads arrive
        pool.commit()

        # --- TMEM alloc + fence ---
        if wg_id == 0:
            if warp_id == 0:
                T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                    tmem_addr.ptr_to([0]), 512)
        T.ptx.fence.proxy.async_.shared__cta()
        T.ptx.fence.mbarrier_init.release.cluster()
        T.cuda.cta_sync()

        tmem = T.cuda.decl_tmem(tmem_addr[0], ty_args=[T.Tensor((128, 512), acc_type, scope="tmem", layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))])

        # --- Tile scheduler ---
        tile_scheduler = ClusterPersistentScheduler2D(
            "ts", num_m_tiles=M // BLK_M, num_n_tiles=N // BLK_N,
            l2_group_size=8, num_clusters=SM_COUNT)
        tile_scheduler.init(bx)

        # =============================================
        # Warpgroup 1: TMA Producer (warp 3) + MMA Consumer (warp 0)
        # =============================================
        if wg_id == 1:
            if warp_id == 3:
                # === TMA Producer ===
                tma_ps = PipelineState(PIPE_DEPTH, phase=1)

                @T.inline
                def tma_load(k_offset, m_st, n_st):
                    transfer_tile = T.decl_tensor(Asmem.ptr_to([tma_ps.stage % PIPE_DEPTH, 0, 0]), ty_args=[T.Tensor(
                        (BLK_M, BLK_K), a_type, scope="shared.dyn", align=1024,
                        layout=mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K)))])
                    Tx.apply(
                        T.ptx["cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"],
                        transfer_tile[:, :], A[:, :],
                        box=(BLK_M, BLK_K), coords=(m_st, k_offset), swizzle=3, mbar=tma2mma.ptr_to([tma_ps.stage % PIPE_DEPTH]))
                    transfer_tile = T.decl_tensor(Bsmem.ptr_to([tma_ps.stage % PIPE_DEPTH, 0, 0]), ty_args=[T.Tensor(
                        (BLK_N, BLK_K), b_type, scope="shared.dyn", align=1024,
                        layout=mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K)))])
                    Tx.apply(
                        T.ptx["cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"],
                        transfer_tile[:, :], B[:, :],
                        box=(BLK_N, BLK_K), coords=(n_st, k_offset), swizzle=3, mbar=tma2mma.ptr_to([tma_ps.stage % PIPE_DEPTH]))

                if T.cuda.elect_sync():
                    while tile_scheduler.valid():
                        m_st = tile_scheduler.m_idx * BLK_M
                        n_st = tile_scheduler.n_idx * BLK_N
                        for k in range(K_TILES):
                            mma2tma.wait((tma_ps.stage % PIPE_DEPTH), tma_ps.phase)
                            tma_load(k * BLK_K, m_st, n_st)
                            tma2mma.arrive((tma_ps.stage % PIPE_DEPTH),
                                           (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE)
                            tma_ps.advance()
                        tile_scheduler.next_tile()

            elif warp_id == 0:
                # === MMA Consumer ===
                mma_ps = PipelineState(PIPE_DEPTH, phase=0)
                ld_ps = PipelineState(1, phase=1)

                if T.cuda.elect_sync():
                    while tile_scheduler.valid():
                        m_st = tile_scheduler.m_idx * BLK_M
                        n_st = tile_scheduler.n_idx * BLK_N
                        # Wait for TMEM to be free from previous tile's writeback
                        ld2mma.wait(ld_ps.stage, ld_ps.phase)
                        ld_ps.advance()

                        for k in range(K_TILES):
                            tma2mma.wait((mma_ps.stage % PIPE_DEPTH), mma_ps.phase)
                            mma_A = T.decl_tensor(Asmem.ptr_to([mma_ps.stage % PIPE_DEPTH, 0, 0]), ty_args=[T.Tensor(
                                (BLK_M, BLK_K), a_type, scope="shared.dyn", align=1024,
                                layout=mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K)))])
                            mma_B = T.decl_tensor(Bsmem.ptr_to([mma_ps.stage % PIPE_DEPTH, 0, 0]), ty_args=[T.Tensor(
                                (BLK_N, BLK_K), b_type, scope="shared.dyn", align=1024,
                                layout=mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K)))])
                            Tx.apply(
                                T.ptx["tcgen05.mma.cta_group::1.kind::f16"],
                                tmem.sub[:, :BLK_N].rearrange("(mr m) (nr n) -> mr nr m n", m=128, n=128),
                                mma_A.rearrange("(mr m) (kr k) -> mr kr m k", m=128, k=16),
                                mma_B.rearrange("(nr n) (kr k) -> nr kr n k", n=128, k=16),
                                instruction_shape=(128, 128, 16), accum=k != 0)
                            mma2tma.arrive((mma_ps.stage % PIPE_DEPTH), cta_group=1, cta_mask=0)
                            mma_ps.advance()

                        # Signal results ready for writeback
                        mma2ld.arrive(0, cta_group=1, cta_mask=0)
                        tile_scheduler.next_tile()

        # =============================================
        # Warpgroup 0: Writeback
        # =============================================
        elif wg_id == 0:
            wb_ps = PipelineState(1, phase=0)
            reg_f16 = T.alloc_local((BLK_N,), d_type)

            while tile_scheduler.valid():
                m_st = tile_scheduler.m_idx * BLK_M
                n_st = tile_scheduler.n_idx * BLK_N
                # Wait for MMA results
                mma2ld.wait(wb_ps.stage, wb_ps.phase)
                wb_ps.advance()
                T.ptx.tcgen05.fence__after_thread_sync()

                # Read TMEM -> registers (warpgroup scope)
                reg = T.alloc_local((BLK_N,), acc_type)
                reg_wg = reg.view(128, BLK_N,
                    layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))
                Tx.apply(
                    T.ptx["tcgen05.ld.sync.aligned.32x32b.x128.b32"],
                    reg_wg.sub[:].view(4, 32, 128),
                    tmem.sub[:, :BLK_N].view(4, 32, 128), scope="warpgroup")
                T.ptx.tcgen05.wait__ld.sync.aligned()

                # Signal TMEM free (all 128 threads arrive)
                ld2mma.arrive(0)

                # Cast fp32 -> fp16
                for cast_col in T.unroll(128):
                    reg_f16.sub[:][cast_col] = T.float16(reg.sub[:][cast_col])

                # Write to Dsmem + TMA store
                for store_col in T.unroll(128):
                    Dsmem.sub[warp_id * 32 + lane_id, :][store_col] = reg_f16.sub[:][store_col]
                T.ptx.fence.proxy.async_.shared__cta()
                T.cuda.warpgroup_sync(10)
                if warp_id == 0:
                    if lane_id == 0:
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

                tile_scheduler.next_tile()

        # --- Cleanup ---
        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tmem_addr[0], 512)

    return kernel
```

### 检查屏障交接

第 7 步用四道屏障连接了三个角色。如果 Kernel 无限挂起（deadlock），请逐一排查每道屏障：哪个角色在等待、哪个角色负责到达，以及初始化时的期望到达计数是否与实际通知次数完全一致。如果 Kernel 能够结束但输出结果错误，则应检查消费者是否在必需的等待与内存栅栏（fence）完成之前就读取了数据。

同时还需核查每块存储区域何时真正变得可复用：TMA 只有在 `mma2tma` 完成后才能覆写 `Asmem` 或 `Bsmem` 的某个 stage；MMA 只有在 `ld2mma` 完成后才能覆写 TMEM 累加器；后续的写回只有在之前的 TMA 存储完成后才能复用 `Dsmem`。沿着这些交接链条逐段排查，就能把死锁或数值错误迅速定位到某一次具体的数据交接，而不必盲目排查整条流水线。

**追踪屏障**：沿着单个 K Tile 的生命周期，依次追踪它经过 `tma2mma`、`mma2tma`、`mma2ld` 和 `ld2mma` 的过程。针对每道屏障，明确指出谁在等待、谁负责到达、哪份数据变为安全可读，以及哪块缓冲区变为可复用。

### 流水线深度的 SMEM 代价

`PIPE_DEPTH=2` 提供了两组 A/B 流水线槽位：当 MMA 读取其中一组时，TMA 可以填充另一组。增大深度能让生产者提前预取更多 Tile，但每增加一个阶段就需要额外分配一对 `Asmem` 和 `Bsmem`。

当 `BLK_M=BLK_N=128`、`BLK_K=64` 且操作数为 fp16 时，单个流水线阶段占用的空间为：

```text
(128×64 + 128×64) × 2 bytes = 32 KB
```

用于写回的 `Dsmem` 缓冲区还需要额外的 32 KB。因此，忽略屏障与其他状态占用的少量元数据后，`PIPE_DEPTH=4` 大约消耗 `4×32+32=160 KB`，而 `PIPE_DEPTH=6` 大约消耗 `6×32+32=224 KB`。NVIDIA B200 的单个 SM 提供 228 KB 共享内存，深度为 6 时已几乎耗尽可用容量。更深的流水线未必更快，甚至可能因超出容量上限而导致当前 Tile 形状根本无法启动。

## 第 8 步：双 CTA 集群

第 7 步在单个 CTA 内部协调多个角色；第 8 步将这种协作进一步扩展到由两个 CTA 组成的集群（Cluster）。

> **第 8 步执行结构**
> - **协作范围（Scope）**：协作边界从单个 CTA 扩展为集群中的两个 CTA。
> - **内存布局（Layout）**：A 与 B 的切片分布在两个 CTA 各自的 SMEM 中，而累加器横跨两者的 TMEM 空间。
> - **指令派发（Dispatch）**：`Tx.apply` 使用 `cta_group=2` 发射双 CTA 协同 MMA，并使用 `cta_mask=3` 将完成通知广播至两个 CTA。

### A 与 B 如何在两个 CTA 之间切分

下面以一个 $256\times256$ 的输出 Tile 为例，说明如何在两个 CTA 之间划分操作数与输出区域。先看 `Asmem` 分块：CTA 0 加载 A 的第 0–127 行，CTA 1 加载 A 的第 128–255 行。这两个切片决定了各自 CTA 负责的输出行，因此两个输出区域分别是 `D[0:128, 0:256]` 与 `D[128:256, 0:256]`。

再看两个 `Bsmem` 分块。由于 B 按形状 `N×K` 存储，CTA 0 与 CTA 1 加载的存储形态 B 行在转置 `B.T` 之后，分别对应前 128 列与后 128 列输出。每个 CTA 都需要为自己负责的 128 个输出行计算全部 256 列结果。因此，协同 MMA 会通过跨 CTA 读取（cross-CTA SMEM read）同时访问对端 CTA 的 `Bsmem`，使每一份 A 切片都与两份 B 切片相乘。

```text
           CTA 0 (SMEM)                              CTA 1 (SMEM)
  +---------------------------+             +---------------------------+
  | Asmem_0: A[0:128, k:k+64] |             | Asmem_1: A[128:256,k:k+64]|
  +-------------+-------------+             +-------------+-------------+
                |                                         |
  +-------------+-------------+             +-------------+-------------+
  | Bsmem_0: B[0:128, k:k+64] |<===跨CTA===>| Bsmem_1: B[128:256,k:k+64]|
  +------+--------------------+   SMEM读取  +--------------------+------+
         |           \                              /            |
         |            \______  协同 UMMA  _________/             |
         |                   \ (256x256) /                       |
         v                    v         v                        v
  +---------------------------+             +---------------------------+
  | CTA 0 TMEM (128 x 256)    |             | CTA 1 TMEM (128 x 256)    |
  | D[0:128,   0:128 |128:256]|             | D[128:256, 0:128 |128:256]|
  +---------------------------+             +---------------------------+
```

*双 CTA 集群协同 MMA 示意图：CTA 0 与 CTA 1 各自缓存一半的 `Asmem` 与 `Bsmem`，硬件协同 MMA 通过跨 CTA 的 SMEM 读取让两份 `Asmem` 均与两份 `Bsmem` 相乘，并将完整的 256 列结果分别累加至各自 CTA 的 TMEM 中。*

Tile 调度器为每个 $256\times256$ 的集群输出 Tile 返回坐标 `(m_idx, n_idx)`。令其左上角起始坐标为 `m_base = m_idx * 256`、`n_base = n_idx * 256`，两个 CTA 的分工如下：

| CTA | 加载的 A 切片 | 加载的存储形态 B 切片 | 写回的 D 区域 |
|---|---|---|---|
| CTA 0 | `A[m_base:m_base+128, :]` | `B[n_base:n_base+128, :]` | `D[m_base:m_base+128, n_base:n_base+256]` |
| CTA 1 | `A[m_base+128:m_base+256, :]` | `B[n_base+128:n_base+256, :]` | `D[m_base+128:m_base+256, n_base:n_base+256]` |

在第 7 步中，单个 CTA 加载一片 $128\times K$ 的 A 和一片 $128\times K$ 的 B，以计算 $128\times128$ 的输出 Tile。现在整个集群分别加载两个操作数的各两片数据，暂存的操作数总量翻倍，而 $256\times256$ 输出 Tile 的元素总数却扩大为原来的四倍。由于两份 A 切片都会与两份 B 切片相乘，每份暂存在片上的操作数所参与的计算量大约翻了一番。

### Tile 地址计算

由于调度器现在以 $256\times256$ 的集群 Tile 为单位工作，M 和 N 方向上的 Tile 数量分别为 `M // 256` 和 `N // 256`。

`cbx` 表示当前 CTA 在集群内的位置，取值为 0 或 1。以 `m_base` 和 `n_base` 为起点，每个 CTA 根据 `cbx` 选择各自负责加载的 A 与 B 切片：

```python
cbx, cby = (T.cuda.cluster_cta_id("x"), T.cuda.cluster_cta_id("y"))
m_st = m_base + cbx * BLK_M
n_st = n_base + cbx * BLK_N
```

CTA 0 从 `m_base` 和 `n_base` 开始；CTA 1 将两个起始地址各自偏移 128 行。`m_st` 同时也是该 CTA 负责写回的输出起始行；而 `n_st` 仅用于选择该 CTA 为协同 MMA 贡献的存储形态 B 行。

因为两份 B 切片都会参与 MMA，所以每个 CTA 在自己负责的 128 行上都会得到完整的 256 列输出。后处理阶段通过 `no=0,1` 将这 256 列拆成两个 128 列块依次写回：

```python
n_st_epi = n_base + no * BLK_N
```

注意这个表达式中不包含 `cbx`：`cbx` 只决定该 CTA 加载哪一片 B，而不影响它写回哪些输出列。

### 集群内的数据交接

两个 CTA 各自拥有独立的 SMEM 空间与屏障。一次协同 MMA 必须等待两套 A、B 切片全部就绪后才能执行，并在结束后通知两个 CTA 相应的结果或缓冲区已可用。这需要完成三类交接。

**TMA → MMA。** 本实现使用 CTA 0 的 `tma2mma` 屏障统一追踪两个 CTA 发起的 TMA 加载。双方通过同一个远端视图（remote view）访问该屏障：

```python
tma2mma_cta0 = tma2mma.remote_view(0)
```

两个 CTA 的 TMA 加载都会将传输完成信号上报到这道屏障。CTA 0 中被选中的生产者线程负责登记两个 CTA 合并后的总字节数。每个 CTA 分别加载一片 `BLK_M×BLK_K` 的 A 和一片 `BLK_N×BLK_K` 的 B，因此总字节数为：

```python
CTA_GROUP * (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE
```

只有当这些字节全部传输完毕，CTA 0 中的 MMA 消费者才能继续推进。

**MMA → TMA 与写回。** 协同 MMA 只需发射一次。`if cbx == 0:` 守卫仅保留 CTA 0 上的 MMA 路径，由其中被选中的单个线程以 `cta_group=2` 发射指令：

```python
if cbx == 0 and T.cuda.elect_sync():
    Tx.apply(
        T.ptx["tcgen05.mma.cta_group::2.kind::f16"],
        D_atoms, A_atoms, B_atoms, instruction_shape=(256, 256, 16), accum=False)
```

硬件会自动从两个 CTA 的 SMEM 中读取数据，并同步更新两端的 TMEM 累加器。在 K 循环内每次发射异步 MMA 后，同一线程通过 `mma2tma` 登记完成通知；当整个 K 循环全部发射完毕后，再通过 `mma2ld` 登记最终累加器就绪通知：

```python
for k in range(K_TILES):
    if cbx == 0 and T.cuda.elect_sync():
        Tx.apply(
            T.ptx["tcgen05.mma.cta_group::2.kind::f16"],
            D_atoms, A_atoms, B_atoms,
            instruction_shape=(256, 256, 16), accum=(k != 0))
        mma2tma.arrive(mma_ps.stage, cta_group=2, cta_mask=3)

if cbx == 0 and T.cuda.elect_sync():
    mma2ld.arrive(0, cta_group=2, cta_mask=3)
```

`cta_mask=3` 对应二进制 `11`，表示 CTA 0 与 CTA 1 都会收到该通知。每当一次 MMA 完成，`mma2tma` 就会允许双方的 TMA 生产者复用其所消耗的 SMEM 阶段；当整个 K 循环完成，`mma2ld` 会通知两个 CTA 各自的写回 Warpgroup：TMEM 累加器已准备就绪。

**写回 → 下一个输出 Tile。** 两个写回 Warpgroup 使用完 TMEM 后，每个 CTA 中的 128 个线程都会向 CTA 0 的 `ld2mma` 屏障上报到达。因此其期望到达计数为 `128 * CTA_GROUP`，即 256。只有在收集齐全部 256 次到达后，下一个输出 Tile 才能复用该 TMEM 区域。

TMEM 的分配与释放同样使用 `cta_group=2`。在释放之前，必须调用 `cluster_sync()` 以确保两个 CTA 均已结束对 TMEM 的访问。写回路径将 256 个输出列拆分为两个 128 列块，每次只加载并写回其中一半，从而避免每个线程同时在寄存器中保持 256 个 fp32 数值。

### 完整 Kernel

第 8 步的完整 Kernel 结合了上述 Tile 切分、协同 MMA 与跨 CTA 屏障协议：

```python
def hgemm_v8(M, N, K):
    a_type = "float16"
    b_type = "float16"
    d_type = "float16"
    acc_type = "float32"

    CTA_GROUP = 2
    BLK_M, BLK_N, BLK_K = 128, 128, 64
    MMA_M, MMA_N = 256, 256
    K_TILES = K // BLK_K
    PIPE_DEPTH = 4
    WG_NUMBER = 2
    F16_SIZE = 2  # fp16

    A_layout = mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_M, BLK_K))
    B_layout = mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = mma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, 128))

    @T.function
    def kernel(
        A: T.Tensor((M, K), a_type),
        B: T.Tensor((N, K), b_type),
        D: T.Tensor((M, N), d_type),
    ):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=[SM_COUNT], block=WG_NUMBER * 128, cluster=(2, 1)))
        bx = T.cuda.block_idx("x")
        cbx, cby = (T.cuda.cluster_cta_id("x"), T.cuda.cluster_cta_id("y"))
        wg_id = T.cuda.warpgroup_id()
        warp_id = T.cuda.warp_in_warpgroup()
        lane_id = T.cuda.lane_id()

        # --- Allocation ---
        pool = SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        tma2mma = TMABar(pool, PIPE_DEPTH)
        mma2tma = TCGen05Bar(pool, PIPE_DEPTH)
        mma2ld  = TCGen05Bar(pool, 1)
        ld2mma  = MBarrier(pool, 1)
        pool.move_base_to(1024)
        Asmem = pool.alloc((PIPE_DEPTH, BLK_M, BLK_K), a_type, layout=A_layout, align=1024)
        Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout, align=1024)
        Dsmem = pool.alloc((BLK_M, 128), d_type, layout=D_layout, align=1024)

        # --- Barrier init ---
        tma2mma.init(1)
        mma2tma.init(1)
        mma2ld.init(1)
        ld2mma.init(128 * CTA_GROUP)  # both CTAs' writeback threads
        pool.commit()

        # --- TMEM alloc (cooperative) ---
        if wg_id == 0:
            if warp_id == 0:
                T.ptx.tcgen05.alloc.cta_group__2.sync.aligned.shared__cta.b32(
                    tmem_addr.ptr_to([0]), 512)
        T.ptx.fence.proxy.async_.shared__cta()
        T.ptx.fence.mbarrier_init.release.cluster()
        T.cuda.cta_sync()

        tmem = T.cuda.decl_tmem(tmem_addr[0], ty_args=[T.Tensor((128, 512), acc_type, scope="tmem", layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))])

        # --- Tile scheduler (cluster tiles) ---
        tile_scheduler = ClusterPersistentScheduler2D(
            "ts", num_m_tiles=M // 256, num_n_tiles=N // 256,
            l2_group_size=8, num_clusters=SM_COUNT // CTA_GROUP)
        tile_scheduler.init(bx // CTA_GROUP)

        # --- Cross-CTA barrier view ---
        tma2mma_cta0 = tma2mma.remote_view(0)
        ld2mma_cta0 = ld2mma.remote_view(0)

        # =============================================
        # Warpgroup 1: TMA Producer (warp 3) + MMA Consumer (warp 0)
        # =============================================
        if wg_id == 1:
            if warp_id == 3:
                tma_ps = PipelineState(PIPE_DEPTH, phase=1)

                @T.inline
                def tma_load(k_offset, m_st, n_st):
                    transfer_tile = T.decl_tensor(Asmem.ptr_to([tma_ps.stage % PIPE_DEPTH, 0, 0]), ty_args=[T.Tensor(
                        (BLK_M, BLK_K), a_type, scope="shared.dyn", align=1024,
                        layout=mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K)))])
                    Tx.apply(
                        T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::2"],
                        transfer_tile[:, :], A[:, :],
                        box=(BLK_M, BLK_K), coords=(m_st, k_offset), swizzle=3, mbar=tma2mma_cta0.ptr_to([tma_ps.stage % PIPE_DEPTH]))
                    transfer_tile = T.decl_tensor(Bsmem.ptr_to([tma_ps.stage % PIPE_DEPTH, 0, 0]), ty_args=[T.Tensor(
                        (BLK_N, BLK_K), b_type, scope="shared.dyn", align=1024,
                        layout=mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K)))])
                    Tx.apply(
                        T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::2"],
                        transfer_tile[:, :], B[:, :],
                        box=(BLK_N, BLK_K), coords=(n_st, k_offset), swizzle=3, mbar=tma2mma_cta0.ptr_to([tma_ps.stage % PIPE_DEPTH]))

                if T.cuda.elect_sync():
                    while tile_scheduler.valid():
                        m_st = (tile_scheduler.m_idx * CTA_GROUP + cbx) * BLK_M
                        n_st = (tile_scheduler.n_idx * CTA_GROUP + cbx) * BLK_N
                        for k in range(K_TILES):
                            mma2tma.wait((tma_ps.stage % PIPE_DEPTH), tma_ps.phase)
                            tma_load(k * BLK_K, m_st, n_st)
                            if cbx == 0:
                                tma2mma_cta0.arrive((tma_ps.stage % PIPE_DEPTH),
                                    CTA_GROUP * (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE)
                            tma_ps.advance()
                        tile_scheduler.next_tile()

            elif warp_id == 0:
                mma_ps = PipelineState(PIPE_DEPTH, phase=0)
                ld_ps = PipelineState(1, phase=1)

                if cbx == 0:
                    if T.cuda.elect_sync():
                        while tile_scheduler.valid():
                            m_st = (tile_scheduler.m_idx * CTA_GROUP + cbx) * BLK_M
                            n_st = (tile_scheduler.n_idx * CTA_GROUP + cbx) * BLK_N
                            ld2mma.wait(ld_ps.stage, ld_ps.phase)
                            ld_ps.advance()

                            for k in range(K_TILES):
                                tma2mma.wait((mma_ps.stage % PIPE_DEPTH), mma_ps.phase)
                                mma_A = T.decl_tensor(Asmem.ptr_to([mma_ps.stage % PIPE_DEPTH, 0, 0]), ty_args=[T.Tensor(
                                    (BLK_M, BLK_K), a_type, scope="shared.dyn", align=1024,
                                    layout=mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K)))])
                                mma_B = T.decl_tensor(Bsmem.ptr_to([mma_ps.stage % PIPE_DEPTH, 0, 0]), ty_args=[T.Tensor(
                                    (BLK_N, BLK_K), b_type, scope="shared.dyn", align=1024,
                                    layout=mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K)))])
                                Tx.apply(
                                    T.ptx["tcgen05.mma.cta_group::2.kind::f16"],
                                    tmem.sub[:, :MMA_N].rearrange("(mr m) (nr n) -> mr nr m n", m=128, n=256),
                                    mma_A.rearrange("(mr m) (kr k) -> mr kr m k", m=128, k=16),
                                    mma_B.rearrange("(nr n) (kr k) -> nr kr n k", n=128, k=16),
                                    instruction_shape=(256, 256, 16), accum=k != 0)
                                mma2tma.arrive((mma_ps.stage % PIPE_DEPTH), cta_group=CTA_GROUP, cta_mask=3)
                                mma_ps.advance()

                            mma2ld.arrive(0, cta_group=CTA_GROUP, cta_mask=3)
                            tile_scheduler.next_tile()

        # =============================================
        # Warpgroup 0: Writeback (256 columns in 2 x 128-column chunks)
        # =============================================
        elif wg_id == 0:
            wb_ps = PipelineState(1, phase=0)
            reg_f16 = T.alloc_local((128,), d_type)

            while tile_scheduler.valid():
                m_st = (tile_scheduler.m_idx * CTA_GROUP + cbx) * BLK_M
                n_st = (tile_scheduler.n_idx * CTA_GROUP + cbx) * BLK_N
                mma2ld.wait(wb_ps.stage, wb_ps.phase)
                wb_ps.advance()
                T.ptx.tcgen05.fence__after_thread_sync()

                for no in T.unroll(2):  # 2 chunks of 128 columns = 256 total
                    reg = T.alloc_local((128,), acc_type)
                    reg_wg = reg.view(128, 128,
                        layout=TileLayout(S[(128, 128) : (1@tid_in_wg, 1)]))
                    Tx.apply(
                        T.ptx["tcgen05.ld.sync.aligned.32x32b.x128.b32"],
                        reg_wg.sub[:].view(4, 32, 128),
                        tmem.sub[:, no * 128:(no + 1) * 128].view(4, 32, 128), scope="warpgroup")
                    T.ptx.tcgen05.wait__ld.sync.aligned()
                    for cast_col in T.unroll(128):
                        reg_f16.sub[:][cast_col] = T.float16(reg.sub[:][cast_col])
                    for store_col in T.unroll(128):
                        Dsmem.sub[warp_id * 32 + lane_id, :][store_col] = reg_f16.sub[:][store_col]
                    T.ptx.fence.proxy.async_.shared__cta()
                    T.cuda.warpgroup_sync(10)
                    if warp_id == 0:
                        if lane_id == 0:
                            n_st_epi = T.meta_var(tile_scheduler.n_idx * 256 + no * 128)
                            for store_half in T.unroll(2):
                                transfer_tile = T.decl_tensor(Dsmem.ptr_to([0, store_half * 64]), ty_args=[T.Tensor(
                                    (BLK_M, 64), d_type, scope="shared.dyn", align=1024,
                                    layout=mma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, 64)))])
                                Tx.apply(
                                    T.ptx["cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"],
                                    D[:, :], transfer_tile[:, :],
                                    box=(BLK_M, 64), coords=(m_st, n_st_epi + store_half * 64), swizzle=3)
                            T.ptx.cp.async_.bulk.commit_group()
                            T.ptx.cp.async_.bulk.wait_group.read(0)
                    T.cuda.warpgroup_sync(10)

                ld2mma_cta0.arrive(0)
                tile_scheduler.next_tile()

        # --- Cleanup ---
        T.cuda.cluster_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit.cta_group__2.sync.aligned()
            T.ptx.tcgen05.dealloc.cta_group__2.sync.aligned.b32(tmem_addr[0], 512)

    return kernel
```

## 第 9 步：多消费者 Warp 专业化

在第 8 步中，一次协同 MMA 利用两个 CTA 的 A、B 切片计算出 $256\times256$ 的输出 Tile。第 9 步在同一个双 CTA 集群内发射两次这样的协同 MMA：它们读取不同的 A 行，但共享相同的 B 切片。每个流水线阶段加载的 B 数据量保持不变，而整个集群的输出 Tile 沿 M 维度扩展到了 $512\times256$。

> **第 9 步执行结构**
> - **协作范围（Scope）**：CTA 0 现在拥有两个消费者 Warp 负责发射 MMA 操作，通过 `warp_id` 进行区分。
> - **内存布局（Layout）**：A 新增了一个消费者维度，TMEM 被划分为两段独立的累加器列区间；两个消费者共同复用同一份暂存的 B Tile。
> - **指令派发（Dispatch）**：Kernel 仍使用 `cta_group=2` 的 `tcgen05` 指令，但分别为每个消费者各发射一次协同 MMA。

### 每个消费者负责计算哪些行

令 `m_base` 与 `n_base` 表示当前集群 Tile 的起始坐标。消费者 0 计算前 256 行，消费者 1 计算后 256 行。在每个消费者内部，CTA 0 和 CTA 1 各贡献 128 行。两次 MMA 均使用 `B[n_base:n_base+256, :]`，因此它们覆盖相同的 256 个输出列：

| 消费者 | CTA 0 中的 A / D 行 | CTA 1 中的 A / D 行 | CTA 对提供的 B 行 | 各 CTA TMEM 中的 TCol 区间 | 写回负责方 |
|---|---|---|---|---|---|
| **0** | `m_base:m_base+128` | `m_base+128:m_base+256` | `n_base:n_base+256` | `[0:256]` | WG 0 |
| **1** | `m_base+256:m_base+384` | `m_base+384:m_base+512` | `n_base:n_base+256` | `[256:512]` | WG 1 |

表中的每一个消费者都代表一次横跨两个 CTA 的协同 MMA。CTA 0 中对应的 MMA 发射 Warp 只负责发射指令；硬件随后会从两个 CTA 读取各自的 A、B 切片，并将各 CTA 对应的 128 个输出行写入各自的本地 TMEM。两个消费者合起来正好覆盖 `D[m_base:m_base+512, n_base:n_base+256]`。

### Warp 角色分配

Kernel 配置了两个 MMA 发射 Warp 来派发这两次协同 MMA，并配置了两个写回 Warpgroup 来处理各自对应的累加器。在每个发射 Warp 内部，只有被 `elect_sync()` 选中的单个线程负责发射指令。当 `NUM_CONSUMER=2` 且 `WG_NUMBER=3` 时，角色分配如下：

| Warpgroup | Warp | 角色 |
|---|---|---|
| **WG 2** | warp 0 | MMA 发射 Warp 0：CTA 0 中被选中的线程使用 `Asmem[..., 0]` 发射消费者 0 的 MMA，写入 TMEM `[0:256]` |
| **WG 2** | warp 1 | MMA 发射 Warp 1：CTA 0 中被选中的线程使用 `Asmem[..., 1]` 发射消费者 1 的 MMA，写入 TMEM `[256:512]` |
| **WG 2** | warp 3 | TMA 生产者：每个 CTA 各自加载本地的两块 A 与一块 B |
| **WG 0** | 全部 Warp | 每个 CTA 写回消费者 0 的本地输出行，读取 TMEM `[0:256]` |
| **WG 1** | 全部 Warp | 每个 CTA 写回消费者 1 的本地输出行，读取 TMEM `[256:512]` |

两个消费者需要不同的 A 块，因为它们计算的是不同的输出行；但它们可以使用同一组 B 切片，因为两组输出覆盖相同的输出列。这样，一份暂存的 B 切片就能参与两次协同 MMA，相对于总计算量，B 的加载代价几乎减半。

### 引入第二个 MMA 消费者

引入第二个消费者需要对内存布局、屏障和 Tile 调度器进行协同调整。

**扩展操作数与累加器布局。** `Asmem` 新增一个长度为 `NUM_CONSUMER` 的维度，使每个流水线阶段能够容纳两块 A：

```python
Asmem = pool.alloc(
    (PIPE_DEPTH, NUM_CONSUMER, BLK_M, BLK_K), ...
)
```

每个 CTA 中的 TMA 生产者加载 `Asmem[stage, 0]`、`Asmem[stage, 1]` 以及本地的 `Bsmem[stage]`。由于两个消费者共享 B 切片，不需要分配第二块 B。为两个 CTA 的 TMA 加载登记的总字节数变为：

```python
CTA_GROUP * (
    NUM_CONSUMER * BLK_M * BLK_K + BLK_N * BLK_K
) * F16_SIZE
```

两个 MMA Warp 通过 `warp_id` 选择各自对应的 A 块，并分别写入 TMEM 的 `[0:256]` 和 `[256:512]` 列区间。

**更新屏障。** `tma2mma` 与 `mma2tma` 依然按流水线阶段（stage）索引。一旦 TMA 为某个 stage 加载完两块 A 和一块 B，两个 MMA 发射 Warp 会等待同一个 `tma2mma[stage]`。而在反向上，只有当两个消费者都完成对该 stage 的读取后，生产者才能覆写该槽位，因此 `mma2tma[stage]` 的期望到达计数变为 `NUM_CONSUMER`。

`mma2ld` 与 `ld2mma` 则改为按消费者编号索引，而非按流水线阶段索引。槽位 0 保护消费者 0 的 TMEM 区间 `[0:256]`，槽位 1 保护消费者 1 的区间 `[256:512]`。消费者 0 通过 `mma2ld[0]` 通知两个 CTA 中的 WG 0，消费者 1 通过 `mma2ld[1]` 通知 WG 1。对应的 `ld2mma` 槽位随后收集来自两个 CTA 的写回到达通知；只有全部到达计数收齐后，相应消费者才能复用其 TMEM 区间。MMA 端使用 `warp_id` 选择槽位，写回端则使用 `wg_id` 选择相同的槽位。

**调整调度器与写回。** 集群输出 Tile 现在变为 $512\times256$，因此调度器按如下方式计算 Tile 数量：

```python
num_m_tiles = M // (NUM_CONSUMER * CTA_GROUP * BLK_M)  # M // 512
num_n_tiles = N // (CTA_GROUP * BLK_N)                 # N // 256
```

`m_st` 指向消费者 0 对应的 A 起始行；消费者 `c` 的起始行位于 `m_st + c * CTA_GROUP * BLK_M`，因此消费者 1 在此基础上再前进 256 行。在写回阶段，每个消费者将其 256 列划分为 4 个 `EPI_N=64` 的分块，每个线程每次转换并存储 64 列，随后再进入下一个分块。

### 完整 Kernel

第 9 步的完整 Kernel 保留了第 8 步的双 CTA 集群，并新增了第二块 A Tile、第二个 MMA 消费者以及第二个写回 Warpgroup。两个消费者共享同一份 B Tile，并各自更新独立的 TMEM 累加器区间。

```python
def hgemm_v9(M, N, K):
    a_type = "float16"
    b_type = "float16"
    d_type = "float16"
    acc_type = "float32"

    CTA_GROUP = 2
    NUM_CONSUMER = 2
    BLK_M, BLK_N, BLK_K = 128, 128, 64
    MMA_N = BLK_N * CTA_GROUP   # 256
    K_TILES = K // BLK_K
    PIPE_DEPTH = 4
    EPI_N = 64
    WG_NUMBER = 3
    F16_SIZE = 2  # fp16

    A_layout = mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                 (PIPE_DEPTH, NUM_CONSUMER, BLK_M, BLK_K))
    B_layout = mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                 (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = mma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                 (NUM_CONSUMER, BLK_M, EPI_N))

    @T.function
    def kernel(
        A: T.Tensor((M, K), a_type),
        B: T.Tensor((N, K), b_type),
        D: T.Tensor((M, N), d_type),
    ):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=[SM_COUNT], block=WG_NUMBER * 128, cluster=(2, 1)))
        bx = T.cuda.block_idx("x")
        cbx, cby = (T.cuda.cluster_cta_id("x"), T.cuda.cluster_cta_id("y"))
        wg_id = T.cuda.warpgroup_id()
        warp_id = T.cuda.warp_in_warpgroup()
        lane_id = T.cuda.lane_id()

        # --- Allocation ---
        pool = SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        tma2mma = TMABar(pool, PIPE_DEPTH)
        mma2tma = TCGen05Bar(pool, PIPE_DEPTH)
        mma2ld  = TCGen05Bar(pool, NUM_CONSUMER)   # depth=2, one slot per consumer
        ld2mma  = MBarrier(pool, NUM_CONSUMER)     # depth=2, one slot per consumer
        pool.move_base_to(1024)
        Asmem = pool.alloc((PIPE_DEPTH, NUM_CONSUMER, BLK_M, BLK_K), a_type, layout=A_layout, align=1024)
        Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout, align=1024)
        Dsmem = pool.alloc((NUM_CONSUMER, BLK_M, EPI_N), d_type, layout=D_layout, align=1024)

        # --- Barrier init ---
        tma2mma.init(1)
        mma2tma.init(NUM_CONSUMER)  # each stage expects 2 arrivals
        mma2ld.init(1)              # each slot gets 1 arrival
        ld2mma.init(128 * CTA_GROUP)  # both CTAs' writeback threads
        pool.commit()

        # --- TMEM alloc (cooperative) ---
        if wg_id == 0:
            if warp_id == 0:
                T.ptx.tcgen05.alloc.cta_group__2.sync.aligned.shared__cta.b32(
                    tmem_addr.ptr_to([0]), 512)
        T.ptx.fence.proxy.async_.shared__cta()
        T.ptx.fence.mbarrier_init.release.cluster()
        T.cuda.cta_sync()

        tmem = T.cuda.decl_tmem(tmem_addr[0], ty_args=[T.Tensor((128, 512), acc_type, scope="tmem", layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))])

        # --- Tile scheduler (512x256 cluster tiles) ---
        tile_scheduler = ClusterPersistentScheduler2D(
            "ts", num_m_tiles=M // 256 // NUM_CONSUMER, num_n_tiles=N // 256,
            l2_group_size=8, num_clusters=SM_COUNT // CTA_GROUP)
        tile_scheduler.init(bx // CTA_GROUP)

        tma2mma_cta0 = tma2mma.remote_view(0)
        ld2mma_cta0 = ld2mma.remote_view(0)

        # =============================================
        # Warpgroup 2: TMA Producer (warp 3) + 2 MMA Consumers (warp 0, 1)
        # =============================================
        if wg_id == 2:
            if warp_id == 3:
                # === TMA Producer: loads 2 A blocks + 1 B block per stage ===
                tma_ps = PipelineState(PIPE_DEPTH, phase=1)

                @T.inline
                def tma_load(k_offset, m_st, n_st):
                    m_st_c1 = T.meta_var(m_st + CTA_GROUP * BLK_M)
                    transfer_tile = T.decl_tensor(Asmem.ptr_to([tma_ps.stage % PIPE_DEPTH, 0, 0, 0]), ty_args=[T.Tensor(
                        (BLK_M, BLK_K), a_type, scope="shared.dyn", align=1024,
                        layout=mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K)))])
                    Tx.apply(
                        T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::2"],
                        transfer_tile[:, :], A[:, :],
                        box=(BLK_M, BLK_K), coords=(m_st, k_offset), swizzle=3, mbar=tma2mma_cta0.ptr_to([tma_ps.stage % PIPE_DEPTH]))
                    transfer_tile = T.decl_tensor(Asmem.ptr_to([tma_ps.stage % PIPE_DEPTH, 1, 0, 0]), ty_args=[T.Tensor(
                        (BLK_M, BLK_K), a_type, scope="shared.dyn", align=1024,
                        layout=mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K)))])
                    Tx.apply(
                        T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::2"],
                        transfer_tile[:, :], A[:, :],
                        box=(BLK_M, BLK_K), coords=(m_st_c1, k_offset), swizzle=3, mbar=tma2mma_cta0.ptr_to([tma_ps.stage % PIPE_DEPTH]))
                    transfer_tile = T.decl_tensor(Bsmem.ptr_to([tma_ps.stage % PIPE_DEPTH, 0, 0]), ty_args=[T.Tensor(
                        (BLK_N, BLK_K), b_type, scope="shared.dyn", align=1024,
                        layout=mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K)))])
                    Tx.apply(
                        T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::2"],
                        transfer_tile[:, :], B[:, :],
                        box=(BLK_N, BLK_K), coords=(n_st, k_offset), swizzle=3, mbar=tma2mma_cta0.ptr_to([tma_ps.stage % PIPE_DEPTH]))

                if T.cuda.elect_sync():
                    while tile_scheduler.valid():
                        m_st = (tile_scheduler.m_idx * NUM_CONSUMER * CTA_GROUP + cbx) * BLK_M
                        n_st = (tile_scheduler.n_idx * CTA_GROUP + cbx) * BLK_N
                        for k in range(K_TILES):
                            mma2tma.wait((tma_ps.stage % PIPE_DEPTH), tma_ps.phase)
                            tma_load(k * BLK_K, m_st, n_st)
                            if cbx == 0:
                                tma2mma_cta0.arrive((tma_ps.stage % PIPE_DEPTH),
                                    CTA_GROUP * (NUM_CONSUMER * BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE)
                            tma_ps.advance()
                        tile_scheduler.next_tile()

            elif warp_id < NUM_CONSUMER:
                # === MMA Consumer: warp_id selects A block and TMEM range ===
                mma_ps = PipelineState(PIPE_DEPTH, phase=0)
                ld_ps = PipelineState(1, phase=1)

                if cbx == 0:
                    if T.cuda.elect_sync():
                        while tile_scheduler.valid():
                            m_st = (tile_scheduler.m_idx * NUM_CONSUMER * CTA_GROUP + cbx) * BLK_M
                            n_st = (tile_scheduler.n_idx * CTA_GROUP + cbx) * BLK_N
                            ld2mma.wait(warp_id, ld_ps.phase)
                            ld_ps.advance()

                            for k in range(K_TILES):
                                tma2mma.wait((mma_ps.stage % PIPE_DEPTH), mma_ps.phase)
                                mma_A = T.decl_tensor(Asmem.ptr_to([mma_ps.stage % PIPE_DEPTH, warp_id, 0, 0]), ty_args=[T.Tensor(
                                    (BLK_M, BLK_K), a_type, scope="shared.dyn", align=1024,
                                    layout=mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K)))])
                                mma_B = T.decl_tensor(Bsmem.ptr_to([mma_ps.stage % PIPE_DEPTH, 0, 0]), ty_args=[T.Tensor(
                                    (BLK_N, BLK_K), b_type, scope="shared.dyn", align=1024,
                                    layout=mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K)))])
                                Tx.apply(
                                    T.ptx["tcgen05.mma.cta_group::2.kind::f16"],
                                    tmem.sub[:, warp_id * MMA_N:warp_id * MMA_N + MMA_N].rearrange("(mr m) (nr n) -> mr nr m n", m=128, n=256),
                                    mma_A.rearrange("(mr m) (kr k) -> mr kr m k", m=128, k=16),
                                    mma_B.rearrange("(nr n) (kr k) -> nr kr n k", n=128, k=16),
                                    instruction_shape=(256, 256, 16), accum=k != 0)
                                mma2tma.arrive((mma_ps.stage % PIPE_DEPTH), cta_group=CTA_GROUP, cta_mask=3)
                                mma_ps.advance()

                            mma2ld.arrive(warp_id, cta_group=CTA_GROUP, cta_mask=3)
                            tile_scheduler.next_tile()

        # =============================================
        # Warpgroup 0/1: Writeback (each reads its consumer's TMEM range)
        # =============================================
        elif wg_id < NUM_CONSUMER:
            wb_ps = PipelineState(1, phase=0)
            reg_f16 = T.alloc_local((EPI_N,), d_type)

            while tile_scheduler.valid():
                m_st = (tile_scheduler.m_idx * NUM_CONSUMER * CTA_GROUP + cbx) * BLK_M
                n_st = (tile_scheduler.n_idx * CTA_GROUP + cbx) * BLK_N
                mma2ld.wait(wg_id, wb_ps.phase)  # wait for THIS consumer
                wb_ps.advance()
                T.ptx.tcgen05.fence__after_thread_sync()

                # Read TMEM in EPI_N=64 column chunks (4 iterations for 256 cols)
                for i in T.unroll(MMA_N // EPI_N):
                    reg = T.alloc_local((EPI_N,), acc_type)
                    reg_wg = reg.view(128, EPI_N,
                        layout=TileLayout(S[(128, EPI_N) : (1@tid_in_wg, 1)]))
                    col_st = T.meta_var(wg_id * MMA_N + i * EPI_N)
                    col_end = T.meta_var(wg_id * MMA_N + i * EPI_N + EPI_N)
                    Tx.apply(
                        T.ptx["tcgen05.ld.sync.aligned.32x32b.x64.b32"],
                        reg_wg.sub[:].view(4, 32, EPI_N),
                        tmem.view(128, NUM_CONSUMER, MMA_N // EPI_N, EPI_N).sub[:, wg_id, i, :].view(4, 32, EPI_N), scope="warpgroup")
                    T.ptx.tcgen05.wait__ld.sync.aligned()
                    for cast_col in T.unroll(EPI_N):
                        reg_f16.sub[:][cast_col] = T.float16(reg.sub[:][cast_col])
                    for store_col in T.unroll(EPI_N):
                        Dsmem.sub[wg_id, warp_id * 32 + lane_id, :][store_col] = reg_f16.sub[:][store_col]
                    T.ptx.fence.proxy.async_.shared__cta()
                    T.cuda.warpgroup_sync(wg_id + 10)
                    if warp_id == 0:
                        if lane_id == 0:
                            m_st_epi = T.meta_var(
                                (tile_scheduler.m_idx * NUM_CONSUMER * CTA_GROUP + wg_id * CTA_GROUP + cbx) * BLK_M)
                            n_st_epi = T.meta_var(tile_scheduler.n_idx * MMA_N + i * EPI_N)
                            for store_half in T.unroll(1):
                                transfer_tile = T.decl_tensor(Dsmem.ptr_to([wg_id, 0, store_half * 64]), ty_args=[T.Tensor(
                                    (BLK_M, 64), d_type, scope="shared.dyn", align=1024,
                                    layout=mma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, 64)))])
                                Tx.apply(
                                    T.ptx["cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"],
                                    D[:, :], transfer_tile[:, :],
                                    box=(BLK_M, 64), coords=(m_st_epi, n_st_epi + store_half * 64), swizzle=3)
                            T.ptx.cp.async_.bulk.commit_group()
                            T.ptx.cp.async_.bulk.wait_group.read(0)
                    T.cuda.warpgroup_sync(wg_id + 10)

                ld2mma_cta0.arrive(wg_id)
                tile_scheduler.next_tile()

        # --- Cleanup ---
        T.cuda.cluster_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit.cta_group__2.sync.aligned()
            T.ptx.tcgen05.dealloc.cta_group__2.sync.aligned.b32(tmem_addr[0], 512)

    return kernel
```

## 端到端性能结果

下表展示了从朴素基线到 Warp 专业化集群 Kernel 的完整性能演进，并附上了 cuBLAS 参考实现的耗时。所有测量均在 NVIDIA B200 上完成，测试配置为 `M=N=K=4096`、fp16 输入、锁定频率，每个被测版本计时 1,000 次迭代。如需开展新的性能测量或复现实验，请遵循性能基准测试章节中的完整评测规程。

| 步骤 | 核心技术 | 耗时 | 加速比 |
|---|---|---|---|
| 1 | 同步加载 + MMA | 70 ms | 1× |
| 2 | K 循环累加 | — | — |
| 3 | 空间分块（Spatial tiling） | 53.6 ms | ~1.3× |
| 4 | TMA 异步加载 | 0.49 ms | ~142× |
| 5 | 软件流水线 | — | — |
| 6 | 持久化 Kernel | — | — |
| 7 | Warp 专业化 | 0.23 ms | ~309× |
| 8 | 双 CTA 集群 | 0.104 ms | ~676× |
| 9 | 多消费者 | 0.094 ms | ~744× |
| — | cuBLAS（参考） | 0.094 ms | ~744× |

表中每一行带有实测耗时的数据均基于相同的 `M=N=K=4096` 问题规模，因此可以直接横向对比。第 1 步的 70 ms 来自采用相同串行数据路径的全矩阵基线实现，而非 GEMM 基础章节中仅计算单个 Tile 的 `hgemm_v1`。基础章节使用较小规模的问题来演示第 1 至第 3 步，而这里的第 1 步与第 3 步对应的是全矩阵版本的实测耗时。

第 2 步仍然只计算单个输出 Tile，因此无法直接与全矩阵结果比较。第 5 步和第 6 步是介于 TMA 加载 Kernel 与 Warp 专业化 Kernel 之间的过渡版本，它们的机制已被完整保留在第 7 步中，因此表格只呈现了该区间的两个端点。第 2、5、6 步以破折号标示，不列出相对于第 1 步的累计加速比。

以上数据取自单次 B200 参考运行结果，旨在在相同条件下对比本教程各版本的演进效果，而不代表其他矩阵规模或运行环境下的峰值性能。

这些实测版本清晰地支撑起四组阶段性对比：

1. **第 1 步 → 第 4 步**：耗时从 70 ms 降至 0.49 ms，累计加速约 142×。这一区间同时叠加了 K 循环、空间分块、多 CTA 并行与 TMA，因此全部收益不能单独归因于 TMA。
2. **第 4 步 → 第 7 步**：软件流水线、持久化调度与 Warp 专业化将耗时从 0.49 ms 压低至 0.23 ms，额外获得约 2.2× 加速。
3. **第 7 步 → 第 8 步**：双 CTA 协同 MMA 提升了片上暂存操作数的复用率，耗时从 0.23 ms 进一步降至 0.104 ms，再获约 2.2× 加速。
4. **第 8 步 → 第 9 步**：第二个 MMA 消费者复用了同一组暂存的 B 切片，使耗时从 0.104 ms 降至 0.094 ms，性能再提升约 10%。

下图直观对比了各实测版本与 cuBLAS 参考实现的性能表现：

![GEMM 优化演进与性能对比](/assets/images/gemm_perf.png)

纵观这九个版本，整条优化主线始终围绕两个核心目标展开：**不让 Tensor Core 停下来等数据**，以及**让每一份搬运到片上的 Tile 支撑尽可能多的计算**。

第 1 至第 3 步从单个 $128\times128$ 输出 Tile 起步，补齐 K 循环并通过 M/N 维度的空间分块覆盖完整矩阵。第 4 至第 7 步着力改善数据供给：TMA 负责高效搬运 Tile，双缓冲提前预取下一个 K Tile，持久化调度器让 CTA 持续满载工作，而 Warp 专业化使加载、MMA 与写回得以并发推进。到第 7 步时，Tensor Core 已经不必再等待一整轮加载或写回结束才能继续计算。

最后两步则聚焦于片上数据复用。双 CTA 集群计算更大的输出 Tile，使每一份 A 和 B Tile 都能参与更多乘加运算；随后引入的第二个 MMA 消费者又让两块 A 共享同一份 B Tile。于是，每一次从 GMEM 发起的数据搬运都能换来更高的片上计算密度。

在此次 B200 实测中，综合运用 TMA、软件流水线、持久化调度、Warp 专业化以及集群级复用，将运行时间从 70 ms 缩短至 0.094 ms，在同等测试条件下与 cuBLAS 持平。这一成果并非源自某一项孤立技术，而是数据搬运、执行重叠与片上复用多项机制紧密协同的产物。

## 习题

1. 在第 7 步中，如果将 TMA 和 MMA 的 `PipelineState` 初始 `phase` 同时设为 `0`，会发生什么？请画出对应的死锁场景。
2. 在第 8 步的 `cta_group=2` 模式下，TMA 的到达字节数设为 `CTA_GROUP * (BLK_M*BLK_K + BLK_N*BLK_K) * F16_SIZE`。既然每个 CTA 各自加载自己的数据，为什么还需要乘以 `CTA_GROUP`？
3. 在第 9 步中，两个消费者沿 M 维度扩展输出 Tile：它们处理不同的 M 行，但覆盖相同的 N 列。为什么这种映射能够复用 B？如果改为沿 N 维度扩展，又将复用哪一个操作数？
