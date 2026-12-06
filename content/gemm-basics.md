<div class="callout" markdown="1">
**本章概览**

- **步骤 1** 计算输出矩阵 $D$ 的单个 $128\times128$ 分块（Tile）。来自 $A$ 和 $B$ 的输入分块从 GMEM 搬运至 SMEM，`tcgen05` 将计算结果写入 TMEM，随后 Kernel 将 $D$ 读回并写回 GMEM。
- **步骤 2** 对 $K$ 维度进行切分，并在同一个 TMEM 累加器中累加部分和。每次复用 MMA 屏障（Barrier）时，都必须更新下一次迭代所需的等待状态（Phase）。
- **步骤 3** 沿 $M$ 和 $N$ 维度对输出矩阵进行分块，并将这些分块分配给多个 CTA，从而覆盖整个输出矩阵。
</div>

GEMM（通用矩阵乘法）是贯穿全书的核心计算。线性层、注意力机制中的投影（Projection）以及许多卷积实现都建立在矩阵乘法之上，这些算子往往占据了 GPU 执行时间的绝大部分。在优化 GEMM 之前，我们需要一个结构清晰、易于跟踪的正确基线 Kernel。

如果一次性引入数据搬运、$K$ 维累加、空间分块以及 Tensor Core 调度，一旦出错将很难定位故障原因。因此，我们每次只为 Kernel 扩展一种机制，并将每一个早期版本保留作为对照基准。

我们首先从单个 CTA 计算一个 $128\times128$ 输出分块开始；随后添加 $K$ 维循环以完成完整的归约；最后沿 $M$ 和 $N$ 维度切分输出，使多个 CTA 共同覆盖完整的矩阵问题。到本章结束时，该 Kernel 已经能够处理任意完整尺寸的矩阵，但此时性能尚未作为首要目标。

这些步骤同时将前几章介绍的 TIRx 编程模型落实到具体代码中。阅读时请始终关注三个核心问题：该操作由哪个**作用域（Scope）**执行、操作数分块采用了何种**布局（Layout）**，以及该分块操作通过哪条**派发（Dispatch）**路径实现。接下来的两章将在此基线之上，进一步引入异步数据搬运、流水线化以及其他性能优化技术。

## GEMM

GEMM 即稠密矩阵乘法，是线性层、注意力投影和众多卷积实现背后的基础运算。本章采用如下约定：

- $A$ 的形状为 $M \times K$。
- $B$ 的形状为 $N \times K$。
- $D$ 的形状为 $M \times N$。
- $D[m,n] = \sum_k A[m,k] \cdot B[n,k]$。

我们将 $B$ 按 $N\times K$ 的形状存储，这是线性层权重的常见布局。Kernel 直接读取 $B[n,k]$。在矩阵记法下，这等价于 $D=AB^{\top}$，但 Kernel 在运行时并不对 $B$ 执行转置或重排。

本章示例中的 $A$、$B$ 和 $D$ 均以 fp16 存储。MMA 沿 $K$ 维度以 fp32 进行累加，以降低累计舍入误差。

我们以 TFLOPS 衡量 Kernel 的计算性能。每次乘加（Multiply-Add）计为两次浮点运算，因此：

$$\text{TFLOPS} = \frac{2 \times M \times N \times K}{t_{\text{seconds}} \times 10^{12}}$$

### GEMM 数据通路

后续的每一项优化都取决于数据驻留在何处以及如何流动，因此我们先从基础的 Blackwell GEMM 数据通路入手。Kernel 执行两类工作：在不同存储空间之间搬运分块，以及对这些分块执行计算。下图追踪了数据从输入到输出的完整流向：

![内存数据流（Memory Data Flow）：GMEM → SMEM → tcgen05.mma → TMEM → Epilogue（Registers）→ GMEM](/assets/images/memory_dataflow.png)

从左向右阅读该图：操作数分块首先从 GMEM 搬运至 SMEM；`tcgen05.mma` 从 SMEM 读取操作数并将累加器写入 TMEM；最后的写回阶段称为 **Epilogue（尾声阶段）**，它将结果从 TMEM 读入寄存器，再存回 GMEM。后续优化会改变这条通路中各个步骤的执行方式，但数据通路本身保持不变。

## 优化路线

基础数据通路足以保证计算正确性，但尚未充分榨干硬件性能。后续章节将通过 TIRx 分块原语逐步加入以下机制：

- **TMA 异步搬运（TMA async movement）**：通过 Blackwell 的硬件拷贝通路完成 GMEM $\leftrightarrow$ SMEM 分块搬运，并使用屏障追踪完成状态。
- **软件流水线（Software pipelining）**：使用多个 SMEM 缓冲区阶段（Stage），使下一个 $K$ 分块的数据搬运能够与当前分块的 Tensor Core 计算重叠执行。
- **持久调度（Persistent scheduling）**：维护固定数量的 CTA 池，让每个 CTA 通过分块调度器（Tile Scheduler）连续处理多个输出分块，而不再是每个分块启动一个 CTA。
- **Warp 专业化（Warp specialization）**：将生产者（Producer）、MMA 消费者（Consumer）和写回（Writeback）角色分别分配给专用的 Warp 或 Warpgroup。
- **CTA 簇（CTA clusters）**：让两个 CTA 协同执行单个更大的 Blackwell MMA 分块。
- **多消费者执行（Multi-consumer execution）**：使用多个 MMA 消费者 Warp，每个配对一个写回 Warpgroup，在共享已暂存的 $B$ 分块的同时分别计算不同的行区间。

---

## 步骤 1：顺序单分块 GEMM

步骤 1 复用了前文 TIRx 编程模型入门章节中的 `hgemm_v1`。本节不引入新的 Kernel，而是深入剖析它的数据通路，并将其作为后续所有版本的正确性基线。该 Kernel 计算单个 $128\times128$ 输出分块，且固定 $K=64$。在这一规模下无需循环，数据通路中的每个环节恰好只出现一次。

<div class="callout" markdown="1">
**步骤 1 执行结构**

- **作用域（Scope）**：由一个包含 128 个线程的 Warpgroup 顺序执行整条通路。
- **布局（Layout）**：$A$ 和 $B$ 分块驻留在 SMEM 中，累加器驻留在 TMEM 中，结果经由寄存器写回。
- **派发（Dispatch）**：同步张量访存负责数据加载，`tcgen05` 负责执行 MMA。
</div>

### 单分块数据流

该 Kernel 无循环地单次走完 `GMEM -> SMEM -> TMEM -> registers -> GMEM` 通路：

1. **分配（Allocate）**：通过内存池分配器分配 SMEM，用 `tcgen05.alloc` 分配 TMEM，并初始化一个用于追踪 MMA 完成状态的 mbarrier。
2. **加载（Load）**：全部 128 个线程通过同步张量访存协作将 $A$ 和 $B$ 分块从 GMEM 拷贝到 SMEM。
3. **计算（Compute）**：由唯一选出的线程发射 `Tx.apply` 和 `tcgen05.commit`；整个 Warpgroup 在 mbarrier 上等待完成。
4. **写回（Write back）**：Warpgroup 将 TMEM 读入寄存器；每个线程将 fp32 转换为 fp16 并将自己负责的一行写回 GMEM。
5. **释放（Release）**：释放 TMEM 分配空间。

### 首个 Kernel 的四个组成部分

我们首先分别审视存储分配、操作数加载、MMA 发射和结果写回这四个部分，然后再将它们拼合为完整的 Kernel。相关 API 已在第二部分（TIRx 编程模型入门与 TIRx Layout API 章节）中介绍。本节固定 `BLK_M=BLK_N=128` 与 `BLK_K=64`。变量 `m_st` 和 `n_st` 表示当前输出分块在 $D$ 中的起始行和起始列；在这个单分块 Kernel 中两者均为零。

**分配存储空间。** Kernel 为操作数分配共享内存，并为 TMEM 地址和 mbarrier 预留空间：

```python
pool = SMEMPool()
tmem_addr = pool.alloc((1,), "uint32")           # TMEM address (4 bytes)
mma_bar = pool.alloc((1,), "uint64", align=8)    # mbarrier (8 bytes)
pool.move_base_to(1024)                           # Skip to offset 1024
Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout, align=1024)  # 128×64 fp16
Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout, align=1024)  # 128×64 fp16
pool.commit()
```

`pool.move_base_to(1024)` 将当前 SMEM 分配指针移动到字节偏移 1024 处。`Asmem` 从此处开始分配，`Bsmem` 紧随其后；较低地址区间则留给 `tmem_addr` 和 `mma_bar` 这类小型控制变量。

`mma_shared_layout(dtype, swizzle_mode, shape)` 根据数据类型、Swizzle 模式和分块形状构造共享内存布局。在这里，它生成了一个与当前 `tcgen05.mma` 派发相匹配的 128 字节 Swizzle 排布。传入 `layout=A_layout` 和 `layout=B_layout` 即可将这些布局绑定到 `Asmem` 和 `Bsmem`。

在步骤 1 中，CTA 线程按照这些布局写入数据，而 `tcgen05.mma` 则按相匹配的排布读取数据。

**加载操作数分块。** 缓冲区分配完成后，CTA 线程将操作数搬运到 SMEM：

```python
for copy_col in T.serial(BLK_K):
    Asmem.sub[:, :][warp_id * 32 + lane_id, copy_col] = A.sub[:, :][warp_id * 32 + lane_id, copy_col]
for copy_col in T.serial(BLK_K):
    Bsmem.sub[:, :][warp_id * 32 + lane_id, copy_col] = B.sub[:, :][warp_id * 32 + lane_id, copy_col]
T.ptx.fence.proxy.async_.shared__cta()
T.cuda.cta_sync()
```

由于只有一个分块（`M=N=128, K=64`），Kernel 会拷贝整个 $A$ 和 $B$。CTA 中的所有线程分摊这项拷贝任务。随后，`T.cuda.cta_sync()` 等待所有线程完成，并使其对共享内存的写入对后续 MMA 可见，从而确保 `Asmem` 和 `Bsmem` 在被读取前已完全就绪。下一章（TMA 异步加载与多级流水线）将用 TMA 取代这种线程驱动的拷贝方式。

**发射 MMA。** 两个操作数均进入 SMEM 后，由单个选出的线程发射 MMA：

```python
if warp_id == 0:
    if T.cuda.elect_sync():
        Tx.apply(
            T.ptx["tcgen05.mma.cta_group::1.kind::f16"],
            tmem.sub[:, :BLK_N].rearrange("(mr m) (nr n) -> mr nr m n", m=128, n=128),
            Asmem.sub[:, :].rearrange("(mr m) (kr k) -> mr kr m k", m=128, k=16),
            Bsmem.sub[:, :].rearrange("(nr n) (kr k) -> nr kr n k", n=128, k=16),
            instruction_shape=(128, 128, 16), accum=False)
        T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(
            mma_bar.ptr_to([0]))

T.cuda.mbarrier_wait(mma_bar.ptr_to([0]), phase_mma)
```

外层的 `if warp_id == 0` 只保留 Warp 0，而 `T.cuda.elect_sync()` 从该 Warp 中选出一个活跃 Lane。因此，恰好只有单个线程执行 `Tx.apply` 和 `tcgen05.commit`。

仅由一个线程发射，并不意味着这是一次单线程矩阵乘法。硬件依然会按照 SMEM 操作数布局和 TMEM 累加器布局所描述的方式执行分块级 MMA。如果 128 个线程同时发射同一条操作，该计算就会被重复启动 128 次。

`Tx.apply` 表示的是一个分块级操作，而非单条硬件指令。该分块沿 $K$ 维跨越 64 个元素，而每条底层 MMA 指令处理 16 个 $K$ 维元素，因此 TIRx 会将该操作降级（Lower）为一组简短的 `tcgen05.mma` 指令序列。

`tcgen05.mma` 是异步执行的。`tcgen05.commit` 将已发射的 MMA 操作与 `mma_bar` 关联起来，Warpgroup 在从 TMEM 读取结果之前必须在 mbarrier 上等待其完成。

`accum=False` 表示开启一个新的累加器，而不从 TMEM 中读取先前的部分和。由于本步骤仅执行一次分块操作，不存在先前的累加和；步骤 2 将在后续的 $K$ 维迭代中使用 `accum=True`。

**写回结果。** 此时计算结果位于 TMEM 中，而 $D$ 必须以 fp16 格式存回 GMEM。Epilogue 先将累加器读入寄存器，并在寄存器中完成类型转换：

```python
Dreg = T.alloc_local((BLK_N,), acc_type)        # per-thread fp32 register row
Dreg_f16 = T.alloc_local((BLK_N,), d_type)      # same row, cast to fp16
Dreg_wg = Dreg.view(128, BLK_N, layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))
T.ptx.tcgen05.fence__after_thread_sync()
Tx.apply(
    T.ptx["tcgen05.ld.sync.aligned.32x32b.x128.b32"],
    Dreg_wg.sub[:, :].view(4, 32, 128),
    tmem.sub[:, :BLK_N].view(4, 32, 128), scope="warpgroup")
T.ptx.tcgen05.wait__ld.sync.aligned()
for cast_col in T.unroll(128):
    Dreg_f16.sub[:][cast_col] = T.float16(Dreg.sub[:][cast_col])
m_thr = T.meta_var(m_st + warp_id * 32 + lane_id)
for store_col in T.unroll(128):
    D.sub[m_thr, n_st : n_st + BLK_N][store_col] = Dreg_f16.sub[:][store_col]
```

MMA 在 TMEM 中留下一个 $128\times128$ 的 fp32 累加器分块。沿 $K$ 维使用 fp32 累加可以减小舍入误差。由于 $D$ 为 fp16 类型，结果必须先经过寄存器，在寄存器内完成类型转换后再存回 GMEM。

这两个寄存器缓冲区各有用途。`Dreg` 是每个线程私有的、长度为 `BLK_N` 的缓冲区；`Dreg_wg` 对同一批寄存器施加了一个布局，并将其呈现为整个 Warpgroup 范围的视图：

```python
TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)])
```

该布局将第一维映射到 Warpgroup 内的各个线程：线程 0 拥有第 0 行，线程 1 拥有第 1 行，依此类推直至第 127 行。第二维则保持在每个线程自己的寄存器缓冲区内部，因此每个线程持有完整的一行。128 个线程由此与 128 个输出行形成一对一映射。

带 `tcgen05.ld` 的 `Tx.apply` 通过该视图读取累加器，并降级为 Blackwell 的 TMEM 加载指令 `tcgen05.ld`。该加载是异步的，因此必须在任何线程使用 `Dreg` 之前执行 `T.ptx.tcgen05.wait__ld.sync.aligned()` 等待其完成。

等待结束后，每个线程的 `Dreg[:]` 中即包含其对应逻辑输出行的 fp32 数值。线程将它们转换为 `Dreg_f16`，并计算其全局行号：

```python
m_thr = T.meta_var(m_st + warp_id * 32 + lane_id)
```

随后写入 `D[m_thr, n_st:n_st + BLK_N]`。四个 Warp 依次覆盖连续的 32 行分组：Warp 0 写入第 0–31 行，Warp 1 写入第 32–63 行，Warp 2 写入第 64–95 行，Warp 3 写入第 96–127 行。

### 完整 Kernel

现在我们将上述四个部分重新拼接为一个完整的可运行 Kernel（`M=N=128, K=64`）。首先是导入语句：

```python
import tvm_tirx
from tvm_tirx.script import tirx as T
from tvm_tirx.backend.cuda.script import tile as Tx
from tvm_tirx.backend.cuda.layout import mma_shared_layout, SwizzleMode
from tvm_tirx.tirx.layout import TileLayout, S
from tvm_tirx.backend.cuda.axis import TLane, TCol, tid_in_wg
from tvm_tirx.backend.cuda.lang import SMEMPool
```

该 Kernel 封装为与后续步骤一致的 `hgemm_vX(M, N, K)` 形式。一次 Kernel 启动的所有 CTA 共同构成其 Grid。步骤 1 运行于 `M=N=128, K=64`，只需要一个 CTA，因此 Grid 形状为 `1×1`：

```python
def hgemm_v1(M, N, K):
    a_type = "float16"
    b_type = "float16"
    d_type = "float16"
    acc_type = "float32"

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    # MMA_M/MMA_N/MMA_K document the underlying hardware instruction shape.
    # Tx.apply specifies this shape explicitly; later steps use literals.
    MMA_M, MMA_N, MMA_K = 128, 128, 16

    A_layout = mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))

    @T.function
    def kernel(
        A: T.Tensor((M, K), a_type),
        B: T.Tensor((N, K), b_type),
        D: T.Tensor((M, N), d_type),
    ):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=[M // BLK_M, N // BLK_N], block=128))
        # Step 1 is a single-tile kernel: M = BLK_M and N = BLK_N, so the grid
        # is 1x1. Starting with a 1x1 grid keeps the per-CTA tile offsets
        # (m_st, n_st) trivially zero; Steps 3+ generalise this to larger M / N.
        bx, by = (T.cuda.block_idx("x"), T.cuda.block_idx("y"))
        wg_id = T.cuda.warpgroup_id()      # single warpgroup, so wg_id is always 0 (unused below)
        warp_id = T.cuda.warp_in_warpgroup()
        lane_id = T.cuda.lane_id()

        # --- SMEM allocation ---
        pool = SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout, align=1024)
        Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout, align=1024)
        pool.commit()

        # --- Barrier + TMEM init (warp 0 only) ---
        if warp_id == 0:
            if lane_id == 0:
                T.ptx.mbarrier.init.shared.b64(mma_bar.ptr_to([0]), 1)
            T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                tmem_addr.ptr_to([0]), 512)

        T.ptx.fence.proxy.async_.shared__cta()
        T.ptx.fence.mbarrier_init.release.cluster()
        T.cuda.cta_sync()

        tmem = T.cuda.decl_tmem(tmem_addr[0], ty_args=[T.Tensor((128, 512), "float32", scope="tmem", layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))])

        m_st = T.meta_var(bx * BLK_M)
        n_st = T.meta_var(by * BLK_N)
        phase_mma: T.int32 = 0

        # --- Load: all threads copy global -> shared (synchronous) ---
        for copy_col in T.serial(BLK_K):
            Asmem.sub[:, :][warp_id * 32 + lane_id, copy_col] = A.sub[:, :][warp_id * 32 + lane_id, copy_col]
        for copy_col in T.serial(BLK_K):
            Bsmem.sub[:, :][warp_id * 32 + lane_id, copy_col] = B.sub[:, :][warp_id * 32 + lane_id, copy_col]
        T.ptx.fence.proxy.async_.shared__cta()
        T.cuda.cta_sync()

        # --- Compute: single elected thread issues MMA ---
        if warp_id == 0:
            if T.cuda.elect_sync():
                Tx.apply(
                    T.ptx["tcgen05.mma.cta_group::1.kind::f16"],
                    tmem.sub[:, :BLK_N].rearrange("(mr m) (nr n) -> mr nr m n", m=128, n=128),
                    Asmem.sub[:, :].rearrange("(mr m) (kr k) -> mr kr m k", m=128, k=16),
                    Bsmem.sub[:, :].rearrange("(nr n) (kr k) -> nr kr n k", n=128, k=16),
                    instruction_shape=(128, 128, 16), accum=False)
                T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(
                    mma_bar.ptr_to([0]))

        T.cuda.mbarrier_wait(mma_bar.ptr_to([0]), phase_mma)

        # --- Writeback: TMEM -> RF -> GMEM ---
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
        for cast_col in T.unroll(128):
            Dreg_f16.sub[:][cast_col] = T.float16(Dreg.sub[:][cast_col])
        m_thr = T.meta_var(m_st + warp_id * 32 + lane_id)
        for store_col in T.unroll(128):
            D.sub[m_thr, n_st : n_st + BLK_N][store_col] = Dreg_f16.sub[:][store_col]

        # --- Deallocate TMEM ---
        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tmem_addr[0], 512)

    return kernel
```

后续每一个 GEMM 步骤的编译、运行与正确性校验方式都完全相同，因此我们仅在这里完整展示一次驱动脚手架代码，之后只给出 Kernel 本身。若要运行后续步骤，只需将下方代码中的 `hgemm_v1` 和问题规模替换为对应的 `hgemm_vX` 及其匹配的矩阵尺寸即可。有一点需要注意：每次全新的 Python 会话中只编译一个步骤，尝试另一个版本前请重启会话，因为这些示例复用了内部名称，且编译器持有会话级状态。

```python
import torch

target = tvm_tirx.target.Target("cuda")
device = torch.device('cuda')  # gpu(0)

M, N, K = 128, 128, 64
kernel = hgemm_v1(M, N, K)
with target:
    ex = tvm_tirx.tirx.compile(tvm_tirx.IRModule({"main": kernel}), target=target)

torch.cuda.empty_cache()
torch.cuda.synchronize()
A_tensor = torch.randn(M, K, dtype=torch.float16, device=device)
B_tensor = torch.randn(N, K, dtype=torch.float16, device=device)
D_tensor = torch.zeros(M, N, dtype=torch.float16, device=device)

# ex.mod(...) takes torch tensors directly, the same call form used in every chapter.
ex.mod(A_tensor, B_tensor, D_tensor)

D_ref = (A_tensor.float() @ B_tensor.float().T).half()
max_err = float((D_tensor - D_ref).abs().max())
print(f"Max error vs torch reference: {max_err:.6f}")
# Relative tolerance, like the warp-specialization and Flash Attention cells:
# output magnitude grows with K, so a fixed absolute bound would fail at larger K.
torch.testing.assert_close(D_tensor, D_ref, rtol=2e-2, atol=1e-2)
print("PASS")

# Optional timing for larger kernels.
ITERS = 10
for _ in range(3):
    ex.mod(A_tensor, B_tensor, D_tensor)
torch.cuda.synchronize()
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
start.record()
for _ in range(ITERS):
    ex.mod(A_tensor, B_tensor, D_tensor)
end.record()
torch.cuda.synchronize()
ms = start.elapsed_time(end) / ITERS
tflops = 2 * M * N * K / ms / 1e9
print(f"Performance: {ms:.3f} ms, {tflops:.1f} TFLOPS")
```

这段简短的计时循环足以进行冒烟测试（Smoke Measurement），但并非完整的实验评测方案。对于正式汇报的性能结果，请遵循附录 A（可复现 GPU Kernel 基准测试与剖析工作流）：明确定义计时边界、采集多个样本、说明缓存刷新与时钟锁定策略，并将无剖析开销的延迟测量与 Proton 或 Nsight Compute 性能分析分离开来。

### 单分块 Kernel 的局限

该 Kernel 虽然结果正确，但适用范围仍然非常有限：

- 它只处理单个 $K$ 分块，无法按块沿更大的 $K$ 维进行累加。
- 它只处理单个输出分块，因此 $M$ 和 $N$ 被固定为 128。
- 它采用同步的 GMEM $\rightarrow$ SMEM 拷贝，而非 TMA。
- 它没有将数据搬运与计算重叠执行，两者始终串行交替，从未同时运行。

---

## 步骤 2：K 维循环累加

我们首先解除对 $K$ 维度的限制。步骤 1 仅处理宽度为 64 的单个 $K$ 分块，而真实场景中的矩阵往往具有大得多的 $K$ 维度。步骤 2 仍然计算单个输出分块，但 $K$ 现在可以跨越多个宽度为 64 的分块。

对于每个分块，Kernel 重复执行 `load -> MMA -> wait`，并将每一次 MMA 的结果累加到同一个 TMEM 位置中。`Tx.apply` 仅发射异步 MMA；当它返回时，Tensor Core 可能仍在更新 TMEM。紧随其后的 `tcgen05.commit` 将该次 MMA 的完成事件绑定到 `mma_bar`。只有当累加器更新彻底完成后，硬件才会向该屏障报告到达（Arrival）。`try_wait` 等待这一完成信号，因此其返回即确认当前分块已经写入 TMEM。

每一次迭代都复用同一个 `mma_bar`。每次完成后屏障都会推进到新的相位（Phase），因此 `phase_mma` 用来标识当前正在等待的具体是哪一次迭代。如果相位追踪出错，某次等待就可能把前一次迭代的完成误判为当前 MMA 的完成，从而静默地破坏计算结果。

<div class="callout" markdown="1">
**步骤 2 执行结构**

- **作用域（Scope）**：保持不变，仍为单个 Warpgroup。
- **布局与复用（Layout/reuse）**：整个 $K$ 维循环复用同一对 SMEM 分块缓冲区和同一个 TMEM 累加器槽位。无需额外分配存储：操作数分块流式经过固定的一对缓冲区，而累加器状态始终保存在同一个 TMEM 槽位中。
- **同步（Synchronization）**：被复用的 MMA 屏障必须在每个 $K$ 分块上按正确的相位推进，否则后续等待可能会观察到更早一次迭代的完成信号。
- **派发（Dispatch）**：保持不变。
</div>

### 沿 K 维累加

当 `K > 64` 时，Kernel 将 $K$ 切分为宽度为 `BLK_K=64` 的若干分块。每次迭代从 $A$ 和 $B$ 加载一个 $K$ 维切片，然后发射 `Tx.apply`。

`accum` 参数控制 MMA 是否从 TMEM 读取已有的累加器内容。第一个分块使用 `accum=False` 来写入初始部分和；之后的每一个分块都使用 `accum=True`，将本次乘积累加到持续更新的结果上。

在每次迭代中，被选出的线程在 `Tx.apply` 之后调用 `tcgen05.commit(mma_bar)`。只有当 MMA 完成并报告到达后，屏障才会离开当前相位。`phase_mma` 记录了当前迭代必须等待的相位：

| $K$ 迭代轮次 | 传给 `try_wait` 的 `phase_mma` | MMA 完成后屏障的新相位 |
|---|---:|---:|
| 0 | 0 | 1 |
| 1 | 1 | 0 |
| 2 | 0 | 1 |

当屏障离开所指定的相位后，`try_wait(bar, phase_mma)` 返回。每次成功等待之后，Kernel 执行：

```python
phase_mma ^= 1
```

这为下一次 MMA 更新了等待相位值。

如果没有这次翻转，第二次迭代仍会等待相位 0。由于第一次 MMA 完成后屏障已经进入相位 1，该等待会立即通过，从而让 Kernel 在第二次 MMA 尚未完成时就开始读取累加器。

### 完整 Kernel

步骤 2 的 Kernel 保留了步骤 1 的整体结构，仅添加了上述 $K$ 维循环与相位更新逻辑。导入语句保持不变：

```python
import tvm_tirx
from tvm_tirx.script import tirx as T
from tvm_tirx.backend.cuda.script import tile as Tx
from tvm_tirx.backend.cuda.layout import mma_shared_layout, SwizzleMode
from tvm_tirx.tirx.layout import TileLayout, S
from tvm_tirx.backend.cuda.axis import TLane, TCol, tid_in_wg
from tvm_tirx.backend.cuda.lang import SMEMPool
```

该 Kernel 封装在 `hgemm_v2(M, N, K)` 中。由于我们仍只计算单个输出分块，Grid 依然是 `[1, 1]`，唯一扩展的只是 $K$ 维长度：

```python
def hgemm_v2(M, N, K):
    a_type = "float16"
    b_type = "float16"
    d_type = "float16"
    acc_type = "float32"

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K

    A_layout = mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))

    @T.function
    def kernel(
        A: T.Tensor((M, K), a_type),
        B: T.Tensor((N, K), b_type),
        D: T.Tensor((M, N), d_type),
    ):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=[M // BLK_M, N // BLK_N], block=128))
        bx, by = (T.cuda.block_idx("x"), T.cuda.block_idx("y"))  # still one output tile (M=N=128)
        wg_id = T.cuda.warpgroup_id()
        warp_id = T.cuda.warp_in_warpgroup()
        lane_id = T.cuda.lane_id()

        pool = SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout, align=1024)
        Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout, align=1024)
        pool.commit()

        if warp_id == 0:
            if lane_id == 0:
                T.ptx.mbarrier.init.shared.b64(mma_bar.ptr_to([0]), 1)
            T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                tmem_addr.ptr_to([0]), 512)

        T.ptx.fence.proxy.async_.shared__cta()
        T.ptx.fence.mbarrier_init.release.cluster()
        T.cuda.cta_sync()

        tmem = T.cuda.decl_tmem(tmem_addr[0], ty_args=[T.Tensor((128, 512), "float32", scope="tmem", layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))])

        phase_mma: T.int32 = 0
        m_st = T.meta_var(bx * BLK_M)
        n_st = T.meta_var(by * BLK_N)

        # === K-loop: iterate over K in chunks of BLK_K ===
        for i in T.serial(K_TILES):   # serial device loop (keeps the full-K A/B parameters correctly shaped)
            # Load the i-th K chunk
            for copy_col in T.serial(BLK_K):
                Asmem.sub[:, :][warp_id * 32 + lane_id, copy_col] = A.sub[:, i*BLK_K:(i+1)*BLK_K][warp_id * 32 + lane_id, copy_col]
            for copy_col in T.serial(BLK_K):
                Bsmem.sub[:, :][warp_id * 32 + lane_id, copy_col] = B.sub[:, i*BLK_K:(i+1)*BLK_K][warp_id * 32 + lane_id, copy_col]

            T.ptx.fence.proxy.async_.shared__cta()
            T.cuda.cta_sync()

            # MMA: accum=False for first tile, True for rest
            if warp_id == 0:
                if T.cuda.elect_sync():
                    Tx.apply(
                        T.ptx["tcgen05.mma.cta_group::1.kind::f16"],
                        tmem.sub[:, :BLK_N].rearrange("(mr m) (nr n) -> mr nr m n", m=128, n=128),
                        Asmem.sub[:, :].rearrange("(mr m) (kr k) -> mr kr m k", m=128, k=16),
                        Bsmem.sub[:, :].rearrange("(nr n) (kr k) -> nr kr n k", n=128, k=16),
                        instruction_shape=(128, 128, 16), accum=i != 0)
                    T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(
                        mma_bar.ptr_to([0]))

            # Wait for MMA, then flip phase
            T.cuda.mbarrier_wait(mma_bar.ptr_to([0]), phase_mma)
            phase_mma ^= 1
            T.cuda.cta_sync()  # all warps finish before reusing the shared tile

        # === Writeback (same as Step 1) ===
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

        for cast_col in T.unroll(128):
            Dreg_f16.sub[:][cast_col] = T.float16(Dreg.sub[:][cast_col])
        m_thr = T.meta_var(m_st + warp_id * 32 + lane_id)
        for store_col in T.unroll(128):
            D.sub[m_thr, n_st : n_st + BLK_N][store_col] = Dreg_f16.sub[:][store_col]

        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tmem_addr[0], 512)

    return kernel
```

---

## 步骤 3：空间分块（多 CTA）

步骤 2 允许 $K$ 超过 64，但仍然要求 `M=N=128`，因此只能计算单个 $128\times128$ 输出分块。真实的 GEMM 问题通常具有大得多的 $M$ 和 $N$ 维度。步骤 3 将 $M\times N$ 的输出矩阵划分为若干 $128\times128$ 分块，并为每个分块启动一个 CTA。

前两个步骤使用的 Grid 仅包含一个 CTA。由于输出分块现在同时沿 $M$ 和 $N$ 两个方向排布，步骤 3 采用二维 Grid。CTA 的坐标 `(bx, by)` 标识了它所负责计算的输出分块的行索引和列索引。

例如，当 `M=N=256, K=256` 时，输出矩阵包含一个 $2\times2$ 的分块阵列。因此 Grid 的形状为 $2\times2$，共包含 4 个 CTA。每个 CTA 计算一个输出分块，并在内部执行步骤 2 中的 $K$ 维循环。

<div class="callout" markdown="1">
**步骤 3 执行结构**

- **作用域（Scope）**：二维 CTA Grid，每个 CTA 负责一个 $128 \times 128$ 输出分块。
- **布局（Layout）**：保持不变；在每个 CTA 内部，仍采用与步骤 2 相同的 SMEM / TMEM / 寄存器通路。
- **派发（Dispatch）**：保持不变。
</div>

### Grid 映射

Grid 的形状为：

```text
[M // BLK_M, N // BLK_N]
```

对于 CTA `(bx, by)`，定义其起始偏移为：

```text
m_st = bx * BLK_M
n_st = by * BLK_N
```

该 CTA 计算输出子块：

```text
D[m_st : m_st + BLK_M, n_st : n_st + BLK_N]
```

在每次 $K$ 维迭代中，它加载以下输入切片：

```text
A[m_st : m_st + BLK_M, k : k + BLK_K]
B[n_st : n_st + BLK_N, k : k + BLK_K]
```

这一索引关系直接源自 `D = A @ B.T`：`bx` 选择 $A$ 和 $D$ 的行，而 `by` 选择 $B$ 的行；经过 `B.T` 转置语义后，这些行恰好对应于 $D$ 的列。

具有相同 `bx` 的 CTA 会读取相同的 $A$ 分块，而具有相同 `by` 的 CTA 会读取相同的 $B$ 分块。当前版本并未在 CTA 之间显式共享这些分块。

### 完整 Kernel

这一版本的 Kernel 依然以步骤 2 为基础，仅做两处修改：Grid 形状与每个 CTA 的起始偏移。内部的 $K$ 维循环和写回逻辑完全保持不变。导入语句也完全相同：

```python
import tvm_tirx
from tvm_tirx.script import tirx as T
from tvm_tirx.backend.cuda.script import tile as Tx
from tvm_tirx.backend.cuda.layout import mma_shared_layout, SwizzleMode
from tvm_tirx.tirx.layout import TileLayout, S
from tvm_tirx.backend.cuda.axis import TLane, TCol, tid_in_wg
from tvm_tirx.backend.cuda.lang import SMEMPool
```

Grid 变为 `[M // BLK_M, N // BLK_N]` 而非 `[1, 1]`，且加载与存储均按 CTA 自身的 `m_st` 和 `n_st` 进行偏移：

```python
def hgemm_v3(M, N, K):
    a_type = "float16"
    b_type = "float16"
    d_type = "float16"
    acc_type = "float32"

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K

    A_layout = mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))

    @T.function
    def kernel(
        A: T.Tensor((M, K), a_type),
        B: T.Tensor((N, K), b_type),
        D: T.Tensor((M, N), d_type),
    ):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=[M // BLK_M, N // BLK_N], block=128))
        # 2D grid: one CTA per 128x128 output tile
        bx, by = (T.cuda.block_idx("x"), T.cuda.block_idx("y"))
        wg_id = T.cuda.warpgroup_id()
        warp_id = T.cuda.warp_in_warpgroup()
        lane_id = T.cuda.lane_id()

        pool = SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout, align=1024)
        Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout, align=1024)
        pool.commit()

        if warp_id == 0:
            if lane_id == 0:
                T.ptx.mbarrier.init.shared.b64(mma_bar.ptr_to([0]), 1)
            T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                tmem_addr.ptr_to([0]), 512)

        T.ptx.fence.proxy.async_.shared__cta()
        T.ptx.fence.mbarrier_init.release.cluster()
        T.cuda.cta_sync()

        tmem = T.cuda.decl_tmem(tmem_addr[0], ty_args=[T.Tensor((128, 512), "float32", scope="tmem", layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))])

        phase_mma: T.int32 = 0

        # Per-CTA tile offsets
        m_st = T.meta_var(bx * BLK_M)
        n_st = T.meta_var(by * BLK_N)

        # K-loop with offset A and B slices
        for i in T.serial(K_TILES):   # serial device loop (keeps the full-K A/B parameters correctly shaped)
            for copy_col in T.serial(BLK_K):
                Asmem.sub[:, :][warp_id * 32 + lane_id, copy_col] = A.sub[m_st:m_st+BLK_M, i*BLK_K:(i+1)*BLK_K][warp_id * 32 + lane_id, copy_col]
            for copy_col in T.serial(BLK_K):
                Bsmem.sub[:, :][warp_id * 32 + lane_id, copy_col] = B.sub[n_st:n_st+BLK_N, i*BLK_K:(i+1)*BLK_K][warp_id * 32 + lane_id, copy_col]

            T.ptx.fence.proxy.async_.shared__cta()
            T.cuda.cta_sync()

            if warp_id == 0:
                if T.cuda.elect_sync():
                    Tx.apply(
                        T.ptx["tcgen05.mma.cta_group::1.kind::f16"],
                        tmem.sub[:, :BLK_N].rearrange("(mr m) (nr n) -> mr nr m n", m=128, n=128),
                        Asmem.sub[:, :].rearrange("(mr m) (kr k) -> mr kr m k", m=128, k=16),
                        Bsmem.sub[:, :].rearrange("(nr n) (kr k) -> nr kr n k", n=128, k=16),
                        instruction_shape=(128, 128, 16), accum=i != 0)
                    T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(
                        mma_bar.ptr_to([0]))

            T.cuda.mbarrier_wait(mma_bar.ptr_to([0]), phase_mma)
            phase_mma ^= 1
            T.cuda.cta_sync()  # all warps finish before reusing the shared tile

        # Writeback to the correct output tile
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

        for cast_col in T.unroll(128):
            Dreg_f16.sub[:][cast_col] = T.float16(Dreg.sub[:][cast_col])
        m_thr = T.meta_var(m_st + warp_id * 32 + lane_id)
        for store_col in T.unroll(128):
            D.sub[m_thr, n_st:n_st+BLK_N][store_col] = Dreg_f16.sub[:][store_col]

        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tmem_addr[0], 512)

    return kernel
```

## 练习题

1. 在步骤 1–3 中，CTA 线程会在 MMA 之前将 $A$ 和 $B$ 分块搬运到 SMEM。为什么在 `Tx.apply` 读取这些 SMEM 分块之前，Kernel 必须执行 `T.cuda.cta_sync()`？
2. 在步骤 2 中，如果从 $K$ 维循环中移除 `phase_mma ^= 1` 会发生什么？Kernel 还会等待每一次 MMA 吗，还是后续的等待会过早放行？
3. 当 `M=N=4096` 且 `BLK_M=BLK_N=128` 时，步骤 3 的 Grid 形状是什么，总共启动了多少个 CTA？对于 CTA `(bx, by)`，哪些其他 CTA 会独立地读取相同的 $A$ 分块，哪些会独立地读取相同的 $B$ 分块？当前 Kernel 是否显式共享了这些数据？
