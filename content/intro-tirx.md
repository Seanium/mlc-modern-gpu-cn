<div class="callout" markdown="1">
**本章概览**

- TIRx 是一种用于编写 GPU 内核（kernel）的 Python DSL，它通过结构化的中间表示（IR）直接暴露线程（thread）、SMEM、TMEM、屏障（barrier）和 Tensor Core 等硬件概念。
- 在 TIRx 中，一个 tile 操作由三项核心信息共同决定：由哪些线程执行它（**Scope**）、数据如何排布（**Layout**），以及由哪条硬件路径实现它（**Dispatch**）。
- 本章首先给出一个可直接运行的单 tile GEMM 内核，随后讲解如何编写、编译与验证一个 TIRx 内核，并剖析 Scope、Layout 与 Dispatch 如何协同决定内核行为。
</div>

<div class="callout" markdown="1">
**运行本章示例的环境要求**

本章示例需要一台 Blackwell 架构 GPU（`sm_100a`，例如 B200）、TIRx 编译器以及支持 CUDA 的 PyTorch 构建版本。TIRx 以 `tvm_tirx` 模块的形式包含在 `apache-tvm-tirx` wheel 包中；通过 NVRTC 编译 CUDA 代码还需要 `cuda-bindings`，因此请同时安装这两个包：

```bash
pip install apache-tvm-tirx==0.1.0a6 cuda-bindings
```

安装完成后，运行以下命令验证 TVM 与 TIRx 能否正常导入：

```bash
python -c "import tvm_tirx; print(tvm_tirx.__version__)"
```

后续章节中的所有可运行示例均使用相同的运行环境。
</div>

第一部分介绍了现代 GPU 的执行模型、数据布局，以及 TMA、Tensor Core、TMEM 和异步同步等硬件机制。接下来的一步，是将这些机制组织成真正可以运行的 GPU 内核。

同样的工作当然可以直接使用 CUDA 或 PTX 完成，但底层程序往往会把若干关键设计决策零散地隐藏在 intrinsic 参数、地址计算公式和编码约定之中：到底哪些线程负责执行某个操作？操作数 tile 存放在哪级存储中？最终由哪条硬件指令落盘执行？这些信息虽然都客观存在，但编译器很难把它们作为一个整体去检查和变换。

**TIRx（Tensor IR next）** 是一种 Python DSL，它在结构化 IR 中将这三项决策显式表达出来：

- **Scope（执行域）**：指定哪些线程执行某项操作；
- **Layout（数据布局）**：指定逻辑 tile 如何映射到物理内存、lane 或寄存器；
- **Dispatch（硬件派发）**：指定由哪一种硬件实现来执行该 tile 操作。

TIRx 仍然直接面向线程、SMEM、TMEM、barrier 和 `tcgen05.mma` 等底层硬件概念。不同之处在于，这些设计选择被显式编码在 IR 之中，使编译器能够在编译期对其进行校验，并将其降级（lower）为机器级代码。

本章不打算从枯燥的语法清单讲起，而是直接从一个完整内核切入：我们先运行一个最小化的单 tile GEMM，再回过头分析其中的 Scope、Layout 与 Dispatch 选择，最后查看编译器是如何将它编译为底层代码的。

## 第一个 TIRx 内核

下面的内核计算如下矩阵乘法：

```text
D = A B^T
```

其中 `A` 和 `B` 的形状均为 `128x64`，输出 `D` 的形状为 `128x128`。本示例仅计算单个 `128x128` 输出 tile，因此启动的 Grid 只包含一个 CTA。其完整数据通路为：

```text
A/B: GMEM -> SMEM -> tcgen05.mma
D:   tcgen05.mma -> TMEM -> registers -> GMEM
```

矩阵乘法本身通过单次 `Tx.apply` tile 操作来表达。这一条操作就描述了整个 `128x128x64` tile 的 GEMM 计算。由于底层每条 `tcgen05.mma` 指令沿 K 维推进 16 个元素，编译器会自动发射 4 条 MMA 指令以覆盖完整的 K 维（64）。操作数的视图（view）为显式选定的指令提供了重复轴（repeat axes）。

阅读代码时，请始终抓住以下四个执行阶段：

1. 分配 SMEM 和 TMEM；
2. 将 `A` 和 `B` 从 GMEM 拷贝至 SMEM；
3. 通过 `Tx.apply` 发射 MMA 计算；
4. 将累加结果从 TMEM 读入寄存器，再写回 GMEM。

阅读时可优先聚焦于由线程驱动的张量拷贝，以及分别用于 MMA 与 TMEM 回读的两次 `Tx.apply` 调用。其余底层调用负责分配和释放 TMEM、初始化 barrier 以及建立同步关系，目前可先将它们视为支撑上述四个阶段的辅助步骤。

首先导入内核所需的模块：

```python
import tvm_tirx
from tvm_tirx.script import tirx as T
from tvm_tirx.backend.cuda.script import tile as Tx
from tvm_tirx.backend.cuda.layout import mma_shared_layout, SwizzleMode
from tvm_tirx.tirx.layout import TileLayout, S
from tvm_tirx.backend.cuda.axis import TLane, TCol, tid_in_wg
from tvm_tirx.backend.cuda.lang import SMEMPool
```

函数 `hgemm_v1(M, N, K)` 负责构建并返回一个 TIRx `Function`。

`@T.function` 用于定义 GPU 函数，`T.device_entry(launch=T.cuda.LaunchConfig(...))` 用于指定设备端启动配置。`T.cuda.block_idx` 返回当前 CTA 在 Grid 中的坐标，`T.cuda.warpgroup_id` 返回 CTA 内的 warpgroup 编号，`T.cuda.warp_in_warpgroup` 返回 warpgroup 内的 warp 编号，`T.cuda.lane_id` 返回线程在其 warp 内的 lane ID。这些 API 共同暴露了用于定义 tile 坐标和执行守卫（execution guard）的线程层级结构。

```python
def hgemm_v1(M, N, K):
    a_type = "float16"
    b_type = "float16"
    d_type = "float16"
    acc_type = "float32"

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    A_layout = mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))

    @T.function
    def kernel(
        A: T.Tensor((M, K), a_type),
        B: T.Tensor((N, K), b_type),
        D: T.Tensor((M, N), d_type),
    ):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=[M // BLK_M, N // BLK_N], block=128))
        # This chapter calls the builder with M=BLK_M and N=BLK_N,
        # so the grid shape is 1x1 and both m_st and n_st are zero.
        bx, by = (T.cuda.block_idx("x"), T.cuda.block_idx("y"))
        wg_id = T.cuda.warpgroup_id()
        warp_id = T.cuda.warp_in_warpgroup()
        lane_id = T.cuda.lane_id()

        # --- Allocate SMEM ---
        pool = SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout, align=1024)
        Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout, align=1024)
        pool.commit()

        # --- Warp 0 initializes the barrier and TMEM ---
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

        # --- Load: all threads synchronously copy A and B from GMEM to SMEM ---
        for copy_col in T.serial(BLK_K):
            Asmem.sub[:, :][warp_id * 32 + lane_id, copy_col] = A.sub[m_st:m_st + BLK_M, :][warp_id * 32 + lane_id, copy_col]
        for copy_col in T.serial(BLK_K):
            Bsmem.sub[:, :][warp_id * 32 + lane_id, copy_col] = B.sub[n_st:n_st + BLK_N, :][warp_id * 32 + lane_id, copy_col]
        T.ptx.fence.proxy.async_.shared__cta()
        T.cuda.cta_sync()

        # --- Compute: one elected thread issues the MMA ---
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

        # --- Writeback: TMEM -> registers -> GMEM ---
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

        # --- Release TMEM ---
        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tmem_addr[0], 512)

    return kernel
```

后续的 GEMM 章节将以这一版本为起点，逐步引入 K 维循环累加、多输出 tile 划分、TMA 异步搬运以及 Warp 专业化（warp specialization）。

## 编译并验证结果

现在我们可以编译该内核，并将其输出与 PyTorch 计算的同一矩阵乘法结果进行比对。编译目标（target）只需指定为 `"cuda"`，TVM 会自动探测当前设备架构（如 `sm_100a`）。`tvm_tirx.tirx.compile` 默认启用 TIRx 降级管线（lowering pipeline）。

编译得到的 `ex.mod(...)` 可直接接收 PyTorch 张量作为输入输出参数，无需手动进行内存封装转换：

```python
import torch

target = tvm_tirx.target.Target("cuda")
device = torch.device("cuda")

M, N, K = 128, 128, 64
kernel = hgemm_v1(M, N, K)
with target:
    ex = tvm_tirx.tirx.compile(tvm_tirx.IRModule({"main": kernel}), target=target)

torch.cuda.empty_cache()
torch.cuda.synchronize()
A_tensor = torch.randn(M, K, dtype=torch.float16, device=device)
B_tensor = torch.randn(N, K, dtype=torch.float16, device=device)
D_tensor = torch.zeros(M, N, dtype=torch.float16, device=device)

ex.mod(A_tensor, B_tensor, D_tensor)

D_ref = (A_tensor.float() @ B_tensor.float().T).half()
max_err = float((D_tensor - D_ref).abs().max())
print(f"Max error vs torch reference: {max_err:.6f}")
torch.testing.assert_close(D_tensor, D_ref, rtol=2e-2, atol=1e-2)
print("PASS")
```

如果程序打印出 `PASS`，则说明编译生成的内核在选定容差范围内与 PyTorch 参考实现结果一致。

## Scope、Layout 与 Dispatch

现在让我们回到内核代码本身。TIRx 中的每一个 tile 操作都必须回答三个问题：由谁执行它、它的数据存放在何处、以及它采用哪条硬件实现路径。这正是 **Scope**、**Layout** 和 **Dispatch** 三大设计要素。

下表提取了单 tile GEMM 内核中的关键语句（省略了基础分配与 barrier 初始化细节），并按 **Scope**、**Layout** 与 **Dispatch** 三个维度对应标注了各自所控制的代码行：

| 设计维度 | 单 tile GEMM 中受该维度控制的关键语句 | 控制语义说明 |
| :--- | :--- | :--- |
| **Scope（执行域）** | `T.device_entry(launch=T.cuda.LaunchConfig(grid=(1, 1), block=128))`<br>`for col in T.serial(BLK_K): row = warp_id * 32 + lane_id; Asmem[row, col] = ...; Bsmem[row, col] = ...`<br>`if warp_id == 0: if T.cuda.elect_sync(): ...`<br>`Tx.apply(..., scope="warpgroup")` | 决定哪些线程参与执行：全 CTA 128 线程通过标量张量访问拷贝 `A`/`B`；单个被选中的线程（elected thread）发射 MMA；`scope="warpgroup"` 令全部 128 个线程协作执行 TMEM 回读。 |
| **Layout（数据布局）** | `A_layout = mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))`<br>`B_layout = mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))`<br>`Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout, align=1024)`<br>`Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout, align=1024)`<br>`tmem = T.cuda.decl_tmem(..., layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))`<br>`tmem.sub[:, :BLK_N].rearrange(...)`、`Asmem.rearrange(...)`、`Bsmem.rearrange(...)`<br>`Dreg_wg.view(4, 32, 128)`、`tmem.sub[:, :BLK_N].view(4, 32, 128)` | 决定逻辑 tile 中每个元素的物理落点：`A`/`B` 采用 128B swizzle SMEM 布局；TMEM 累加器使用 `TLane`/`TCol`；每条 tile 指令接收显式的规范操作数视图（canonical operand views）。 |
| **Dispatch（硬件派发）** | `T.ptx["tcgen05.mma.cta_group::1.kind::f16"]`<br>`T.ptx["tcgen05.ld.sync.aligned.32x32b.x128.b32"]` | 决定执行的底层硬件指令：`Tx.apply` 接收显式 PTX 操作码（opcode），在校验执行 Scope 与操作数视图合法后，将其展开为对应的底层指令序列。 |

**Scope 决定哪些线程执行操作。** CTA 中的全部 128 个线程共同参与从 GMEM 到 SMEM 的拷贝。MMA 对应的 `Tx.apply` 同时受到 `warp_id == 0` 和 `elect_sync()` 的守卫，仅留下一个被选出的线程负责发射指令。`T.cuda.mbarrier_wait` 阻塞等待 MMA 完成；随后 TMEM 加载对应的 `Tx.apply` 将累加结果分布到整个 warpgroup 全部 128 个线程的寄存器中。

**Layout 决定 tile 如何映射到物理位置。** `A_layout` 和 `B_layout` 以 128 字节 swizzle 方式将 `A` 和 `B` 排布在 SMEM 中。`tmem` 的 `TileLayout` 将累加器映射到硬件轴 `TLane` 和 `TCol`。`Dreg_wg` 视图则利用 `tid_in_wg` 为每个线程分配结果矩阵中的一行。为了让 MMA 或拷贝操作正确执行，生产和消费同一个 tile 的每一个操作，都必须对每个逻辑元素的物理位置达成一致。

**Dispatch 决定由哪条硬件指令执行 tile 操作。** `Tx.apply` 的第一个参数显式指名 PTX 指令：`tcgen05.mma` 用于 GEMM 计算，`tcgen05.ld` 用于 TMEM 回读。操作数视图则提供该指令所需的布局和重复轴信息。在本版本中，从 GMEM 到 SMEM 的拷贝由普通线程执行；而在后续版本中，这部分拷贝将改由 TMA 执行。

编译器综合 Scope、Layout 与 Dispatch 三类信息，最终生成具体的线程级控制流、地址计算公式和硬件指令。

## TIRx 如何编译

前文我们已经通过以下两行代码完成了内核编译：

```python
target = tvm_tirx.target.Target("cuda")
ex = tvm_tirx.tirx.compile(tvm_tirx.IRModule({"main": kernel}), target=target)
```

`Function` 首先被封装进一个 `IRModule` 并传入 `tvm_tirx.tirx.compile`，该函数默认调用 TIRx 降级管线。管线中的 `TileDispatch` Pass 会对 `Tx.apply` 所指定的 PTX 指令进行合法性校验，并依据操作数视图展开指令；紧接着，`LowerTensorLayouts` Pass 将逻辑张量坐标转换为物理地址访问。

后续的编译 Pass 会完成张量扁平化（flatten）、主机端与设备端代码切分（split host and device code）以及设备代码生成（device code generation），最终产出一个可直接调用的 `Executable` 对象。

若想对比编译器在降级前后的产物，可以打印出原始 TIRx `Function` 以及最终生成的 CUDA C 源码：

```python
kernel.show()
print(kernel.script())

print(ex.mod.imports[0].inspect_source())
```

通过对照这两个抽象层级，可以清晰看到一条 tile 操作展开出了哪些底层指令，以及它的布局与线程作用域是如何具体化为地址计算与控制流的。

## 后续章节导引

下一章（第 11 章：TIRx Layout API 详解）将更深入地介绍 `TileLayout`、命名坐标轴（named axes）以及 swizzle 机制。随后的 GEMM 系列章节将在此单 tile 内核的基础上逐步扩展，引入 K 维循环累加、空间分块（spatial tiling）、TMA 以及 Warp 专业化。此外，语言参考附录专门涵盖数据类型、Buffer、控制流、线程同步以及 TIRx 的其余语法细节。
