第一部分完整梳理了现代 Blackwell GPU 的硬件机制——从 Cluster/CTA/Warpgroup 层级、Swizzle 布局代数、TMA 异步搬运、第 5 代 Tensor Core（`tcgen05` UMMA）、片上累加器存储 TMEM 到异步屏障 `mbarrier`。从本章开始，我们进入**工程落地层**：如何通过 **TIRx（Tensor IR next）** 将这些硬件原语系统化地组织为可验证、可编译、可演进的高性能 GPU 内核。

<div class="callout" markdown="1">
**本章精学目标与运行环境**

- **核心心智模型**：理解为什么在 Blackwell 架构上需要 TIRx，以及 **Scope（执行域）× Layout（数据布局）× Dispatch（硬件派发）** 三维正交抽象如何取代传统 CUDA/PTX 中零散的编码约定。
- **硬件映射能力**：逐行吃透首个可运行单 Tile GEMM（`hgemm_v1`）的四阶段执行流，掌握 TIRx 内存作用域（GMEM / SMEM / TMEM / Registers）、命名坐标轴（`TLane` / `TCol` / `tid_in_wg`）与 PTX Intrinsic 的一一对应关系。
- **编译器视角**：掌握 `TileDispatch` 与 `LowerTensorLayouts` 的编译期职责，学会对比 TIRx IR 与最终 CUDA C 源码。

**环境准备**（需 Blackwell `sm_100a` GPU 如 B200，及 CUDA 版 PyTorch）：

```bash
pip install apache-tvm-tirx==0.1.0a6 cuda-bindings
```

验证安装（后续所有可运行章节均复用同一环境）：

```bash
python -c "import tvm_tirx; print(tvm_tirx.__version__)"
```
</div>

## 为什么是 TIRx：与 CUDA C++、Triton、CuTe DSL 的工程定位对比

在 Blackwell（`sm_100a`）上编写 SOTA 算子，本质上是在极高的硬件自由度与编译器可分析性之间寻找平衡点。直接手写 CUDA C++ + 内联 PTX 虽然能触达全部硬件特性，但三个最关键的结构性决策被严重打散了：

1. **执行者信息（Scope）** 隐含在散落的 `if (warp_idx == 0 && elect_one_sync())`、隐式 warp 同步约定与注释之中；
2. **数据布局信息（Layout）** 隐含在手写偏移公式、Swizzle 位运算和 SMEM Descriptor 编码之中；
3. **指令选择信息（Dispatch）** 隐含在冗长的内联 PTX 字符串与模板特化参数之中。

编译器无法把这三者作为一等公民（first-class IR）整体检查，一旦生产者和消费者对某个 tile 的 Swizzle 模式、TMEM 列偏移或执行 Scope 理解不一致，就会酿成极难排查的静默数值错误或硬件死锁。

TIRx 在结构化 IR 层显式暴露 **Scope、Layout、Dispatch**，同时保留对硬件原语的直接操控力。下表从 8 个核心工程维度对比四种主流 GPU Kernel 开发范式：

| 对比维度 | 原始 CUDA C++ / 内联 PTX | Triton | CUTLASS / CuTe DSL（C++ / Python） | **TIRx（TVM Tensor IR next）** |
| :--- | :--- | :--- | :--- | :--- |
| **抽象层级** | 线程级（SIMT）+ 汇编级 | Block / Tile 级（完全隐藏线程与硬件原语） | 线程/Tile 混合，强依赖 C++ 模板库与 CuTe Layout 代数 | **结构化硬件 IR**：同时表达 Tile 级语义与显式线程/Warp/Warpgroup 级控制流 |
| **Scope（执行域）表达** | 隐式散落在分支判断与开发者约定中 | 编译器全自动推导，用户无法直接指定 Warp 专业化或单线程发射 | 通过 `tiled_mma` / 角色划分代码与 C++ 抽象类表达 | **IR 一等概念**：通过 `LaunchConfig`、`elect_sync()` 与 `Tx.apply(..., scope="warpgroup")` 显式声明并校验 |
| **Layout 与 Swizzle 代数** | 手写指针算术与位异或公式，极易出错 | 编译器内部黑盒推导（`Blocked` / `Swizzled` 等自动选择） | 完备的 CuTe `Shape:Stride` 与 `Swizzle<B,M,S>` 代数 | 原生 `TileLayout`、`S[shape : stride]`、硬件命名轴（`TLane`/`TCol`/`tid_in_wg`）与 `mma_shared_layout` |
| **Blackwell 原语覆盖（UMMA / TMEM / TMA / CLC）** | 100% 覆盖，但手写内联 PTX 极繁琐 | 滞后于前沿硬件特性，难以精细掌控 TMEM 列分配与 2-CTA UMMA | 官方首选覆盖最快，但 C++ 模板栈极深、编译耗时高 | **直接映射**：`T.ptx[...]` 与 `Tx.apply` 直达 `tcgen05.mma/ld/alloc`、TMA、mbarrier 与 CLC |
| **异步同步显式性** | 显式手写 PTX barrier / fence，无编译器校验 | 编译器自动插入同步，难以定制跨阶段细粒度重叠 | 封装为 `Pipeline` / `TransactionBarrier` 类 | **全显式且可分析**：`mbarrier`、`fence.proxy.async`、`tcgen05.commit` 直接存在于 IR 中 |
| **编译器可变换性与校验** | 几乎不可做高阶 Tile 级变换（已被提前打散为标量地址） | 强 IR 变换能力，但缺乏显式硬件操控逃生舱 | C++ 前端模板元编程，非独立可编程 IR Pass 管线 | **可组合 Pass 管线**：`TileDispatch` 校验操作数视图与 Scope，`LowerTensorLayouts` 统一降级地址 |
| **代码可检视性与调试** | 直接即源码，但宏与模板展开后可读性差 | 需导出 TTIR / TTGIR / PTX，与 Python 源码映射较远 | 模板报错冗长，实例化后符号极复杂 | 支持 `kernel.show()` / `kernel.script()` 查看结构化 IR，且可通过 `inspect_source()` 直接审查生成的 CUDA C |
| **典型适用场景** | 极端底层微基准测试、驱动/底层库开发 | 快速原型开发、常规算子融合 | 生产级通用 GEMM/Attention 库 | **前沿 MLSys 算子研发与编译系统**：需完全掌控 Blackwell 硬件特性并保持 Python 快速迭代与 IR 可验证性 |

<div class="callout" markdown="1">
**核心设计哲学**：TIRx 并不是像 Triton 那样替你隐藏 SMEM、TMEM 和 `mbarrier`，而是**让你显式决策硬件机制，再由编译器把枯燥且易错的“重复轴展开、Swizzle 地址计算、寄存器/Lane 索引映射、视图一致性校验”自动化完成**。
</div>

## 首个完整内核：`hgemm_v1` 单 Tile GEMM 逐阶段剖析

本节实现一个单 CTA、单输出 Tile 的半精度矩阵乘法（FP16 输入、FP32 TMEM 累加、FP16 输出）：

```text
D = A B^T
```

其中 $A \in \mathbb{R}^{128 \times 64}$（`float16`），$B \in \mathbb{R}^{128 \times 64}$（`float16`），$D \in \mathbb{R}^{128 \times 128}$（`float16`）。Grid 维度为 $(1, 1)$，Block 维度为 128 线程（即恰好 1 个 Warpgroup = 4 个 Warp）。

### 硬件数据流与四阶段总览

整个内核的数据通路如下：

```text
A/B: GMEM -> SMEM -> tcgen05.mma
D:   tcgen05.mma -> TMEM -> registers -> GMEM
```

将其展开为 Blackwell SM 内部的物理存储流向图：

```text
┌───────────────────┐   128 线程标量拷贝     ┌─────────────────────────────┐
│  GMEM (A: 128×64) │ ────────────────────► │ SMEM: Asmem (128B Swizzle)  │
│  GMEM (B: 128×64) │   [Stage 2: Load]     │ SMEM: Bsmem (128B Swizzle)  │
└───────────────────┘                       └──────────────┬──────────────┘
                                                           │ fence.proxy.async + cta_sync
                                                           ▼ (1 个 elected thread 发射)
                                            ┌─────────────────────────────┐
                                            │   tcgen05.mma (4× k=16)     │
                                            │   [Stage 3: Compute]        │
                                            │   kr=0: accum=False         │
                                            │   kr=1..3: accum=True       │
                                            └──────────────┬──────────────┘
                                                           │ tcgen05.commit -> mma_bar
                                                           │ mbarrier_wait + fence_after_sync
                                                           ▼
┌───────────────────┐   128 线程 T.unroll   ┌─────────────────────────────┐   tcgen05.ld (32x32b.x128)   ┌─────────────────────────────┐
│  GMEM (D: 128×128)│ ◄──────────────────── │ Registers: Dreg (128 FP32)  │ ◄─────────────────────────── │ TMEM: tmem (128×512 FP32)   │
│  (FP16 行主序写回) │   FP32 → FP16 写回    │       -> Dreg_f16 (128 F16) │   [Stage 4: Writeback]       │ 实际使用 cols [0, 128)      │
└───────────────────┘                       └─────────────────────────────┘   scope="warpgroup" (4×32)   └─────────────────────────────┘
```

阅读完整代码时，请紧扣以下四个阶段：

1. **Stage 1（分配与初始化）**：通过 `SMEMPool` 分配 SMEM，由 Warp 0 初始化 `mbarrier` 并调用 `tcgen05.alloc` 申请 TMEM，完成代理内存屏障与 CTA 同步；
2. **Stage 2（加载）**：全部 128 个线程协作将 `A`、`B` 从 GMEM 写入带 128B Swizzle 布局的 SMEM，并做 `fence.proxy.async` + `cta_sync`；
3. **Stage 3（计算）**：由 Warp 0 内 `elect_sync()` 选出的单个线程调用 `Tx.apply` 发射 `tcgen05.mma`（展开为 4 条 $128 \times 128 \times 16$ 指令），并用 `tcgen05.commit` 绑定 `mma_bar`；
4. **Stage 4（回写与释放）**：等待 `mma_bar` 完成后，全 Warpgroup（128 线程）通过 `tcgen05.ld` 将结果从 TMEM 读入寄存器，经 FP32→FP16 转换写回 GMEM，最后释放 TMEM。

### 完整可运行代码

首先导入模块：

```python
import tvm_tirx
from tvm_tirx.script import tirx as T
from tvm_tirx.backend.cuda.script import tile as Tx
from tvm_tirx.backend.cuda.layout import mma_shared_layout, SwizzleMode
from tvm_tirx.tirx.layout import TileLayout, S
from tvm_tirx.backend.cuda.axis import TLane, TCol, tid_in_wg
from tvm_tirx.backend.cuda.lang import SMEMPool
```

定义构建函数 `hgemm_v1(M, N, K)`，返回带有 `@T.function` 的 TIRx `Function`：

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

### 编译与 PyTorch 数值验证

使用 `tvm_tirx.target.Target("cuda")` 自动识别本机 GPU（如 `sm_100a`），调用 `tvm_tirx.tirx.compile` 即可生成可直接接收 PyTorch Tensor 的 `Executable`（零拷贝 DLPack 对接）：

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

若输出 `PASS`，说明在 `rtol=2e-2, atol=1e-2` 容差内（FP16 截断舍入与累加顺序差异）与 PyTorch FP32 累加参考结果完全吻合。

### 关键资源预算与地址对齐定量核对

在进一步抽象之前，我们先对 `hgemm_v1` 中的片上存储占用做一次精确核算：

- **SMEM 布局（`SMEMPool` 字节偏移）**：
  - `tmem_addr`：偏移 `0` B，占 `4` B（1 个 `uint32`，存放 `tcgen05.alloc` 返回的 TMEM 基址句柄）；
  - `mma_bar`：8 字节对齐，偏移 `8` B，占 `8` B（1 个 `uint64` mbarrier 对象）；
  - `pool.move_base_to(1024)`：将后续大块张量基址推至 **1024 B 对齐**（满足 128B Swizzle 原子低 10 bit 基址对齐约束，避免 swizzle 地址计算时基址低位污染 XOR 域）；
  - `Asmem`：形状 $(128, 64)$ `float16`，占 $128 \times 64 \times 2 = 16\,384\text{ B} = 16\text{ KB}$（偏移 `1024 .. 17407`）；
  - `Bsmem`：形状 $(128, 64)$ `float16`，占 $128 \times 64 \times 2 = 16\,384\text{ B} = 16\text{ KB}$（偏移 `17408 .. 33791`）；
  - 单 CTA 总 SMEM 仅占 $33\text{ KB}$（远低于 B200 单 SM 的 $228\text{ KB}$ 上限）。
- **TMEM 布局**：
  - `tcgen05.alloc` 申请 $512$ 列，物理容量为 $128\text{ lanes} \times 512\text{ cols} \times 4\text{ B} = 256\text{ KB}$（即单 SM 的整块 TMEM）；
  - 本例仅使用前 `BLK_N = 128` 列（`tmem.sub[:, :BLK_N]`）存放 $128 \times 128$ 的 FP32 累加矩阵（$64\text{ KB}$），其余列留空（后续多阶段流水线可复用剩余列实现双累加器重叠）。

## 内存作用域（Memory Scope）、命名轴与硬件 Intrinsic 映射图谱

要读懂并自由编写 TIRx 内核，最关键的是建立 **TIRx 语法构造 $\leftrightarrow$ Blackwell 物理硬件单元** 的精确映射。

### 1. 存储域（Memory Scope）与命名坐标轴映射

| TIRx 声明 / 分配接口 | 作用域 (`scope`) | 对应 Blackwell 硬件存储 | 地址空间与对齐要求 | 坐标轴 / Layout 机制 | 代理域（Proxy）与访问特性 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `A: T.Tensor((M, K), "float16")` | 默认 `global` | **GMEM（HBM3e）** + L2 Cache | 64-bit 虚拟地址，合并访存推荐 128B 对齐 | 默认行主序线性 Layout；支持 `.sub[...]` 逻辑切片 | 通用代理（Generic Proxy）或 TMA 异步代理 |
| `pool = SMEMPool()`<br>`pool.alloc(..., layout=A_layout, align=1024)` | `shared` | **SMEM（片上 SRAM，228 KB/SM）** | 32-bit SMEM 偏移；128B Swizzle 需 1024B 基址对齐以简化描述符 | `mma_shared_layout(..., SWIZZLE_128B_ATOM, ...)` 在编译期生成无 Bank 冲突 XOR 映射 | 线程读写走 Generic Proxy；`tcgen05.mma` 读走 **Async Proxy**（跨代理必须插 `fence.proxy.async`） |
| `T.cuda.decl_tmem(tmem_addr[0], ty_args=[T.Tensor((128, 512), "float32", scope="tmem", layout=...)])` | `tmem` | **TMEM（片上累加器存储，256 KB/SM）** | 32-bit TMEM 句柄（高 16 位 lane 起始，低 16 位 col 起始），由 `tcgen05.alloc` 动态分配 | `TileLayout(S[(128, 512) : (1@TLane, 1@TCol)])` 绑定硬件物理 **Lane（0–127）** 与 **Column（0–511）** | 仅允许 `tcgen05.mma` 与 `tcgen05.ld/st` 访问，不可用普通 LD/ST 指针解引用 |
| `Dreg = T.alloc_local((128,), "float32")` | `local`（寄存器） | **SM Register File（RMEM）** | 每线程私有（编译期尽可能映射为物理寄存器 R0–R254） | 通过 `Dreg.view(128, 128, layout=TileLayout(S[(128, 128) : (1@tid_in_wg, 1)]))` 将 128 个线程的私有寄存器阵列逻辑拼装为一张 $128 \times 128$ 分布式张量 | 零延迟单周期访问；`tid_in_wg`（0–127）将分布式张量的行号直接绑定到 Warpgroup 线程号 |

### 2. 硬件 Intrinsic 与同步原语逐条映射

下表梳理 `hgemm_v1` 中出现的每一条底层 `T.ptx`、`T.cuda` 和 `Tx.apply` 调用：

| TIRx 调用 | 对应 PTX / 硬件指令 | 执行 Scope（谁必须执行） | 硬件语义与作用 | 若遗漏会引发的故障 |
| :--- | :--- | :--- | :--- | :--- |
| `T.cuda.block_idx` / `warpgroup_id` / `warp_in_warpgroup` / `lane_id` | 特殊寄存器 `%ctaid`, `%tid` 派生计算 | 所有线程 | 暴露 `Grid → CTA → Warpgroup → Warp → Lane` 线程层级坐标 | 无法构造 tile 坐标与执行守卫 |
| `T.ptx.mbarrier.init.shared.b64(ptr, 1)` | `mbarrier.init.shared.b64` | **单线程**（`warp_id==0 && lane_id==0`） | 初始化 SMEM 中的 64-bit 异步屏障，设定期望到达计数 `expected_count = 1` | 屏障状态未定义，后续 `mbarrier_wait` 立即死锁或跳过 |
| `T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(ptr, 512)` | `tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32` | **单个完整 Warp**（`warp_id == 0` 全部 32 线程，**不可单线程调用**） | 为 1-CTA 组分配 512 列 TMEM，并将基址写入 SMEM 中的 `tmem_addr[0]` | 非整 Warp 调用触发未定义行为/硬件异常；未分配即访问 TMEM 崩溃 |
| `T.ptx.fence.proxy.async_.shared__cta()` | `fence.proxy.async.shared::cta` | 所有写入 SMEM 或观察 SMEM 写入的线程 | 建立 **Generic Proxy → Async Proxy** 内存顺序：确保普通线程对 SMEM 的写入对后续 `tcgen05.mma`（Async Proxy）可见 | `tcgen05.mma` 读到旧数据或全 0（静默数值错误） |
| `T.ptx.fence.mbarrier_init.release.cluster()` | `fence.mbarrier_init.release.cluster` | 初始化与使用屏障的线程 | 发布 `mbarrier.init` 状态至 Cluster 可见域，确保异步操作可安全对该屏障执行 arrive | `tcgen05.commit` 到达未完成初始化的屏障，导致死锁 |
| `T.cuda.cta_sync()` | `bar.sync 0` | **全 CTA**（128 线程） | CTA 级线程屏障，确保所有线程完成前序初始化/拷贝后再进入下一阶段 | 出现读后写（WAR）或写后读（RAW）数据竞争 |
| `T.cuda.elect_sync()` | `elect.sync` | Warp 0 全体参与，仅 **1 个线程返回 True** | 在当前活跃线程掩码中硬件选举唯一领航线程，比 `lane_id == 0` 更适合 Uniform Datapath 优化 | 若整个 Warp 32 线程同时发射 MMA，会重复执行 32 次导致结果与屏障计数全乱 |
| `Tx.apply(T.ptx["tcgen05.mma.cta_group::1.kind::f16"], ...)` | 4 条 `tcgen05.mma.cta_group::1.kind::f16` | **单线程**（`warp_id==0 && elect_sync()`） | 异步提交 $128 \times 128 \times 64$ FP16→FP32 矩阵乘累加，输入来自 SMEM，累加结果直接写 TMEM | 若操作数视图或 `instruction_shape` 不匹配，`TileDispatch` 编译期报错 |
| `T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(ptr)` | `tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64` | **同一发射线程**（单线程） | 将前序所有已发射的 `tcgen05.mma` 打包为一个异步完成点，硬件在 MMA 彻底写完 TMEM 后自动对 `mma_bar` 执行一次 arrive | `mbarrier_wait` 永远等不到 arrive，内核挂起死锁 |
| `T.cuda.mbarrier_wait(ptr, phase_mma)` | `mbarrier.try_wait.parity` 自旋轮询循环 | **全 CTA**（所有需要读取结果的线程） | 阻塞等待 `mma_bar` 翻转出 `phase_mma = 0`，确认 MMA 异步执行完毕 | 线程提前读 TMEM，读到未计算完的脏数据 |
| `T.ptx.tcgen05.fence__after_thread_sync()` | `tcgen05.fence::after_thread_sync` | **执行 `tcgen05.ld` 的所有线程**（128 线程） | 告知硬件在线程同步（`mbarrier_wait`）之后对 TMEM 的读操作与前序异步 MMA 写建立严格可见性 | 即使 `mbarrier_wait` 返回，仍可能读到 TMEM 管线未刷新的陈旧数据 |
| `Tx.apply(T.ptx["tcgen05.ld.sync.aligned.32x32b.x128.b32"], ..., scope="warpgroup")` | `tcgen05.ld.sync.aligned.32x32b.x128.b32` | **Warpgroup（128 线程）** | 4 个 Warp 协作：每个 Warp 读 32 条 TMEM Lane × 128 列（每线程一次读回 128 个 32-bit FP32 至 `Dreg`） | Scope 或视图形状不是 `(4, 32, 128)` 时编译校验失败 |
| `T.ptx.tcgen05.wait__ld.sync.aligned()` | `tcgen05.wait::ld.sync.aligned` | **Warpgroup（128 线程）** | 显式等待异步 TMEM Load 数据全部落入目的寄存器 `Dreg` | 后续 `T.float16(Dreg[...])` 读到尚未抵达寄存器的未定义值 |
| `tcgen05.relinquish_alloc_permit` + `tcgen05.dealloc` | `tcgen05.relinquish_alloc_permit` + `tcgen05.dealloc` | **单个完整 Warp**（`warp_id == 0`，需先 `cta_sync`） | 归还 TMEM 分配许可并释放 512 列 TMEM 给 SM 上其他 CTA 使用 | 内核退出前未释放 TMEM 属于非法行为，会引发 CUDA 设备端异常 |

## Scope、Layout 与 Dispatch：三维正交解耦与编译管线

回到核心架构：TIRx 中的每一个 Tile 操作都必须严格回答三个问题——**谁执行（Scope）**、**数据在哪且怎么排（Layout）**、**用哪条硬件指令（Dispatch）**。

### 单 Tile GEMM 的三维归属对照

| 维度 | 受该维度控制的关键代码语句 | 核心约束与编译期检查逻辑 |
| :--- | :--- | :--- |
| **Scope** | `T.device_entry(launch=T.cuda.LaunchConfig(grid=(1, 1), block=128))`<br>`for col in T.serial(BLK_K): ... Asmem[row, col] = ...`<br>`if warp_id == 0: if T.cuda.elect_sync(): ...`<br>`Tx.apply(..., scope="warpgroup")` | 决定并发粒度：标量拷贝由 128 线程执行；`tcgen05.mma` 仅由 1 个 elected thread 发射；`tcgen05.ld` 显式声明 `scope="warpgroup"`，要求 4 个 Warp（128 线程）协同执行。 |
| **Layout** | `A_layout = mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))`<br>`B_layout = mma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))`<br>`Asmem = pool.alloc(..., layout=A_layout, align=1024)` / `Bsmem = ...`<br>`tmem = T.cuda.decl_tmem(..., layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))`<br>`Dreg_wg = Dreg.view(128, BLK_N, layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))`<br>`tmem.sub[:, :BLK_N].rearrange(...)` / `Asmem.rearrange(...)` / `Bsmem.rearrange(...)`<br>`Dreg_wg.sub[:, :].view(4, 32, 128)` / `tmem.sub[:, :BLK_N].view(4, 32, 128)` | **布局一致性不变量（Layout Agreement Invariant）**：生产一个 Tile 的操作与消费该 Tile 的操作，必须对每个逻辑坐标 $(i, j)$ 的物理落点（SMEM 字节偏移、TMEM `(TLane, TCol)` 或 `(tid_in_wg, reg_idx)`）完全一致。 |
| **Dispatch** | `T.ptx["tcgen05.mma.cta_group::1.kind::f16"]`<br>`T.ptx["tcgen05.ld.sync.aligned.32x32b.x128.b32"]` | 显式选择硬件执行路径：传入目标 PTX Opcode，编译器结合操作数视图中的重复轴（repeat axes）将其展开为具体指令序列；本例中 GMEM→SMEM 拷贝走普通线程标量路径，后续章节可将其无缝替换为 TMA Dispatch。 |

### TIRx 编译与 Lowering 管线剖析

编译代码极其简洁：

```python
target = tvm_tirx.target.Target("cuda")
ex = tvm_tirx.tirx.compile(tvm_tirx.IRModule({"main": kernel}), target=target)
```

其内部执行的结构化编译管线如下：

```text
  Python @T.function (hgemm_v1)
               │  TVMScript 解析
               ▼
       TIRx IRModule (高阶结构化 IR：含 TileLayout / Tx.apply / 命名轴)
               │
               ├──► [Pass 1] TileDispatch
               │      • 校验 Tx.apply 的 PTX Opcode、执行 Scope、操作数视图形状与内存域
               │      • 将 repeat axes (mr, nr, kr) 展开为 4 条具体 tcgen05.mma 指令
               │      • 将 warpgroup 级 tcgen05.ld 绑定到 warp_id/lane_id 与寄存器组
               │      • 构造 UMMA SMEM Matrix Descriptor（基址、stride、128B Swizzle 模式）
               ▼
               ├──► [Pass 2] LowerTensorLayouts
               │      • 将逻辑索引 Asmem[row, col] 按 SWIZZLE_128B_ATOM 展开为带 XOR 的物理偏移
               │      • 将 TLane / TCol / tid_in_wg 映射为 TMEM 地址字段与线程局部寄存器下标
               ▼
               ├──► [Pass 3] FlattenBuffer & SplitHostDevice
               │      • 多维张量扁平化为一维指针访问
               │      • 切分 Host 端启动封装（LaunchConfig）与 Device 端 __global__ 函数
               ▼
               └──► [Pass 4] CodeGenCUDA + NVRTC (sm_100a)
                      • 输出含内联 PTX 的 CUDA C 源码
                      • 调用 NVRTC 编译为 cubin/PTX 并封装为可直接调用的 Executable (ex.mod)
```

通过以下三行调试接口，可以并排对照 **降级前的 TIRx IR** 与 **降级后的 CUDA C 源码**：

```python
kernel.show()
print(kernel.script())

print(ex.mod.imports[0].inspect_source())
```

对比二者是学习 TIRx 最高效的方法：你可以直观验证单条 `Tx.apply(T.ptx["tcgen05.mma..."])` 如何变成 4 条内联 PTX 指令、以及 `Asmem[row, col]` 如何在生成的 CUDA 代码里自动附带上 128B Swizzle 位异或计算。

## 深度推导与自测思考题

{% details 深度推导 1：rearrange 视图如何将 1 条 Tx.apply 展开为 4 条 tcgen05.mma？ %}
观察 `hgemm_v1` 中的 MMA 调用：

```python
Tx.apply(
    T.ptx["tcgen05.mma.cta_group::1.kind::f16"],
    tmem.sub[:, :BLK_N].rearrange("(mr m) (nr n) -> mr nr m n", m=128, n=128),
    Asmem.sub[:, :].rearrange("(mr m) (kr k) -> mr kr m k", m=128, k=16),
    Bsmem.sub[:, :].rearrange("(nr n) (kr k) -> nr kr n k", n=128, k=16),
    instruction_shape=(128, 128, 16), accum=False)
```

1. **逻辑张量形状与规范视图（Canonical Operand Views）推导**：
   - `tmem.sub[:, :128]` 原始形状为 $(128, 128)$。按 `m=128, n=128` 重排后：
     $$mr = \frac{128}{128} = 1, \quad nr = \frac{128}{128} = 1 \implies \text{视图形状 } (1, 1, 128, 128)$$
   - `Asmem` 原始形状为 $(128, 64)$。按 `m=128, k=16` 重排后：
     $$mr = \frac{128}{128} = 1, \quad kr = \frac{64}{16} = 4 \implies \text{视图形状 } (1, 4, 128, 16)$$
   - `Bsmem` 原始形状为 $(128, 64)$。按 `n=128, k=16` 重排后：
     $$nr = \frac{128}{128} = 1, \quad kr = \frac{64}{16} = 4 \implies \text{视图形状 } (1, 4, 128, 16)$$
2. **Repeat Axes 展开与 `accum` 标志演变**：
   - 硬件单条指令形状 `instruction_shape = (128, 128, 16)` 消费末尾的 $(m, n)$、$(m, k)$、$(n, k)$ 维度；前置维度 $(mr, nr, kr) = (1, 1, 4)$ 构成**重复轴**。
   - `TileDispatch` 沿 $kr \in \{0, 1, 2, 3\}$ 展开 4 条 `tcgen05.mma`：
     - $kr = 0$：输入 `A[:, 0:16]`、`B[:, 0:16]`，由于调用参数 `accum=False`，指令描述符置 `enable_input_d = 0`，硬件直接清零并写入 $D^{(0)} = A_{[:,0:16]} B_{[:,0:16]}^T$（避免预先手写清零 TMEM）；
     - $kr = 1, 2, 3$：输入分别沿 K 轴步进 $16$ 个 FP16 元素（逻辑步长 $16 \times 2 = 32\text{ B}$，恰好在一个 128B Swizzle 原子行内线性推进 4 步，总共 $4 \times 32 = 128\text{ B}$），编译器自动将 `enable_input_d` 置为 `1`，执行：
       $$D^{(kr)} = D^{(kr-1)} + A_{[:, 16\cdot kr : 16(kr+1)]} B_{[:, 16\cdot kr : 16(kr+1)]}^T$$
   - 最终覆盖完整 $K = 64$，将结果精确留在 `tmem[:, 0:128]` 中。
{% enddetails %}

{% details 深度推导 2：为何在线程拷完 SMEM 后必须同时调用 fence.proxy.async.shared::cta() 与 cta_sync()？ %}
在 Stage 2 结束处有紧邻的两行同步代码：

```python
T.ptx.fence.proxy.async_.shared__cta()
T.cuda.cta_sync()
```

二者解决的是**正交的两个硬件一致性问题**，缺一不可：

1. **跨内存代理可见性（Memory Proxy Ordering）——`fence.proxy.async.shared::cta()`**：
   - 线程执行 `Asmem[row, col] = A[...]` 使用的是普通的 `st.shared` 指令，属于 **Generic Proxy**；
   - 而 `tcgen05.mma` 硬件单元从 SMEM 取数走的是 **Async Proxy**。
   - 在 PTX 内存模型中，不同 Proxy 之间默认不保证内存可见性（即使由同一个线程按程序顺序执行）。只有插入 `fence.proxy.async.shared::cta`，才能强制 Generic Proxy 对 SMEM 的写缓冲排空并同步到 Async Proxy 可见域。
2. **跨线程执行顺序（Thread Execution Ordering）——`T.cuda.cta_sync()`**：
   - `Asmem` 和 `Bsmem` 的 128 行由全部 128 个线程分别写入，而 `tcgen05.mma` 仅由 Warp 0 的单个 elected thread 发射。
   - 如果没有 `cta_sync()`，Warp 0 可能在 Warp 1、2、3 尚未把各自负责的 96 行数据写入 SMEM 时就提前发射 MMA，导致结果下半部分读到未初始化的垃圾数据。

**顺序要求**：必须先由每个写 SMEM 的线程执行 `fence.proxy.async.shared::cta()`（将各自的 Generic 写推入 Async 域），再执行 `cta_sync()`（确保全部 128 个线程都完成了写入与 proxy 刷新），之后 Warp 0 才能安全发射 `tcgen05.mma`。
{% enddetails %}

{% details 自测思考题：分析 Dreg_wg.view(4, 32, 128) 与 tcgen05.ld.sync.aligned.32x32b.x128.b32 的 Lane 与寄存器映射 %}
**问题**：在 Stage 4 回写阶段，为什么 `Dreg_wg` 和 `tmem.sub[:, :BLK_N]` 都要 `.view(4, 32, 128)`？每个线程在此时占用多少个 32-bit 寄存器用于结果回写？

**解答**：

1. **硬件指令几何形状与 Warpgroup 映射**：
   - 指令 `tcgen05.ld.sync.aligned.32x32b.x128.b32` 是一条 Warp 级同步加载指令：
     - `32x32b` 表示单个 Warp 的 32 个 Lane 各对应 TMEM 中的 1 条 Lane（共 32 条 TMEM Lane），每次读 32 bit（1 个 FP32）；
     - `.x128` 表示沿 TMEM 列方向（`TCol`）一次性连续读取 $128$ 列。
   - 因此，**1 个 Warp** 执行该指令可搬运一个 $32 \times 128$ 的 FP32 区域。
   - 一个 Warpgroup 共有 **4 个 Warp**（128 线程），分别负责 TMEM 的 Lane `[0..31]`、`[32..63]`、`[64..95]`、`[96..127]`。
   - 将 $(128, 128)$ 视图重塑为 $(4, 32, 128)$ 后：
     - 第 0 维 `4` 对应 `warp_id`（0–3）；
     - 第 1 维 `32` 对应 `lane_id`（0–31），且在 `tmem` 中映射到 `TLane = warp_id * 32 + lane_id`，在 `Dreg_wg` 中恰好映射到 `tid_in_wg = warp_id * 32 + lane_id`；
     - 第 2 维 `128` 对应每个线程本地连续的 128 个元素（`TCol = 0..127` $\to$ `Dreg[0..127]`）。
2. **每线程寄存器压力定量计算**：
   - `Dreg = T.alloc_local((128,), "float32")`：占用 $128 \times 4\text{ B} = 512\text{ B}$，即 **128 个 32-bit 物理寄存器**；
   - `Dreg_f16 = T.alloc_local((128,), "float16")`：占用 $128 \times 2\text{ B} = 256\text{ B}$，打包后占 **64 个 32-bit 物理寄存器**（若编译器对两个 `T.unroll(128)` 循环做寄存器生命周期复用或融合，实际峰值还可显著降低，但当前单 CTA 仅 128 线程，Blackwell 每 SM 拥有 65,536 个 32-bit 寄存器，平均每线程上限 255 个寄存器，128 + 64 = 192 < 255，完全不会溢出到本地内存）。
{% enddetails %}

## 后续章节演进路线

本章的 `hgemm_v1` 确立了 TIRx 编程模型的骨架。接下来全书将按两条主线递进展开：

- **语言与布局深化（第 11 章）**：深入剖析 `TileLayout`、命名坐标轴（named axes）、布局组合与 Swizzle 数学，以及附录 C 的完整 TIRx 语言参考与附录 D 的编译器内部实现；
- **GEMM 与 Attention 工程演进（第 12–15 章）**：以 `hgemm_v1` 为基线，依次引入 **K 维循环累加**、**多 CTA 空间分块**、**TMA 异步搬运（取代标量拷贝）**、**多阶段环形流水线**、**Warp 专业化（Producer / Consumer / Epilogue 分离）**、**2-CTA Cluster 协同 UMMA**，最终构建出 Blackwell 平台上的 SOTA GEMM 与 FlashAttention-4。
