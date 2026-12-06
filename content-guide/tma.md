在 GEMM 主循环中，当 Tensor Core 正在计算第 $k$ 个分块（Tile）时，第 $k+1$ 步所需的 $A$、$B$ 分块必须提前送达共享内存（SMEM）；一旦数据迟到，Tensor Core 便被迫空转，流水线出现**气泡（Bubble）**。本章从硬件微架构出发，系统拆解 Hopper/Blackwell 架构中专为异步多维张量搬运设计的硬件引擎——**TMA（Tensor Memory Accelerator）**：从单线程描述符发射、`CUtensorMap` 字段布局、越界自动补零（OOB Zero-Fill）、写入期 XOR Swizzle 与 3D 多原子 Bank 冲突证明，到 **Cluster Multicast 带宽节流推导**、`mbarrier` / `wait_group` 双路径同步状态机与多阶段流水线编排。

<div class="callout" markdown="1">
**本章工程核心结论**

1. **控制流极简与零寄存器中转**：单条线程即可发射整块 1D–5D 张量分块的异步搬运指令；地址生成、越界判定、Swizzle 重排与多播分发全部卸载到专用 TMA 硬件单元，彻底消除每元素地址计算指令与寄存器中转压力。
2. **静态描述符 + 动态坐标分离**：128 字节的 `CUtensorMap` 描述“张量在全局内存中如何组织”，TMA 指令参数仅传递“本次拷贝的起始坐标与目标 SMEM 地址”。
3. **非对称双路径同步**：TMA Load（GMEM → SMEM）通过 `mbarrier` 的 `(arrival_count, tx_bytes)` 双计数器向消费者交接数据；TMA Store（SMEM → GMEM）通过 `cp.async.bulk.commit_group` / `wait_group` 向生产者确认源缓冲区可安全复用。
</div>

## 1. 为什么需要 TMA：传统搬运 vs. TMA 硬件引擎

在 Ampere 及之前的架构中，即便引入了绕过寄存器的 `cp.async`，每条线程仍需独立计算自己的全局坐标、越界谓词（Predicate）以及共享内存写入地址（包括软件计算的 XOR Swizzle 偏移）。到了 Hopper/Blackwell 时代，Tensor Core 算力飙升至单 SM 每周期数千次乘加（FMA），如果仍由大量线程执行地址算术与加载指令，指令发射槽（Issue Slot）、整数 ALU 与寄存器文件都会迅速成为瓶颈。

| 维度 | 传统 `LDG` + `STS` | Ampere `cp.async` | Hopper / Blackwell **TMA** |
| :--- | :--- | :--- | :--- |
| **参与发射线程数** | 整个 CTA（128–256 线程） | 整个 CTA（每线程负责 16B） | **单个 Warp 内的 1 条线程**（如 `elect.sync` 选出） |
| **地址与步长计算** | 每线程执行多条整数算术指令 | 每线程执行多条整数算术指令 | **专用硬件地址生成器**（AGU），依据 `CUtensorMap` 自动展开 |
| **寄存器占用** | 高（数据须经寄存器文件中转） | 零数据寄存器，但仍需保存地址/谓词 | **极低**（不经寄存器中转，单线程仅需少量坐标标量） |
| **SMEM Swizzle** | 线程软件计算 XOR 地址 | 线程软件计算 XOR 地址 | **硬件写入期原生完成**（`32B` / `64B` / `128B`） |
| **越界处理（OOB）** | 显式 `if` / 谓词掩码 + 手动填 0 | 显式谓词 + `src-size=0` 参数 | **硬件自动越界补零（Load）/ 静默丢弃（Store）** |
| **跨 SM 数据复用** | 无（各 CTA 重复读 L2/HBM） | 无（各 CTA 重复读 L2/HBM） | **Cluster Multicast 硬件组播**（单次 L2 读广播至多 CTA） |
| **同步机制** | `__syncthreads()` | `cp.async.commit/wait_group` | Load：`mbarrier` 字节计数；Store：`bulk commit/wait_group` |

在 SIMT 模型下，发射 TMA 指令的 Warp 仅在指令发射瞬间激活 1 条选定线程（其余 31 条线程被硬件屏蔽 Masked Off）；请求一经提交至 TMA 引擎队列，整条 Warp 乃至整个 CTA 内的其他 Warp 即可立即恢复并行执行，将完整的访存延迟异步隐藏在计算之后。

## 2. 深度展开：TMA Tensor Map 描述符（`CUtensorMap`）字段全解

发射 TMA 拷贝的线程从不遍历分块内的单个元素，它只需提供两类正交信息：

- **张量映射描述符（`CUtensorMap`）**：回答“这个全局张量是如何组织的？”。它是一个固定 **128 字节（64 字节对齐）**的不透明硬件描述符结构，通常在 Host 端调用驱动 API `cuTensorMapEncodeTiled` 构造，通过 Kernel 参数（标记为 `__grid_constant__` 驻留于 Constant Memory，或置于全局内存中按 64B 对齐访问）传递给设备端，并在整个 GEMM 主循环的所有 Tile 拷贝中反复复用。
- **单次指令参数（Per-Copy Arguments）**：回答“本次拷贝从哪里开始、应写入何处？”。主要包括：目标 SMEM 地址、`mbarrier` 地址（Load 时）、以及当前 Tile 在全局张量各维度上的起始元素坐标 $(c_0, c_1, \dots, c_{r-1})$。

### 2.1 `cuTensorMapEncodeTiled` 核心字段与硬件约束

下表逐字段解析 Tiled 模式下 `CUtensorMap` 编码的硬件参数及其对齐硬约束：

| 描述符字段 | 数据类型 / 维度 | 硬件语义说明 | 关键硬件约束（违规将导致编码失败或运行异常） |
| :--- | :--- | :--- | :--- |
| `tensorDataType` | 枚举（`CU_TENSOR_MAP_DATA_TYPE_*`） | 元素类型（`UINT8`, `FP16`, `BF16`, `FP32`, `INT32`, `BFLOAT16`, `UINT16`, `FP8/FP4` 打包等） | 决定最内层元素字节宽度 $\text{sizeof}(T)$ 与 OOB 填充格式 |
| `tensorRank` | `uint32_t`（$1 \sim 5$） | 全局张量的逻辑秩 $r$（1D 至 5D） | 支持最高 5 维；多 Swizzle Atom 场景常用 3D/4D 视图 |
| `globalAddress` | `void*` | 全局张量起始虚拟地址 | 必须 **16 字节对齐**（若用 32B/64B/128B Swizzle，建议按对应宽度对齐） |
| `globalDim[r]` | `uint64_t[r]` | 各维度的全局**元素数量**（dim 0 为最内层连续维） | $1 \le \text{globalDim}[d] \le 2^{32}$；作为硬件越界判定的上界 |
| `globalStrides[r-1]` | `uint64_t[r-1]` | 维度 $1 \dots r-1$ 的**字节步长**（注意：不包含 dim 0！） | 显式假设 dim 0 连续（步长 $=\text{sizeof}(T)$）；所有 `globalStrides[d]` 必须为 **16 字节的整数倍** |
| `boxDim[r]` | `uint32_t[r]` | 单次 TMA 指令搬运的 Tile **元素尺寸** | $1 \le \text{boxDim}[d] \le 256$；**最内层字节宽 $\text{boxDim}[0]\cdot\text{sizeof}(T)$ 必须 $\le$ Swizzle 宽度** |
| `elementStrides[r]` | `uint32_t[r]` | 各维度在 Tile 内的采样步进（通常全为 1） | $1 \le \text{elementStrides}[d] \le 8$；用于带空洞（Strided）采样 |
| `interleave` | 枚举 | 通道交织模式（`NONE` / `16B` / `32B`） | GEMM/Attention 常规场景使用 `INTERLEAVE_NONE` |
| `swizzle` | 枚举 | SMEM 写入期 XOR 重排模式（`NONE` / `32B` / `64B` / `128B`） | 必须与 SMEM 布局及后续 MMA（WGMMA/UMMA）描述符严格一致 |
| `l2Promotion` | 枚举 | L2 Cache 预取提升粒度（`NONE` / `64B` / `128B` / `256B`） | 提示硬件按更大 Cache Line 粒度提升 L2 命中率 |
| `oobFill` | 枚举 | 越界元素填充策略（`NONE` 即全 0 填充 / `NAN_REQUEST_ZERO_FMA`） | 仅对 Load 生效；`NONE` 填充全 0 比特，保证 GEMM 累加精确 |

### 2.2 硬件地址生成方程

当单条线程提交起始坐标 $(c_0, c_1, \dots, c_{r-1})$ 时，TMA 硬件地址生成器在 Tile 内部遍历 $0 \le i_d < \text{boxDim}[d]$，按如下公式计算全局内存字节地址：

$$
\text{addr}_{\text{gmem}}(i_0, i_1, \dots, i_{r-1}) = \text{globalAddress} + \bigl(c_0 + i_0 \cdot s_0\bigr)\cdot \text{sizeof}(T) + \sum_{d=1}^{r-1} \bigl(c_d + i_d \cdot s_d\bigr)\cdot \text{globalStrides}[d-1]
$$

其中 $s_d = \text{elementStrides}[d]$（常规密集矩阵中 $s_d = 1$）。可以看到，索引循环、乘法累加以及向 SMEM 的 16B 扇区 Swizzle 映射全部由固定功能硬件流水线完成，SM 的 CUDA Core 流水线完全不需要介入。

```text
Host (cuTensorMapEncodeTiled) ──► 128B CUtensorMap (驻留 Constant / Global 内存)
                                          │
                                          ▼ (复用 N 次)
Warp 选定单线程 ──► cp.async.bulk.tensor.3d [smem_ptr], [desc, {c0, c1, c2}], [mbar]
                                          │
                                          ▼
TMA 硬件引擎：
  1. 展开 (i0, i1, i2) ∈ [0, boxDim)
  2. 逐维比对 0 ≤ c_d + i_d < globalDim[d]（越界则拦截并补零）
  3. 从 HBM/L2 合并读取有效 16B 扇区
  4. 按 swizzle 模式对 SMEM 地址做 XOR 重排并写入目标 SMEM
  5. 向 mbarrier 执行 complete-tx(total_box_bytes) 扣减字节计数
```

## 3. 深度展开：越界自动补零（Out-of-Bounds Zero-Fill）与零谓词开销

实际生产中的 LLM 矩阵形状（如词表维度、非 128 对齐的 Sequence Length $S$ 或隐藏层维度 $M, N, K$）往往无法被 Tile 尺寸 $B_M, B_N, B_K$ 整除。

在传统线程协作加载中，边界 Tile 的处理极其痛苦：
- 必须对每个线程的坐标执行 `if (row < M && col < K)` 分支判断；
- 一旦部分元素越界，128-bit 向量化加载（`LDG.128`）可能无法直接发射，被迫退化为标量加载或增加大量谓词（Predicate）指令；
- 对于 $K$ 维末尾残块，必须显式将共享内存中越界位置清零，否则残留的脏数据会通过 Tensor Core 乘加直接污染累加器结果。

**TMA 将越界检查完全沉降到硬件电路中**：在展开 Tile 内每个坐标 $p_d = c_d + i_d \cdot s_d$ 时，TMA 引擎自动与描述符记录的 `globalDim[d]` 进行区间判定 $0 \le p_d < \text{globalDim}[d]$：

1. **TMA Load（GMEM → SMEM）的 OOB Zero-Fill**：
   - 对于任意越界坐标（包括 $p_d \ge \text{globalDim}[d]$，以及**负起始坐标** $p_d < 0$，后者在卷积 Padding 场景中极为有用），TMA **绝不向 HBM/L2 发起全局内存读事务**，因此绝不会触发 `Illegal Memory Access`。
   - 与此同时，TMA 硬件在写入 SMEM 对应位置时自动写入零值（当 `oobFill = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE` 时写入全 `0x00` 比特，对 `fp16`/`bf16`/`fp32`/`fp8`/`int8` 均为精确数学零 $0.0$）。
   - 对于 GEMM 主循环，这意味着 $A$ 或 $B$ 的边界分块中所有越界元素自动变成 $0$，Tensor Core 依然可以无分支、满尺寸执行 MMA，因为 $a \cdot 0 = 0$ 与 $0 \cdot b = 0$ 严格不改变有效输出元素的累加值！
   - 另有一种特殊模式 `CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA`：针对浮点类型的越界位置填入特殊 NaN 编码，配合特定归约/掩码逻辑（如某些特殊池化场景）识别无效通道。
2. **TMA Store（SMEM → GMEM）的 OOB Masked Drop**：
   - 在 Epilogue 将完整 $B_M \times B_N$ 的 `Dsmem` 写回全局矩阵 $D$ 时，TMA 硬件自动对 $p_d < 0$ 或 $p_d \ge \text{globalDim}[d]$ 的元素执行**静默丢弃**，不会覆写全局内存中相邻行或越界内存，Epilogue 主路径同样无需编写任何边界 `if` 判断。

<div class="callout" markdown="1">
**高频死锁警示：OOB 场景下 `expect_tx` 必须填写完整 Box 字节数！**

假设 `boxDim` 定义的 Tile 完整大小为 `16384 bytes`，而最后一个边界 Tile 只有一半落在 `globalDim` 内（有效数据仅 `8192 bytes`）。此时传给 `mbarrier.arrive.expect_tx(bytes)` 的参数**仍然必须是完整的 `16384`，而不是 `8192`！**

原因是：TMA 引擎的 `complete-tx` 统计的是**写入共享内存的总字节数**——硬件对越界区域执行的零填充写入同样计入已完成的事务字节数。如果软件按有效区域裁剪为 `8192`，或反之软件按完整 Box 期待但忽略了 16B 对齐截断，都会破坏 `mbarrier` 计数守恒导致不可恢复的死锁。
</div>

## 4. Swizzle 写入、3D TMA 多原子搬运与 Bank 冲突的位级数学证明

### 4.1 硬件写入期 XOR Swizzle

对于 `SWIZZLE_128B` 模式，每行 128 字节由 8 个 16 字节扇区（Sector，对应 8 个连续 `fp16` 元素）组成。在 `None` 模式下，第 `row` 行的逻辑扇区 `col` 直接落入物理扇区 `col`；而在 `128B` 模式下，TMA 引擎在写入 SMEM 的瞬间自动应用按位异或映射：

$$
\text{physical\_sector} = \text{col} \oplus (\text{row} \bmod 8)
$$

其中 $\oplus$ 表示 3-bit 按位异或（XOR）。同一逻辑列在不同行上的扇区被分散到互不相同的物理扇区位置，使得后续 Tensor Core（`ldmatrix` / WGMMA / UMMA）跨行读取同一逻辑列时命中完全不同的共享内存 Bank。

<div class="callout" markdown="1">
**三方布局一致性铁律（TMA ↔ SMEM ↔ MMA）**

Swizzle 改变的是字节在共享内存中的**物理排列**，而非逻辑矩阵内容。因此，**TMA Tensor Map 描述符的 `swizzle` 字段、SMEM 静态/动态布局定义、以及后续 MMA 指令（WGMMA/UMMA）的共享内存描述符**三者必须严格一致。若 TMA 按 `SWIZZLE_128B` 写入而 MMA 按线性布局读取，数据虽已送达，但 Tensor Core 会读出完全错乱的矩阵元素。
</div>

你可以在下面的交互实验室中自由切换 Swizzle 模式（`NONE` / `32B` / `64B` / `128B`）与访问行号，实时验证每一行的 16B 扇区物理重排以及按列跨 8 行访问时的 32-Bank 冲突路数：

<div data-widget="blackwell-swizzle"></div>

### 4.2 3D TMA 逻辑重塑：跨越 128 字节最内层上限

`SWIZZLE_128B` 的基本重复单元是一个 **`8 行 × 128 字节` 的 Swizzle 原子（Swizzle Atom）**。因为地址重映射严格限定在单个原子内部，TMA 硬件强制规定：**TMA 拷贝盒的最内层连续维度（`boxDim[0] * sizeof(T)`）绝对不能超过所选模式的 Swizzle 宽度**（对于 `SWIZZLE_128B` 即 $\le 128$ 字节，对 `fp16` 恰好为 64 个元素）。

当需要搬运一个 `16×128` 的 `fp16` 矩阵切片（行宽 $128 \times 2 = 256$ 字节 $> 128$ 字节）时，无法用单个 2D `SWIZZLE_128B` Box 直接搬运。工程上的标准解法是**零拷贝 3D 视图拆分**：将每行的 128 个 `fp16` 列拆成两个 64 元素（128 字节）的分组：

```text
group 0: columns 0–63   = 128 bytes
group 1: columns 64–127 = 128 bytes
```

列坐标 `j` 经逻辑重映射变为三维坐标 `(group, row, col)`：

```text
group = j // 64
col   = j % 64

global[row, j] = global3[group, row, col]
```

这一变换**完全不需要提前重排全局内存**，只需调整 `CUtensorMap` 的 3D `globalDim` 与 `globalStrides`（设原始全局矩阵为 `16×256` `fp16`，行步长 $512$ 字节）：
- `globalDim = [col=64, row=16, group=4]`（最内层宽度 $64 \times 2 = 128$B，合法！）
- `globalStrides = [stride_row = 512B, stride_group = 128B]`
- `boxDim = [64, 16, 2]`

单次 3D TMA 指令即可将 `16×128` 切片分成 `g0`（16 行 × 128B）与 `g1`（16 行 × 128B）两段连续写入 SMEM。由于每个分组有 16 行，而单个 Swizzle 原子仅 8 行，因此 `g0` 内部含 2 个原子（第 0–7 行、第 8–15 行），`g1` 内部同样含 2 个原子，整次搬运共计 **4 个 Swizzle 原子**，每个原子内独立执行 $\text{physical\_sector} = \text{logical\_sector} \oplus (\text{row} \bmod 8)$。

### 4.3 位级证明：为何 256B 行步长必现 2-Way 冲突，而 128B 分组严格无冲突

Shared Memory 由 32 个宽度为 4 字节的物理 Bank（`Bank 0`–`Bank 31`）组成，周期恰好为 $32 \times 4 = 128$ 字节。一个 16 字节的扇区恰好占据 4 个连续 Bank，因此 32 个 Bank 自然划分为 8 个 16 字节 **Bank 扇区（Bank Sector）** $S_0, S_1, \dots, S_7$（其中 $S_k$ 对应 `Bank 4k .. 4k+3`）。

考虑一个 `16×16` 扇区网格（每行 16 扇区 = 256 字节），同时从连续 8 行（$r \in \{0, 1, \dots, 7\}$）读取同一扇区列 `col`：

- **情形 A：保留 256B 行步长（每行占 2 个 128B 跨度）**
  令 $\text{span} = \lfloor \text{col}/8 \rfloor \in \{0, 1\}$，$\text{local\_col} = \text{col} \bmod 8$。第 $r$ 行所在 128B 跨度的全局序号为 $2r + \text{span}$，硬件对其按 128B 跨度序号做模 8 XOR 重排，命中的 Bank 扇区为：
  $$
  \text{bank\_sector}_A(r) = \text{local\_col} \oplus \bigl((2r + \text{span}) \bmod 8\bigr)
  $$
  观察 $r$ 与 $r+4$（$r \in \{0,1,2,3\}$）：
  $$
  2(r + 4) + \text{span} = (2r + \text{span}) + 8 \equiv 2r + \text{span} \pmod 8
  $$
  因此对所有 $r \in \{0,1,2,3\}$ 恒有 $\text{bank\_sector}_A(r+4) = \text{bank\_sector}_A(r)$！在 $r \in \{0,\dots,7\}$ 上，$2r \bmod 8$ 仅遍历偶子群 $\{0, 2, 4, 6\}$（基数仅为 4），8 次并行读取必定两两碰撞，严格退化为 **2-Way Bank 冲突**（并且由于内层为 256B，该布局本来也无法作为单个 `SWIZZLE_128B` TMA Box）。

- **情形 B：3D 128B 分组 `(group, row, local_col)`**
  同一 `group` 内相邻两行在 SMEM 中恰好相隔 128 字节（1 个跨度），故第 $r$ 行命中的 Bank 扇区简化为：
  $$
  \text{bank\_sector}_B(r) = \text{local\_col} \oplus (r \bmod 8)
  $$
  在二元向量空间 $\mathbb{Z}_2^3$ 上，固定常数 $c = \text{local\_col}$ 的异或映射 $f_c(r) = c \oplus r$ 是**严格双射（Bijection）**：若 $c \oplus r_1 = c \oplus r_2$，两边同时异或 $c$ 即得 $r_1 = r_2$。因此 $r \in \{0,\dots,7\}$ 精确覆盖全部 8 个互异的 Bank 扇区 $S_0 \dots S_7$，**8 次 16B 访问在单周期内 100% 并行无冲突完成**。

### 4.4 Swizzle 模式选型边界表

| Swizzle 模式 | Swizzle 原子尺寸 | 内层维度字节上限（`boxDim[0] * sizeof(T)`） | 对应 `fp16/bf16` 最大内层列数 | SMEM 最小分配宽度要求 |
| :--- | :--- | :--- | :--- | :--- |
| `SWIZZLE_NONE` | 无重排 | 无 128B 限制（受 `boxDim ≤ 256` 约束） | 256 | 实际宽度 |
| `SWIZZLE_32B` | `8 行 × 32B`（2 扇区/行） | $\le 32\text{ B}$ | 16 | **须预留满 32B** |
| `SWIZZLE_64B` | `8 行 × 64B`（4 扇区/行） | $\le 64\text{ B}$ | 32 | **须预留满 64B** |
| `SWIZZLE_128B` | `8 行 × 128B`（8 扇区/行） | $\le 128\text{ B}$ | 64 | **须预留满 128B** |

> 注意：如果数据实际行宽窄于所选 Swizzle 宽度，SMEM 分配依然必须按完整 Swizzle 宽度预留空间（否则 XOR 重排会越出窄行边界），因此应结合 Tile 宽度与 MMA 访存模式合理选择 128B / 64B / 32B 模式。

## 5. 深度展开：Cluster Multicast 组播机制与带宽节流定量推导

在大规模矩阵乘法 $C = A \times B$ 中，全局输出网格按 2D 划分到多个 CTA：同一行的 CTA 需要读取**完全相同的 $A$ 分块**，同一列的 CTA 需要读取**完全相同的 $B$ 分块**。如果没有硬件组播，每个 CTA 都必须独立发起 TMA Load，导致相同数据被重复从 L2 Cache（甚至 HBM）拉取多次。

### 5.1 TMA Multicast 硬件数据路径

在 Hopper/Blackwell 架构中，多个相邻 CTA 可组成一个 **Thread Block Cluster**（例如 $C_M \times C_N$ 的 2D Cluster，运行在同一个 GPC 内的多颗 SM 上，并通过高速 **SM-to-SM 互连网络**直接相连）。

当发射带 `.multicast::cluster` 修饰符和 16-bit 目标位掩码 `ctaMask` 的 TMA Load 指令时：
1. TMA 引擎仅从 HBM / L2 Cache 读取 **1 份**分块数据；
2. 数据经由片上 SM-to-SM 网络广播，同时写入 `ctaMask` 指定的所有目标 CTA 的共享内存对应偏移处（同样支持写入期硬件 Swizzle）；
3. 传输完成后，TMA 引擎自动向 `ctaMask` 中**每一个目标 CTA 各自的 `mbarrier`** 发送 `complete-tx` 事务字节扣减信号！

```text
                       HBM / L2 Cache
                             │ (仅读取 1 份 A_tile)
                             ▼
                    TMA Multicast 引擎
                  (ctaMask = 0b0011 / 行内所有 CTA)
                   ┌─────────┴─────────┐
                   ▼ (SM-to-SM 网络)   ▼
         ┌─────────────────┐ ┌─────────────────┐
         │ CTA (m, n=0)    │ │ CTA (m, n=1)    │
         │  SMEM ← A_tile  │ │  SMEM ← A_tile  │
         │  mbar -= bytes  │ │  mbar -= bytes  │
         └─────────────────┘ └─────────────────┘
```

### 5.2 定量带宽节流推导

设一个 2D Thread Block Cluster 包含 $C_M \times C_N$ 个 CTA，每个 CTA 计算输出分块 $B_M \times B_N$，主循环每步沿 $K$ 维步进 $B_K$，元素宽度为 $e$ 字节（`fp16`/`bf16` 为 $e=2$，`fp8` 为 $e=1$）。

- **无 Multicast（Unicast 单播）**：Cluster 内每个 CTA 各自加载 $B_M \times B_K$ 的 $A$ 和 $B_K \times B_N$ 的 $B$，单步 $K$ 迭代的 L2/HBM 总读取流量为：
  $$
  V_{\text{unicast}} = C_M C_N \cdot (B_M + B_N) B_K e
  $$
- **开启 2D Cluster Multicast**：
  - $A$ 矩阵被分为 $C_M$ 个行分块，每个 $A$ 分块仅拉取 1 次并沿 $N$ 维组播给同行的 $C_N$ 个 CTA，耗费流量 $C_M B_M B_K e$；
  - $B$ 矩阵被分为 $C_N$ 个列分块，每个 $B$ 分块仅拉取 1 次并沿 $M$ 维组播给同列的 $C_M$ 个 CTA，耗费流量 $C_N B_N B_K e$；
  - 单步 $K$ 迭代的 L2/HBM 总读取流量降至：
  $$
  V_{\text{mcast}} = (C_M B_M + C_N B_N) B_K e
  $$

由此得到 **Cluster Multicast 带宽节流压缩比（Bandwidth Saving Factor）** 与 **流量节省比例**：

$$
R_{\text{save}} = \frac{V_{\text{unicast}}}{V_{\text{mcast}}} = \frac{C_M C_N (B_M + B_N)}{C_M B_M + C_N B_N}, \qquad \text{节省比例} = 1 - \frac{1}{R_{\text{save}}}
$$

当方阵分块 $B_M = B_N$ 时，压缩比进一步化简为经典的调和平均形式：

$$
R_{\text{save}} = \frac{2 C_M C_N}{C_M + C_N}
$$

| Cluster 形状 $C_M \times C_N$ | CTA 总数 | $B_M = B_N = 128$ 时的 $R_{\text{save}}$ | L2/HBM 读流量节省比例 | 典型工程场景 |
| :--- | :---: | :---: | :---: | :--- |
| $1 \times 1$（无 Cluster） | 1 | $1.00\times$ | $0\%$ | 基础单 CTA GEMM |
| $2 \times 1$ 或 $1 \times 2$ | 2 | $1.33\times$ | $25.0\%$ | 仅对 $B$（或仅对 $A$）2 路组播；Blackwell 2-CTA 协作基础单元 |
| $2 \times 2$ | 4 | **$2.00\times$** | **$50.0\%$** | Hopper/Blackwell 黄金甜点配置，A/B 双向各省一半流量 |
| $4 \times 2$ 或 $2 \times 4$ | 8 | $2.67\times$ | $62.5\%$ | 长宽比不对称的 GEMM（如 $B_M=128, B_N=256$ 匹配 $2\times 4$） |
| $4 \times 4$ | 16 | **$4.00\times$** | **$75.0\%$** | 极限带宽压缩（需注意大 Cluster 调度导致的尾波碎片权衡） |

<div class="callout" markdown="1">
**工程补充：Multicast 反向释放屏障与 Blackwell 2-CTA 协作**

1. **反向释放必须覆盖整个组播组**：当 Producer 准备复用共享内存槽位 $s$ 进行下一轮 Multicast 加载前，必须等待**所有目标 CTA** 都消费完槽位 $s$（通过跨 CTA `mbarrier.arrive.release.cluster` 向 Producer 的 `empty_mbar` 汇报），否则会出现慢速 CTA 仍在读 SMEM 而快速 Producer 已经组播覆写的竞态条件。
2. **与 Blackwell 2-CTA UMMA 的区别**：在 Blackwell 的 2-CTA `tcgen05.mma` 协作模式中，两个 CTA 共同计算一个超级分块，硬件直接让 CTA 0 和 CTA 1 各自分别加载一半的 $A$ 与一半的 $B$（无需重复搬运），再结合更大 Cluster（如 $4\times 2$）叠加 TMA Multicast，能将 HBM/L2 压力压到极致。
</div>

## 6. TMA Load 与 TMA Store 双路径同步状态机

TMA 加载与存储的数据流方向相反，决定了两者采用截然不同的硬件同步原语。

### 6.1 TMA Load：`mbarrier` 双计数器状态机

`mbarrier` 的每一个阶段（Phase，由单比特 `0` / `1` 交替翻转标识）内部维护两个硬件计数器：
- **到达计数（`arrival_count`）**：记录还差多少次线程到达（Arrival）。
- **待完成事务字节计数（`pending_tx_bytes`）**：记录还差多少字节的异步 DMA 传输未落地。

**阶段完成与 Phase 翻转条件**：当且仅当 `arrival_count == 0` **且** `pending_tx_bytes == 0` 时，当前 Phase 结束，硬件自动将 Phase 位翻转（`phase ^= 1`）并重置内部计数器为下一轮做好准备。

以双操作数加载为例（`A_tile = 2048 B`，`B_tile = 2048 B`，初始化 `expected_arrival_count = 1`）：

| 时序步骤 | 执行主体 | 硬件操作 | `arrival_count` | `pending_tx_bytes` | Phase 0 状态 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 0. 初始化 | CTA 线程 | `mbarrier.init(&mbar, 1)` | `1` | `0` | 未完成 |
| 1. 预期注册 | Producer 单线程 | `mbarrier.arrive.expect_tx(&mbar, 4096)` | `0`（减 1） | `4096`（加 4096） | 未完成（等字节） |
| 2. 发射加载 | Producer 单线程 | 发射 `TMA Load A (2048B)` 与 `TMA Load B (2048B)` 绑定 `&mbar` | `0` | `4096` | 传输进行中 |
| 3. A 落地 | TMA 硬件引擎 | 写完 A 后执行 `complete-tx(2048)` | `0` | `2048` | 未完成（等 B） |
| 4. B 落地 | TMA 硬件引擎 | 写完 B 后执行 `complete-tx(2048)` | `0` | **`0`** | **完成！Phase 翻转** |
| 5. 消费者放行 | Consumer Warp | `mbarrier.try_wait(&mbar, phase=0)` 返回成功，读取 A/B | （重置为 1） | （重置为 0） | 准备进入 Phase 1 |

![TMA 加载同步流程：单个线程发射拷贝并注册预期字节数，TMA 引擎在传输完数据后更新 mbarrier，消费者等待该阶段完成后读取数据](/assets/images/tma_sync_flow.svg)

### 6.2 TMA Store：Bulk Async Group 批量异步组

当 Epilogue 将累加结果写入共享内存缓冲区 `Dsmem` 并通过 TMA Store 写回全局矩阵 $D$ 时，核心问题不再是“谁来读 `Dsmem`”，而是**“Producer（Epilogue Warp）何时可以安全覆写 `Dsmem` 以存放下一个输出子块”**。此时采用批量异步组机制：

```text
issue one or more TMA stores       // 发射一次或多次 TMA Store（从 Dsmem 读取）
cp.async.bulk.commit_group         // 将此前未提交的 Store 打包为 1 个 Bulk Async Group
cp.async.bulk.wait_group 0         // 阻塞等待：允许最多 0 个未完成组（即全部完成）
reuse Dsmem                        // 此时可安全覆写 Dsmem
```

**进阶流水技巧**：若 Epilogue 在共享内存中分配了**双缓冲**（`Dsmem[0]` 和 `Dsmem[1]`），则可将 `wait_group 0` 放宽为 `wait_group 1`——只要硬件中**最多只剩 1 个**在途存储组（正在读取另一块缓冲区），当前刚空出来的缓冲区就已经完成读取，可以立即开始写入下一个输出子块，从而把 TMA Store 的写回延迟也完全隐藏起来！

### 6.3 Load 与 Store 同步路径总览

| 对比维度 | TMA Load（GMEM → SMEM） | TMA Store（SMEM → GMEM） |
| :--- | :--- | :--- |
| **等待主体** | 消费者（MMA / Compute Warp） | 生产者（Epilogue / Store Warp） |
| **等待语义** | 目标 SMEM 分块数据是否已全部写完可读 | 源 SMEM 缓冲区是否已全部读完可安全覆写 |
| **核心同步原语** | `mbarrier`（`expect_tx` + `complete-tx` + `try_wait`） | `cp.async.bulk.commit_group` + `cp.async.bulk.wait_group N` |
| **追踪粒度** | 精确到**字节数**（支持多个 TMA Load 汇聚至同一屏障） | 精确到**异步组数**（FIFO 队列语义，允许保留 $N$ 个在途组） |
| **发射前内存可见性** | 硬件自动保证读 GMEM 顺序 | 须先执行 `fence.proxy.async.shared::cta` 确保普通线程对 SMEM 的写入对 TMA 异步代理可见 |

## 7. 将 TMA 接入多阶段流水线与片上 SRAM 预算

TMA 的真正威力在于与 Tensor Core 形成**深度异步生产者-消费者流水线**。以最基础的双阶段（2-Stage）乒乓缓冲为例，需要两套对称屏障：`full_mbar[s]`（通知消费者“槽位 `s` 数据已就绪”）和 `empty_mbar[s]`（通知生产者“槽位 `s` 消费完毕可覆写”）：

```text
时间轴 ──►   t = 0             t = 1             t = 2             t = 3
───────────────────────────────────────────────────────────────────────────────
TMA 引擎   [Fill Stage 0]    [Fill Stage 1]    [Fill Stage 0]    [Fill Stage 1]
                │(full[0])        │(full[1])        │(full[0])        │(full[1])
                ▼                 ▼                 ▼                 ▼
TensorCore    (等待)          [MMA Stage 0]     [MMA Stage 1]     [MMA Stage 0]
                                  │(empty[0])       │(empty[1])
                                  └────► 允许 t=2 覆写 Stage 0
```

推广到 $S$ 阶段（典型 $S = 3 \sim 7$）环形队列时，需要同时平衡两个硬指标：
1. **隐藏主存延迟所需的最小级数**：设单次 MMA 耗时 $T_{\text{mma}}$，HBM/L2 往返延迟 $L_{\text{mem}}$，要完全消除气泡需满足 $(S - 1) \cdot T_{\text{mma}} \ge L_{\text{mem}}$；
2. **SM 片上容量硬上限**：Blackwell 单 SM 仅有 **228 KB Shared Memory**（需容纳 $S$ 份 $A/B$ 分块 + `mbarrier` + Epilogue 缓冲）以及 **256 KB TMEM**（用于存放 FP32 累加器）。

你可以拖动下方交互计算器的滑块，调节 Tile 尺寸、流水线级数 `Stages` 与 2-CTA 协作开关，直接观测单 CTA 的 SMEM/TMEM 容量占用、算术强度（FLOP/B）以及是否触及片上 SRAM 上限：

<div data-widget="blackwell-pipeline"></div>

## 8. 深度推导与自测思考题

{% details 思考题 1：3D TMA 描述符设计、Swizzle 原子计数与 expect_tx 精确计算 %}
**题目**：假设你在全局内存中有一个行主序 `bf16` 矩阵 $A$，全局形状为 `M = 4096, K = 1024`。现在需要用单条 `SWIZZLE_128B` 的 TMA Load 指令搬运一个逻辑大小为 `32 行 × 256 列` 的 `bf16` 分块到共享内存。
1. 为什么不能直接使用 2D `boxDim = [256, 32]`？
2. 请写出合法的 3D `CUtensorMap` 参数：`globalDim`、`globalStrides` 和 `boxDim`。
3. 本次搬运在共享内存中一共包含多少个 `SWIZZLE_128B` 原子？`mbarrier.arrive.expect_tx` 应注册多少字节？

---

**硬件级推导与解答**：
1. **为何 2D 非法**：`bf16` 每元素占 2 字节，256 列对应的最内层行宽为 $256 \times 2 = 512\text{ B}$，远超 `SWIZZLE_128B` 硬件允许的最内层最大宽度 $128\text{ B}$。
2. **合法的 3D 重塑参数**：
   - 将最内层 $K = 1024$ 维按每组 $128\text{ B} / 2\text{ B} = 64$ 个元素拆分为 `col = 64` 和 `group = 1024 / 64 = 16`。
   - `globalDim = [col=64, row=4096, group=16]`（从最内层 dim 0 到最外层 dim 2）。
   - `globalStrides`（不含 dim 0，单位为字节，且均为 16B 的整数倍）：
     - `globalStrides[0]`（沿 `row` 步进 1 行）$= 1024 \times 2 = 2048\text{ B}$；
     - `globalStrides[1]`（沿 `group` 步进 1 组 64 元素）$= 64 \times 2 = 128\text{ B}$。
   - 切片宽度 256 列包含 $256 / 64 = 4$ 个 `group`，因此 `boxDim = [64, 32, 4]`。
3. **原子数与预期字节数**：
   - 每个 `SWIZZLE_128B` 原子覆盖 `8 行 × 128 B`（即 `8 行 × 64 bf16`）。
   - 每个 `group` 有 32 行，包含 $32 / 8 = 4$ 个原子；4 个 `group` 共计 $4 \times 4 = \mathbf{16}$ **个 Swizzle 原子**。
   - 总搬运字节数 $= 64 \times 32 \times 4 \times 2\text{ B} = 32 \times 256 \times 2\text{ B} = \mathbf{16384\text{ bytes}}$（16 KB），故 `expect_tx` 必须注册 **`16384`**。
{% enddetails %}

{% details 思考题 2：不规则矩阵边界下的 OOB Zero-Fill 与 mbarrier 死锁排查 %}
**题目**：在 GEMM 计算中，矩阵 $A$ 的实际全局形状为 `M = 1000, K = 500`（`fp16`），采用 `boxDim = [64, 128]`（即 $B_M = 128, B_K = 64$，每个完整 Tile 占 $128 \times 64 \times 2 = 16384\text{ B}$）。
现在某个 CTA 负责最后一个行块（起始行坐标 $c_m = 896$）与最后一个 $K$ 块（起始列坐标 $c_k = 448$）。
1. 该 Tile 中落在有效全局矩阵范围内的子矩形尺寸是多少？硬件实际需要从 HBM/L2 读取的有效数据约占多少字节？
2. 某工程师为防止多等字节，将最后一个边界 Tile 的 `expect_tx` 动态修改为有效区域的字节数，结果 Kernel 在运行到最后一块时直接卡死（Hang）或报异常。请从 TMA 硬件协议角度解释原因并给出正确写法。

---

**硬件级推导与解答**：
1. **有效范围计算**：
   - 行有效数：$\min(128, 1000 - 896) = 104$ 行（其余 $24$ 行越界）；
   - 列有效数：$\min(64, 500 - 448) = 52$ 列（其余 $12$ 列越界）；
   - 有效数据量：$104 \times 52 \times 2 = 10816\text{ B}$（实际全局内存事务按 16B 扇区对齐读取有效部分，所有完全越界的 24 行和右侧越界元素均**不发往 GMEM**）。
2. **为何动态缩减 `expect_tx` 会引发死锁/状态错乱**：
   - TMA 硬件的 `complete-tx` 扣减量严格等于**写入共享内存的完整 Box 字节数**（即 $128 \times 64 \times 2 = 16384\text{ B}$），其中包含硬件 OOB Zero-Fill 写入 SMEM 的 $5568\text{ B}$ 零填充数据！
   - 若软件只向 `mbarrier` 注册了 `10816 B`，而 TMA 引擎返回 `complete-tx(16384)`，就会导致 `mbarrier` 的无符号待完成字节计数下溢或提前翻转并污染下一 Phase 的计数，引发整个流水线状态机崩溃与死锁。
   - **正确写法**：无论当前 Tile 是否越界，只要复用同一个 `CUtensorMap`，每次 TMA Load 对应的 `expect_tx` **恒为常量 `16384`**，代码完全无需任何边界分支！
{% enddetails %}

{% details 思考题 3：2×4 Cluster Multicast 带宽压缩比与算术强度增益推导 %}
**题目**：在 Blackwell 上启动一个 $C_M \times C_N = 2 \times 4$ 的 Thread Block Cluster（共 8 个 CTA）执行 `fp16` GEMM。每个 CTA 计算 $B_M = 128, B_N = 256, B_K = 64$ 的分块。
1. 分别计算关闭 Multicast（Unicast）与开启 2D Cluster Multicast 时，整个 Cluster 在单次 $K$ 步迭代中消耗的 L2/HBM 读取总字节数。
2. 计算带宽压缩比 $R_{\text{save}}$ 与流量节省百分比，并分析开启 Multicast 后整个 Cluster 的有效算术强度（FLOP/Byte）从多少提升到多少？

---

**硬件级推导与解答**：
1. **单次 $K$ 步流量计算（$e = 2\text{ B}$）**：
   - 单 CTA 的 $A$ Tile 大小：$128 \times 64 \times 2 = 16384\text{ B}$（16 KB）；
   - 单 CTA 的 $B$ Tile 大小：$256 \times 64 \times 2 = 32768\text{ B}$（32 KB）；
   - **Unicast 总流量**：8 个 CTA 各自加载 $16 + 32 = 48\text{ KB}$，总计
     $$V_{\text{unicast}} = 8 \times 48\text{ KB} = \mathbf{384\text{ KB}}$$
   - **2D Multicast 总流量**：
     - 沿 $M$ 维有 $C_M = 2$ 行不同的 $A$ Tile，每块拉取 1 次后组播给同行 4 个 CTA：$2 \times 16\text{ KB} = 32\text{ KB}$；
     - 沿 $N$ 维有 $C_N = 4$ 列不同的 $B$ Tile，每块拉取 1 次后组播给同列 2 个 CTA：$4 \times 32\text{ KB} = 128\text{ KB}$；
     - 总计 $V_{\text{mcast}} = 32 + 128 = \mathbf{160\text{ KB}}$。
2. **压缩比与算术强度提升**：
   - 带宽压缩比：
     $$R_{\text{save}} = \frac{384\text{ KB}}{160\text{ KB}} = \mathbf{2.40\times}, \qquad \text{流量节省} = 1 - \frac{1}{2.40} = \mathbf{58.33\%}$$
     （注意：此处 $B_M \neq B_N$，由于 $B$ Tile 体积是 $A$ 的两倍，沿 $M$ 维只有 2 路复用而 $A$ 有 4 路复用；若将 Cluster 改为 $4 \times 2$，则 $V_{\text{mcast}} = 4\times 16 + 2\times 32 = 128\text{ KB}$，压缩比可进一步提升至 **$3.00\times$**，即省去 **66.7%** 流量！这说明 **Cluster 形状应把更大维度分配给体积更大的操作数复用方向**。）
   - 单步 $K$ 迭代总计算量：
     $$\text{FLOPs} = 8 \times (2 \times 128 \times 256 \times 64) = 33{,}554{,}432\text{ FLOPs}$$
   - **Unicast 算术强度**：$\dfrac{33{,}554{,}432}{384 \times 1024} = \mathbf{85.33\text{ FLOP/B}}$；
   - **2×4 Multicast 算术强度**：$\dfrac{33{,}554{,}432}{160 \times 1024} = \mathbf{204.8\text{ FLOP/B}}$（直接提升 $2.4\times$，使 Kernel 从 L2 带宽受限区间大幅推向 Tensor Core 计算受限屋顶！）。
{% enddetails %}
