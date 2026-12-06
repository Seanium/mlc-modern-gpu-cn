<div class="callout" markdown="1">

**本章概览**

- `tcgen05.mma` 通常从 SMEM 读取 A 和 B，并在 TMEM 中更新 C/D 累加器；随后在 Epilogue 阶段通过 `tcgen05.ld` 将结果搬回寄存器。
- `cta_group::1` 使用当前 CTA，而 `cta_group::2` 使用一对 CTA（CTA pair）。这两种模式采用不同的 TMEM 累加器映射。
- 块缩放（Block-scaled）MMA 还需要位于 TMEM 中的 SFA 与 SFB。在本章讨论的加载路径中，这些缩放因子先进入 SMEM，再通过 `tcgen05.cp` 移入 TMEM，并依据 CTA pair 对 A 和 B 的划分方式进行切分（sharded）或复制（replicated）。

</div>

在第 4 章《跨代 GPU 布局演进》中，我们追踪了矩阵乘累加（MMA）在 Ampere、Hopper 与 Blackwell 三代架构上的数据路径。本章将聚焦于 Blackwell 的 `tcgen05.mma`：单条 MMA 指令如何发射、其累加器如何映射到 TMEM，以及 `cta_group` 如何决定该操作作用于当前 CTA 还是一个 CTA pair。

上一章介绍的 TMA 通常负责将 A 和 B 的分块（tile）异步搬运至 SMEM。本章的讨论从这些分块抵达 SMEM 之后开始。由此出发，我们将剖析 `tcgen05.mma` 如何执行矩阵乘累加、如何将结果写入 TMEM，以及为何块缩放 MMA 需要额外的一条缩放因子通路。

<div style="overflow-x:auto;">
<iframe src="https://mlc.ai/modern-gpu-programming-for-mlsys/demo/tcgen05_intro.html?v=block-units-20260715" title="tcgen05 与 Tensor Memory 交互演示" loading="lazy" style="width:100%; min-width:1100px; height:640px; border:1px solid var(--border, #d0d0d0); border-radius:6px;"></iframe>
</div>

*保持默认的 `M=128` 与 `N=16`，沿 K 维单步推进，观察部分积如何在 TMEM 中累加。你也可以对 A 或 B 进行转置，或修改 N，以对比不同配置下的输入分块、输出分块与指令参数。（若浏览器限制内嵌视图，可直接访问[原版交互演示 ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/tcgen05_intro.html?v=block-units-20260715)。）*

先从默认视图开始。每个单元格代表一个 `16 × 16` 的元素块。因此，尽管输出分块 C 的形状为 `128 × 16`，它在图中显示为一个 8 行 1 列的单元格网格。每次点击 **K iteration**，Tensor Core 都会读取一个 `128 × 16` 的 A 切片（显示为 `8 × 1` 个块）和一个 `16 × 16` 的 B 切片（显示为单个块）。它们的乘积贡献一个 `128 × 16` 的部分结果。

第一次迭代使用 `accum=0`。它不会读取 TMEM 中已有的累加器，而是将当前乘积直接写入 C 分块：

```text
C[0:128, 0:16] =
    A[0:128, k:k+16] × B[k:k+16, 0:16]
```

后续迭代使用 `accum=1`，将每一个新的部分结果累加到 TMEM 中已有的数值上：

```text
C[0:128, 0:16] +=
    A[0:128, k:k+16] × B[k:k+16, 0:16]
```

每一次 K 迭代都更新同一块 `128 × 16` 的 TMEM 区域。只有当最后一次迭代完成后，该区域中才存放着最终的 C 分块。

交互图底部还展示了该 MMA 所使用的描述符与 PTX 指令。下一节将逐一解释其各个字段。

接下来，我们将依次剖析该指令如何发射、`cta_group` 控制了什么，以及累加器如何映射到 TMEM。

## `tcgen05.mma` 的执行方式

`tcgen05.mma` 是 Blackwell 的 Tensor Core 矩阵乘累加指令。它作用于整个矩阵分块，而不是为每个线程分配独立的标量乘累加操作。

与 Ampere 的 `mma.sync` 和 Hopper 的 `wgmma.mma_async` 不同，`tcgen05.mma` 具备**单线程语义（single-thread semantics）**。只需由一个被选举出的线程（elected thread）发射该指令，硬件即会启动完整的分块级 MMA。其余线程无需各自提交同一条指令的副本。

当 A 和 B 均驻留在 SMEM 中且未启用块缩放时，`tcgen05.mma` 的常见形式如下：

```text
tcgen05.mma.cta_group.kind
    [d-tmem], a-desc, b-desc, idesc,
    {disable-output-lane}, enable-input-d {, scale-input-d};
```

其操作数与修饰符的作用如下：

| 字段 | 作用 |
| --- | --- |
| `cta_group` | 选择当前 CTA 或一个 CTA pair 作为该 MMA 使用的硬件资源 |
| `kind` | 选择 A 和 B 的数据类型族 |
| `d-tmem` | 给出 C/D 累加器在 TMEM 中的起始地址 |
| `a-desc`, `b-desc` | 描述 A 和 B 在 SMEM 中的地址与布局 |
| `idesc` | 指定 M、N、K、A/B 与 C/D 的具体数据类型、操作数主序（major modes）及其他指令参数 |
| `disable-output-lane` | 选择不更新的 TMEM lane；默认示例启用了全部 lane |
| `enable-input-d` | 对应交互图中的 `accum`：为 false 时计算 `D=A × B`，为 true 时计算 `D=A × B+D` |
| `scale-input-d` | 可选地在累加前对已有 D 进行缩放；本章示例未使用此项 |

交互图中的默认配置使用了 `cta_group::1.kind::f16`。本书后续的 Kernel 也常在 `.kind::f16` 下通过 `idesc` 选择 `f32` 累加器。这里的 `.kind::f16` 标识了 A 和 B 所属的 16 位浮点类型族，而 `idesc` 则单独决定 A 和 B 具体是 `f16` 还是 `bf16`，以及 C/D 是 `f16` 还是 `f32`。

`cta_group` 并不会改变单线程发射语义；它仅决定该操作使用当前 CTA 还是一个 CTA pair。对应的 CTA 职责分工与 TMEM 映射，以及块缩放形式所需的 SFA、SFB 地址，将在本章后文介绍。

对于此处讨论的 A、B 来自 SMEM 的路径，有两种布局至关重要：

- **SMEM 布局**：决定 Tensor Core 如何解释并读取 A 和 B。
- **TMEM 布局**：决定 C/D 累加器如何映射到 TMEM 的 lane 与 column。

这两种布局分属不同的存储空间。它们的具体映射取决于当前 `tcgen05.mma` 的指令形状、数据类型以及操作数主序。我们将沿用第 3 章《数据布局代数与共享内存 Swizzling》中引入的命名轴（named axes）与 Swizzle 概念来描述它们。

发射 `tcgen05.mma` 只是启动了一个异步操作，并不意味着结果已经抵达 TMEM。同一个线程可以发射一条或多条 MMA 指令，随后执行：

```text
tcgen05.commit
```

以令某个 `mbarrier` 追踪该线程此前发射的异步 `tcgen05` 操作。当硬件完成这些操作时，会通过该屏障发出完成信号。

在 MMA 处于在途（in flight）执行期间，其他 Warp 可以搬运数据或准备后续分块。在消费者通过 `tcgen05.ld` 读取累加器之前，它必须等待对应的 `mbarrier` 并执行：

```text
tcgen05.fence::after_thread_sync
```

以保证完成通知的顺序排在后续 TMEM 访问之前。否则，Epilogue 可能会在累加器仍在更新时读取 TMEM。第 8 章《异步屏障（mbarrier）与生产者-消费者流水线同步》将详细展开这一同步协议。

## TMEM 中的累加器

在 Ampere 和 Hopper 的 PTX 编程模型中，累加器驻留在寄存器中。MMA 结果以寄存器片段（register fragments）的形式分布在参与计算的线程间，Epilogue 可以直接读取并处理这些寄存器。随着累加器分块尺寸增大，这些长生命周期的片段会消耗越来越多寄存器。

Blackwell 将长生命周期累加器移入了 TMEM。TMEM 是一个二维、CTA 作用域（CTA-scoped）的片上存储空间。在 `sm_100a` 架构上，每个 CTA 拥有 128 个 Lane 行和 512 个 Col 列，每个 `(Lane, Col)` 坐标处存放一个 32-bit 单元。`tcgen05.mma` 在 TMEM 中反复更新累加器，而 Epilogue 最终通过 `tcgen05.ld` 将其加载到寄存器中，以执行类型转换、逐元素操作和写回存储。

`tcgen05.ld` 本身也是异步的。在使用其目标寄存器之前，Warp 必须执行 `tcgen05.wait::ld` 以确认此前的 TMEM 加载操作已经完成。

因此，累加器不再在整个主循环期间占用寄存器。相应地，Kernel 必须管理 TMEM 的分配与布局：MMA 必须将每个结果写入正确的 TMEM 坐标，而 Epilogue 必须以匹配的布局将其读回。下一章（第 7 章《TMEM》）将详细讲解 TMEM 的分配、寻址与数据搬运。

## `cta_group` 如何设定操作作用域

使用 `cta_group::1` 时，MMA 仅更新当前 CTA 的 TMEM。我们首先讨论常见的稠密 A（dense-A）路径，即 A 的每个元素均显式存储，且 A 和 B 均通过描述符由 SMEM 提供。部分 `tcgen05.mma` 变体则可以改为从 TMEM 读取 A。

使用 `cta_group::2` 时，MMA 会同时访问一个 CTA pair 中两个 CTA 的 TMEM。一个 CTA pair 由同一个 Cluster 中 `%cluster_ctarank` 仅在最低有效位（LSB）上不同的两个 CTA 组成。其中一个 rank 为偶数，另一个为奇数；下文分别称其为**偶数 CTA（even CTA）**与**奇数 CTA（odd CTA）**。

整个 CTA pair 中只需一个线程发射 `tcgen05.mma`。该线程可以属于 pair 中的任意一个 CTA，但对端 CTA（peer CTA）必须保持活跃。本书后续的 Kernel 通常在偶数 CTA 中选举一个线程来发射 MMA，并使用 `tcgen05.commit` 将先前发射操作的完成状态绑定到某个 `mbarrier` 上。

累加器布局取决于四个选择：`cta_group`、`M` 的大小、A 是稠密还是结构化稀疏（structured sparse），以及指令是普通的 `tcgen05.mma` 还是权重驻留形式 `tcgen05.mma.ws`。选定的布局将每个逻辑坐标 `(m, n)` 映射到 `TLane` 与 `TCol`。

指令描述符（`idesc`）指定了 N。对于此处讨论的 `f16`/`bf16` 路径，`cta_group::1` 支持以 8 为步长、从 8 到 256 的 N；而 `cta_group::2` 支持以 16 为步长、从 16 到 256 的 N。下面四幅图中的符号 N 均代表这些合法取值中的任意一个。图中紫色表示 SMEM 操作数，橙色表示 TMEM 累加器，绿色表示 Tensor Core 的 MMA 路径。

### `cta_group::1`，`M = 128`

这是最直接的情形。单个 CTA 计算一个 128 行的输出分块，而其 TMEM 恰好拥有 128 个 Lane 行。因此，累加器第 `m` 行直接映射到 TMEM 的第 `m` 个 Lane，而 N 沿 TMEM 的列方向延伸。

结果占用 128 个 Lane 行和 N 个 Col 列。该 CTA 从自身的 SMEM 读取 A 和 B，并将完整的累加器分块保存在自身的 TMEM 中。

![`cta_group::1`，`M=128`：逻辑行 m 直接映射到 TMEM 的 Lane m](/assets/images/mma_cg1_m128.svg)

### `cta_group::1`，`M = 64`（非 `.ws`）

沿用上文记号，图中将 MMA 的输出累加器记为 `C`。其逻辑形状为 `M x N`；本节取 `M = 64`，因此 `C` 的形状为 `64 x N`。TMEM 依然有 128 个 Lane 行。本节讨论的是普通的 `tcgen05.mma`，而非权重驻留的 `.ws` 形式，其 TMEM 映射采用 **Layout F**。

Layout F 将 128 条 TMEM lane 划分为四个 32-lane 区域，分别对应硬件数据通路中的 `warp-rank % 4 = 0, 1, 2, 3`。同时，它将 64 个 M 行划分为四组、每组 16 行，并在每个 32-lane 区域内放置一组。由于每组仅包含 16 行，当前分块只使用了每个 32-lane 区域的一半。

设 `a` 为 TMEM 的 lane 对齐偏移（lane alignment），取值为 0 或 16。逻辑行 `m` 的映射公式为：

```text
group        = m // 16
row_in_group = m % 16
TLane        = group * 32 + a + row_in_group
```

当 lane 对齐偏移为 0 时，映射关系为：

```text
rows  0-15  -> lanes   0-15
rows 16-31  -> lanes  32-47
rows 32-47  -> lanes  64-79
rows 48-63  -> lanes 96-111
```

Lanes `16-31`、`48-63`、`80-95` 与 `112-127` 不属于当前分块。

如果 Kernel 需要保留第二个独立的 `M=64` 累加器分块，可以将该分块的 lane 对齐偏移设为 16。它的四个行组便会恰好映射到上面空出的 Lane 位置：

```text
rows  0-15  -> lanes  16-31
rows 16-31  -> lanes  48-63
rows 32-47  -> lanes  80-95
rows 48-63  -> lanes 112-127
```

在图中，橙色条带表示 lane 对齐偏移为 0 的当前分块，而斜线阴影条带表示 lane 对齐偏移为 16 时可用的位置。由于两者的 Lane 位置互不重叠，这两个分块可以共享相同的 TMEM 列。N 仍然沿 TMEM 列方向延伸。

![`cta_group::1`，`M=64`（非 `.ws`）：四个 16 行组采用步长为 32 的 Lane 映射；lane 对齐偏移 0 或 16 选择互补位置](/assets/images/mma_cg1_m64.svg)

### `cta_group::2`，`M = 256`

当 `M = 256` 时，单个 CTA 的 128 个 Lane 行无法容纳完整的 M 维，因此累加器会分布在 CTA pair 的两份 TMEM 分配之中。

偶数 CTA 存储逻辑行 `0-127`，奇数 CTA 存储逻辑行 `128-255`。每个 CTA 使用自身 TMEM 中的 lanes `0-127`，而 N 沿各自对应的全部 TMEM 列方向延伸。

在物理上，这是归属于不同 CTA 的两块独立的 128 行 TMEM 区域；在逻辑上，它们共同组成一个 `256 × N` 的累加器分块。A 和 B 如何在两个 CTA 的 SMEM 之间分布取决于具体 Kernel 的实现，并不属于此处的累加器布局定义。

![`cta_group::2`，`M=256`：M 维在 CTA pair 间连续切分，每个 CTA 各存 128 行](/assets/images/mma_cg2_m256.svg)

### `cta_group::2`，`M = 128`（稠密 A）

对于稠密 A 的 `cta_group::2, M=128`，PTX 对累加器采用 **Layout B**。它首先在 pair 间切分 M 维：偶数 CTA 存储 C 的 `0-63` 行，奇数 CTA 存储 `64-127` 行。

在每个 CTA 内部，其所持有的 64 个 M 行被分为两组、每组 32 行，而 N 被分为低半部与高半部。这两个行组与两个 N 半部形成一个 2×2 映射，落入该 CTA 的四个 32-lane 区域：

| N 范围 | CTA 内局部 M 行 | TMEM lanes |
| --- | --- | --- |
| `0 ... N/2-1` | `0-31` | `0-31` |
| `0 ... N/2-1` | `32-63` | `32-63` |
| `N/2 ... N-1` | `0-31` | `64-95` |
| `N/2 ... N-1` | `32-63` | `96-127` |

令 `m_local = m % 64`，逻辑元素 `C[m, n]` 所在的 CTA 与 TLane 为：

```text
CTA   = even,  if m < 64
        odd,   if m >= 64

TLane = m_local,       if n < N/2
        64 + m_local,  if n >= N/2
```

例如，当 `N=16` 时，`C[10, 3]` 位于偶数 CTA 的 TLane 10；`C[10, 11]` 同样位于偶数 CTA，但由于它属于 N 的高半部，因此映射到 TLane 74。

上述为稠密 A 对应的 Layout B。若采用结构化稀疏 A，`cta_group::2, M=128` 会改用 **Layout C**，因而上述映射不再适用。

![`cta_group::2`，`M=128`（稠密 A）：每个 CTA 存储 64 个 M 行，N 的两个半部分别映射到 Lane 轴的低半部与高半部](/assets/images/mma_cg2_m128.svg)

这四种布局明确规定了 `tcgen05.mma` 将每个累加器元素写入哪一个 CTA 以及哪一个 TMEM 坐标。后续的 `tcgen05.ld` 必须采用兼容的 TMEM 地址与加载形状，才能重建出原始的逻辑 C 分块。

## 块缩放 MMA

前文已经介绍过两种具体的块缩放格式：MXFP8 与 NVFP4。第 3 章《数据布局代数与共享内存 Swizzling》解释了块缩放机制，并推导了 SFA 与 SFB 在 TMEM 中的打包与跨 Warp 复制布局；第 4 章《跨代 GPU 布局演进》进一步追踪了 `tcgen05.cp` 数据通路，并说明了 `scale_vec` 如何选择字节。这里不再重复这些细节，而是聚焦于缩放因子在一个 CTA pair 中的存放位置。

我们需要把握两组对应关系：`SFA(M, SFK)` 为 A 的每一行提供缩放因子，而 `SFB(N, SFK)` 为 B 的每一列提供缩放因子。块缩放 `tcgen05.mma` 从 TMEM 读取这些缩放因子，同时继续从 SMEM 读取 A 和 B：

```text
A, B:     global memory -> SMEM -> tcgen05.mma
SFA, SFB: global memory -> SMEM -> tcgen05.cp -> TMEM -> tcgen05.mma
```

### 在两个 CTA 之间放置缩放因子

对于输出坐标 `(m, n)`，A 使用 `SFA[m, sfk]`，B 使用 `SFB[n, sfk]`。因此，缩放因子在 CTA pair 中的放置方式紧随 M 和 N 的划分。

考虑图中所示的 `M=256` MMA。偶数 CTA 计算 C 的 `0-127` 行，奇数 CTA 计算 `128-255` 行。每一侧只需要其所负责 A 行对应的 SFA 条目：

```text
even CTA: SFA[0:128,   :]
odd CTA:  SFA[128:256, :]
```

图中采用了一种常见的实现：每个 CTA 仅将 B 的一半 N 列搬入本地 SMEM，而协同 MMA 会消费完整的 B 分块。因此，覆盖完整 N 维的 SFB 条目必须在两个 CTA 中均可访问：

```text
SFB[0:N, :]
```

一种常见做法是先将 SFB 组播（multicast）到 CTA pair 的两份 SMEM 分配中，再通过一条 `tcgen05.cp.cta_group::2` 操作，将数据从每个 CTA 的本地 SMEM 复制到各自的本地 TMEM 中。

在每个 CTA 内部还存在第二级复制。对于 SFA 与 SFB，`tcgen05.cp.32x128b.warpx4` 都会将打包好的 32-lane 基础布局复制到全部四个 32-lane TMEM 分区：`TLane 0-31`、`32-63`、`64-95` 与 `96-127`。

因此，图中展示了沿 M 维切分的 SFA，以及在每个 CTA 中完整保存一份副本的 SFB。而在每个 CTA 内部，这两种缩放因子布局又进一步复制到全部四个 32-lane 分区中。

![块缩放 MMA 的数据放置：A 与 B 打包存放在 SMEM 中；SFA、SFB 与 C 驻留在 TMEM 中；SFA 沿 M 维切分，而 SFB 组播到整个 CTA pair](/assets/images/mma_block_scaled.svg)

## 在 `tcgen05` 指令之间交接数据

尽管仅由单个线程发射 `tcgen05.mma`，该指令执行的却是分块级的协同计算。`cta_group` 决定了它使用当前 CTA 还是一个 CTA pair 的 SMEM 与 TMEM 资源；对应的 TMEM 布局进而决定了接收每个累加器元素的 CTA 与 `TLane`/`TCol` 坐标。在本文所讨论的块缩放路径中，SFA 和 SFB 先通过 `tcgen05.cp` 移入 TMEM，并依照 A 与 B 在 CTA pair 间的划分方式进行切分或复制。

串联 `tcgen05.cp`、`tcgen05.mma` 与 `tcgen05.ld` 等异步指令必须同时满足三个条件：操作必须面向正确的 CTA 或 CTA pair；生产者的输出布局必须与消费者期望的布局相匹配；消费者在访问数据前必须使用对应的完成通知与内存定序机制。只要其中任一条件不满足，硬件就可能按错误的 TMEM 坐标解释数据，或读到仍在更新中的未就绪结果。

因此，掌握 `tcgen05` 的关键在于始终追问三个问题：这条指令使用了哪些 CTA 的资源？它将数据映射到了哪里？以及下一阶段在何时才能安全地消费其结果？
