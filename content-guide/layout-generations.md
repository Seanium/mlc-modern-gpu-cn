<div class="callout" markdown="1">
**精学导读：一条贯穿三代 GPU 的硬件主线**

数学上，Ampere、Hopper 与 Blackwell 执行的都是同一个矩阵乘累加公式 $D = AB + C$；但在物理硬件上，三代架构围绕**“如何给吞吐量暴涨的 Tensor Core 持续喂数，同时压低寄存器文件（RF）压力”**这一核心矛盾，完成了一次彻底的数据通路重塑：

- **Ampere（`sm_80`）**：`mma.sync` 全部面向**寄存器**——A、B、C 由单个 Warp（32 线程）的寄存器片段（Register Fragment）输入，D 写回寄存器；依赖 `ldmatrix` + 手写 XOR Swizzle 衔接 SMEM 与 RF。
- **Hopper（`sm_90`）**：`wgmma.mma_async` 升级到 Warpgroup（128 线程），通过 64 位**矩阵描述符（Matrix Descriptor）**直接从 SMEM 消费 B（以及 SS 模式下的 A），彻底卸下 SMEM→RF 的 `ldmatrix` 搬运负担；但累加器 C/D 依然占据大量线程寄存器。
- **Blackwell（`sm_100`）**：`tcgen05.mma` 保留 SMEM 描述符输入通路，并将累加器 C/D 与块缩放因子（Scale Factor）迁入独立的**张量内存（TMEM）**；寄存器片段退守到 TMEM 与 Epilogue 交界处，通过异步 `tcgen05.ld` 按需读取。
</div>

## 物理现实：Tensor Core 布局的“三重硬约束”

线性代数公式

$$
D = AB + C
$$

隐藏了全部硬件细节：矩阵驻留在哪一级存储、元素按什么字节序排布、哪个硬件单元读取哪一个字节。然而 Tensor Core 指令并不具备动态查表能力——它们严格按照固化在微架构中的地址解释规则去消费寄存器槽位、共享内存偏移和 TMEM 坐标。只要有一个元素的物理坐标与指令预期错位，Tensor Core 就会把它当作另一个矩阵元素参与乘加，直接导致静默数值错误。

因此，工程上任何一个高性能 Tensor Core 内核的布局设计，都必须同时满足三项约束：

| 约束层级 | 针对存储层次 | 硬件目标 | 违背后果 |
|---|---|---|---|
| **约束 1：访存合并（Coalescing）** | 全局内存（GMEM） | 单个 Warp 的访存请求合并为尽可能少、连续对齐的内存事务 | 带宽利用率断崖式下跌 |
| **约束 2：无 Bank 冲突（Bank-Conflict-Free）** | 共享内存（SMEM） | 同一周期内并发访问分散到不同 4 字节 Bank | 串行化重放（如 8 路冲突导致 8 倍延迟） |
| **约束 3：指令布局契约（MMA Layout Contract）** | RF / SMEM / TMEM | 每个元素精准落入 MMA 指令硬编码的物理槽位/描述符视图 | **计算结果直接错误**（或被迫插入昂贵重排指令） |

本章沿用前一章“数据布局”引入的形式化布局记法（`S[shape : stride]` 与 `R[shape : stride]`），围绕三个统一问题剖析三代架构的演进：**输入从哪来？累加器放哪去？内核如何向硬件描述布局？**

```text
[Ampere  sm_80 ]  GMEM ──(LDG/cp.async)──▶ SMEM ──(ldmatrix)────▶ RF(A,B) ──▶ mma.sync ──▶ RF(C/D) ──(STG)──▶ GMEM
[Hopper  sm_90 ]  GMEM ──(TMA + Swizzle)─▶ SMEM ──(Descriptor)──────────▶ wgmma.mma_async ──▶ RF(C/D) ──▶ GMEM
                                           RF(A, RS模式可选) ─────────────▲
[Blackwell sm_100] GMEM ─(TMA + Swizzle)─▶ SMEM ──(Descriptor)──────────▶ tcgen05.mma ──▶ TMEM(C/D) ─(tcgen05.ld)─▶ RF ─▶ GMEM
                  GMEM ─(TMA)─▶ SMEM ─(tcgen05.cp)─▶ TMEM(SFA,SFB) ──────▲
```

---

## 第一代范式（Ampere）：操作数与累加器全面驻留寄存器

Ampere 的主力 Tensor Core 指令族为 `mma.sync.aligned.m16n8k*`。其最鲜明的硬件特征是**全寄存器接口**：A、B、C 三个输入与 D 输出全部以寄存器片段形式分散存储在单个 Warp 的 32 个线程中。

标准的高性能数据通路如下：

```text
SMEM --ldmatrix--> registers
registers --mma.sync--> registers
registers --ordinary store--> SMEM or GMEM
```

需要注意的是，在 `mma.sync` 发射执行的那一拍，硬件只检验 32 个线程的寄存器状态，并不关心这些数据是如何装填进去的——`ldmatrix` 只是最高效的专用搬运指令；使用普通加载指令配合寄存器洗牌（shuffle）构造出相同的寄存器分布，在语义上完全等价。

### `mma.sync.aligned.m16n8k16` 坐标代数与位级推导

以行主序 A、列主序 B、输入 `fp16`/`bf16`、累加 `fp32` 的 `mma.sync.aligned.m16n8k16` 为例，单个 Warp 协同完成：

$$
D_{16\times8}=A_{16\times16}B_{16\times8}+C_{16\times8}.
$$

每个线程的 Lane ID $l \in \{0, 1, \dots, 31\}$ 是一个 5 位二进制数 $b_4 b_3 b_2 b_1 b_0$。PTX 规范将其拆分为高 3 位的**组号 $g$** 和低 2 位的**组内位置 $t$**：

$$
g = l \mathbin{//} 4 = (l \gg 2) \in \{0,\dots,7\}, \qquad
t = l \bmod 4 = (l \mathbin{\&} 3) \in \{0,1,2,3\}.
$$

![mma.sync.m16n8k16 的 C/D 寄存器片段映射：每 4 个 Lane 组成一组，每个 Lane 在两行中各持有一对相邻列](/assets/images/mma_m16n8k16_fragment_en.svg)

观察上图，C/D 的 `16x8` 映射规律极其规整：
1. **按行分组**：32 个 Lane 分为 8 组（$g=0\dots7$），第 $g$ 组同时掌管上半块的第 $g$ 行与下半块的第 $g+8$ 行（图中以相同底色相连）。
2. **按列切分**：同组 4 个线程（$t=0\dots3$）把 8 列分成 4 对相邻列，位置 $t$ 持有第 $2t$ 列与第 $2t+1$ 列。

因此，Lane $l$ 持有的 4 个 `fp32` 累加器坐标为：

$$
(g, 2t),\qquad (g, 2t+1),\qquad (g+8, 2t),\qquad (g+8, 2t+1).
$$

以图中黑框高亮的 **Lane 5**（二进制 `001_01`）为例：$g = 5 \mathbin{//} 4 = 1$，$t = 5 \bmod 4 = 1$，立即得出其负责的四个 C/D 元素为：

$$
(1, 2),\quad (1, 3),\quad (9, 2),\quad (9, 3).
$$

同样基于 $(g, t)$，我们可以把 A、B、C/D 三个矩阵在单个 Lane 中的寄存器布局汇总为一张完整的硬件映射表：

| 矩阵 | 形状 & 数据类型 | 单 Lane 元素数 | 单 Lane 32 位寄存器数 | 寄存器到矩阵坐标的映射规则 |
|---|---|---|---|---|
| **A** | $16\times 16$，`fp16`/`bf16`（行主序） | 8 个（两两打包） | 4 个（`r0`–`r3`） | `r0`: $(g, 2t+\{0,1\})$，`r1`: $(g+8, 2t+\{0,1\})$<br>`r2`: $(g, 2t+\{8,9\})$，`r3`: $(g+8, 2t+\{8,9\})$ |
| **B** | $16\times 8$，`fp16`/`bf16`（列主序） | 4 个（两两打包） | 2 个（`r0`–`r1`） | `r0`: $(2t+\{0,1\}, g)$<br>`r1`: $(2t+\{8,9\}, g)$ |
| **C / D** | $16\times 8$，`fp32` | 4 个（每元素 1 个寄存器） | 4 个（`r0`–`r3`） | `r0`: $(g, 2t)$，`r1`: $(g, 2t+1)$<br>`r2`: $(g+8, 2t)$，`r3`: $(g+8, 2t+1)$ |

<div class="callout" markdown="1">
**为什么 A、B、C 复用同一套 $(g, t)$ 坐标拆分？**

仔细观察上表：对于矩阵 A，每个 Lane 在两个 M 坐标（$g$ 与 $g+8$）上，分别持有 K 维度的前半段 $2t+\{0,1\}$ 与后半段 $2t+\{8,9\}$；对于矩阵 B，组号 $g$ 转为决定列号 $n$，而 $t$ 与寄存器号共同索引同样的 K 维度切分 $2t+\{0,1\}$ 与 $2t+\{8,9\}$。这意味着整个 `16x8x16` 矩阵乘法被自然分解为多个 `8x8` 子原子块，硬件内部只需在固定 4 线程小组内做局部交叉路由即可完成乘加归约，极大简化了 Tensor Core 内部数据总线布线。
</div>

#### 用 TIRx 布局记法精确表达 `8x8` 原子

C/D 的前 8 行构成一个标准的 `8x8` 局部原子模式，用前一章的记法可写作：

```text
S[(8, 4, 2) : (4@laneid, 1@laneid, 1@reg)]
```

其三维逻辑坐标与物理索引的转换关系为：

```text
# 逻辑坐标语义
(row, column_pair, element_in_pair)

# 从二维矩阵坐标 (row, col) 映射到原子坐标
(row, col // 2, col % 2)

# 由步长 (4@laneid, 1@laneid, 1@reg) 展开的物理寻址公式
lane_id = row * 4 + col // 2
slot    = col % 2
```

代入 Lane 5 的两个上半块元素 `(1, 2)` 与 `(1, 3)` 验证：
- 坐标 `(1, 2)` $\to$ 原子坐标 `(1, 1, 0)` $\to$ `lane_id = 1*4 + 1 = 5`，`slot = 0`。
- 坐标 `(1, 3)` $\to$ 原子坐标 `(1, 1, 1)` $\to$ `lane_id = 1*4 + 1 = 5`，`slot = 1`。

完整的 `16x8` C/D 片段在 M 维度上堆叠了两个这样的 `8x8` 原子（即把 `row` 再外扩一层长度为 2、步长为 `2@reg` 的维度）。这里的 `8x8` 原子是布局描述上的模块化积木，硬件执行时仍然是一条完整的 `mma.m16n8k16` 指令。

### `ldmatrix`：解耦“地址提供”与“数据接收”

为了将 SMEM 中的分块零额外开销地装入上述 `8x8` 寄存器片段，Ampere 提供了 Warp 协同指令 `ldmatrix`：

```text
ldmatrix.sync.aligned.m8n8.x1.shared.b16
ldmatrix.sync.aligned.m8n8.x2.shared.b16
ldmatrix.sync.aligned.m8n8.x4.shared.b16
```

理解 `ldmatrix` 最核心的要点是**双角色分离**：

1. **地址提供者（Address Provider）**：`.x1`、`.x2`、`.x4` 分别加载 1、2、4 个 `8x8` 矩阵（每个元素 16 位）。第 `m` 个矩阵的第 `r` 行首地址由 Lane `m*8 + r` 提供：
   - `.x1`：仅 Lane `0–7` 的地址指针有效（其余 Lane 指针被忽略）。
   - `.x2`：Lane `0–15` 提供 2 个矩阵共 16 个行基址。
   - `.x4`：全部 32 个 Lane 提供 4 个矩阵共 32 个行基址（正好一次填满 `mma.m16n8k16` 所需的全部 4 个 A 寄存器！）。
2. **数据接收者（Data Receiver）**：无论哪种变体，加载出来的每个 `8x8` 矩阵（共 64 个 `b16` 元素）都会**均匀分发给全部 32 个线程**。每个 Lane $l$ 接收 2 个相邻 `fp16` 元素并打包入 1 个 32 位寄存器：

```text
row  = l // 4
cols = 2 * (l % 4), 2 * (l % 4) + 1
```

例如第 0 行的 8 个元素依次分发给 Lane 0–3（Lane 0 拿第 0–1 列，Lane 1 拿第 2–3 列，依此类推）。若指令附加 `.trans` 限定符，硬件会在搬运途中顺便完成 `8x8` 块内转置，直接以列主序装入寄存器片段（这正是 `mma.m16n8k16` 加载 B 矩阵的常见手法）。

![ldmatrix 将 8x8 共享内存分块加载为 Warp 寄存器片段；反向的 stmatrix 路径从 Hopper sm_90 及后续架构开始提供](/assets/images/ldstmatrix.svg)

图中反向箭头标注的 `stmatrix` 是 Hopper（`sm_90`）新增的对称指令，用于把寄存器片段直接存回共享内存；在 Ampere 上则没有 `stmatrix`，尾声写回必须依靠普通逐线程存储指令配合 Warp Shuffle 或局部重排完成。

### 共享内存 Bank 冲突与 XOR Swizzle 的数学必然性

在 Ampere 的 SMEM 暂存环节中，写入与读取存在天然的访问方向冲突：
- **写入端**（GMEM $\to$ SMEM）：线程沿行方向写入连续元素，天然分散在不同 Bank。
- **读取端**（`ldmatrix`）：指令一次取 8 行地址并发读取 8 行中的对应列元素，属于**跨行访问**。

以 `(8, 64)` 的 `float16` 分块为例做一次精确的 Bank 编号计算：
- 每行元素占 $64 \times 2 = 128\text{ 字节}$。
- GPU 共享内存共有 32 个 4 字节宽的 Bank，一整轮 Bank 循环恰好覆盖 $32 \times 4 = 128\text{ 字节}$。
- 于是第 $r$ 行、第 $c$ 个 4 字节字（含 2 个 `fp16`）所在的 Bank 编号为：

$$
\text{bank}(r, c) = \left(\frac{r \times 128 + 4c}{4}\right) \bmod 32 = (32r + c) \bmod 32 = c \bmod 32.
$$

结果与行号 $r$ 完全无关！当 `ldmatrix` 同时读取第 $0 \dots 7$ 行的第 0 列（$c=0$）时，8 个访问请求全部命中 **Bank 0**，触发严重的 **8 路 Bank 冲突（8-way conflict）**。

解决办法是前一章推导的 **XOR Swizzle**：对物理列块索引施加按行异或变换（例如以 16 字节为单位，`phys_col_chunk = col_chunk ^ row`）。由于同一行内 `row` 为常数，异或是双射置换，连续行写入依然零冲突覆盖不同 Bank；而当 `ldmatrix` 固定逻辑列 `col_chunk` 跨 8 行读取时，`row` 遍历 `0..7` 将物理列块打散到 8 个不同的 16 字节段（对应完全不重叠的 Bank 集合），8 路冲突瞬间清零。

![在普通行主序分块中，行写入分散在各个 Bank 上，但列读取会全部撞在同一个 Bank 上；XOR Swizzle 在不牺牲合并行写入的前提下，将列读取均匀打散到不同 Bank](/assets/images/swizzle_conflict.svg)

---

## 第二代范式（Hopper）：WGMMA 与共享内存描述符直读

在 Ampere 上，随着 Tensor Core 算力飙升，每个周期需要吞吐海量 A/B 数据，如果仍然全部经由 `ldmatrix` 中转到寄存器文件，不仅浪费宝贵的寄存器容量，还会打满 RF 读端口带宽。Hopper 为此做出了架构级跃迁。

### Warpgroup 协同与 SS / RS 两种模式

Hopper 将单条 MMA 指令的协同范围从 1 个 Warp（32 线程）扩大为 1 个 **Warpgroup**（4 个连续 Warp，共 128 个线程），执行异步指令 `wgmma.mma_async`。

输入路径被彻底重构：操作数 **B 始终通过矩阵描述符直接从 SMEM 读取**；操作数 **A 可以来自 SMEM（SS 模式），也可以来自寄存器（RS 模式）**：

```text
SS: A from SMEM, B from SMEM -> wgmma -> register accumulator
RS: A from registers, B from SMEM -> wgmma -> register accumulator
```

- **SS 模式**（GEMM 主流路径）：A、B 均不经过 `ldmatrix`、不占用输入寄存器，Tensor Core 直接从 SMEM 取数，极大释放了寄存器空间并消除 RF 读带宽瓶颈。
- **RS 模式**（如 FlashAttention 中第二阶段 $P \times V$）：当 A 本身是前一步刚在寄存器中算完的中间结果（如 Softmax 后的概率矩阵 $P$）时，无需绕道写回 SMEM，直接从寄存器送入 WGMMA。

### 64-bit 矩阵描述符（Matrix Descriptor）深度解析

既然 Tensor Core 要直接去 SMEM 取数，内核就必须把共享内存里的物理布局压缩进一个 **64 位寄存器值**——即**矩阵描述符**，作为寻址配方传给 `wgmma.mma_async`：

| 描述符字段 | 编码单位 / 含义 | 硬件作用 |
|---|---|---|
| `matrix start address` | 16 字节为单位（实际地址右移 4 位） | 指向该矩阵分块在 SMEM 中的起始字节 |
| `leading dimension byte offset` (`ldo`) | 16 字节为单位 | 沿主维度（leading dimension）跳到下一个数据组的字节偏移 |
| `stride dimension byte offset` (`sdo`) | 16 字节为单位 | 沿步长维度（stride dimension）跳到下一个数据组的字节偏移 |
| `matrix base offset` | Swizzle 周期内对齐偏移 | 标定矩阵起点在重复 Swizzle 模式中的相对位置；对齐到模式边界时为 `0` |
| `swizzle mode` | 枚举：None / 32B / 64B / 128B | 指定硬件自动解 Swizzle 时使用的原子宽度与 XOR 置换规则 |

<div class="callout" markdown="1">
**工程易错点：K-major Swizzle 模式下的 `ldo` 与 `sdo`**

三个地址/偏移字段均以 **16 字节**为编码粒度（例如编码值 `1` 代表 `16` 字节，编码值 `64` 代表 `1024` 字节）。具体哪一个矩阵维度对应 leading 还是 stride，由 **major mode（K-major 或 MN-major）** 与 **swizzle mode** 共同决定：
- 在带 Swizzle 的 **K-major** 布局下，K 方向紧贴原子内部固定排布，因此 `ldo` 取固定编码 **`1`**；
- 沿 M（或 N）方向每跨越一个 **8 行数据组**，硬件使用 `sdo` 计算下一个 8 行组的起始偏移；
- 定位到目标 8 行原子后，硬件直接按 `swizzle mode` 内置的 XOR 规则还原字节地址，内核**再也不用像 Ampere 那样手写每次访存的异或地址逻辑**。
</div>

下图直观展示了 K-major 128 字节 Swizzle 的定位流程：K 水平展开、M 垂直展开，每个彩色块是一个 8 行 $\times$ 128 字节（总计 1024 字节）的 Swizzle 原子。左上角黑点为 `start_address`，沿 K 方向由固定原子布局决定（`ldo = 1`），沿 M 方向每下移 8 行则累加一次 `sdo` 进入下一个 8 行组，组内精确字节由 128B XOR 置换自动解码。

![对于 K-major 128 字节 Swizzle，矩阵描述符使用起始地址和 `sdo` 定位 8 行数据组；再由固定的原子布局与 XOR Swizzle 确定内部字节位置](/assets/images/wgmma_descriptor_kmajor.svg)

**TMA 与 WGMMA 的布局契约**：TMA（负责 GMEM $\to$ SMEM 写入）和 WGMMA（负责 SMEM $\to$ Tensor Core 读取）使用的是各自独立的描述符结构，但二者必须描述**完全一致的物理排布**。如果 TMA 写入时指定了 128B Swizzle，WGMMA 描述符也必须配置为 128B Swizzle 且 `matrix base offset` 匹配；任何不匹配都不会触发硬件报错，只会让 Tensor Core 默默读入错乱的字节。

### Hopper 的遗留瓶颈：累加器仍困于寄存器

虽然 WGMMA 解放了输入端，但累加器 C/D 依然静态分布在整个 Warpgroup 128 个线程的寄存器文件中，指令形状与累加数据类型决定了每个线程必须长期持有的累加器寄存器数（在大型 Tile 如 `M=64, N=256, fp32` 下，每线程仅累加器就要消耗 128 个 32 位寄存器！）。

这也使得 Hopper 内核必须同时维护**两套异构布局表示**：
1. **矩阵描述符**：描述位于 SMEM 中的 B 与 SS 模式的 A；
2. **逐线程寄存器片段**：描述 RS 模式的 A 以及全部 C/D 累加器（供 Epilogue 消费）。

---

## 第三代范式（Blackwell）：累加器与缩放因子全面入驻 TMEM

Blackwell（`sm_100`）进一步回答了 Hopper 留下的终极问题：既然 MMA 吞吐继续翻倍、累加器体积已令寄存器文件不堪重负，为什么不给 Tensor Core 单独配一块专属片上存储？答案就是 **Tensor Memory（TMEM）**。

### `tcgen05.mma` 与 TMEM 异步数据通路

Blackwell 保留了 Hopper 基于描述符的 SMEM 输入通路：`tcgen05.mma` 继续通过描述符从 SMEM 读取 A 和 B（部分模式也允许 A 直接来自 TMEM）。决定性的架构变革在于**累加器 C/D 彻底迁出线程寄存器、驻留在 TMEM 中**：

```text
A/B in SMEM --tcgen05.mma--> C/D in TMEM
C/D in TMEM --tcgen05.ld--> register fragment --store--> GMEM
```

完整同步时序必须严格遵循**两段式异步屏障**：
1. 发射异步的 `tcgen05.mma`；
2. 等待 MMA 完成（例如通过 `mbarrier` / commit 机制确认 TMEM 中的累加器已就绪）；
3. 尾声阶段发射异步的 `tcgen05.ld`，将 TMEM 中的结果搬回线程寄存器片段；
4. 执行 `tcgen05.wait::ld` 确保寄存器数据落地，再执行尾声计算与全局内存写回。

其中最核心的布局约束是**读写坐标一致性**：`tcgen05.mma` 将元素 $(m, n)$ 写入到哪一个 `(TLane, TCol)` 坐标，尾声的 `tcgen05.ld` 就必须采用匹配的形状与坐标把该元素读入对应的线程寄存器。

### 块缩放 MMA（Block-Scaled MMA）与双通道数据流

对于低精度块缩放格式（如 MXFP8 / NVFP4），Blackwell 引入了块缩放 MMA，需要额外输入两张缩放因子矩阵：

```text
SFA(M, SFK)   # SFA[m, sfk] 缩放 A 的第 m 行、第 sfk 个 K 缩放块
SFB(N, SFK)   # SFB[n, sfk] 缩放 B 的第 n 列、第 sfk 个 K 缩放块
```

> **记法对照提醒**：本书沿用前一章的逻辑索引顺序 `SFB(N, SFK)`（行索引对应输出列 $n$，列索引对应 K 缩放块 `sfk`）；而在 NVIDIA PTX 官方文档表格中，同一个 B 侧缩放矩阵写作 `SFB[sfk, n]`，形状记为 `SFB_M x N`。二者描述的是同一组数学量，阅读 PTX 手册时需注意转置记法差异。

因为 TMA 只能把数据从 GMEM 搬到 SMEM，而 `tcgen05.mma` 要求缩放因子必须位于 TMEM，所以 A/B 与 SFA/SFB 走出了两条并行的搬运通道——缩放因子多了一步 `tcgen05.cp`：

```text
A, B:     GMEM --TMA--> SMEM --tcgen05.mma--> Tensor Core
SFA, SFB: GMEM --TMA--> SMEM --tcgen05.cp--> TMEM --tcgen05.mma--> Tensor Core
```

### 完整推导：`tcgen05.cp` 如何把缩放因子写入 TMEM

衔接前一章“在 TMEM 中跨 Warp 广播缩放因子”以 `M=128, SFK=4` 推导出的完整布局：

```text
S[(4, 32, 4) : (4@TCol, 1@TLane, 1@TCol)]
+ R[4 : 32@TLane]
```

我们把这一布局公式拆成**基础打包层 `S[...]`** 与**跨 Warp 多播层 `R[...]`** 两步彻底展开：

1. **逻辑坐标拆解**：将 $M = 128$ 行拆为 4 个 32 行分组，即 $m = 32 \cdot \text{Mgroup} + \text{lane}$，其中 $\text{Mgroup} \in \{0,1,2,3\}$，$\text{lane} \in \{0,\dots,31\}$，缩放块索引 $\text{sfk} \in \{0,1,2,3\}$。
2. **8-bit 逻辑 TCol 到 32-bit 硬件 TCol 的映射**：在带类型的 TIRx 布局中，`@TCol` 步长按缓冲区元素（此处为 8-bit 缩放因子）计量。代入步长 `(4@TCol, 1@TLane, 1@TCol)` 得：

$$
\text{logical\_TCol} = 4 \cdot \text{Mgroup} + \text{sfk}, \qquad \text{base\_TLane} = \text{lane}.
$$

由于每个硬件 TMEM 列单元（`hardware_TCol`）宽度为 **32 位（4 字节）**，恰好打包 4 个连续的 8-bit 缩放因子，因此物理硬件位置为：

$$
\text{hardware\_TCol} = (4 \cdot \text{Mgroup} + \text{sfk}) \mathbin{//} 4 = \text{Mgroup},
$$
$$
\text{byte\_in\_word} = (4 \cdot \text{Mgroup} + \text{sfk}) \bmod 4 = \text{sfk}.
$$

也就是说，同一个 `Mgroup` 的 4 个 K 缩放因子恰好紧凑打包进同一个 32 位硬件 TCol 字的 4 个字节里！
3. **跨 Warp 窗口多播（`R[4 : 32@TLane]`）**：`tcgen05.cp` 的 `.32x128b.warpx4` 变体将上述 32-Lane 基础分块同时多播写入到 TMEM 的 4 个 32-Lane 窗口中：

$$
\text{TLane}_w = \text{lane} + 32 \cdot w, \qquad w \in \{0, 1, 2, 3\}.
$$

### `scale_vec` 字内复制与三层复用辨析

进入 TMEM 之后，在每一个 **32 位 TMEM 字（4 字节）内部**还存在一层独立的布局规则，由指令限定符 `scale_vec` 控制：

```text
scale_vec::1X: [SF0, SF0, SF0, SF0]
scale_vec::2X: [SF0, SF1, SF0, SF1]
scale_vec::4X: [SF0, SF1, SF2, SF3]
```

`tcgen05.mma` 通过指令参数 `SFA_ID` / `SFB_ID` 选择字内的哪一份副本生效：

| `scale_vec` 模式 | 32 位字内字节排布 | 逻辑缩放因子数 | 合法的 `SFA_ID` / `SFB_ID` | 选择含义 |
|---|---|---|---|---|
| `scale_vec::1X` | `[SF0, SF0, SF0, SF0]` | 1 个（重复 4 次） | `0, 1, 2, 3` | 选择对应字节偏移 0/1/2/3 |
| `scale_vec::2X` | `[SF0, SF1, SF0, SF1]` | 2 个（重复 2 次） | `0` 或 `2` | `0` 选低半字（bytes 0–1），`2` 选高半字（bytes 2–3） |
| `scale_vec::4X` | `[SF0, SF1, SF2, SF3]` | 4 个（全不重复） | 仅 `0` | 全部 4 字节同时参与 4 个 K 块缩放 |

![`scale_vec` 打包方式：1X 将单个缩放因子在 4 个字节内重复，2X 重复一对缩放因子，4X 则存放四个不同的 K 块缩放因子](/assets/images/sf_scale_vec.svg)

<div class="callout" markdown="1">
**务必区分三个完全独立的“复用/复制”概念**

初学 Blackwell 块缩放 MMA 时，极易把以下三件事混为一谈：
1. **字内字节复制（`scale_vec::{1X,2X,4X}`）**：发生在单个 **32 位 TMEM 字内部**，用冗余字节填满 4 字节字并由 `SFA_ID`/`SFB_ID` 索引。
2. **跨 Lane 窗口多播（`R[4 : 32@TLane]`）**：发生在 TMEM 的 **128 条 Lane 之间**，由 `tcgen05.cp.32x128b.warpx4` 将同一份 32-Lane 缩放分块复制到 4 个 32-Lane 窗口。
3. **K 块内数学广播（Mathematical Reuse）**：发生在**乘加计算语义层面**——单个缩放因子对同一个缩放块内的全部 K 个矩阵元素（如 16 或 32 个元素）统一生效。
</div>

---

## 三代架构数据布局全景演进对比

### 核心数据通路与硬件特性演进表

| 对比维度 | Ampere（`sm_80`） | Hopper（`sm_90`） | Blackwell（`sm_100`） |
|---|---|---|---|
| **主力 MMA 指令** | `mma.sync.aligned.m16n8k*` | `wgmma.mma_async` | `tcgen05.mma` |
| **执行协同粒度** | 1 Warp（32 线程，同步） | 1 Warpgroup（4 Warps = 128 线程，异步） | 单线程/单 CTA 或 2-CTA 协同发射（异步，操作独立 TMEM） |
| **A 操作数来源** | 寄存器片段（RF） | SMEM（SS 模式）或 RF（RS 模式） | 主要 SMEM；部分模式支持 TMEM |
| **B 操作数来源** | 寄存器片段（RF） | 始终 SMEM | 主要 SMEM |
| **累加器 C/D 载体** | 逐线程寄存器片段（RF） | 逐线程寄存器片段（RF） | **独立张量内存（TMEM）** |
| **块缩放因子载体** | 不适用 | 不适用 | **TMEM**（经 TMA $\to$ SMEM $\to$ `tcgen05.cp` 写入） |
| **SMEM $\to$ MMA 衔接指令** | `ldmatrix.sync.aligned.m8n8.x{1,2,4}` | 无（WGMMA 通过 64-bit 描述符直读 SMEM） | 无（`tcgen05.mma` 通过描述符直读 SMEM） |
| **SMEM Swizzle 处理方式** | 内核显式手写 XOR 地址计算 | 硬件通过描述符 `swizzle mode`（None/32B/64B/128B）自动解码 | 沿用描述符硬件自动解码 + TMEM 布局原语 |
| **结果写回 / Epilogue 路径** | RF 片段 $\to$ 普通存储 / Warp Shuffle $\to$ SMEM/GMEM | RF 片段 $\to$ `stmatrix`（可选）或普通存储 $\to$ SMEM/GMEM | TMEM $\xrightarrow{\text{tcgen05.ld + wait::ld}}$ RF 片段 $\to$ 存储到 SMEM/GMEM |
| **寄存器文件（RF）压力特征** | **极高**：A、B、C/D 全部挤占 RF | **中高**：卸载了 SMEM 输入，但大型 C/D 累加器仍重度占用 RF | **大幅释放**：A、B 在 SMEM，C/D 在 TMEM，RF 仅在 Epilogue 边界瞬态承载 |

### 逐线程寄存器片段的角色变迁

纵观三代架构，逐线程寄存器片段并没有消失，而是完成了从“全场主角”到“边界接口”的战略转移：

| 架构代际 | 寄存器片段承担的核心职责 | 典型构建/消费指令 |
|---|---|---|
| **Ampere** | 全程承载输入 A/B 与计算期累加器 C/D | `ldmatrix` 构建输入片段 $\to$ `mma.sync` 读写片段 $\to$ 普通存储写回 |
| **Hopper** | 仅承载计算期累加器 C/D（以及 RS 模式下的 A） | `wgmma.mma_async` 写入累加片段 $\to$ Epilogue / `stmatrix` 消费 |
| **Blackwell** | 退守 **TMEM 与 Epilogue 的交界处**，计算期间不持有累加器 | `tcgen05.ld` 从 TMEM 装载片段（支持 `m8n8` 之外的多种形状）$\to$ Epilogue 写回；反向可用 `tcgen05.st` |

### 核函数开发者的“生产者-消费者布局契约”检查清单

编写任意一代 Tensor Core 内核时，必须沿着数据流逐跳核验上一跳的写入布局是否与下一跳的读取布局严格一致：

| 数据跳（Producer $\to$ Consumer） | 必须对齐的布局契约 | 错配的典型后果 |
|---|---|---|
| GMEM 写入 $\to$ SMEM `ldmatrix`（Ampere） | 行步长、元素宽度与 XOR Swizzle 映射完全一致 | Swizzle 错位导致数值错误；无 Swizzle 导致 8 路 Bank 冲突 |
| `ldmatrix` $\to$ `mma.sync`（Ampere） | `.x1/.x2/.x4`、`.trans` 以及寄存器排列顺序与 $(g, t)$ 规范一致 | Tensor Core 读错行列，结果错误 |
| TMA 写入 $\to$ WGMMA / `tcgen05.mma` 描述符 | 两者 `swizzle mode`（32B/64B/128B）、major mode 与 `base offset` 一致 | 静默读入错乱字节，无硬件异常 |
| `tcgen05.mma` $\to$ `tcgen05.ld`（Blackwell） | 累加器写入与读出的 `(TLane, TCol)` 形状与异步等待顺序（先等 MMA，再 `tcgen05.wait::ld`）一致 | 竞态读脏数据或输出矩阵行列错乱 |
| `tcgen05.cp` $\to$ Block-Scaled `tcgen05.mma`（Blackwell） | `S[...]+R[...]` 多播窗口、`scale_vec::{1X,2X,4X}` 字内排布与 `SFA_ID`/`SFB_ID` 合法值匹配 | 缩放因子张冠李戴，量化数值整体漂移 |

---

## 深度推导与自测思考题

{% details 自测题 1：Ampere `mma.sync.m16n8k16` 中 Lane 19 的完整片段坐标与 `ldmatrix.x4` 角色 %}
**题目**：在行主序 A、列主序 B、输入 `fp16`、累加 `fp32` 的 `mma.sync.aligned.m16n8k16` 中，请计算 **Lane 19** 所持有的全部 A、B、C/D 矩阵坐标；并说明当使用 `ldmatrix.sync.aligned.m8n8.x4.shared.b16` 加载 A 矩阵时，Lane 19 负责提供哪个子矩阵哪一行的基地址？

**解答**：

**步骤 1：拆分 Lane ID $l = 19$**

$$
g = 19 \mathbin{//} 4 = 4, \qquad t = 19 \bmod 4 = 3.
$$

**步骤 2：C/D 累加器坐标（4 个 `fp32` 寄存器）**

- `(g, 2t) = (4, 6)`，`(g, 2t+1) = (4, 7)`
- `(g+8, 2t) = (12, 6)`，`(g+8, 2t+1) = (12, 7)`

验证 `8x8` 原子公式（前 8 行）：`(4, 6)` 对应 `(row=4, col_pair=3, elem=0)`，`lane_id = 4*4 + 3 = 19`，`slot = 0`，吻合。

**步骤 3：A 片段坐标（4 个 32 位寄存器，共 8 个 `fp16`）**

- `reg 0`：`(4, 6)` 与 `(4, 7)`
- `reg 1`：`(12, 6)` 与 `(12, 7)`
- `reg 2`：`(4, 14)` 与 `(4, 15)`
- `reg 3`：`(12, 14)` 与 `(12, 15)`

**步骤 4：B 片段坐标（2 个 32 位寄存器，共 4 个 `fp16`）**

- `reg 0`：`(6, 4)` 与 `(7, 4)`
- `reg 1`：`(14, 4)` 与 `(15, 4)`

**步骤 5：`ldmatrix.x4` 地址提供者角色**

因为 Lane `m*8 + r` 提供第 `m` 个 `8x8` 矩阵的第 `r` 行首地址，对 $l = 19$ 有：

$$
m = 19 \mathbin{//} 8 = 2, \qquad r = 19 \bmod 8 = 3.
$$

因此 Lane 19 负责提供**第 2 个 `8x8` 子矩阵（从 0 计）的第 3 行**的共享内存基地址——而这与它最终接收到的第 4 行和第 12 行数据完全不同，充分体现了 `ldmatrix` 中“提供地址”与“接收数据”的职责分离。
{% enddetails %}

{% details 自测题 2：Hopper K-major 128B Swizzle 描述符的 `sdo` 计算与跨指令契约 %}
**题目**：假设在 Hopper 上，TMA 以 **K-major 128 字节 Swizzle** 将一个 `fp16` 的 A 分块（形状 $M=64, K=64$，每行恰好 128 字节）写入共享内存，起始地址与 128B Swizzle 边界对齐。

1. 请计算 `wgmma.mma_async` 矩阵描述符中的 `ldo` 编码值、`sdo` 字节跨度及其 16 字节单位编码值，以及 `matrix base offset`。
2. 如果内核开发者不小心在 WGMMA 描述符中把 `swizzle mode` 写成了 `64B` 而 TMA 仍用 `128B`，运行时会发生什么？

**解答**：

**第 1 问：描述符字段计算**

- **每行字节数**：$64 \times 2 = 128\text{ 字节}$，恰好等于单个 128B Swizzle 原子的宽度。
- **`ldo` 编码**：在带 Swizzle 的 K-major 模式下，沿 K 方向遵循固定原子布局，`ldo` 固定编码为 **`1`**。
- **`sdo` 计算**：沿 M 方向相邻两个 8 行数据组之间相隔 $8 \text{ 行} \times 128\text{ 字节/行} = 1024\text{ 字节}$。由于描述符偏移字段以 **16 字节**为单位编码，故 `sdo` 的寄存器编码值为：

$$
\text{sdo\_encoded} = \frac{1024}{16} = 64.
$$

- **`matrix base offset`**：因为矩阵起始地址已与 Swizzle 周期边界对齐，故为 **`0`**。

**第 2 问：Swizzle 不匹配的后果**

GPU 不会抛出非法访存异常（因为所有地址仍在合法 SMEM 范围内），但 WGMMA 硬件会按 64B 的 XOR 置换规则去反向解码由 TMA 按 128B XOR 写入的共享内存字节，导致读取出的矩阵元素发生严重错位，最终输出完全错误的矩阵乘结果。
{% enddetails %}

{% details 自测题 3：Blackwell Block-Scaled MMA 的 TMEM 坐标、多播窗口与 `scale_vec` 校验 %}
**题目**：在 Blackwell Block-Scaled MMA 中，`SFA(M=128, SFK=4)` 采用布局 `S[(4, 32, 4) : (4@TCol, 1@TLane, 1@TCol)] + R[4 : 32@TLane]` 并通过 `tcgen05.cp.32x128b.warpx4` 写入 TMEM。

1. 逻辑缩放因子 `SFA[m=75, sfk=2]` 被写入到哪一个 32 位硬件 `hardware_TCol`、字内第几个字节 `byte_in_word`，以及哪 4 条物理 `TLane` 上？
2. 若另一组内核使用 `scale_vec::2X` 模式，为什么 `SFA_ID` 只能取 `0` 或 `2` 而不能取 `1` 或 `3`？

**解答**：

**第 1 问：物理 TMEM 坐标推导**

先拆解行号 $m = 75$：

$$
\text{Mgroup} = 75 \mathbin{//} 32 = 2, \qquad \text{lane} = 75 \bmod 32 = 11.
$$

8-bit 逻辑 TCol 位置为：

$$
\text{logical\_TCol} = 4 \cdot \text{Mgroup} + \text{sfk} = 4 \times 2 + 2 = 10.
$$

换算到 32 位硬件 TCol 单元及字内字节偏移：

$$
\text{hardware\_TCol} = 10 \mathbin{//} 4 = 2, \qquad \text{byte\_in\_word} = 10 \bmod 4 = 2.
$$

叠加 `R[4 : 32@TLane]` 的 4 窗口多播（$w \in \{0,1,2,3\}$），该缩放因子被同时写入到以下 4 条物理 TMEM Lane：

$$
\text{TLane} \in \{11,\ 43,\ 75,\ 107\}.
$$

**第 2 问：`scale_vec::2X` 的 `SFA_ID` 合法性**

在 `scale_vec::2X` 模式下，每个 32 位 TMEM 字存放两份成对的 2 字节缩放向量 `[SF0, SF1, SF0, SF1]`：字节 `0–1` 组成低半字（第一份完整缩放对），字节 `2–3` 组成高半字（第二份完整缩放对）。因此只有偏移 `0` 和 `2` 对齐到半字边界，能分别选出完整的 `[SF0, SF1]` 对；偏移 `1` 或 `3` 会跨半字错位，不符合硬件选择规则。
{% enddetails %}
