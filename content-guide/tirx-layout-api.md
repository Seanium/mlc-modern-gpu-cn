<div class="callout" markdown="1">
**本章核心直觉：把数据布局从“人工心算注释”升级为一等编译期类型**

- **`TileLayout`**：用仿射三元组 `S[...]`（分片）+ `R[...]`（副本）+ `O`（偏移），把逻辑坐标精确映射到**具名硬件轴**（`laneid`、`warpid`、`TLane`、`TCol`、`m` 等），描述整个张量分块在计算与存储拓扑中的物理落点。
- **`apply()` 与 `layout.replica` 分工**：`TileLayout.apply()` 仅求值基础物理坐标 $D(x) + O$；副本信息保留在 `layout.replica` 中，由消费该布局的 Tile 操作（如 `tcgen05`、TMA、`Tx.apply`）统一解释执行。
- **`ComposeLayout`**：当需要非仿射的共享内存 XOR Swizzle 时，把“线性 `m` 轴上的仿射 `TileLayout`”与“位级异或置换 $\sigma_{M,B,S}$”复合为一个完整布局对象，同时服务于编译器地址降级与 TMA / UMMA 硬件描述符校验。
</div>

在第 3 章建立了“形状-步长-复制-偏移”的数据布局数学模型后，本章解决的核心工程问题是：**如何在 TIRx 程序中把这套模型构造为可绑定到 Buffer 的一等对象，并在编译期完成组合、补集、切片与 Swizzle 代码生成。**

---

## 一、将物理布局绑定到 TIRx Buffer

在传统 CUDA Kernel 中，哪个线程持有哪几个累加器、TMEM 的哪一列存放缩放因子，往往只能散落在冗长的下标算术和注释里。而在 TIRx 中，一个 `128×256` 的 Blackwell TMEM 分块可以直接写作：

```python
S[(128, 256) : (1@TLane, 1@TCol)]
```

并在设备端入口（Device Entry）中构造为 `TileLayout` 对象，直接挂载到 TMEM 缓冲区声明上：

```python
# Inside a device entry, after tcgen05.alloc has filled tmem_addr:
layout = TileLayout(S[(128, 256) : (1@TLane, 1@TCol)])
tmem = T.cuda.decl_tmem(tmem_addr[0], ty_args=[T.Tensor(
    (128, 256), "float32", scope="tmem", layout=layout,
)])
```

一旦 `layout` 成为 `T.Tensor` 的类型属性，后续的 Tile 操作就可以直接读取缓冲区自带的物理布局，无需在每条指令处反复重写 lane、寄存器或线性地址映射逻辑。

相关 API 分别位于布局模块与 CUDA 后端轴/布局模块中：

```python
from tvm_tirx.tirx.layout import Axis, TileLayout, ComposeLayout, S, R
from tvm_tirx.backend.cuda.axis import laneid, warpid, tid_in_wg, TLane, TCol
from tvm_tirx.backend.cuda.layout import tmem_datapath_layout

m = Axis.get("m")
```

### 两个最容易踩坑的语义细节

<div class="callout" markdown="1">
**工程辨析 1：为什么没有 `@reg` 轴？`m` 轴到底指哪级存储？**

第 3 章在概念推导中使用 `@reg` 来区分线程局部的寄存器分片槽位；但在当前 TIRx API 中，**并未单独注册名为 `reg` 的具名轴**。当一个 `TileLayout` 绑定到寄存器支撑的局部缓冲区（register-backed local buffer）时，省略轴标签的步长默认落在 `m` 轴上，表示该线程局部的线性寄存器槽位索引。底层数据实际驻留在寄存器、共享内存还是全局内存，完全由 **Buffer 的 `scope`** 决定——`m` 本身只代表“默认线性存储轴”。
</div>

<div class="callout" markdown="1">
**工程辨析 2：存储轴（`m` 与 `TCol`）的步长按“元素”而非“硬件字”计量**

对于 `m` 和 `TCol` 等存储轴，步长单位永远是**缓冲区元素个数（buffer elements）**：

| Buffer 数据类型 | 单元素位宽 | 单个 32-bit 硬件 TMEM Col 打包元素数 | 元素索引 `s` 到硬件 `(Col, sub_offset)` 换算 |
|---|---|---|---|
| `float32` / `int32` | 32 bit（4B） | 1 个元素 | 硬件 Col = `s`，一一对应 |
| `float16` / `bfloat16` | 16 bit（2B） | 2 个元素 | 硬件 Col = `s // 2`，半字偏移 = `s % 2` |
| `float8` / `uint8`（缩放因子） | 8 bit（1B） | 4 个元素 | 硬件 Col = `s // 4`，字节偏移 = `s % 4` |
</div>

下面是一个典型的跨线程寄存器分片（register fragment）布局，它同时用到了 `laneid`、`warpid` 与默认轴 `m`，而且同一个物理轴 `laneid` 出现了两次：

```python
frag = TileLayout(
    S[(8, 2, 4, 2) : (4@laneid, 1@warpid, 1@laneid, 1)]
)
```

第一个 iter（范围 8、步长 `4@laneid`）控制 `laneid` 的高位步进，第三个 iter（范围 4、步长 `1@laneid`）控制 `laneid` 的低位步进，两者相加恰好覆盖全部 32 条 lane（$8 \times 4 = 32$）；最后一个步长 `1` 省略了轴标签，自动归属默认轴 `m`。

---

## 二、`TileLayout` 仿射模型与具名硬件轴体系

### 2.1 三段式语法与集合值定义

`TileLayout` 是 TIRx 中最核心的仿射布局对象，由**分片（Shard `S[...]`）**、**副本（Replica `R[...]`）**与**固定偏移（Offset `O`）**三部分线性拼接而成：

```python
# 1. 仅含分片
TileLayout(S[shape : strides])

# 2. 分片 + 副本
TileLayout(S[shape : strides] + R[replica_shape : replica_stride])

# 3. 分片 + 副本 + 固定偏移
TileLayout(S[shape : strides] + R[replica_shape : replica_stride] + offset)
```

在 API 内部，无论是 Shard 还是 Replica，每一个迭代维度（iter）都是一个标准三元组：

```text
(extent, stride, axis)
```

- **`extent`（$e_k$）**：该维度包含的离散位置数，合法分量范围为 $c_k \in [0, e_k)$。
- **`stride`（$s_k$）**：分量每递增 1，在对应物理轴上前进的步长。
- **`axis`（$a_k$）**：该步长所作用的具名物理轴。

三部分协同作用的精确数学语义是一个**集合值映射（set-valued map）**：

```text
L(x) = { D(x) + r + O | r in R }
```

写作标准数学形式：

$$
\mathcal{L}(x) = \left\{\, D(x) + r + O \;\middle|\; r \in \mathcal{R} \,\right\}
$$

其中：
1. **$D(x)$（Shard 贡献）**：将逻辑坐标 $x$ 按 `S[...]` 拆分后，各分量乘以其具名步长并按轴累加得到的基础坐标。
2. **$r \in \mathcal{R}$（Replica 枚举）**：副本 iter（例如 `R[2 : 4@warpid]`）**不依赖于逻辑坐标 $x$**，而是在物理空间中枚举所有拷贝的相对偏移集合 $\mathcal{R}$。若无 `R[...]`，则 $\mathcal{R} = \{0\}$，映射退化为单值函数；若有 `R[2 : 4@warpid]`，则 $\mathcal{R} = \{0@\text{warpid},\; 4@\text{warpid}\}$。
3. **$O$（Offset 平移）**：固定偏移向量（例如 `5@warpid`），无条件叠加到所有映射坐标上，用于定位分块起始位置或在同一硬件资源上划分多个互不重叠的子区域。

完整组合示例与底层等价构造接口如下：

```python
layout = TileLayout(
    S[(8, 2, 4, 2) : (4@laneid, 1@warpid, 1@laneid, 1)]
    + R[2 : 4@warpid]
    + 5@warpid
)
```

```python
TileLayout.from_iters(shard, replica, offset)
```

从左到右读这段定义：`S[...]` 把逻辑分块排布到 lane/warp/寄存器上，`R[2 : 4@warpid]` 在相隔 4 个 warp 的位置放置第二份完全相同的物理拷贝，`5@warpid` 把所有位置整体沿 `warpid` 轴平移 5 个 warp。

### 2.2 具名轴（Named Axes）硬件坐标全景

在 TIRx 中，轴名称本身就是坐标类型的一部分——不同轴上即使整数值相同，也指向完全不同的硬件实体（例如 `1@tx` $\neq$ `1@tid_in_wg`，`1@laneid` $\neq$ `1@TLane`）。

| 轴名称（Axis） | 所属硬件层级 | 精确含义 |
|---|---|---|
| `bx`, `by`, `bz` | Grid 级 | CTA（Thread Block）在 Grid 中的三维坐标 |
| `cbx`, `cby`, `cbz` | Cluster 级 | CTA 在 Blackwell / Hopper Cluster 内的三维坐标 |
| `tx` | CTA 级 | 线程在 CTA 内的线性编号 |
| `wgid`, `tid_in_wg`, `wid_in_wg` | Warpgroup 级 | Warpgroup 编号（128 线程组），以及线程/Warp 在 Warpgroup 内的局部编号 |
| `warpid`, `laneid` | Warp / Thread 级 | Warp 编号（32 线程一组），以及线程在 Warp 内的 Lane 编号（0–31） |
| `m` | 线性存储空间 | 默认线性物理轴；具体位于寄存器、SMEM 还是 GMEM 由 Buffer `scope` 决定 |
| `TLane`, `TCol` | Blackwell TMEM | TMEM 二维物理阵列的 Lane 行坐标（0–127）与 Col 列坐标（按元素计数） |

```text
计算拓扑轴（Execution Hierarchy）                    存储拓扑轴（Storage Hierarchy）
===================================                  ===================================
Grid ──▶ (bx, by, bz)                                Register / SMEM / GMEM ──▶ m (线性元素地址)
  └─▶ Cluster ──▶ (cbx, cby, cbz)
        └─▶ CTA ──▶ tx                               Blackwell TMEM (2D) ───▶ TLane (0..127)
              ├─▶ Warpgroup ──▶ wgid                                       └──▶ TCol  (按元素步长)
              │     ├─▶ wid_in_wg (0..3)
              │     └─▶ tid_in_wg (0..127)
              └─▶ Warp ──▶ warpid
                    └─▶ Thread ──▶ laneid (0..31)
```

---

## 三、正向映射 `apply()` 的算术推导与位域解剖

`layout.apply(...)` 从逻辑坐标出发，计算**基础物理坐标 $D(x) + O$**（**不枚举 `layout.replica`**）。它提供三种调用重载：

```python
layout.apply(linear_coord)
layout.apply(*shard_coord)
layout.apply(*logical_coord, shape=input_shape)
```

| 调用形式 | 省去的步骤 | 适用场景 |
|---|---|---|
| `layout.apply(linear_coord)` | 省去步骤 1（逻辑展平） | 已有逻辑线性索引 `flat` |
| `layout.apply(*shard_coord)` | 省去步骤 1 和步骤 2（展平与拆分） | 直接按 `S[...]` 各 iter 分量传入 |
| `layout.apply(*logical_coord, shape=input_shape)` | 执行完整三步 | 输入逻辑张量形状与 Shard iter 秩或分解方式不同 |

### 3.1 完整三步求值公式

设输入逻辑坐标为 $x = (x_0, x_1, \dots, x_{r-1})$，逻辑张量形状为 $(S_0, S_1, \dots, S_{r-1})$，分片 iter 范围为 $(e_0, e_1, \dots, e_{n-1})$、步长为 $(s_0, s_1, \dots, s_{n-1})$、所属轴为 $(a_0, a_1, \dots, a_{n-1})$：

1. **步骤 1 — 行优先展平（Row-major Flattening）**：

```text
flat = x0 * S1 * S2 * ... * Sr-1
     + x1 * S2 * ... * Sr-1
     + ...
     + xr-2 * Sr-1
     + xr-1
```

$$
\text{flat} = \sum_{d=0}^{r-1} x_d \cdot \left(\prod_{p=d+1}^{r-1} S_p\right)
$$

2. **步骤 2 — 按 Shard Extents 做混合基数拆分（Mixed-Radix Splitting）**：
   将 `flat` 依次按 $(e_0, e_1, \dots, e_{n-1})$ 拆分为 $(c_0, c_1, \dots, c_{n-1})$：

$$
c_k = \left\lfloor \frac{\text{flat}}{\prod_{p=k+1}^{n-1} e_p} \right\rfloor \bmod e_k, \qquad k = 0, 1, \dots, n-1
$$

3. **步骤 3 — 按轴线性累加并加偏移**：
   每个分量贡献 `ck * sk @ ak`，同一物理轴 $a$ 上的贡献全部求和，再加上该轴的固定偏移 $O_a$：

$$
\text{coord}[a] = O_a + \sum_{k:\, a_k = a} c_k \cdot s_k
$$

### 3.2 完整数值追踪与二进制位路由图

对前面的复合布局：

```python
layout = TileLayout(
    S[(8, 2, 4, 2) : (4@laneid, 1@warpid, 1@laneid, 1)]
    + R[2 : 4@warpid]
    + 5@warpid
)
layout.apply(1, 3, shape=[8, 16])

# {"laneid": 5, "warpid": 5, "m": 1}
```

我们来逐步核对结果，并观察其底层的**位域路由结构**（因为所有 extent 恰好都是 2 的幂，混合基数拆分退化为直接切分二进制比特！）：

1. **展平**：在行优先 `(8, 16)` 形状中，$(i, j) = (1, 3)$ 的线性索引为：
   $$\text{flat} = 1 \times 16 + 3 = 19 = (\texttt{001\_0\_01\_1})_2$$
2. **按 `(8, 2, 4, 2)` 拆分**（对应位宽 `3 bit, 1 bit, 2 bit, 1 bit`，后缀乘积为 `16, 8, 2, 1`）：
   - $c_0 = \lfloor 19 / 16 \rfloor \bmod 8 = 1$（高 3 位 `001`）
   - $c_1 = \lfloor 19 / 8 \rfloor \bmod 2 = 0$（第 3 位 `0`）
   - $c_2 = \lfloor 19 / 2 \rfloor \bmod 4 = 1$（第 2–1 位 `01`）
   - $c_3 = 19 \bmod 2 = 1$（最低位 `1`）
   即 `(c0, c1, c2, c3) = (1, 0, 1, 1)`。
3. **按轴加权求和 + 固定偏移**：
   - `laneid` $= c_0 \times 4 + c_2 \times 1 = 1 \times 4 + 1 \times 1 = 5$
   - `warpid` $= c_1 \times 1 + 5 = 0 + 5 = 5$
   - `m` $= c_3 \times 1 = 1$

```text
逻辑坐标 (i, j) in (8, 16) 的 7-bit 展平索引 flat = 16*i + j:

  bit:  [ b6  b5  b4 ] [ b3 ] [ b2  b1 ] [ b0 ]
         └────┬─────┘   └─┬┘   └───┬──┘   └─┬┘
              │           │        │        └──▶ c3 * 1        ──▶ m      = j mod 2
              │           │        └───────────▶ c2 * 1@laneid ──┐
              │           └────────────────────▶ c1 * 1@warpid ──┼─▶ (+5) ──▶ warpid = floor(j/8) + 5
              └────────────────────────────────▶ c0 * 4@laneid ──┘          (+{0,4} via Replica!)
                                                     │
                                                     ▼
                                            laneid = 4*i + (floor(j/2) mod 4)
```

由此立即可得整个 `(8, 16)` 逻辑分块的闭式映射：

```text
laneid = 4 * i + (floor(j / 2) mod 4)
warpid = floor(j / 8) + 5
m      = j mod 2
```

由于 `apply()` 不展开副本，它仅返回基础坐标 `warpid = 5`；而 `R[2 : 4@warpid]` 告诉消费该布局的 Tile 操作：整个逻辑分块既存在于 **warp 5 和 warp 6**，同时也在 **warp 9 和 warp 10** 上有一份完全相同的物理副本。

---

## 四、Blackwell TMEM 累加器、缩放因子与常用构造器

### 4.1 非 2 的幂多级 TMEM 累加器布局

Blackwell 的每个 SM 拥有 128 行（`TLane`）的二维片上 TMEM。看下面这个带两级缓冲（2 stages）的累加器布局：

```python
layout = TileLayout(
    S[(2, 128, 112) : (112@TCol, 1@TLane, 1@TCol)]
)
```

由于逻辑形状与分片范围完全一致，元素 `(a, l, c)` 直接映射为：

```text
TLane = l
TCol  = 112 * a + c
```

两级缓冲一共精确占据 `TCol in [0, 224)`，完全不需要为了对齐 2 的幂而把 112 填充（pad）到 128！这种紧凑设计在**分块缩放 FP8 GEMM（block-scaled FP8 GEMM）**中至关重要：把两级累加器紧压在 224 列内，恰好在单次 256 列（或 512 列 TMEM 分区）的预算中空出剩余列，用来并排存放 A/B 矩阵的块缩放因子（scale factors）。

### 4.2 缩放因子（Scale-Factor）副本布局与 8-bit 字节打包

与“一元素一坐标”的累加器不同，Blackwell 分块缩放 MMA 要求同一组 32 行的缩放因子能被 4 个 warp 各自的 32-lane TMEM 窗口同时读到。其核心重复原子块（`32 × sf_per_mma`）写作：

```python
scale = TileLayout(
    S[(32, sf_per_mma) : (1@TLane, 1@TCol)]
    + R[4 : 32@TLane]
)
```

对于逻辑坐标 `(r, s)`：
- **Shard 基础映射**：`TLane = r`，`TCol = s`。
- **8-bit 硬件列打包**：由于每个缩放因子仅占 1 字节，而每列硬件 TMEM Col 宽 4 字节（32-bit），4 个相邻的 `s` 会被打包进同一个硬件 Col：
  $$\text{hw\_col} = \lfloor s / 4 \rfloor, \qquad \text{byte\_pos} = s \bmod 4$$
- **Replica 跨 Warp 广播复制**：`R[4 : 32@TLane]` 产生 4 份物理拷贝：

```text
TLane = r + 32 * q, where q in {0, 1, 2, 3}
TCol  = s
```

```text
Blackwell TMEM (128 TLanes × 32-bit HW Cols)
                   HW Col = s // 4 (每列打包 4 个 8-bit Scale: byte 0..3)
                 ┌─────────────────────────────────────────┐
TLane   0 ..  31 │ Warp 0 窗口：拷贝 q=0 (逻辑行 r = 0..31) │
                 ├─────────────────────────────────────────┤
TLane  32 ..  63 │ Warp 1 窗口：拷贝 q=1 (逻辑行 r = 0..31) │  ◀── 由 R[4 : 32@TLane]
                 ├─────────────────────────────────────────┤      描述的 4 份物理副本
TLane  64 ..  95 │ Warp 2 窗口：拷贝 q=2 (逻辑行 r = 0..31) │
                 ├─────────────────────────────────────────┤
TLane  96 .. 127 │ Warp 3 窗口：拷贝 q=3 (逻辑行 r = 0..31) │
                 └─────────────────────────────────────────┘
```

完整缩放因子布局只需在此原子块外层再叠加 M 维度与 K-缩放块维度的 iter 即可（对应硬件数据通路详见第 4 章）。可以看到，累加器与缩放因子统一在完全相同的 `TileLayout` 抽象之下，唯一的区别在于是否引入 `R[...]`。

### 4.3 内置构造器与显式寄存器视图

对于 `tcgen05.mma` 的标准硬件数据通路，无需手工拼写步长，直接使用内置构造器：

```python
tmem_datapath_layout(datapath, rows, cols)
```

- `datapath="D"`：对应 `M=128` 时的直接行映射（direct row mapping）。
- `datapath="F"`：对应 `M=64` 时将行分散映射到多个 Lane 区域的映射模式。

在 Epilogue 阶段通过 `tcgen05.ld` / `tcgen05.st` 在 TMEM 与寄存器之间搬运数据时，Warpgroup 中“每线程一行”的寄存器布局可直接写为：

```python
TileLayout(S[(128, cols) : (1@tid_in_wg, 1)])
```

配合 `Tx.apply` 与选定的 `tcgen05.ld` / `tcgen05.st` 操作码，每个 warp 独立访问自己的 32-lane TMEM 分区，且操作数视图形状必须与指令形状严格一致。

---

## 五、深度扩展：Layout 组合、补集与切片代数

为了在实际编写复杂 GEMM / FlashAttention-4 Kernel 时游刃有余，我们需要把 `TileLayout` 放入完整的 **CuTe / TIRx 布局代数框架**中理解四大基本变换：**组合（Composition）**、**补集（Complement）**、**切片（Slicing）**与**复制（Replication）**。

### 5.1 布局组合（Composition：$A \circ B$）

给定两个布局 $A$ 与 $B$，其函数复合定义为：

$$
(A \circ B)(x) = A\bigl(B(x)\bigr)
$$

组合的合法前提是：**内层布局 $B$ 的值域必须是单一线性索引（即只落在默认轴 `m` 上），并且被外层布局 $A$ 的逻辑定义域覆盖**。在 TIRx 中存在两种核心组合情形：

1. **仿射 $\circ$ 仿射（Affine-Affine Composition）**：
   设 $B = \text{S}[(e'_0, \dots) : (s'_0@m, \dots)]$ 表示从一个大张量中抽取子块或重排遍历顺序，$A = \text{S}[(e_0, \dots) : (s_0@a_0, \dots)]$ 表示大张量的物理排布。只要 $B$ 的每个 iter 步长与范围能整除（或被整除于）$A$ 的后缀乘积边界，复合结果 $A \circ B$ 依然是一个干净的单项 `TileLayout`——编译期只需按混合基数重新拆分并相乘步长即可折叠（fold）掉中间层。
2. **非仿射 Swizzle $\circ$ 仿射 Tile（`ComposeLayout`）**：
   当外层映射 $A = \sigma_{M,B,S}$ 是共享内存的 XOR 比特置换时，由于异或运算在整数环上不是线性函数（$\sigma(u+v) \neq \sigma(u) + \sigma(v)$），它**无法**折叠进仿射的 `TileLayout` 三元组中。因此 TIRx 专门引入 `ComposeLayout` 来保存二元复合结构 $\sigma_{M,B,S} \circ B$，并强制要求内层 `tile_layout` $B$ 只能输出默认轴 `m` 上的线性地址。

### 5.2 布局补集（Complement：$\operatorname{comp}(A, N)$）

给定一个单射子布局 $A$（例如单个硬件原子块、单个线程或单个 Warp 覆盖的区域）与目标总大小 $N$，**补集（Complement）** $A^\perp = \operatorname{comp}(A, N)$ 定义为满足以下性质的最小仿射布局：

1. **无冲突覆盖（Disjointness）**：对于任意 $x \in \operatorname{dom}(A)$ 与 $y \in \operatorname{dom}(A^\perp)$，映射 $(x, y) \mapsto A(x) + A^\perp(y)$ 是单射；
2. **填满目标空间（Covering）**：两者的并置（concatenation）$(A, A^\perp)$ 的像恰好铺满 $[0, N)$（或目标硬件轴的全部范围）。

补集在构造 GPU 硬件布局时无处不在——本章的三个真实示例背后全都是补集思想：

| 原始原子布局 $A$ | 目标硬件空间 | 补集 $A^\perp$ | 工程含义 |
|---|---|---|---|
| `S[32 : 1@TLane]`（单个 Warp 的 32-lane 窗口） | 128 条 TMEM Lane | `S[4 : 32@TLane]` | 说明需要 4 个步长为 32 的 Warp 窗口填满 TMEM；直接解释了缩放因子副本 `R[4 : 32@TLane]` 的由来！ |
| `S[8 : 1@m]`（单个 16B `fp16` 向量组） | 128B 行（64 个 `fp16`） | `S[8 : 8@m]` | 每行恰好拆为 8 个 16B 向量组，索引即 $q = \lfloor j / 8 \rfloor$ |
| `S[(128, 112) : (1@TLane, 1@TCol)]`（单级累加器） | 224 列 TMEM 累加器区 | `S[2 : 112@TCol]` | 补集给出两级流水缓冲的步长 `112@TCol`，拼接后即 `S[(2, 128, 112) : (112@TCol, 1@TLane, 1@TCol)]` |

### 5.3 分块与切片（Tiling & Slicing）

**切片（Slicing）**是指固定布局中一个或多个 iter 的坐标，抽取其子视图（sub-tile）。在 `TileLayout` 的三元组表示下，切片具有极其优雅的闭合代数规则：

设原布局包含第 $k$ 个分片 iter $(e_k, s_k, a_k)$，将其坐标固定为常量（或循环变量）$v_0 \in [0, e_k)$：

$$
\text{Slice}_{k = v_0}\bigl(\text{S}[\dots, (e_k, s_k, a_k), \dots] + R + O\bigr)
\;=\;
\text{S}[\dots, \widehat{(e_k, s_k, a_k)}, \dots] + R + \bigl(O + (v_0 \cdot s_k)@a_k\bigr)
$$

也就是说：**固定一个 Shard 维度，等价于从 `S[...]` 中删去该 iter，并把 $(v_0 \cdot s_k)@a_k$ 吸收进固定偏移 `O` 中！**

**示例 1（抽取 TMEM 第 1 级流水累加器）**：对 `S[(2, 128, 112) : (112@TCol, 1@TLane, 1@TCol)]` 在第 0 维切片 `a = 1`，立即得到：

```python
TileLayout(S[(128, 112) : (1@TLane, 1@TCol)] + 112@TCol)
```

**示例 2（按 Warp 切分 Warpgroup 寄存器视图）**：将 `TileLayout(S[(128, cols) : (1@tid_in_wg, 1)])` 的第 0 维先按 `128 = 4 × 32` 逻辑拆分为 `(4, 32, cols) : (32@tid_in_wg, 1@tid_in_wg, 1)`，再固定 Warp 编号 `w`（$0 \le w < 4$），得到该 Warp 专属的 32 行视图：

```python
TileLayout(S[(32, cols) : (1@tid_in_wg, 1)] + (32 * w)@tid_in_wg)
```

当该视图绑定到单 Warp 的 `tcgen05.ld` 时，偏移 `(32*w)@tid_in_wg` 恰好对齐到该 Warp 在 TMEM 中的 32-lane 分区！

### 5.4 四大布局代数操作速查表

| 代数操作 | 数学形式 | 是否保持仿射性 | 在 TIRx 中的表达方式 |
|---|---|---|---|
| **仿射组合** | $A \circ B$（$A,B$ 均仿射） | 是 | 折叠为新的 `TileLayout(S[...])` |
| **Swizzle 组合** | $\sigma_{M,B,S} \circ B$（$B$ 仅输出 `m`） | **否**（含 XOR） | `ComposeLayout(M, B, S, tile_layout=B)` |
| **补集扩展** | $(A, \operatorname{comp}(A, N))$ | 是 | 在 `S[...]` 外层拼接补集 iter（或在 `R[...]` 中复制） |
| **维度切片** | 固定 $c_k = v_0$ | 是 | 删除第 $k$ 个 iter，叠加 `(v0 * sk)@ak` 至偏移 `O` |

---

## 六、`ComposeLayout` 与共享内存 XOR Swizzle 深度剖析

### 6.1 交互实验室：亲手验证 32B / 64B / 128B Swizzle Bank 消除

调节下方的 Swizzle 模式（$B \in \{0,1,2,3\}$）与访问行号（Row `0–7`），实时观察每行 8 个 16B 块的物理重排序列，以及第 0 列跨 8 行命中的 Shared Memory Bank 分布：

<div data-widget="blackwell-swizzle"></div>

<div class="callout" markdown="1">
**扩展工具**：如需自由编辑任意逻辑形状、`S[...]`、`R[...]` 并点选单个元素追踪全部具名轴坐标与副本，可同时打开 MLC 官方在线交互式布局探索器：[MLC.AI TIRx Layout Demo ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/_static/tirx-layout-demo/index.html)。
</div>

### 6.2 为什么行优先共享内存会产生 8-way Bank 冲突

考虑一个行优先的 `(8, 64)` `float16` 共享内存分块：

```python
TileLayout(S[(8, 64) : (64@m, 1@m)])
```

其线性元素地址为：

```text
m = 64 * i + j
```

由于每个 `float16` 占 2 字节，一行 64 个元素恰好是 $64 \times 2 = 128$ 字节，而 NVIDIA GPU 共享内存有 32 个 4 字节宽的 Bank，一整圈 Bank 的周期正是 $32 \times 4 = 128$ 字节！因此，不同行、同一列的元素地址恰好相差 128 字节的整数倍：

$$
\text{bank}(i, 0) = \left\lfloor \frac{64 i}{2} \right\rfloor \bmod 32 = (32 i) \bmod 32 = 0
$$

8 行全部撞击在 Bank 0 上，触发严重的 8-way Bank 冲突。

### 6.3 `ComposeLayout` 与位级 XOR 变换公式

TIRx 使用 `ComposeLayout` 将仿射线性分块布局与 XOR Swizzle 封装在一起：

```python
ComposeLayout(
    per_element=M,
    swizzle_len=B,
    atom_len=S,
    tile_layout=tile,
    swizzle_inner=True,
)
```

三个核心参数均为**比特数（bit counts）**，作用于线性**元素地址** `m`：
- `per_element = M`：保持原样不变的低位比特数（确保 $2^M$ 个相邻元素构成的向量访问组在物理上完全连续）。
- `swizzle_len = B`：参与 XOR 置换的比特域宽度（决定有 $2^B$ 个互不冲突的槽位）。
- `atom_len = S`：高位源比特域与低位目标比特域之间的距离（合法条件为 **$S \ge B$**）。
- `swizzle_inner`：`True` 表示常规的“高位异或到低位”方向；`False` 表示镜像反转异或方向。若只需表示一个裸 swizzle（bare swizzle），只需将参数与覆盖一个 swizzle 周期的恒等 `TileLayout` 组合即可。

```text
线性元素地址 m 的位域解剖（从高位 MSB 到低位 LSB）：

  高地址位       源比特域 (宽 B bit)    中间间隔 (S-B bit)   目标比特域 (宽 B bit)   保留低位 (M bit)
┌──────────┬───────────────────────┬────────────────────┬───────────────────────┬───────────────────┐
│   ...    │  [M+S+B-1 .. M+S]     │  [M+S-1 .. M+B]    │    [M+B-1 .. M]       │     [M-1 .. 0]    │
└──────────┴───────────┬───────────┴────────────────────┴───────────┬───────────┴───────────────────┘
                       │                                            │                   │
                       └────────────────── XOR ────────────────────▶⊕                   │ 原样保持
                                                                    ▼                   ▼
                                                         置换后的 [M+B-1 .. M]       [M-1 .. 0]
```

对应的位运算实现如下：

```text
per_element = M
swizzle_len = B
atom_len    = S
```

```text
x = m >> M
```

```text
mask = (1 << B) - 1

low  = m & ((1 << M) - 1)
x    = m >> M
x2   = x ^ ((x >> S) & mask)

addr = (x2 << M) | low
```

### 6.4 128B Swizzle 在 `(8, 64)` `float16` Tile 上的完整推导

对于 `float16`（2 字节/元素），一次 16 字节向量加载包含 $16 / 2 = 8$ 个连续元素，因此保留低位比特数为：

```text
M = log2(8) = 3
```

128B Swizzle 模式的一行宽 128 字节（即 $128 / 16 = 8 = 2^3$ 个 16B 向量组），整个 Swizzle 原子块包含 8 行，对应 $B = 3, S = 3$：

```python
tile = TileLayout(S[(8, 64) : (64@m, 1@m)])
layout = ComposeLayout(
    per_element=3,
    swizzle_len=3,
    atom_len=3,
    tile_layout=tile,
)
```

将逻辑元素 `(i, j)`（$0 \le i < 8,\; 0 \le j < 64$）分解为 16B 向量组号 $q$ 与组内偏移 $r$：

```text
m = 64 * i + j
```

```text
q = floor(j / 8)
r = j mod 8
```

此时 $m$ 的 9 个比特恰好是三段 3-bit 拼接：$m = (i)_2 \,\|\, (q)_2 \,\|\, (r)_2 = 64i + 8q + r$：
1. `low = m & 7 = r`（保留低 3 位）。
2. `x = m >> 3 = 8 * i + q`（高 3 位是 $i$，低 3 位是 $q$）。
3. `(x >> 3) & 7 = i`，因此 `x2 = x ^ i = 8 * i + (q ^ i)`（高 3 位 $i$ 不变，低 3 位变为 $q \oplus i$）。
4. 拼回低 3 位得到最终物理元素地址：

```text
addr = 64 * i + 8 * (q xor i) + r
```

现在检验列访问（固定任意列 $j$，即固定 $q, r$，让行号 $i$ 从 0 变到 7）。当 $j = 0$ 时，$q = 0, r = 0$，则 $0 \oplus i = i$，代入得：

```text
addr = 72 * i
```

计算 `float16` 对应的共享内存 Bank（每 2 个元素 = 1 个 4B Bank Word）：

```text
bank = floor(addr / 2) mod 32
```

于是 8 行精确映射到：

```text
i = 0: bank 0
i = 1: bank 4
i = 2: bank 8
i = 3: bank 12
i = 4: bank 16
i = 5: bank 20
i = 6: bank 24
i = 7: bank 28
```

**更一般的任意列 $j$ 证明**：

$$
\text{bank}(i, j) = \left(32i + 4(q \oplus i) + \left\lfloor \frac{r}{2} \right\rfloor\right) \bmod 32 = \left(4(q \oplus i) + \left\lfloor \frac{r}{2} \right\rfloor\right) \bmod 32
$$

因为对于任意固定 $q \in \{0,\dots,7\}$，映射 $i \mapsto q \oplus i$ 是 $\{0,\dots,7\}$ 上的**双射（bijection）**，所以无论访问哪一列 $j$，这 8 行永远均匀命中间隔为 4 的 8 个不同 Bank！

对比无 Swizzle 时的 `bank = floor(64 * i / 2) mod 32 = 0`（8 行全部冲突在 Bank 0），Swizzle 在完全不改变逻辑 Tile 内容的前提下彻底消除了该列访问的 Bank 冲突。

> 工程提示：上述推导仅证明此处 `float16` 列访问被分散到 8 个 Bank。真实 Kernel 中的其他访存模式是否无冲突，仍取决于数据类型、访存位宽及具体硬件指令的访问形状；实际编写 Kernel 时通常由数据类型与描述符模式选定 Swizzle 配置，并确保 **TIRx 布局、TMA 描述符与 MMA 描述符三者严格一致**。

### 6.5 常见数据类型与 TMA Swizzle 模式参数速查表

按 16 字节向量组（$16\text{B} = 2^M \times \text{sizeof}(T)$）与标准 TMA 模式（32B / 64B / 128B）：

| 数据类型 | 元素字节数 | `per_element` ($M$) | 32B Swizzle $(M, B, S)$ | 64B Swizzle $(M, B, S)$ | 128B Swizzle $(M, B, S)$ | 128B 原子块形状（行×列元素） |
|---|---|---|---|---|---|---|
| `fp8` / `int8` | 1B | 4（16 元素/16B） | `(4, 1, 3)` | `(4, 2, 3)` | `(4, 3, 3)` | `(8, 128)` |
| `fp16` / `bf16` | 2B | 3（8 元素/16B） | `(3, 1, 3)` | `(3, 2, 3)` | `(3, 3, 3)` | `(8, 64)` |
| `fp32` / `int32` | 4B | 2（4 元素/16B） | `(2, 1, 3)` | `(2, 2, 3)` | `(2, 3, 3)` | `(8, 32)` |

*(注：32B / 64B / 128B 的经典 TMA Swizzle 原子块均为 8 行高；按 16B 块计每行有 $2^B$ 个块，当使用标准 128B 跨度或子块排布时 $S$ 取对应行步长对数，始终满足 $S \ge B$。)*

### 6.6 编译期 Swizzle 代码生成（Swizzle Codegen Mechanics）

当 `ComposeLayout` 绑定到 TIRx 的共享内存 Buffer 后，编译器在 Lowering 阶段会针对两类完全不同的消费者生成截然不同的底层代码：

```text
                  ComposeLayout(M, B, S, tile_layout)
                                  │
             ┌────────────────────┴────────────────────┐
             ▼                                         ▼
  【路径 A：硬件原生异步指令】                【路径 B：显式线程访存指令】
  TMA (cp.async.bulk.tensor)                ld.shared / st.shared / ldmatrix
  Blackwell UMMA (tcgen05.mma)              Epilogue SMEM 回写/读取
             │                                         │
             ▼                                         ▼
  1. 静态验证 (M,B,S) 与 TMA/UMMA           1. 逻辑坐标 (i, j) 降级为仿射偏移 m
     描述符枚举值（SWIZZLE_32B/64B/128B）   2. 插入位运算：
     及 LBO/SBO 完全一致                       shr -> and -> xor -> shl -> or
  2. 热路径发射【0 条额外 ALU 指令】，      3. 循环不变量外提（LICM）：
     XOR 置换完全由硬件地址单元实时完成        外层行掩码 ((i & mask) << M) 外提，
                                               内层每次访问仅耗 1 条 xor.b32 / LOP3！
```

1. **硬件原生路径（零指令开销）**：
   TMA 在从 GMEM 搬运分块写入 SMEM 时，硬件地址生成器直接按照 Tensor Map 中的 `SWIZZLE_128B` 模式写入置换后的物理地址；随后 `tcgen05.mma` 读取 SMEM 时，其 SMEM 描述符同样携带相同的 Swizzle 模式与 SBO/LBO。此时 TIRx 编译器把 `ComposeLayout` 作为**编译期契约（compile-time contract）**来校验生产者与消费者布局的一致性，生成代码时**无需发射任何软件位运算指令**。
2. **显式线程访问路径（代数化简与循环外提）**：
   当 Warp 线程在 Epilogue 或非 TMA 路径中直接读写带 Swizzle 的共享内存时，编译器会自动改写该 Buffer 的下标表达式。直接翻译原公式看似需要 5 条指令（`>>`, `&`, `>>`, `^`, `<<`, `|`），但编译器在 Lowering 时会利用**线性项正交性**做强力优化：
   - 对于上面的 `(8, 64)` `float16` 128B Swizzle，由于 `m` 的 `[M+S+B-1 : M+S]` 域仅取决于外层行循环变量 `i`，编译器会将 `row_xor = (i & 7) << 3` 提到内层列循环之外；
   - 原本的 `addr = (64 * i) | ((q ^ i) << 3) | r` 化简为 **`(base_row_addr + col_offset) ^ row_xor`**，在 PTX 层面只需一条 `xor.b32`，在 SASS 层面甚至常与基址计算融合进一条 `LOP3.LUT` 指令！
3. **`swizzle_inner=True` 与 `False` 的方向性**：
   常规模式（`swizzle_inner=True`）把高位源域 XOR 到低位目标域，保持高层索引（如行号 `i`）的单调分区不变、只重排行内 16B 块顺序；而 `swizzle_inner=False` 将异或方向镜像反转，用于需要对称置换或构造特定转置访问拓扑的场景。

---

## 七、深度推导与自测思考题

{% details 思考题 1：为什么合法 Swizzle 必须满足 S >= B？如果 S < B 会破坏什么性质？ %}

**核心结论**：当且仅当 $S \ge B$ 时，XOR 变换 $\sigma_{M,B,S}$ 既是**双射（Bijection，无地址碰撞）**，又是**自反的（Involution，即 $\sigma(\sigma(m)) = m$，正变换与逆变换完全相同）**。

**严格位级证明**：
忽略原样保留的低 $M$ 位，令 $x = m \gg M$，将 $x$ 的第 $t$ 位记作 $x[t] \in \{0, 1\}$。变换规则为：
$$
x'[t] = \begin{cases}
x[t] \oplus x[t + S], & 0 \le t < B \\
x[t], & t \ge B
\end{cases}
$$

- **情形 1（$S \ge B$）**：所有参与异或的源比特位索引 $t + S$ 都满足 $t + S \ge S \ge B$，因此这些高位比特在变换中**完全保持不变**：$x'[t + S] = x[t + S]$。
  对 $x'$ 再施加一次完全相同的变换：
  $$
  x''[t] = x'[t] \oplus x'[t + S] = (x[t] \oplus x[t + S]) \oplus x[t + S] = x[t] \quad (0 \le t < B)
  $$
  故 $\sigma(\sigma(m)) = m$。由于存在逆映射且逆映射就是自身，$\sigma$ 必为双射——绝不会有两个不同逻辑元素被映射到同一个物理地址！

- **情形 2（$S < B$）**：源比特域 $[S, S+B)$ 与目标比特域 $[0, B)$ 发生重叠！例如取 $B = 2, S = 1$：
  - $x'[0] = x[0] \oplus x[1]$
  - $x'[1] = x[1] \oplus x[2]$
  - $x'[2] = x[2]$
  此时虽然碰巧仍可逆（上三角矩阵），但**不再是自反变换**：再做一次变换得 $x''[0] = x'[0] \oplus x'[1] = x[0] \oplus x[2] \neq x[0]$！这会破坏硬件 TMA / UMMA 地址生成器依赖的“读写同一套对称 XOR 电路”设计，且在循环地址折叠中无法用单次异或还原逻辑地址。因此 TIRx 与 CuTe 均强制要求 $S \ge B$。

{% enddetails %}

{% details 思考题 2：对复合 TileLayout 计算元素 (3, 11) 的完整物理坐标集合 L(3, 11) %}

**题目**：沿用本章布局
```python
layout = TileLayout(
    S[(8, 2, 4, 2) : (4@laneid, 1@warpid, 1@laneid, 1)]
    + R[2 : 4@warpid]
    + 5@warpid
)
```
在输入形状 `shape=[8, 16]` 下，求：
1. `layout.apply(3, 11, shape=[8, 16])` 的返回值；
2. 该元素在 GPU 硬件上的完整物理坐标集合 $\mathcal{L}(3, 11)$。

**完整解答**：
1. **步骤 1 — 行优先展平**：
   $$\text{flat} = 3 \times 16 + 11 = 59$$
2. **步骤 2 — 按 `(8, 2, 4, 2)` 拆分**（后缀乘积 `16, 8, 2, 1`）：
   - $c_0 = \lfloor 59 / 16 \rfloor \bmod 8 = 3$（余 $11$）
   - $c_1 = \lfloor 11 / 8 \rfloor \bmod 2 = 1$（余 $3$）
   - $c_2 = \lfloor 3 / 2 \rfloor \bmod 4 = 1$（余 $1$）
   - $c_3 = 1 \bmod 2 = 1$
   拆分结果为 `(c0, c1, c2, c3) = (3, 1, 1, 1)`。
3. **步骤 3 — 按轴累加 + 固定偏移 `5@warpid`**：
   - `laneid` $= 3 \times 4 + 1 \times 1 = 13$
   - `warpid` $= 1 \times 1 + 5 = 6$
   - `m` $= 1 \times 1 = 1$
   因此，`layout.apply(3, 11, shape=[8, 16])` 返回 `{"laneid": 13, "warpid": 6, "m": 1}`（可用闭式公式复核：`laneid = 4*3 + (floor(11/2) mod 4) = 12 + (5 mod 4) = 13`，`warpid = floor(11/8) + 5 = 6`，`m = 11 mod 2 = 1`，完全吻合！）。
4. **叠加 Replica `R[2 : 4@warpid]`**：
   $\mathcal{R} = \{0@\text{warpid},\; 4@\text{warpid}\}$，因此完整物理坐标集合为：
   $$
   \mathcal{L}(3, 11) = \Bigl\{\, \{\text{laneid}: 13,\; \text{warpid}: 6,\; m: 1\},\;\; \{\text{laneid}: 13,\; \text{warpid}: 10,\; m: 1\} \,\Bigr\}
   $$
   即 **Warp 6 的 Lane 13** 与 **Warp 10 的 Lane 13** 各自在局部寄存器槽位 `m = 1` 中持有同一逻辑元素 `(3, 11)`。

{% enddetails %}

{% details 思考题 3：为 float8_e4m3 的 (8, 128) 共享内存 Tile 推导 128B Swizzle 参数并验算 Bank 分布 %}

**题目**：假设有一个行优先的 `(8, 128)` `float8_e4m3`（1 字节/元素）共享内存分块 `tile = TileLayout(S[(8, 128) : (128@m, 1@m)])`，应用 128B Swizzle。
1. 推导 `ComposeLayout` 的 `(per_element, swizzle_len, atom_len)` = `(M, B, S)`；
2. 写出物理元素地址 `addr(i, j)` 的显式公式；
3. 计算列 `j = 0` 跨 8 行（$i = 0 \dots 7$）命中的 Shared Memory Bank 序列。

**完整解答**：
1. **参数推导**：
   - 每个 `float8_e4m3` 占 1 字节，一个 16 字节向量组包含 $16 / 1 = 16$ 个连续元素，故保留低位比特数：
     $$M = \log_2(16) = 4$$
   - 一行宽 128 个元素 = 128 字节，共含 $128 / 16 = 8 = 2^3$ 个 16B 向量组，故异或域宽度 $B = 3$；
   - 相邻两行在右移 $M=4$ 位后相隔 $128 / 16 = 8 = 2^3$ 个向量组，故移位距离 $S = 3$（满足 $S \ge B$）。
   - 因此配置为 `ComposeLayout(per_element=4, swizzle_len=3, atom_len=3, tile_layout=tile)`。
2. **显式物理地址**：
   令 $q = \lfloor j / 16 \rfloor \in [0, 8)$，$r = j \bmod 16 \in [0, 16)$，则 $m = 128i + 16q + r$：
   - `low = r`
   - `x = m >> 4 = 8 * i + q`
   - `x2 = x ^ ((x >> 3) & 7) = 8 * i + (q ^ i)`
   - 恢复低 4 位得：
     $$\text{addr}(i, j) = 128 i + 16 (q \oplus i) + r$$
3. **列 `j = 0` 的 Bank 分布**：
   当 $j = 0$ 时，$q = 0, r = 0$，于是 $\text{addr}(i, 0) = 144 i$（字节地址亦为 $144 i$）。
   共享内存每 4 字节对应 1 个 Bank（共 32 个 Bank）：
   $$\text{bank}(i) = \left\lfloor \frac{144 i}{4} \right\rfloor \bmod 32 = (36 i) \bmod 32 = (4 i) \bmod 32$$
   随着 $i = 0, 1, 2, 3, 4, 5, 6, 7$，命中 Bank 依次为 **`0, 4, 8, 12, 16, 20, 24, 28`**——与 `float16` 的 128B Swizzle 在物理字节层级上呈现完全一致的 8-Bank 均匀分散效果！

{% enddetails %}

---

## 八、工程实践选型清单

- **标准 `tcgen05` TMEM 累加器**：优先调用 `tmem_datapath_layout(datapath, rows, cols)`，不要手工硬编码行映射。
- **自定义寄存器分片 / TMEM 多级缓冲 / 缩放因子布局**：使用 `TileLayout(S[...] + R[...] + offset)`；切记 `apply()` 仅返回基础坐标 $D(x) + O$，副本永远保存在 `layout.replica` 中。
- **共享内存 Bank 冲突消除**：使用 `ComposeLayout(per_element, swizzle_len, atom_len, tile_layout)` 包裹仅输出默认轴 `m` 的线性 `TileLayout`，并严格保持 TIRx 布局、TMA 描述符与 MMA 描述符三者的 Swizzle 模式完全同步。
