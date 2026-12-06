从手写的 TIRx Python 脚本到真正在 Blackwell / Hopper GPU 上高速执行的机器指令，中间横跨了多层语义鸿沟：高层分块原语（`TilePrimitiveCall`）、逻辑数据布局（Swizzle / TMEM Layout）、抽象线程坐标（`T.cta_id` / `T.thread_id`）、低精度类型合法化、Host/Device 异构拆分，以及目标特定的内联 PTX 与运行时 ABI 封装。本精学指南沿着 `tvm.compile(mod, target, tir_pipeline="tirx")` 的完整执行轨迹，系统展开从 **Python AST → TIRx → Layout Lowering → Intrinsic → CUDA / PTX** 的端到端编译架构，并逐条剖析 19 步 `tirx_pipeline` 与双端 Finalization 背后严格的 Pass 排序不变量（Pass-Ordering Invariants）。

## 1. 端到端编译全景图：从 Python AST 到 CUDA / PTX / SASS

在 Apache TVM（[`python/tvm/tirx/compilation_pipeline.py`](https://github.com/apache/tvm/blob/v0.26.0/python/tvm/tirx/compilation_pipeline.py)）中，`tvm.compile` 并非一步到位地把 Python 代码翻译成 CUDA，而是通过**渐进式降级（Progressive Lowering）**逐层剥离高层抽象，最终分裂为 CPU 端启动器与 GPU 端设备代码两条后端管线：

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ Stage 0 · 前端解析 (Frontend Parsing)                                        │
│   @T.prim_func Python 源码 ──(Python AST 解析 / TVMScript Parser)──▶        │
│   Authored TIRx IRModule                                                    │
│   含: T.device_entry / T.cta_id / T.thread_id / TilePrimitiveCall / Layout  │
└───────────────────────────────────┬─────────────────────────────────────────┘
                                    │ BindTarget(Target("cuda").with_host("llvm"))
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ Stage 1 · TIRx 核心降级 (Pass #1: LowerTIRx)                                 │
│   [1a] TilePrimitiveDispatch : copy/gemm/reduction ──▶ 后端具体实现          │
│                                T.cta_id/T.thread_id ──▶ T.launch_thread     │
│   [1b] LowerTIRxCleanup      : 逻辑 Layout 坐标 ──▶ 物理内存索引表达式        │
└───────────────────────────────────┬─────────────────────────────────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ Stage 2 · TIR 规范化、计算合法化与循环优化 (Pass #2 ~ #12)                    │
│   UnifyThreadBinding ─▶ StmtSimplify ─▶ LowerTIRxOpaque ─▶ FlattenBuffer    │
│   ─▶ BF16ComputeLegalize ─▶ NarrowDataType(32) ─▶ VectorizeLoop ─▶ Unroll   │
│   ─▶ StmtSimplify ─▶ CommonSubexprElim ─▶ FP8ComputeLegalize                │
│   产物: 扁平 1-D Buffer 访问、32-bit 安全索引、向量化/展开后的精简 TIR        │
└───────────────────────────────────┬─────────────────────────────────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ Stage 3 · 内存校验、Host/Device 拆分与存储合法化 (Pass #13 ~ #19)            │
│   VerifyMemory ─▶ AnnotateEntryFunc ─▶ SplitHostDevice ─▶ LowerIket         │
│   ─▶ MakePackedAPI ─▶ FP8StorageLegalize ─▶ BF16StorageLegalize             │
└───────────────────┬───────────────────────────────────────┬─────────────────┘
                    │                                       │
          ┌─────────▼──────────┐                 ┌──────────▼───────────┐
          │   Host PrimFunc    │                 │   Device PrimFunc    │
          │  (CPU 端启动器)     │                 │   (GPU Kernel 主体)   │
          └─────────┬──────────┘                 └──────────┬───────────┘
                    │ Host Finalization                     │ Device Finalization
                    │  1. LowerTVMBuiltin                   │  1. LowerWarpMemory
                    │  2. LowerIntrin                       │  2. StmtSimplify
                    ▼                                       │  3. LowerIntrin
          ┌────────────────────┐                            ▼
          │   C / LLVM IR      │                 ┌──────────────────────┐
          │ (Packed API 包装 +  │                 │   CUDA C++ + 内联PTX  │
          │  cuLaunchKernel)   │                 │ (__global__ / tcgen05│
          └─────────┬──────────┘                 │  / cp.async.bulk)    │
                    │ LLVM MCJIT / AOT           └──────────┬───────────┘
                    ▼                                       │ NVRTC / nvcc
              CPU 机器码 (.o)                          PTX ──(ptxas)──▶ SASS
```

下表总结了每一层降级边界的**输入抽象、消除的语义以及交付给下游的契约（Contract）**：

| 编译阶段 | 代表性 IR 节点 / 构造 | 本阶段消除的高层抽象 | 向下游交付的 IR 契约 |
| :--- | :--- | :--- | :--- |
| **AST → Authored TIRx** | `@T.prim_func`、`T.match_buffer`、`T.device_entry`、`T.cta_id`、`TilePrimitiveCall`、逻辑 `Layout` | Python 语法糖与动态作用域 | 静态强类型、带目标无关原语与布局注解的 `IRModule` |
| **Target 绑定** | `BindTarget(target)` | 硬件架构与 Host/Device 后端未知性 | `PrimFunc` 携带完整 `Target` 属性（如 `cuda` + `host=llvm`） |
| **TIRx Lowering (#1)** | `TilePrimitiveDispatch` + `LowerTIRxCleanup` | Tile 级高阶操作、抽象线程 ID、逻辑坐标布局 | 具体后端指令/循环序列、`T.launch_thread`、物理索引表达式 |
| **规范化与循环降级 (#2–#12)** | `LowerTIRxOpaque`、`FlattenBuffer`、`NarrowDataType(32)`、`VectorizeLoop`、`UnrollLoop`、`CSE` | 单位循环、多维 `BufferLoad/Store`、冗余 64-bit 索引、未合法化 BF16/FP8 计算 | 规范 1-D 扁平访存、紧凑 32-bit 索引、充分化简的合法算术 IR |
| **校验、拆分与 ABI (#13–#19)** | `VerifyMemory`、`AnnotateEntryFunc`、`SplitHostDevice`、`MakePackedAPI`、`*StorageLegalize` | 单函数混合 Host/Device 视角、裸 C 签名、无原生存储的低精度类型 | 独立 Host（Packed ABI）与 Device（Kernel ABI）`PrimFunc`；合法容器存储 |
| **双端 Finalization → Codegen** | Host：`LowerTVMBuiltin`、`LowerIntrin`<br>Device：`LowerWarpMemory`、`StmtSimplify`、`LowerIntrin` | `tvm_*` 运行时内建、warp 作用域缓冲、目标无关数学/硬件 Intrinsic | 可直接被 LLVM 与 CUDA 后端发射的底层 IR，最终编译为 CPU 机器码与 PTX/SASS |

<div class="callout" markdown="1">
**核心概念锚点：`PrimFunc` 与 `Finalization`**

- **`PrimFunc`**：TIR 中函数的核心 IR 节点。在 `SplitHostDevice` 之前，整个 Kernel 与其启动配置共存于同一个 `PrimFunc`；拆分后，原函数演化为 **host `PrimFunc`**（CPU 端启动器，负责解包参数、推导 `gridDim`/`blockDim` 并调用驱动启动接口），而提取出的 GPU 区域成为 **device `PrimFunc`**（真正的 GPU 计算体）。
- **`Finalization`（终结化）**：位于模块级 `tirx_pipeline` 之后、代码生成器（CodeGen）之前的最后一组**目标专属变换**。因为 Host（CPU/LLVM）与 Device（GPU/CUDA）所依赖的运行时与指令集截然不同，终结化必须在两者分叉后各自独立执行。
</div>

---

## 2. 核心阶段深度拆解：`LowerTIRx` 与前端规范化链

在 19 步 `tirx_pipeline` 中，第 1 步 `LowerTIRx` 是连接高层 TIRx DSL 与标准 TVM TIR 生态的桥梁。它的内部实现定义在 Apache TVM 的 [`src/tirx/transform/lower_tirx.cc`](https://github.com/apache/tvm/blob/v0.26.0/src/tirx/transform/lower_tirx.cc) 中，由两个严格的顺序子 Pass 构成：

```text
LowerTIRx = Sequential([ TilePrimitiveDispatch, LowerTIRxCleanup ])
```

### 2.1 `TilePrimitiveDispatch`：原语分派与线程坐标落地

1. **分块原语（`TilePrimitiveCall`）后端分派**：TIRx 将 `copy`（异步/同步数据搬运）、`gemm`（矩阵乘累加）、`reduction`（规约）等分块操作统一抽象为 `TilePrimitiveCall` 节点。`TilePrimitiveDispatch` 读取 `BindTarget` 写入的硬件目标信息，为每个 `TilePrimitiveCall` 匹配具体的后端实现——例如根据架构能力展开为向量化加载循环、TMA 异步搬运、Tensor Core MMA / UMMA 内联原语，或 Warp 级规约序列。
2. **抽象执行作用域落地**：将 `T.cta_id([grid_x, ...])` 与 `T.thread_id([block_x, ...])` 等与具体后端解耦的标识符，改写为带有启动维度（launch extent）的标准 TIR 线程绑定 `T.launch_thread("blockIdx.x", ...)` 与 `T.launch_thread("threadIdx.x", ...)`，并结合 `T.device_entry()` 确立设备端执行区域的边界。

### 2.2 `LowerTIRxCleanup`：逻辑布局到物理地址代数的展开

在 TIRx 中，开发者对 Shared Memory 或寄存器分片进行访存时使用的是**逻辑坐标** $(r, c)$，而缓冲区背后可能绑定了带有跨步（Stride）、分块（Tile）或 XOR Swizzle 的逻辑 `Layout` 对象。`LowerTIRxCleanup` 负责将受支持的逻辑布局应用到所有缓冲区访问节点上，把逻辑下标 $(r, c)$ 显式展开为具体的物理坐标/偏移算术表达式：

$$
\text{Buffer}[r, c]_{\text{logical}} \;\xrightarrow{\;\texttt{LowerTIRxCleanup}\;}\; \text{Buffer}\big[\,\phi_{\text{layout}}(r, c)\,\big]_{\text{physical}}
$$

展开之后，下游所有传统 TIR Pass 都不必理解 TIRx 的 Layout 对象，而只需处理标准的 `PrimExpr` 整数代数即可。

### 2.3 `LowerTIRx` 到 `FlattenBuffer` 的交接边界

为什么经过 `LowerTIRx` 后不能立刻做循环优化，而要先经过 #2–#5？因为 `LowerTIRx` 结束时，IR 中仍残留四类“未规整”结构：

```text
[1] LowerTIRx
    └── 产出: 具体原语实现 + 物理索引 + T.launch_thread（可能含重复绑定与单位循环）
[2] UnifyThreadBinding
    └── 合并重复的 threadIdx / blockIdx 绑定，使同一硬件轴仅有一个规范 Var
[3] StmtSimplify
    └── 化简 Layout 展开后产生的复杂整除/取模/乘加表达式
[4] LowerTIRxOpaque
    └── 转换残留的线程绑定循环、删除无注解的 extent=1 单位循环、规范化循环 pragma
[5] FlattenBuffer
    └── 将剩余多维 TIR BufferLoad/BufferStore 统一降维为 1-D 线性偏移访问
```

<div class="callout" markdown="1">
**工程边界辨析：`LowerTIRxCleanup` vs `LowerTIRxOpaque` vs `FlattenBuffer`**

- **`LowerTIRxCleanup`** 处理的是 **TIRx 逻辑 Layout 语义**（例如 Swizzle/逻辑分块到物理坐标的映射）。
- **`LowerTIRxOpaque`** 处理的是 **TIRx 控制流残留**（线程绑定循环、未注解的单位循环 `for i in range(1)`、TIRx 专有循环 pragma）。
- **`FlattenBuffer`** 处理的是 **标准 TIR 多维张量语义**（将多维形状 $(D_0, D_1, \dots, D_{k-1})$ 按行主序/步长展平为 1-D 缓冲区偏移）。三者职责严格正交，且必须按 `1 → 2 → 3 → 4 → 5` 顺序串联。
</div>

---

## 3. 19 步 `tirx_pipeline` 全景表与 Pass 排序不变量推导

### 3.1 完整 19 步 Pass 清单（含 `PassContext` 控制项）

下表完整保留了 `tirx_pipeline` 的全部 19 个 Pass，并标注了关键 `PassContext` 开关及其上下游契约：

| # | 所属阶段 | Pass 名称 | 核心变换与开关控制 | 依赖的上游前提 / 服务于哪个下游 |
| :-: | :--- | :--- | :--- | :--- |
| 1 | TIRx 降级 | `LowerTIRx` | `TilePrimitiveDispatch` + `LowerTIRxCleanup` | 依赖 `BindTarget`；为全管线消除 TIRx 专有节点 |
| 2 | TIR 规范化 | `UnifyThreadBinding` | 合并等价 `threadIdx`/`blockIdx` 绑定，每轴唯一声明 | 消除 #1 多原语分派产生的重复轴变量，保障支配关系分析 |
| 3 | TIR 规范化 | `StmtSimplify` | 第一次算术与控制流表达式化简 | 折叠 #1 展开的 Layout 索引代数，暴露常量与单位循环 |
| 4 | TIR 规范化 | `LowerTIRxOpaque` | 转换线程绑定循环、消除未注解单位循环、规范化循环 pragma | 依赖 #3 暴露的常量边界；为 #5 及循环降级清理控制流 |
| 5 | TIR 规范化 | `FlattenBuffer` | 将剩余多维 `BufferLoad`/`BufferStore` 展平为一维索引 | 为 #7 区间分析与 #8 向量化提供显式线性地址表达式 |
| 6 | 计算合法化 | `BF16ComputeLegalize` | 硬件无原生 `bfloat16` 计算时，提升至 `float32` 合法计算 | 在循环降级与 CSE 前暴露真实 `fp32` 算术，供 #8–#11 优化 |
| 7 | TIR 规范化 | `NarrowDataType(32)` | 可证明不溢出时，将索引与循环变量窄化为 32 位 | 依赖 #5 展平后的完整 1-D 索引区间；避免 #8/#9 复制 64-bit 索引 |
| 8 | 循环降级 | `VectorizeLoop` | 降级 `T.vectorized` 为向量运算（`tir.disable_vectorize` 时改为标量化） | 依赖 #5 连续 1-D 访存与 #7 的 32-bit 索引 |
| 9 | 循环降级 | `UnrollLoop` | 展开 `T.unroll` 循环；普通定长循环仅在对应配置或 pragma 启用时自动展开 | 在向量化之后展开外层/标量循环，暴露大量编译期常量 |
| 10 | TIR 规范化 | `StmtSimplify` | 第二次表达式化简 | 折叠 #8 向量车道索引与 #9 循环展开代入的常量，规范化 AST |
| 11 | TIR 规范化 | `CommonSubexprElim` | 提升重复子表达式到临时变量（受 `tir.disable_cse_tir` 控制） | 依赖 #10 规范化后的标准形式，最大化结构哈希命中率 |
| 12 | 计算合法化 | `FP8ComputeLegalize` | 硬件无原生 `float8` 计算时，提升为受支持类型（默认 `float32`） | 在循环优化与 CSE 之后对剩余非原生 FP8 计算执行合法化 |
| 13 | 校验与 ABI | `VerifyMemory` | 校验宿主机端代码绝不直接解引用设备端内存 | 必须在 #15 拆分前执行，此时 Host/Device 上下文仍在同一函数内 |
| 14 | 校验与 ABI | `AnnotateEntryFunc` | 标记唯一函数（或多函数模块中唯一对外可见的 `PrimFunc`）为入口 | 必须在 #15 之前标记，防止拆分出新设备函数后产生入口歧义 |
| 15 | 校验与 ABI | `SplitHostDevice` | 识别设备区域、拆分 Host/Device `PrimFunc`，降级为 Kernel 启动 ABI | 依赖 #1/#2 线程绑定与 #13/#14；产生两条独立后端函数 |
| 16 | 校验与 ABI | `LowerIket` | 常规构建移除 NVIDIA IKET 注解；启用 IKET 时降级为 tracing 代码 | 作用于拆分后的函数，不干扰早期优化与 Host/Device 切分 |
| 17 | 校验与 ABI | `MakePackedAPI` | 将 Host 函数改写为 TVM 运行时的打包函数（packed-function）ABI | 必须在 #15 之后，仅包装 Host 启动器而不污染 Device Kernel 签名 |
| 18 | 存储合法化 | `FP8StorageLegalize` | 硬件无原生 `float8` 存储时，改用 `uint8` 容器存储 | 置于管线末尾：在所有计算合法化与 ABI 签名确立后重解释存储位宽 |
| 19 | 存储合法化 | `BF16StorageLegalize` | 硬件无原生 `bfloat16` 存储时，改用 `uint16` 容器存储 | 置于管线末尾：避免 `uint16` 容器位模式干扰前述浮点语义与 ABI |

### 3.2 为什么顺序不能随意调换？六大核心排序不变量（Pass-Ordering Rationale）

理解编译器管线的关键，不是死记 19 个名字，而是掌握支撑这份顺序的 **6 条硬性依赖链**：

#### 依赖链 1：`UnifyThreadBinding` (#2) → `StmtSimplify` (#3) → `LowerTIRxOpaque` (#4) → `FlattenBuffer` (#5)
当单个 Kernel 包含多个 `TilePrimitiveCall`（例如先做一次 `copy` 再做一次 `gemm`）时，`TilePrimitiveDispatch` 可能各自生成独立的 `threadIdx.x` 绑定变量 `tx_1`、`tx_2`。如果不先通过 `UnifyThreadBinding` 将它们合并为同一个 `Var`，`StmtSimplify` 就无法化简跨语句的同类项（如 `tx_1 - tx_2`），`FlattenBuffer` 之后的公共子表达式分析也会失效。紧接着 `LowerTIRxOpaque` 剥离单位循环（`extent == 1`）并规整循环 pragma，确保 `FlattenBuffer` 生成的 1-D 偏移公式里不包含乘以 `0` 的冗余维度项。

#### 依赖链 2：`FlattenBuffer` (#5) → `NarrowDataType(32)` (#7) → `VectorizeLoop` (#8) / `UnrollLoop` (#9)
在 GPU 上，64 位整数乘法与乘加通常需要拆分为多条 32 位指令（例如 `IMAD.WIDE` 及成对的 32-bit 寄存器），直接推高每个线程的寄存器占用（Register Pressure），进而拉低 SM 占用率（Occupancy）。
- **为何必须在 `FlattenBuffer` 之后？** 只有当多维坐标 $(i_0, i_1, \dots)$ 全部展开为 1-D 偏移表达式 $E(i_0, i_1, \dots)$ 后，编译器才能精确求解 $E$ 的值域上界，证明 $\max |E| < 2^{31}$ 从而安全窄化为 `int32`。
- **为何必须在 `VectorizeLoop` 与 `UnrollLoop` 之前？** 向量化与循环展开会将循环体中的索引表达式复制多份（例如展开因子 $U = 8$ 时复制 8 份）。先将所有安全索引窄化为 32 位，可防止 64 位索引计算被成倍放大，同时为向量化访存（如 `float4` / 128-bit LDG）生成紧凑的 32-bit 偏移计算。

#### 依赖链 3：`VectorizeLoop` (#8) → `UnrollLoop` (#9) → `StmtSimplify` (#10) → `CommonSubexprElim` (#11)
这是一条经典的“变换 → 暴露冗余 → 规范化 → 消除冗余”优化闭环：
1. `VectorizeLoop` 先把最内层连续 `T.vectorized` 循环合成为宽向量指令（若 `PassContext` 开启 `tir.disable_vectorize`，则回退为标量化）；
2. `UnrollLoop` 将 `T.unroll` 循环体复制并代入具体的常量迭代号 $k = 0, 1, \dots, U-1$；
3. 代入常量后，大量原本含变量 $k$ 的偏移与掩码瞬间变成可折叠的常数表达式（如 `(base + k * 4) % 16`），因此**必须插入第二次 `StmtSimplify` (#10)** 将所有展开分支折叠并规整为统一的代数范式；
4. 最后由 `CommonSubexprElim` (#11) 扫描规范化后的 IR，将跨展开迭代重复出现的基址偏移（如 `bx * 256 + row * stride`）提取为公共临时变量（可通过 `tir.disable_cse_tir` 关闭以做消融测试或控制寄存器压力）。

#### 依赖链 4：计算合法化与存储合法化的“前/中/尾”三段分离
`BF16ComputeLegalize` (#6)、`FP8ComputeLegalize` (#12) 与 `FP8StorageLegalize` (#18)、`BF16StorageLegalize` (#19) 并没有堆在一起，原因在于**算术语义**与**容器位表示**的生命周期不同：
- **计算合法化（Compute Legalize）**解决的是“硬件 ALU 能否执行该类型的算术运算”。将 `BF16ComputeLegalize` 放在 #6，使得 `bfloat16 → float32` 的类型转换和浮点算术能够充分接受后续 #8–#11 的向量化、展开与 CSE 优化；将 `FP8ComputeLegalize` 放在 #12，使其在循环展开与 CSE 之后兜底合法化剩余不支持原生 FP8 计算的运算（默认提升至 `float32`）。
- **存储合法化（Storage Legalize）**解决的是“目标后端内存/寄存器类型系统能否直接声明该类型变量”。若过早将 `float8`/`bfloat16` 缓冲区改成 `uint8`/`uint16`，会破坏浮点类型检查，也会让 `MakePackedAPI` (#17) 生成错误的运行时张量 `DLDataType` 校验。因此两者必须押后至 #18、#19。

#### 依赖链 5：校验与 ABI 五步锁链（#13 → #14 → #15 → #16 → #17）
这五个 Pass 之间存在严格的前置条件：
1. `VerifyMemory` (#13) 趁 Host 与 Device 代码尚未分离、完整作用域信息仍在时，静态拦截“CPU 直接解引用 GPU 指针”的非法访存；
2. `AnnotateEntryFunc` (#14) 在模块只有单个对外可见函数时打上入口标签——如果等到 `SplitHostDevice` 之后再标注，模块里已经多出了设备端 `PrimFunc`，入口归属语义会被破坏；
3. `SplitHostDevice` (#15) 依据线程绑定与设备区域，把一个 `PrimFunc` 切成 Host 启动器 + Device Kernel，并将跨端调用降级为底层 Kernel 启动 ABI；
4. `LowerIket` (#16) 在拆分完成后的函数上处理 NVIDIA IKET（In-Kernel Execution Tracing）注解（常规构建直接剥离，开启 tracing 时降级为记录指令）；
5. `MakePackedAPI` (#17) 仅对带入口标签的 Host 函数套上 TVM 运行时统一调用约定（Packed Function ABI），而保持 Device Kernel 的原始设备端参数列表不动。

#### 依赖链 6：双端终结化（Host vs Device Finalization）的分叉
完成 19 步模块级 `tirx_pipeline` 后，Host 与 Device 正式分道扬镳：
- **Host Finalization**：
  - `LowerTVMBuiltin`：将 `tvm_stack_alloca`、`tvm_call_packed`、`tvm_struct_get` 等运行时内建宏降级为底层指针与栈操作；
  - `LowerIntrin`：将目标无关的数学/位操作内联原语降级为 CPU / LLVM 目标指令。
- **Device Finalization**：
  - `LowerWarpMemory`：将声明在 `warp` 内存作用域中的缓冲区降级为线程私有寄存器配合 GPU Warp Shuffle（如 `__shfl_sync`）的数据交换指令；
  - `StmtSimplify`：清理 `LowerWarpMemory` 新引入的 lane 计算与掩码表达式；
  - `LowerIntrin`：将 GPU 内联原语降级为 CUDA C++ 内置函数或内联 PTX 指令，最终交由 CUDA CodeGen 输出源码。

---

## 4. 端到端实战追踪：`scale` Kernel 的四级 IR 演化

下面用最精炼的 `scale` Kernel（处理 1,024 个 `float32` 元素，4 个 CTA × 256 线程/CTA）追踪代码如何跨越上述各个编译阶段。

### 快照 0：手写 TIRx（抽象线程标识符）

```python
import tvm
from tvm.script import tirx as T

@T.prim_func
def scale(A_ptr: T.handle, B_ptr: T.handle):
    A = T.match_buffer(A_ptr, (1024,), "float32")
    B = T.match_buffer(B_ptr, (1024,), "float32")
    T.device_entry()
    bx = T.cta_id([4])
    tx = T.thread_id([256])
    B[bx * 256 + tx] = A[bx * 256 + tx] * T.float32(2.0)
```

- `T.device_entry()` 标定了进入 GPU 执行区域的起点，既指导 `LowerTIRx` 建立线程绑定，也为下游 `SplitHostDevice` 提供切分边界。
- `T.cta_id([4])` 与 `T.thread_id([256])` 分别声明沿 $x$ 维度的 4 个 CTA 与每 CTA 256 线程；此刻 `bx`、`tx` 尚属抽象 TIRx 标识符。

### 快照 1：`LowerTIRx` 之后（标准 TIR 线程绑定）

`TilePrimitiveDispatch` 将抽象线程标识符落地为具体硬件轴绑定（省略缓冲区声明后的核心计算等价形式）：

```python
with T.launch_thread("blockIdx.x", 4) as bx:
    tx = T.launch_thread("threadIdx.x", 256)
    B[bx * 256 + tx] = A[bx * 256 + tx] * T.float32(2.0)
```

此时产物仍是 TIR（而非 CUDA C++），但抽象的 `T.cta_id` / `T.thread_id` 已完全转化为带有明确 launch extent 的 `blockIdx.x` 与 `threadIdx.x` 绑定。

### 快照 2：`SplitHostDevice` 与 `MakePackedAPI` 之后（双端分离）

经过规范化、验证与 `SplitHostDevice` 后，单个 `scale` 函数一分为二：

```text
host launcher (generated from scale)
  `-- launch scale_kernel with gridDim.x = 4 and blockDim.x = 256

device scale_kernel
  `-- each GPU thread multiplies one input element by 2
```

- **Host 端**：保留参数校验、启动配置（`gridDim.x = 4, blockDim.x = 256`）与驱动发射调用，并由 `MakePackedAPI` 包装为 TVM 运行时可统一调用的 Packed API。
- **Device 端**：只保留纯粹的逐元素计算体，准备进入 Device Finalization 与 CUDA 代码生成。

### 快照 3：最终 CUDA 代码生成与一般长度边界推广

CUDA 后端最终为设备端 `PrimFunc` 发射等价于如下结构的 `__global__` Kernel：

```cuda
__global__ void scale_kernel(float* A, float* B) {
    int i = blockIdx.x * 256 + threadIdx.x;
    B[i] = A[i] * 2.0f;
}
```

这里无需 `if` 边界判断是因为 $4 \times 256 = 1024$ 恰好整除。对于任意一般向量长度 $N$，当每 CTA 线程数为 $B = 256$ 时，应使用向上取整确定网格规模，并对越界线程施加保护谓词：

$$
\text{gridDim.x} = \left\lceil \frac{N}{256} \right\rceil = \left\lfloor \frac{N + 255}{256} \right\rfloor, \qquad \text{guard: } i = \texttt{blockIdx.x} \cdot 256 + \texttt{threadIdx.x} < N
$$

---

## 5. 可运行实践：截断管线检查中间 IR 与导出最终 CUDA

在开发或排障复杂 GPU Kernel 时，**把编译管线当成可单步调试的流水线**是最有效的工程习惯。

### 5.1 仅运行至 `LowerTIRx`，打印中间 IR

先将 `scale` 装入以 `"main"` 为入口名的 `IRModule`，通过 `tvm.target.Target("cuda").with_host("llvm")` 同时指定 GPU 后端为 CUDA、CPU 启动器后端为 LLVM，附加 `BindTarget` 后单独调用 `LowerTIRx`：

```python
from tvm.tirx import transform as TT

target = tvm.target.Target("cuda").with_host("llvm")
mod = tvm.IRModule({"main": scale})
mod = TT.BindTarget(target)(mod)
mod = TT.LowerTIRx()(mod)         # run LowerTIRx to lower abstract thread IDs
print(mod.script())               # inspect the IR after LowerTIRx
```

运行后检查两点：输出中已出现 `blockIdx.x` 与 `threadIdx.x` 的线程绑定，且原始 `T.cta_id` / `T.thread_id` 调用已完全消失。

### 5.2 运行完整管线，导出生成的 CUDA 源码

调用 `tvm.compile(..., tir_pipeline="tirx")` 完成全部 19 步管线与双端 Finalization；由于宿主机模块只导入了一个设备端模块，`exe.mod.imports[0]` 即为生成的 CUDA 模块，调用 `inspect_source()` 即可查看完整 CUDA 源码：

```python
exe = tvm.compile(tvm.IRModule({"main": scale}), target=target, tir_pipeline="tirx")
cuda_mod = exe.mod.imports[0]
print(cuda_mod.inspect_source())
```

输出中将清晰呈现 `blockIdx.x`、`threadIdx.x` 以及对输入元素乘以 2 的逐元素计算代码。

<div class="callout" markdown="1">
**实用调试技巧：利用 `PassContext` 控制优化行为**

当你想确认某条异常指令是否由向量化或公共子表达式消除引入时，无需修改 Kernel 源码，直接用 `tvm.transform.PassContext` 包裹 `tvm.compile` 即可对比生成代码差异：
- `config={"tir.disable_vectorize": True}`：令 #8 `VectorizeLoop` 将 `T.vectorized` 改为标量化；
- `config={"tir.disable_cse_tir": True}`：跳过 #11 `CommonSubexprElim`，排查 CSE 提升临时变量导致的寄存器膨胀问题。
</div>

---

## 6. 深度推导与自测思考题

{% details 思考题 1：Pass 排序反例推导——调换关键 Pass 会引发什么具体故障？ %}
**问题**：假设有人误改了 `tirx_pipeline` 的顺序，分别出现以下两种改动，请从编译器 IR 不变量的角度推演具体会发生什么错误：
1. 将 `AnnotateEntryFunc` (#14) 移到 `SplitHostDevice` (#15) 之后；
2. 将 `BF16StorageLegalize` (#19) 提前到 `BF16ComputeLegalize` (#6) 之前。

**完整推导**：
1. **调换 #14 与 #15**：
   - `AnnotateEntryFunc` 的语义是“将模块中唯一的 `PrimFunc`（或唯一对外可见的 `PrimFunc`）标记为入口函数”。
   - 在 `SplitHostDevice` 之前，模块只有单个 `scale` 函数，入口归属唯一确定。
   - 一旦先运行 `SplitHostDevice`，模块中会同时出现 `scale`（Host 启动器）与 `scale_kernel`（Device Kernel）两个函数；如果两者可见性尚未区分干净，`AnnotateEntryFunc` 要么因发现多个候选函数而无法自动确定唯一入口（导致后续 `MakePackedAPI` 漏包装 Host 入口，运行时找不到 Packed Function），要么错误地为设备端函数打上入口标签，引发后续 ABI 改写崩溃。
2. **将 #19 提前到 #6 之前**：
   - `BF16StorageLegalize` 会把 `bfloat16` 的存储容器改写为 `uint16`，并在读写边界插入位重解释（reinterpret / bitcast）。
   - 如果在 `BF16ComputeLegalize` 之前就完成存储容器替换，缓冲区与局部声明的类型信息被过早退化为无符号整数 `uint16`，不仅会让中间的向量化（#8）、算术化简（#10）和 CSE（#11）面对大量显式 bitcast 与整数位打包操作而丧失代数化简机会，还会导致 `MakePackedAPI` (#17) 在生成运行时参数类型检查时与原始 `bfloat16` `DLDataType` 语义发生冲突。
   - 因此，**先合法化计算语义（#6 / #12），再完成全部优化与 ABI 封装（#7–#17），最后才把不支持原生存储的缓冲区降级为整数容器（#18 / #19）**，是类型系统保持一致性的必然要求。
{% enddetails %}

{% details 思考题 2：NarrowDataType(32) 的数学安全条件与 GPU 寄存器收益量化 %}
**问题**：为什么 `NarrowDataType(32)` (#7) 必须位于 `FlattenBuffer` (#5) 之后？给定一个形状为 $(M, K)$、按行主序展平的一维缓冲区，写出允许将其线性索引安全窄化为有符号 32 位整数的数学充分条件，并解释在现代 NVIDIA GPU 上这样做为何能直接提升性能。

**完整推导**：
1. **数学安全条件**：
   - 在 `FlattenBuffer` 之后，二维访问 $A[r, c]$（其中 $0 \le r < M,\; 0 \le c < K$）被显式展平为线性索引表达式：
     $$
     \text{idx}(r, c) = r \cdot K + c
     $$
   - 区间分析器（Analyzer / IntSet）沿循环边界向上推导所有中间子表达式的值域 $[L, U]$。要证明该索引及其所有中间项在有符号 32 位整型（`int32`）下绝对不溢出，必须满足：
     $$
     -2^{31} \le L \quad \text{且} \quad U = (M - 1)\cdot K + (K - 1) = M \cdot K - 1 \le 2^{31} - 1 = 2{,}147{,}483{,}647
     $$
   - 若在 `FlattenBuffer` 之前做窄化，多维坐标 $r < M$ 和 $c < K$ 各自看似都在 32 位范围内，但展平后的乘积项 $r \cdot K$ 在大张量（如 $M \cdot K > 2^{31}$）下可能溢出 `int32`；反过来，若未展平则无法对展平后生成的隐式步长表达式执行窄化。因此 `FlattenBuffer` → `NarrowDataType(32)` 构成严格的先后依赖。
2. **GPU 硬件与寄存器收益**：
   - NVIDIA GPU（Ampere / Hopper / Blackwell）的通用寄存器文件以 **32-bit 标量寄存器**为基本分配单元。一个 `int64` 循环变量或索引临时量占用 **2 个 32-bit 寄存器**，而 `int32` 仅占用 **1 个**。
   - 在 `UnrollLoop` (#9) 展开前将索引窄化为 32 位，可使每条地址计算指令从 64-bit 模拟序列退化为单条 32-bit `IMAD` / `IADD3`，并将与索引相关的活跃寄存器数量近似减半；对于高计算密度或双缓冲的 GEMM / Attention Kernel，这直接缓解寄存器溢出（Register Spilling）至 Local Memory 的风险。
{% enddetails %}

{% details 思考题 3：实战排障——如何在 30 秒内二分定位异常 CUDA 代码的责任 Pass？ %}
**问题**：你编写了一个带 `T.unroll` 和 `T.vectorized` 的 TIRx Kernel，发现最终 `inspect_source()` 打印出的 CUDA 代码里出现了未折叠的复杂下标或多余的标量循环。如何利用本附录介绍的编译器内部接口快速定位是哪个 Pass 没有按预期触发？

**排查工作流**：
1. **第一刀：隔离 `LowerTIRx`（#1）**：
   先运行 `BindTarget(target)` + `TT.LowerTIRx()` 并打印 `mod.script()`。确认：
   - 所有 `TilePrimitiveCall` 是否分派到了预期的后端实现；
   - `T.cta_id` / `T.thread_id` 是否全部转为 `T.launch_thread`；
   - 逻辑 `Layout` 是否已在 `LowerTIRxCleanup` 中展开为预期的物理坐标表达式。
2. **第二刀：切分规范化链（#2–#5）与循环降级链（#6–#11）**：
   使用 `tvm.transform.Sequential([...])` 按阶段截取 `tirx_pipeline` 的子序列打印 IR：
   - 在 `#5 FlattenBuffer` 后检查 1-D 偏移是否具备连续步长（stride = 1），这是 `#8 VectorizeLoop` 能否成功向量化的前提；
   - 在 `#7 NarrowDataType(32)` 后检查索引类型是否为 `int32`；
   - 在 `#10 StmtSimplify` 后检查 `#9 UnrollLoop` 展开的循环是否已完全消除，常量表达式是否折叠干净。
3. **第三刀：用 `PassContext` 做开关消融**：
   分别在 `with tvm.transform.PassContext(config={"tir.disable_vectorize": True}):` 和 `with tvm.transform.PassContext(config={"tir.disable_cse_tir": True}):` 下重新 `inspect_source()`，即可立刻判断异常指令（如寄存器暴涨或标量化回退）究竟源自向量化还是 CSE。
4. **第四刀：检查双端 Finalization**：
   若 `#19` 之前的 IR 完全正常，而最终 CUDA 源码异常（例如出现意外的共享内存回退或未降级的内建调用），则焦点直接锁定在 Device Finalization（`LowerWarpMemory` → `StmtSimplify` → `LowerIntrin`）或 CUDA CodeGen 本身。
{% enddetails %}
