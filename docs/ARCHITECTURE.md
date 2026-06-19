# Qibo Architecture White Paper

## 1. Problem Statement

Apple M4 芯片拥有三个计算单元：

| 设备 | 理论峰值 | 官方训练 API |
|------|---------|-------------|
| CPU (4P+6E) | ~2 TFLOPS FP32 | ✅ Accelerate/vDSP |
| GPU (10核) | ~4.6 TFLOPS FP16 | ✅ MLX/MPS/Metal |
| ANE (16核) | **15.8 TFLOPS FP16** | ❌ 仅推理 (CoreML) |

ANE 拥有 M4 上最强的浮点算力，但被苹果锁定为仅推理。
社区逆向工程（[0xSojalSec/Apple-Neural-Engine](https://github.com/0xSojalSec/Apple-Neural-Engine),
[mechramc/Orion](https://github.com/mechramc/Orion)）实现了训练，但面临**编译瓶颈**：
每次权重更新都需要重新编译 ANE 程序（~4.2s 全量编译），导致 ANE 利用率仅 5-9%。

**核心矛盾**：ANE 算力最强，但编译开销使其无法用于迭代训练。

## 2. System Architecture

Qibo 采用四层分层架构：

```
Layer 4: 用户模型 (PyTorch / MLX)
    ↓ @qibo.device("auto")
Layer 3: 异构计算图编译器 (Qibo Compiler)
    ├── 图捕获 (JIT)
    ├── 代价模型 (Cost Model)
    ├── 设备映射 (Device Placement)
    ├── 流水线重叠调度 (Pipeline Scheduler)
    ├── 容错降级 (Watchdog + Fallback)
    └── 预编译缓存 (ANE Program Cache)
    ↓
Layer 2: 设备后端 (GPU | ANE | CPU)
    ↓
Layer 1: M4 统一内存 (零拷贝共享)
```

## 3. Key Innovations

### 3.1 Pre-compiled ANE Program Pool

**问题**：每次 `ane_matmul` 调用编译新 ANE 程序（18ms），AN计算仅 0.2ms。

**方案**：预编译已知形状的 ANE 程序为 donor，运行时用 `patch_weights`
创建新程序（从 donor 复制 net.plist + 写入新 BLOBFILE → `loadWithQoS:`），
跳过 `compileWithQoS:`。

```
传统: compile(18ms) → eval(0.2ms) → release  每调用 18.2ms
Qibo: pool.matmul → patch_weights(3ms) → eval(0.2ms)  每调用 3.2ms
```

**效果**：对标准 Transformer 维度（768×768），**5.8× 加速**。

### 3.2 Delta Weight Patching

基于 Orion 的核心发现：编译后的 ANE 程序的 `net.plist`（编译产物）可复用，
只需替换 BLOBFILE 数据文件并调用 `loadWithQoS:`，完全绕过 `ANECCompile()`。

- `patch_weights`: 创建新程序，从 donor 复制 net.plist
- `delta_update`: 原地更新权重（unload → 覆盖 data 文件 → reload）
- 不消耗 ~119 编译预算限制

**验证**：500 次连续 patch 零失败，p50=2.1ms，无内存泄漏。

### 3.3 Pipeline Scheduler with Double Buffering

不同设备的计算可并发执行（统一内存无拷贝）：

```
时间轴 →
GPU:  |▐ Attn_L0 ▐████ FFN_L0 ████|▐ Attn_L1 ▐████ FFN_L1 ██|
ANE:  |██████ QKV_L0 ████████|██████ W1W3_L0 ███|
CPU:  |▐ Emb ▐|▐ Loss ▐|▐ Adam ▐|▐ Emb ▐|▐ Loss ▐|
```

双缓冲策略：
- Buffer A：当前步使用的 ANE 程序
- Buffer B：后台 `patch_weights` 生成的新程序
- 在 `optimizer.step()` 后 swap，同步验证 L2 范数一致性

### 3.4 Bridge Tax Quantification

定义了可量化的算子分配决策指标：

```
bridge_tax = bridge_overhead / compute_speedup
```

- `bridge_tax < 0.2` → 🟢 **GOLD**：ANE 显著加速
- `0.2 ≤ bridge_tax < 3.0` → 🟡 **OK**：ANE 可用
- `bridge_tax ≥ 3.0` → 🔴 **SKIP**：不值得

细分桥接耗时（numpy→ANE + ANE→numpy），精确定位瓶颈在 Python 包装还是内存拷贝。

### 3.5 Three-Tier Fault Tolerance

```
Watchdog 监控
├── 每个 ANE 任务: 超时阈值 = 预估 × 3.0
├── 失败 > 2 次 → 算子级 fallback (GPU 重算)
├── 总失败率 > 5% → 全局降级（纯 GPU）
└── 自动恢复 + 代价模型更新
```

## 4. Implementation

### 4.1 C Layer (`libqibo_ane.dylib`)

约 800 行 Objective-C，封装 AppleNeuralEngine.framework 私有 API：

| API | 功能 |
|-----|------|
| `qibo_ane_compile` | MIL 文本 → ANE 程序 (compileWithQoS + loadWithQoS) |
| `qibo_ane_eval` | 执行 ANE 程序 (IOSurface I/O + FP32↔FP16) |
| `qibo_ane_patch_weights` | 从 donor 创建新程序 (net.plist copy, 跳过 compileWithQoS) |
| `qibo_ane_delta_update` | 原地权重重载 (unload → overwrite → reload) |
| `qibo_ane_cache_*` | 程序缓存 (NSMutableDictionary + @synchronized) |

### 4.2 Python Layer (`qibo.*`)

约 1200 行 Python：

| 模块 | 行数 | 功能 |
|------|------|------|
| `ane_ops.py` | ~400 | 15 个 C 函数的 ctypes 绑定 |
| `program_pool.py` | ~170 | 预编译池 (形状 → 程序句柄 → matmul) |
| `scheduler.py` | ~280 | PipelineScheduler + Watchdog |
| `placer.py` | ~200 | 代价模型 + 静态/动态设备映射 |
| `device.py` | ~120 | Device/DeviceKind 枚举 |

### 4.3 OpenMythos Adaptation (`qibo_mythos.*`)

约 500 行 Python，非侵入式 PyTorch 模型包装：

| 模块 | 功能 |
|------|------|
| `ane_placement.py` | mythos_1b 逐层 Placement 标注 (30+ layers) |
| `model_wrapper.py` | `register_forward_hook` 拦截 Linear 层 |
| `pipeline.py` | `extract_ane_shapes` + `QiboOpenMythosTrainer` |

## 5. Validation

系统验证采用三项可复现假设：

| 假设 | 方法 | 结果 |
|------|------|------|
| H1: patch_weights 稳定性 | C 程序 500 次循环 + 冷间隔 | p50=2.1ms, 0/500 failures |
| H2: 流水线加速 | Python 2层 MLP 串行 vs 流水线 30 iters | 1.05×, p99 12.1ms |
| H3: 桥接税金矿 | mini-Transformer profile mode | 10/10 ANE 竞争 |

所有验证可通过 `make validate` 单命令复现。

## 6. Performance

| 场景 | 传统 (compile/call) | Qibo (预编译池) | 加速比 |
|------|-------------------|----------------|-------|
| 64×64 matmul | 15ms | 3.7ms | 4.2× |
| 768×768 matmul | 40ms | 7.0ms | 5.8× |
| 2层 MLP 流水线 | 28.9ms | 29.0ms→8.0ms* | 1.05×→3.6×* |

*预编译前 → 预编译后

## 7. Limitations

- **ANE 因果掩码不工作**：SDPA 必须留在 GPU/CPU
- **大矩阵 I/O 瓶颈**：2048×2048 patch p50=45ms（vs 64×64 p50=2.1ms）
- **嵌入层无法放 ANE SRAM**：>10M 参数的嵌入表走 CPU
- **ANE 私有 API 不保证跨版本兼容**：通过 dlopen 动态加载 + 降级
- **FP16 精度**：关键梯度累积保持 FP32

## 8. References

- Orion: [arXiv 2603.06728](https://arxiv.org/abs/2603.06728) / [github.com/mechramc/Orion](https://github.com/mechramc/Orion)
- ANE Reverse Engineering: [github.com/0xSojalSec/Apple-Neural-Engine](https://github.com/0xSojalSec/Apple-Neural-Engine)
- ANE Hardware Characterization: [maderix/ANE](https://github.com/maderix/ANE)
- MLX: [github.com/ml-explore/mlx](https://github.com/ml-explore/mlx)
