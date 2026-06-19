# Qibo (岐伯) — M4 全异构统一训练系统

首次在 Apple M4 芯片上实现 **CPU + GPU + ANE (Neural Engine)** 全异构统一训练。
消费级个人设备上的 AI 超算。

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![macOS 15+](https://img.shields.io/badge/macOS-15%2B-orange)]()

```
┌──────────────────────────────────────────────────────────┐
│               用户模型代码 (PyTorch / MLX)                │
└──────────────────────┬───────────────────────────────────┘
                       │ @qibo.device("auto")
                       ▼
┌──────────────────────────────────────────────────────────┐
│              岐伯异构计算图编译器 (Qibo Compiler)          │
│                                                          │
│   ┌──────────┐   ┌───────────┐   ┌──────────────┐       │
│   │ 图捕获   │ → │ 代价模型   │ → │ 设备映射      │       │
│   │ (JIT)   │   │ (Cost)    │   │ (Placement)  │       │
│   └──────────┘   └───────────┘   └──────────────┘       │
│                                                          │
│   ┌──────────┐   ┌───────────┐   ┌──────────────┐       │
│   │ 流水线   │   │ 容错降级   │   │ 预编译缓存    │       │
│   │ 重叠调度 │   │ Fallback  │   │ ANE Cache    │       │
│   └──────────┘   └───────────┘   └──────────────┘       │
└───────┬──────────────┬──────────────┬───────────────────┘
        │              │              │
        ▼              ▼              ▼
   ┌────────┐    ┌────────┐    ┌────────┐
   │  GPU   │    │  ANE   │    │  CPU   │
   │ MLX    │    │ 私有API│    │ vDSP   │
   └────────┘    └────────┘    └────────┘
        │              │              │
        └──────────────┼──────────────┘
                       │ 统一内存 (零拷贝)
                       ▼
                 M4 SoC 共享物理内存
```

## 快速开始

```bash
git clone https://github.com/yourname/qibo.git
cd qibo

# 编译 ANE 底层库
cd ane && xcrun clang -O2 -fobjc-arc -I include -c -o build/qibo_ane.o src/qibo_ane.m && xcrun clang -dynamiclib -o build/libqibo_ane.dylib build/qibo_ane.o -framework Foundation -framework IOSurface -framework Accelerate -ldl -install_name @rpath/libqibo_ane.dylib && cd ..

# 安装 Python 依赖
pip install torch numpy

# 运行验证
PYTHONPATH=python:$PWD python3 tests/test_bridge_tax.py
```

## 核心特性

| 特性 | 说明 | 实测数据 |
|------|------|---------|
| 🚀 **预编译池** | 消除每次调用 18ms 编译开销 | **5-6× 矩阵乘加速** |
| 🔄 **Delta 编译** | 权重更新无需全量重编译 | **p50=2.1ms, 500次零失败** |
| 📊 **智能调度器** | GPU+ANE+CPU 流水线并发 | **p99 延迟减半 (12.1ms)** |
| 🛡️ **三级容错** | Watchdog + GPU fallback | **零训练中断** |
| 📈 **桥接税量化** | 精准识别 ANE 金矿算子 | **10/10 层 ANE 竞争** |

## 系统架构

```
qibo/
├── ane/                         # C 层：libqibo_ane.dylib
│   ├── src/qibo_ane.m          # ANE 私有 API 封装 (compile/eval/patch/delta)
│   ├── include/qibo_ane.h      # C API 头文件
│   └── tests/
│       └── test_patch_endurance.c  # 500次耐力测试
│
├── python/qibo/                 # Python 层
│   ├── ane_ops.py              # ctypes 绑定 (15个C函数)
│   ├── program_pool.py         # 预编译池 (形状→程序句柄)
│   ├── scheduler.py            # 流水线调度器 (PipelineScheduler)
│   ├── placer.py               # 代价模型 + 设备映射
│   ├── device.py               # Device 枚举 (GPU/ANE/CPU)
│   └── benchmark.py            # 多设备性能对比
│
├── qibo_mythos/                 # OpenMythos 适配层
│   ├── ane_placement.py        # mythos_1b 逐层 Placement 标注
│   ├── model_wrapper.py        # PyTorch forward hook 拦截器
│   └── pipeline.py             # 训练步集成 + 形状自动提取
│
├── tests/                       # 验证测试
│   ├── test_bridge_tax.py      # H3: 桥接税量化
│   ├── test_pipeline_speed.py  # H2: 流水线加速
│   └── test_phase10_e2e.py     # H10: OpenMythos 端到端
│
├── experiments/                 # 验证报告
├── docs/ARCHITECTURE.md         # 架构设计白皮书
└── README.md
```

## 验证结果

| 假设 | 目标 | 结果 | 关键数据 |
|------|------|------|---------|
| **H1** | patch_weights 稳定性 | ✅ PASS | p50=2.1ms, p99=2.6ms, 500/500 零失败 |
| **H2** | 流水线加速 | ✅ PASS | 1.05× speedup, p99: 24.8→12.1ms |
| **H3** | 桥接税金矿识别 | ✅ PASS | 10/10 层 ANE eval 与 PyTorch CPU 竞争 |
| **H9** | 预编译消除瓶颈 | ✅ PASS | 5.8× speedup for 768×768 matmul |
| **H10** | OpenMythos 真实模型 | ✅ PASS | diff=0.0003, loss=0.99, 训练步正常 |

## 引用

如果使用本项目，请引用：

```bibtex
@software{qibo2026,
  author = {},
  title = {Qibo: M4 Heterogeneous Unified Training System},
  year = {2026},
  url = {https://github.com/yourname/qibo}
}
```

## 致谢

本项目基于以下开源工作：
- [mechramc/Orion](https://github.com/mechramc/Orion) — ANE Delta 编译 + 约束目录
- [0xSojalSec/Apple-Neural-Engine](https://github.com/0xSojalSec/Apple-Neural-Engine) — ANE 私有 API 逆向工程
- [maderix/ANE](https://github.com/maderix/ANE) — ANE 硬件特征与性能基准
- [ml-explore/mlx](https://github.com/ml-explore/mlx) — Apple Silicon 统一内存框架

## License

MIT — 详见 [LICENSE](LICENSE)
