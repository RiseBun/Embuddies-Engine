# 关节跟踪实验记录

在 Windows 上用同一套原生 Rust 物理和评分逻辑比较直接位置控制、绝对动作 PPO 和残差 PPO。GPU 训练设备为 RTX 4070 Laptop。所有导出策略都在 CPU 上独立评测。

## 三滑动关节搬运机构

示例文件为 `examples/transfer.json`。每个策略用种子 7、32 个世界、240 次更新、每轮 32 个控制周期训练。评测使用 7、31、73、109、271 五组种子，每组 32 个目标，评测采样流与训练流分离。每组调用一次 `emb assess`，在同一命令中传入所有策略目录。前两项策略在 CPU 上训练，残差策略分别在 CPU 和 GPU 上训练。

160 个原始目标有 55 个在终点处检测到额外穿透，另有 96 个仅在所检查的中间位姿出现额外穿透。筛查保留 9 个原目标，重新采样 151 个。两列目标分布差异很大，不能把替换目标带来的变化算作策略改进。

| 控制方式与训练目标 | 原始常规 | 原始扰动 | 筛查常规 | 筛查扰动 | 筛查常规 MAE | 筛查扰动 MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 直接位置控制 | 21 | 19 | 160 | 157 | 0.000000 | 0.029577 |
| 绝对 PPO，原始 | 6 | 5 | 0 | 0 | 0.331625 | 0.331474 |
| 绝对 PPO，筛查 | 6 | 4 | 1 | 2 | 0.204353 | 0.205065 |
| 残差 PPO，筛查，CPU | 22 | 24 | 160 | 160 | 0.007661 | 0.025559 |
| 残差 PPO，筛查，GPU | 21 | 22 | 160 | 160 | 0.007424 | 0.025317 |

前四个数值列为 held5 达标数，各列分母为 160。原始常规和扰动集上，直接控制各有 3 个求解失败，CPU 残差策略分别为 2 和 1 个，GPU 残差策略各 2 个。全部计为未达标。筛查后未发生求解失败。筛查后的无扰动控制以直接位置控制最准确。有驱动误差时，残差策略降低了这组数据上的平均误差。每种方法只有一个训练种子，不能据此判断统计显著性。

## 三旋转关节复核

另用三连杆平面机械臂独立重新训练 CPU 残差策略，保持其他训练参数不变。评测种子 31，128 个目标均通过筛查。直接控制和残差策略均达到 128/128。扰动下 MAE 从 0.020044 降至 0.014917，常规 MAE 从 0.000333 升至 0.006652。该实验未测试跨机器人直接迁移。

## 复现

```sh
emb ppo examples/transfer.json examples/transfer.json raw --workers 4
emb ppo examples/transfer.json examples/transfer.json screened --workers 4 --goals screened
emb ppo examples/transfer.json examples/transfer.json cpu --workers 4 --goals screened --controller residual
emb ppo examples/transfer.json examples/transfer.json gpu --cuda-physics 0 --goals screened --controller residual
emb assess examples/transfer.json --seed 7 --policy raw --policy screened --policy cpu --policy gpu
emb ppo examples/three-hinge.json examples/three-hinge.json hinge --workers 4 --goals screened --controller residual
emb assess examples/three-hinge.json --seed 31 --worlds 128 --policy hinge
```

对搬运机构重复运行评测命令，将种子改为其余四个值。手动检查关节跟踪可使用 `emb studio examples/transfer.json --policy gpu --open`。该目标不包含物体保持、搬运或放置判据。
