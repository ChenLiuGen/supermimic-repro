# 09 · 部署：从策略到真机 / VLA

> **边界声明**：本仓库**没有**真机控制器，也没有在 G1 上做过上机验证。本文给的是「把 policy-only 权重接进现有机器人栈」的设计、接口、ONNX 导出、安全清单与 VLA 分层方案；真机执行需要机器人本体、厂商 SDK 和独立安全验收。

---

## 1. 部署时到底跑什么

训练有三件套：世界模型、策略、critic。**上机只跑策略**。

```mermaid
flowchart LR
  A["参考动作源<br/>技能库 / 生成器 / 遥操作"] --> B["未来 10 帧目标<br/>680 维"]
  C["本体传感<br/>关节角/速 + IMU"] --> D["过去 10 帧观测<br/>930 维"]
  B --> E["策略 π<br/>ONNX / TorchScript"]
  D --> E
  E --> F["29 维动作"]
  F --> G["q_sp = q0 + α·a"]
  G --> H["低增益 PD"]
  H --> I["G1 关节"]
  I --> C
```

- **世界模型**：可微身体替身，只在训练时提供梯度。
- **critic**：只在训练时补 32 步之后的回报。
- **策略**：8.89M 参数，35.6MB fp32；CPU 单步 <1ms（论文/BeyondMimic 口径）。

---

## 2. 接口契约

### 2.1 观测（930 维）

```text
obs_hist = concat(
  joint_pos_rel(10×29),      # q - q0，可选 encoder bias
  joint_vel(10×29),
  base_ang_vel(10×3),        # 基座系
  projected_gravity(10×3),   # 基座系重力方向
  last_action(10×29),
)
```

- 历史长度 10；**term-major**：每个项内部由旧到新，项之间按上面顺序拼接。
- reset 时历史用当前观测回填；动作历史为零。
- 归一化在策略内部（`obs_term_scale`），端侧喂原始值。

### 2.2 目标（680 维）

```text
goal = concat over 10 future frames of [
  ref_joint_pos - q0 (29),
  ref_joint_vel (29),
  projected_gravity(ref_root_quat) (3),
  ref_root_ang_vel in root frame (3),
  ref_root_lin_vel in heading frame (3),
  ref_root_height (1),
]
```

- 未来 10 帧；不足 10 帧时重复最后一帧。
- 本仓库目标是 680 维；论文的 640 维目标含锚点相对朝向，**不能直接套用**。

### 2.3 动作（29 维）

```text
q_sp = q0 + alpha * a
```

`alpha` 是每个关节的 action scale（`G1_ACTION_SCALE`，约 0.075–0.55），`q0` 是默认姿态。**动作顺序是关节顺序，不是执行器顺序**；映射见 `scripts/render_rollout.py::_joint_mapping`。

---

## 3. ONNX 导出

```bash
# 可选依赖
uv pip install onnx onnxruntime

uv run python scripts/export_onnx.py \
  weights/policy_getup_260k.pt policy.onnx
```

脚本会：
- 导出 `obs (B,930) → action (B,29)`，`goal (B,680)` 为第二输入；
- 固化编码器/解码器的归一化 buffer；
- 如果装了 `onnxruntime`，用随机输入做 `|onnx - torch| < 1e-4` 校验。

**端侧推理伪码**：

```python
obs = build_obs_hist()           # 930
goal = build_goal(future_refs)   # 680
a = ort_session.run(None, {"obs": obs[None], "goal": goal[None]})[0][0]
q_sp = q0 + alpha * a
robot.set_joint_position_target(q_sp)
```

> 注意：`export_onnx.py` 是**最小导出**，不包含参考动作查表/时间步管理；真机需要自己维护「当前帧 → 未来 10 帧」的参考缓冲区。

---

## 4. 真机栈（以 BeyondMimic 为参照）

SuperMimic 官方没有开源真机控制器。可参考的栈：

| 层 | 项目 | 说明 |
|---|---|---|
| 训练 | 本仓库 / [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) | 策略 |
| 真机控制器 | [HybridRobotics/motion_tracking_controller](https://github.com/HybridRobotics/motion_tracking_controller) | C++ / ROS2 Jazzy / legged_control2；BeyondMimic 的部署栈 |
| 仿真 | [mjlab](https://github.com/mujocolab/mjlab) + MuJoCo Warp | 训练/验证 |
| 机器人 | Unitree G1 | 29 DoF；厂商 SDK |

**需要改的地方**：
1. **观测构造器**：BeyondMimic 的观测是 154 维（含 motion_phase/anchor_error 等），本策略是 930 维历史；要按 §2.1 重写。
2. **目标构造器**：BeyondMimic 条件于当前帧 ψ；本策略条件于未来 10 帧 680 维；要加参考缓冲区。
3. **动作后处理**：`q_sp = q0 + alpha*a`，PD 增益按机器人实际执行器标定。
4. **频率**：策略 50Hz；PD 可 200Hz–1kHz；状态估计频率按厂商。
5. **安全层**：软限位、力矩上限、急停、摔倒检测、过热保护。

---

## 5. 延迟与实时性

| 项 | 预算 | 说明 |
|---|---|---|
| 策略推理 | <1ms（CPU） | 8.89M MLP；ONNX Runtime 单线程 |
| 观测构造 | <0.5ms | 历史环形缓冲 + 投影重力 |
| 目标构造 | <0.5ms | 参考缓冲区查表 |
| 通信 | 1–5ms | EtherCAT/CAN/ROS2，取决于栈 |
| PD/执行 | 0.5–5ms | 200Hz–1kHz |
| **总预算** | **<20ms** | 50Hz 控制周期；目标 <10ms 留裕量 |

**建议**：策略线程实时优先级；避免在控制线程做 Python GC/日志/网络；参考缓冲区预分配；ONNX 用 `CPUExecutionProvider` + 固定 shape。

---

## 6. VLA / 高层接入

SuperMimic 是**低层全身控制器**，不是通用智能。它接受「参考动作」，不接受语言/图像。VLA 要做的是「语言/视觉 → 技能 → 参考动作」。

```mermaid
flowchart LR
  A["相机 / 语言"] --> B["VLA / LLM<br/>π0.5、GR00T、GPT"]
  B --> C["技能标签 / 计划"]
  C --> D["技能库检索<br/>142k clips"]
  C --> E["text-to-motion<br/>生成参考"]
  D --> F["参考 motion.npz"]
  E --> F
  F --> G["SuperMimic 低层跟踪"]
  G --> H["G1"]
```

三条路径：

| 路径 | 做法 | 可行性 |
|---|---|---|
| A 技能库检索 | VLA 输出技能 → 从 142k 库检索 clip → 跟踪 | ★★★ 最高（库现成） |
| B text-to-motion | 语言 → 生成参考 motion → 跟踪 | ★★（生成质量/物理可行性） |
| C 视频/人体 → 重定向 | 视频/pose → SMPL → G1 重定向 → 跟踪 | ★★（需 IK 管线） |

**关于 π0.5**：它输出的是特定平台（ALOHA/DROID/Franka）的动作块，没有 G1 配置；不能直接对接。推荐 π0.5 只做「语言 → 技能」，SuperMimic 做「技能 → 29 关节」。

---

## 7. 安全清单（真机前必须）

- [ ] 急停物理按钮 + 软件急停
- [ ] 关节软限位/硬限位（与训练 soft limit 一致）
- [ ] 力矩/电流/温度上限
- [ ] 摔倒检测（复用根高/倾角阈值）+ 自动泄力
- [ ] 单关节测试 → 悬吊测试 → 低增益站立 → 慢动作 → 高难动作
- [ ] 遥操作/人工接管开关
- [ ] 数据记录（关节/IMU/参考/动作）用于复盘
- [ ] 电池/通信失联保护
- [ ] 场地安全绳/护具/隔离区

**不要**直接上高难动作（空翻/侧滚）；先在仿真里过 Appendix-F，再在真机上从「站立 → 走 → 慢跑」逐步升级。

---

## 8. Sim-to-real 差距

| 来源 | 影响 | 缓解 |
|---|---|---|
| 执行器模型 | PD/延迟/摩擦/背隙 | 系统辨识；armature/增益按实测 |
| 接触/地面 | 摩擦/刚度 | 域随机化；地面标定 |
| 状态估计 | 根位姿/速度漂移 | 以躯干为锚的奖励；外部动捕/视觉 |
| 延迟 | 高频抖动 | 实时线程；延迟随机化（需重训） |
| 参考可行性 | 真机做不到的姿势 | 数据过滤；软限位；人工审核 |

**论文的边界**：世界模型只学仿真数据；真机零样本是论文演示，不等于任意场景可靠。本仓库不做真机保证。

---

## 9. 路线图（如果要继续）

1. **ONNX 对齐**：随机输入 + 真实观测序列，`|onnx-torch| < 1e-4`；
2. **参考缓冲区**：实现「当前帧 → 未来 10 帧」的线程安全查表；
3. **控制器适配**：BeyondMimic `motion_tracking_controller` 的观测/目标构造器改造；
4. **仿真回放对齐**：同一参考、同一初始状态，仿真 vs 真机日志对比；
5. **安全验收**：低增益、悬吊、限速、急停；
6. **技能库 + VLA**：先做路径 A 的最小闭环（技能 → 检索 → 跟踪）。

---

## 10. 相关文档

- 论文精读：[02-paper-notes](02-paper-notes.md)
- 训练/评测：[06](06-training.md)、[07](07-evaluation.md)
- 可视化：[08](08-visualization.md)
- 数据/重定向：[05](05-data-pipeline.md)
