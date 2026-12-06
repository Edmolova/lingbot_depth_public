# 真机注胶 Pipeline：逻辑与安全执行梳理

> 入口：`scripts/run_online_glue.py --config config/online_glue.yaml`
> 核心：`src/lingbot_depth/execution/online_glue.py::run_online_glue()`
> 执行：`execution/glue_execute.py` → `hardware/robot/fr_execute.py`
> 本文档梳理**操作流程、数据/标定加载、体积输出、Modbus 注胶、以及安全执行的全部检查点**。

## 1. 操作流程（与现场一致）

```
[操作员] 手动拖动机械臂到「拍照位」——相机能拍到目标裂缝的姿态
   │
   ▼  触发 run_online_glue（source=camera, dry_run=false）
1. 采图：相机取一帧 gray + depth；分割得裂缝 mask
2. 残差：主模型（MDMModel）对去畸变帧推理得物理残差 R(mm)、体积 V(mm³)
3. 绑定相机位姿：眼在手上，紧接采图读取当时 T_base_from_camera
   └─ 同时【记录拍照位姿】：关节角 capture_joints（+ 可选 TCP 位姿）
4. 规划：去畸变 → 像素裂缝图 → 3D 反投影 → OCPS 顺序 → 展平 → 法线 → 逐点截面 A(s)
5. 执行：展平轨迹 → IK → 关节限速/加速度重定时 → 分段抬针 → 派发注胶流量
6. 【回位】先竖直抬针 return_lift_mm，再关节空间平滑回到 capture_joints
7. 记录关节跟踪误差、落盘结果（summary/npz/csv/tracking）
```

> 第 3、6 步为本次新增：`execution.return_to_capture_pose: true` 时生效（默认 false）。
> 仅真实机械臂 + 非 dry_run 才动作。

## 2. 数据与标定加载

| 项 | 来源 | 说明 |
|---|---|---|
| 相机内参 / 畸变 | `config/hardware/*.yaml`（xema/gemini2/gemini335） | `source=camera` 由适配器提供；`file` 由 `camera.intrinsics_path` 读取（自动检测归一化内参并按图像尺寸反归一化） |
| **手眼标定** | `config/hardware/fr.yaml: hand_eye_path` | `config/handeye_calibration/T_fr5_wrist_from_camera.txt`（4×4，mm，由 `solve_handeye.py` 生成）；加载后用于 `get_camera_pose()` 把腕部位姿换算成相机位姿 |
| **TCP（工具坐标系）** | `config/hardware/fr.yaml: tcf_source: tcp_calibration` | 从 `config/tcp_calibration/tcp_fr5.txt` 加载 `[x,y,z,rx,ry,rz]`（当前 `-31.955,28.408,276.654,0,0,0`），`set_tcf` 下发；`tcf_source=yaml` 时用 `tcf:` 字面值 |
| 关节限位 | `config/fr/joint.yaml` + `fr.yaml: joint_limits_deg` | joint3 强制 `[0,150]`（肘部朝下，避免解分支翻转） |
| 注胶器 | `config/hardware/dispenser.yaml` | 见 §4 |

**手眼 + TCP 的链路**：`T_base_from_camera = wrist_pose · T_wrist_from_camera`；
运动指令用 TCP 位姿（`set_tool_pose`/`movel` 内部按 TCF 逆推腕部），保证「看的」与「动的」同源。

## 2b. 真机采图与在线分割（2026-12 增强）

- **同帧彩色+深度**：`_acquire_from_camera` 优先 `adapter.read_color()`（同一帧取彩图与深度），
  避免 `read()`/`read_color()` 各取一帧导致深度与彩色错配；彩色不可用（如单色 xema）时回退灰度。
  彩色 `rgb_bgr` 会一路传给**残差主模型**（其训练用 RGB），避免「灰度复制成 BGR」的分布偏差。
- **分割模型缓存**：`_SEG_MODEL_CACHE` 按 `(pretrained, checkpoint, seg_head, device)` 缓存，
  同一进程内不再每次触发都 `torch.load` ~1.2 GB。
- **分割后处理可配**：`segmentation.camera.model.threshold`（默认 **0.6**，与论文一致）+
  `min_component_px`（默认 20，剔除小连通碎片）；实现为 logits→sigmoid→阈值 + 连通域过滤。


## 2c. 工具位姿与朝向逻辑（为什么 tool 指向目标）

「tool 指向目标」由**位置**与**朝向**共同定义：

- **位置（原点=裂缝中心线点）**：`waypoints` 是裂缝 mask 骨架按去畸变深度反投影得的**相机系 3D 中心线点**；
  `compute_tool_poses` 把工具原点放在每个 waypoint，针尖即沿裂缝中心线走。
- **朝向（Z 轴=表面法线）**：`estimate_surface_normals` 由深度梯度得法线（远离相机、指向材料内，z+）；
  `compute_tool_poses` 令 **工具 Z = `tool_z_sign` × 法线**、X=沿缝切线、Y=Z×X，再转 ZYX RPY。
  于是**针轴对准板面法线**（垂直扎入），而不是斜拖。
- **变换到基座**：`poses_cam → T_base_from_camera @ poses_cam`（`T_base_from_camera = base←wrist(FK) @ wrist←camera(手眼)`）；
  控制器已 `set_tcf`，`ServoCart/movel` 按 **TCP** 解释，与「针尖 TCP 目标」一致。

**三个可配旋钮（`config/online_glue.yaml`）**：
| 配置 | 默认 | 作用 |
|---|---|---|
| `planning.tool_z_sign` | `1.0` | 针轴相对法线符号：+1=针轴沿法线(指向材料内)；若自定义 TCF 使针轴为法兰 −Z 则设 −1 |
| `planning.needle_standoff_mm` | `1.0` | 针尖沿法线反向（朝相机侧）抬升的留隙，>0 不硬接触槽底；仅在有法线时生效 |
| `execution.normal_macro_smooth_sigma` | `15.0` | 法线前对深度做大尺度平滑，滤除缝内凹槽高频，使针轴近似垂直板面 |

**TCF 旋转可自定义**：手眼是 wrist↔camera（与 TCF 无关），下发的是目标 TCP 位姿；只要自定义 TCF 满足
「针尖=TCF 原点、针轴=TCF 的 ±Z（与 `tool_z_sign` 一致）」，最终针即到位。标定时须核对这两点。


## 3. 体积输出（注胶量）

- 残差模型（`residual_model.enabled`，默认 true）在去畸变帧上输出物理 `R(mm)` 与 `V(mm³)`；
- 规划阶段 `estimate_crack_sections(..., residual_mm=...)` 用 R 逐点估计截面 `A(s)`；
- 流量律 `Q(s)=g_Q·v(s)·A(s)`；注胶体积 `∫Q dt = ∫A ds`；
- 若某帧无可测凹坑（R 全 0），回退 `nominal_cross_section_mm2`，避免流量被压成 0；
- 结果落盘含 `total_glue_volume_mm3 / peak_flow / mean_flow`（见 `results/sim/online_glue*/summary.json`）。

> 说明：`Q(s)` 是**指令流量**，实际挤出量取决于注胶器标定（§4），目前无在线流量传感器，属「指令体积」。

## 4. Modbus 注胶器（`hardware/dispenser/modbus_dispenser.py`）

- 协议：Modbus RTU 串口（`dispenser.yaml`：port/baudrate/slave_id）；
- 流量映射：`register = round(flow / flow_max_mm3_s · flow_max_value)`，裁剪到 `[0, flow_max_value]`；0 流量 → `zero_flow_value`；
- 接口：`connect / enable / set_flow(flow) / disable`；
- 执行调度（`fr_execute._dispatch_flow`）：以伺服时刻为轴，逐点 `set_flow`；异常/结束时 `set_flow(0)` 并 disable；
- **待调试**：寄存器地址/满量程/使能寄存器按实际设备填写（`dispenser.yaml` 中为占位），需实测标定 `flow_max_mm3_s ↔ register`。

## 5. 安全执行的全部检查点

**A. 规划期**
1. 掩码为空 → 抛错，不执行；
2. 3D 反投影按 `min_depth_mm..max_depth_mm` 过滤无效深度、`fill_gaps` 线性补洞；
3. 可选 `repair_mask_connectivity`：端点桥接（方向一致 + 距离小）降低漏边。

**B. 执行前（`fr_execute._check_trajectory_safety`，逐段）**
| 检查 | 默认阈值 | 触发行为 |
|---|---|---|
| 相邻点步长 | `max_step_mm=5.0` | `reject_on_violation=true` 时**拒绝执行** |
| 方向突变角 | `max_dir_change_deg=170°` | 同上 |
| 等效速度 | `max_vel_mm_s=600` | 同上 |
| 等效加速度 | `max_acc_mm_s2=20000` | 同上 |

**C. 关节空间（`trajectory/joint_limits.py`）**
- 速度限幅 `vel_limits_dps`（FR5 180°/s）、加速度限幅 `accel_limits_dpss`（360°/s²），带 margin；
- 超限 → 计算全局时间缩放因子重定时（`time_scale_factor`），保证下发轨迹满足限幅；
- IK 分支翻转 → 单次「抬针–换臂–落回」重配置（`reconfig_lift_mm`），消除关节阶跃。

**D. 几何/碰撞（离线验证，`tab:collision`）**
- COAL(hpp-fcl) 对每 FR5 连杆做 V-HACD 凸包 + 正解，测与板面盒的间隙；
- 39 掩码 38 无碰撞，1 例（Specimen D）连杆下探板下被记录为已知情况；
- 运行时未强制板面间隙检查（仅关节限位）；如需，应加「plan-time clearance」（见 §6 改进）。

**E. 中途空行程（`lift_deadhead_mm`）**
- 段间空中抬针 `lift_deadhead_mm>0` 启用分段执行；与 `deadhead_retract_mm`（法向退让）互斥，空中抬针优先；
- 保证空行程不拖拽胶条、针不刮板。

**F. 注胶器**
- 非 dry_run 且 enabled 才 connect；连接失败即中止；
- 结束/异常 `set_flow(0)` + disable；流量寄存器写入裁剪到满量程。

**G. 回位（本次新增，抬针+上方中转点 + IK 软检查）**
- 仅真实臂 + 非 dry_run + 执行 status∈{success} 时执行；
- 笛卡尔三段（直线、保持拍照位姿态），`return_path="lift-overhead-down"`：
  1. **原地竖直抬针**到 `max(当前Z+return_lift_mm, return_safe_z_mm)`；
  2. **中转高度平移到拍照位 XY 上方**（避免斜穿障碍）；
  3. **竖直下降**到拍照位姿。
- **IK 软检查**（`_soft_ik_ok`）：执行前检查中转点 p2 与终点 p3 可达性
  （优先适配器 `ik_solvable`，否则底层 `inverse_kinematic`；都无法判断时视为可达、不阻塞）；
  不可达则「先抬针 → `movej(capture_joints)`」回退，`return_path="lift-joint-fallback"`；
- 若无 TCP 记录仅有 `capture_joints`，直接单段关节 `movej`（`return_path="joint"`）；
- 失败仅告警，不影响已注入结果；结果字典写 `return_to_capture` / `return_path` / `ik_reachable`。
- 配置：`return_to_capture_pose`（默认 false）、`return_lift_mm`（70）、`return_safe_z_mm`（300）。


**H. 落盘 / 追踪**
- 关节记录（`JointRecorder`，间隔 `joint_record_interval_ms`），计算跟踪误差；
- summary.json / npz / csv / tracking.json。

## 6. 已知缺口与建议改进

1. **Modbus 标定未完成**：`flow_max_mm3_s ↔ register` 与使能寄存器需实测（§4）。
2. **体积为指令量**：无在线流量/称重反馈；建议加注胶前后称重或流量计做闭环校正。
3. **运行期无板面碰撞检查**：仅离线 COAL 验证；建议在执行前对基座系轨迹做「盒面间隙」检查并纳入 `reject_on_violation`。
4. **回位可用性**：已改为「抬针 + 上方中转点」三段笛卡尔，并加 IK 软检查与关节回退（§5G）；
   仍建议真机首次运行用较低 `vel` 并观察中转点 p2 是否越界。
5. **手眼/TCP 一致性**：`tcf_source=tcp_calibration` 与 `hand_eye_path` 必须对应同一末端装配；更换针头需重新标定并同步更新两文件。

## 7. 关键文件索引

- 主入口/编排：`scripts/run_online_glue.py`、`src/lingbot_depth/execution/online_glue.py`
- 执行/安全：`src/lingbot_depth/execution/glue_execute.py`、`src/lingbot_depth/hardware/robot/fr_execute.py`
- 关节限幅：`src/lingbot_depth/trajectory/joint_limits.py`
- 残差/体积：`src/lingbot_depth/crack_geometry/{estimator,scale_estimate,volume}.py`
- 注胶器：`src/lingbot_depth/hardware/dispenser/{base,modbus,sim}_dispenser.py`、`config/hardware/dispenser.yaml`
- 标定：`config/hardware/fr.yaml`、`config/tcp_calibration/tcp_fr5.txt`、`config/handeye_calibration/T_fr5_wrist_from_camera.txt`
- 配置：`config/online_glue.yaml`（`execution.return_to_capture_pose`、`return_lift_mm` 等）
