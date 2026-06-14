# HEEDB 预处理规范 (Preprocessing Specification)

> **目标**: 在 BDSP/HEEDB 挂载数据上复现 CLEF 风格的信号→频谱图 token 输入及 session 级标签构建。
> **范围**: 信号 pipeline（已定稿）+ 标签/链接规则（先 I0002 验证）+ 开放决策清单。
> **基线依据**: CLEF (NeurIPS 2026 投稿) Appendix B.2 / C；本仓库 `HEEDB_dataset_report.md` 与 `HEEDB_gap_verification.md`。
> **版本**: v1.0 · 2026-06-14

---

## 0. 决策基线（已拍板）

| # | 项 | 结论 |
|---|---|---|
| 1 | 标签范围 | 先用 **I0002**（已有 48 特征 CSV）验证，跑通后再扩 I0001/I0003 |
| 2 | 长程切分 | **非重叠 1280 s 段**，一条记录内所有完整段都取，不滑窗 |
| 3 | 去伪迹 | **不加 ICA/Autoreject**，仅滤波 + 通道掩码（复现论文 baseline） |
| 4 | 参考方式 | **保持 EDF 原始参考**，不重参考 |
| 5 | PRN 用药 | 延后（待确认 `frequency` 列） |
| 6 | Phecode 映射 | 需外部资源（PheWAS catalog），先用 ICD-10 直接分组占位 |

---

## 1. 信号 Pipeline（定稿）

### 1.1 总览

```
EDF (per-site fs) → 选 19 通道 (10-20) → resample 到 200 Hz → 带通+陷波
  → 切成 1280 s 段 → 每通道 multitaper STFT → dB → 线性归一化到 [-1,1]
  → 堆叠 19 通道 + 19 通道 mask = 38 通道张量 → 交给 tokenizer
```

最终每段产出张量 **S ∈ ℝ^(19 × 128 × 2048)**（通道 × 频率 bin × 时间帧），归一化后与 19 通道 mask 拼成 **38 通道**输入。

### 1.2 采样率与重采样（逐站点）

各站点原生采样率不统一，**必须逐站点判断**，不能假设统一值：

| 站点 | 原生 fs | 重采样 | 标注时间戳换算 |
|------|---------|--------|----------------|
| S0001 | 256 Hz | → 200 Hz | `annotations.csv` Stamp = sample_index / 256；`_PersystSpikes.csv` Time 已是秒 |
| I0002 | 256 Hz | → 200 Hz | Stamp / 256 |
| I0003 | **200 Hz** | 无需 | Stamp / 200 |
| I0009 | 256 Hz | → 200 Hz | Stamp / 256 |
| 其它 | **运行时探测** | 按需 | 按探测到的 fs 换算 |

**实现要求**：从 EDF header 读取每文件实际 `sfreq`，不要写死。重采样用 polyphase（`scipy.signal.resample_poly` 或 MNE `raw.resample`），对 256→200 用比值 25/32。标注秒数始终按**原生** fs 换算后再用，不受重采样影响。

### 1.3 通道选择与蒙太奇

固定 **19 通道标准 10-20** 顺序（所有站点均完整、命名一致）：

```
Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, Fz, Cz, Pz
```

- 仅取上述 19 个 EEG 导联；PSG/EOG/EMG/ECG/呼吸/DC/血氧等通道**全部丢弃**。
- I0009 额外有 T1/T2，**不纳入**（其它站点没有，保持跨站点一致）。
- 通道缺失：若某 EDF 缺其中任一导联，将该通道置零并在 mask 中标记为缺失（见 §1.6），不丢整段。
- **参考**：保持 EDF 原始参考，不做 CAR / linked-mastoid 重参考（决策 4）。后续若要切换为 CAR，在 §6 开放项处理。

### 1.4 滤波

按论文设置：

- 带通 **0.1–75 Hz**，零相位 IIR（`scipy.signal.sosfiltfilt`，Butterworth 4 阶 SOS）。
- 陷波 **60 Hz 及其谐波**（120, 180, …）至 Nyquist；零相位。
- 顺序：先带通、再陷波，均在重采样**之后**做（Nyquist=100 Hz，75 Hz 带通与 60 Hz 陷波均合法）。

> 注：论文正文一处写 50 Hz/0.3 Hz（欧洲设置），Appendix C 明确为 **60 Hz / 0.1–75 Hz**。本规范以 Appendix C（美国院区，HEEDB 为波士顿四院区）为准。

### 1.5 Multitaper 频谱图

逐通道做 multitaper STFT，参数严格对齐论文 Appendix C：

| 参数 | 值 | 说明 |
|------|----|----|
| 窗长 | 4 s = **800 samples** @200Hz | |
| 步长 (hop) | 0.625 s = **125 samples** | |
| NFFT | 800 | 使频率分辨率 = 200/800 = **0.25 Hz** |
| Taper | DPSS, **NW=2.0**, 保留 **K=3** taper | 低偏准则 eigenvalue > 0.9 |
| 功率谱 | taper 特征值加权平均的 |FFT|²，按 taper 权重与 fs 归一 | |
| 转 dB | `10·log10(P)` | |
| 频率范围 | **[0, 32) Hz**, 0.25 Hz 步进 → **H = 128 bins** | |
| 帧数 | 1280 s / 0.625 s = **W = 2048** | 用中心化补齐使整除 |

**帧数核对**：1280 s @ 200 Hz = 256000 样本；256000 / 125 = 2048（中心化 padding，`center=True`）。短于 1280 s 的段右侧补零并在时间维 mask。

### 1.6 归一化与通道 mask

- dB 值从 **[−40, 40] dB 线性映射到 [−1, 1]**，超界**硬截断**（clamp）。
  - 映射：`x_norm = clip(x_dB / 40, -1, 1)`。
  - 安全性：±40 dB（相对 1 µV）≈ ±100 µV 线性幅值，落在各站点 EDF physical range（[−8711, 8711] µV，I0009 为 [−9999, 8711]）内，无溢出。
- **19 通道 mask**：对每个通道生成同形状（128×2048）的二值 mask，1=有效、0=缺失/补零。与 19 通道频谱图拼成 **38 通道**张量交给 tokenizer。
- 训练时额外通道掩码（论文超参，tokenizer 阶段）：以 `p_PSG=0.3` 只保留 PSG 子集、剩余通道各 `p_drop=0.1` 丢弃，前 100k 步线性 ramp。**本规范的离线预处理只产出"真实有效性 mask"**；随机掩码在训练 dataloader 里做，不写进缓存。

### 1.7 切分规则（决策 2）

| 段时长 | 处理 |
|--------|------|
| < 1280 s | 右侧补零到 1280 s，时间维 mask 标记 padding |
| 1280 s ~ N×1280 s | 切成连续**非重叠** 1280 s 段，余下不足 1280 s 的尾段按上一行补零（或丢弃，见开放项） |
| 长程 (LTM/EMU 24h+) | 同上，全部非重叠段都保留（不滑窗、不抽样） |

> S0001 的 LTM/EMU 记录可产生几十~上百段。若总量过大需限段，见 §6 开放项 O3。

---

## 2. 标签构建（先 I0002）

### 2.1 报告级 EEG 特征（I0002，48 标签）

- 直接用 `HEEDB_Metadata/I0002_EEG_reports_findings.csv`，48 个二值发现（normal/abnormal/spikes/seizure/LPD/GPD/LRDA/GRDA/slowing/…）。
- **空值语义**：空 = 报告未提及该发现，**不能当 0**。仅当报告显式判定"无"才作负类。建模时把"未提及"样本从该标签的 loss 中 mask 掉（每标签独立的 valid mask）。
- 通过 `BDSPPatientID + SessionID` 关联到具体 EEG 记录（session 级标签）。
- 任务过滤：test/val 阳性 < 15 的标签丢弃。

### 2.2 疾病标签（ICD-10 → Phecode）

- ICD-10 取自 encounter diagnosis + problem list。
- 阳性判定：同一 ICD-10 在**不同天** encounter dx 出现 ≥2 次，或 problem list 出现 1 次，且发生在记录之前。
- 慢性病：记录前任意时间；非慢性：记录前 **≤1 周**。
- ICD-10 聚合成 **Phecode**（需外部映射表，见 §6 O5）；映射表就绪前先用 `HEEDB_ICD10_for_Neurology.csv` 的神经类别聚合占位。

### 2.3 用药标签（→ ATC）

- 药名 → ATC（LLM + RxNorm ATC API），用 `HEEDB_Medication_ATC.csv` 现成映射优先。
- 住院：记录后 **1 天内完成给药**；门诊：记录时仍 **active** 的处方。
- **剔除 PRN**（按需用药）——待确认 `frequency` 列后实现（§6 O4）。
- 住院/门诊判定需 ADT 表确定患者当时是否在院。

### 2.4 报告文本抽取（扩站点用）

I0001/I0003 只有 `.txt` 报告（ZIP 内），无现成 48 特征。扩展时用同款 LLM QA prompt 批量抽取：

```
According to the report, does the EEG session contain XXX?
If report says it is present, answer 1. If it says not present, answer 0.
If not mentioned or unsure, answer -1. Provide reasoning.
```

- "未提及(-1)"丢弃，保留显式"无(0)"作负类。
- 报告任务与 EHR 任务重叠时**优先报告版**。

---

## 3. 数据链接 (Linkage)

```
BDSPPatientID ─┬─ bids/{Site}/sub-{Site}{ID}/ses-{N}/eeg/*.edf  (+ annotations.csv)
                ├─ HEEDB_patients.csv  (HasEEG / HasReports / MatchedEEGReports)
                ├─ I0002_EEG_reports_findings.csv  (48 特征, session 级)
                └─ bdsp_ehr/{Site}-EHR/  (结构化表 + 报告 ZIP)
```

- 患者筛选：`HEEDB_patients.csv` 中 `MatchedEEGReports=Y` 取 EEG+报告齐全患者。
- session 关联：`BidsFolder + SessionID`（来自 `eeg-metadata/*.csv`）→ EDF 路径。
- BIDS 路径拼接：`sub-{SiteID}{BDSPPatientID}` **无分隔符**（如 `sub-S0001111189188`）。
- SessionID 跨站点不唯一，须配 `SiteID + BDSPPatientID` 使用。

### 划分

患者级 **80/10/10** train/val/test，同一患者所有 session 进同一 split（防泄漏）。

---

## 4. 输出产物格式（建议）

每个 1280 s 段缓存一条样本：

| 字段 | 形状/类型 | 说明 |
|------|-----------|------|
| `spec` | float16 [19,128,2048] | 归一化频谱图 [-1,1] |
| `chan_mask` | uint8 [19] | 通道有效性 |
| `time_mask` | uint8 [2048] | 时间帧有效性（padding=0） |
| `site`, `patient_id`, `session_id`, `seg_idx` | meta | 溯源 + split |
| `labels` | dict | 标签值 + 每标签 valid mask |

格式建议 WebDataset/`.npz` 分片或 Parquet（频谱图存 float16 省一半空间）。

---

## 5. 实现注意（来自数据报告）

1. **rclone fuse 慢**：批量读用 `rclone cat`，首次访问有延迟；EDF 建议先拷到本地/`/tmp` 再读。
2. **ZIP 报告**：需解压，不能直接 cat；先复制到本地。
3. **Parquet**：`pd.read_parquet(dir)` 可直接读分区目录。
4. **I0009 物理范围不对称**（−9999 vs 8711）：resample 后检查是否有通道 clipping。
5. **S0001 = EMU**：Persyst + XLTEK 双标注、长程；细粒度棘波/发作任务的最佳来源。
6. **日期偏移**：I0004 用 `shifted_*` 字段（已偏移）；I0002/I0003 为真实日期。跨模态时间窗前必须确认同患者 EEG 与 EHR 偏移一致（§6 O6）。

---

## 6. 开放决策清单 (Open Items)

| ID | 项 | 现状 | 需要的动作 |
|----|----|------|-----------|
| O1 | 参考方式切换 | 默认保持原始参考 | 若跨站点数值漂移大，评估改 CAR |
| O2 | 尾段处理 | 默认补零 | 确认 <1280s 尾段是补零还是丢弃 |
| O3 | 长程限段 | 默认全取 | 若 S0001 LTM 段数爆炸，定上限 N 或按标注密度选段 |
| O4 | PRN 识别 | 待确认 | 查 I0003/I0004 medication `frequency` 列是否含 "PRN" |
| O5 | Phecode 映射 | 缺 | 获取 PheWAS catalog (如 v1.2) 并定版本 |
| O6 | EEG/EHR 日期偏移一致性 | 待核实 | 取同患者比对 EEG StartTime 与 MedicationDate 是否同日历 |
| O7 | I0009 X 通道 / 不对称范围 | 待确认 | 确认 X2/X5-18 含义、检查 clipping |

---

## 附：与 CLEF 论文的差异点（备查）

- 论文未公开重参考方案；本规范默认不重参考（与论文不冲突，可后续对齐）。
- 论文 tokenizer 输入为 38 通道（19 spec + 19 mask），本规范一致。
- 通道随机掩码（p_PSG=0.3 / p_drop=0.1，100k 步 ramp）属训练期增强，放 dataloader，不进离线缓存。
