# 说话人实验结果与数据到智能过程

正式验收运行 `20261202T145919Z_ef1823b1` 达到三个门槛。自研融合权重已通过本地发布标记接入悬浮窗。固定评估采用同一份正式样本清单和公开剧情音轨。[SwanLab 运行](https://swanlab.cn/@NayukiChiba/data-intelligence-work/runs/20261202T145919Z_ef1823b1)

## 从采集到正式样本

| 阶段 | 操作与产物 |
| --- | --- |
| 获取与理解 | 采集米游社观测枢中文配音，保存原始词条、音频、台词和角色英文名。旅行者的空、荧与派蒙按逐轮角色区分。见[采集与标注](./voice-collection.md)。 |
| 数据质量 | FFmpeg 解码检查、文件指纹查重、文字及切片边界核对。原始标注 9,256 条，其中 9,254 个录音可解码，另有 2,744 个可解码切片。见[质量分析](./data-quality.md)。 |
| 样本构造 | 统一为 16 kHz 单声道 16 位 PCM WAV，筛除过短、多人、重复及对齐不可靠记录。同源录音、同组对话和相同音频指纹绑定后划分。见[样本构造](./sample-preparation.md)。 |
| 数据分析 | 正式样本 9,623 条、127 个角色、约 25.34 小时。训练、验证、测试分别为 6,736、1,925、962 条，跨集合的样本组为 0。时长中位数 5.852 秒，P90 为 22.169 秒。派蒙有 1,000 条。 |
| 模型与应用 | 冻结 CAM++ 编码器并拟合基线分类头。两条自研时频网络从随机参数学角色声纹。选定组合与拒识后由 FastAPI 和 Windows 悬浮窗调用。见[模型和训练](./speaker-model.md)、[实时识别](./speaker-overlay.md)。 |

正式清单 SHA-256 为 `741bd87802695a1e055580dfde777fbd4216b7a9d5dc446a6f4b1da7d077c184`。`outputs/data_analysis.json` 保存按来源和角色的统计，`outputs/figures/data_analysis/` 保存分布图。

## 对照实验与发布版本

固定音频测试使用首个最多三秒的窗口。混音采用固定合成背景和 +3 dB 信噪比。准确率和 Macro-F1 统计全部样本，覆盖率统计通过阈值的比例。剧情重放第 2、4、48 集的 46 个窗口，其中 43 个有角色标注，3 个无对白窗口单独统计。两种模型接收相同的 PCM。[剧情合集](https://www.bilibili.com/video/BV1G44y1t7EY/)

| 固定指标 | CAM++ | 自研融合 |
| --- | ---: | ---: |
| 干净分类正确 | 885/962（92.00%） | **890/962（92.52%）** |
| 混音分类正确 | 814/962（84.62%） | **841/962（87.42%）** |
| 干净 Macro-F1 | 90.95% | 90.11% |
| 混音 Macro-F1 | 84.08% | 84.33% |
| 干净覆盖率 | 90.54% | 86.07% |
| 混音覆盖率 | 82.12% | 76.30% |
| 已接受干净预测准确率 | 97.82% | 98.91% |
| 已接受混音预测准确率 | 92.66% | 98.09% |
| 剧情接受且正确 / 误判 / 待确认 | 29 / 1 / 13 | **29 / 1 / 13** |
| 剧情最高分角色正确 | 40/43 | 33/43 |
| 无对白窗口误报 | 0/3 | 1/3 |

自研选择了 64 Mel 背景增强运行 `20261202T133943Z_3689aaa9` 的第 5 轮，以及 80 Mel 独立训练 `20261202T134644Z_50623012` 的第 55 轮。两者各使用原特征前端，等权平均原始分类分数。验证干净和混音准确率分别为 94.44% 和 90.39%。独立训练在第 70 轮早停，原始短台词重复采样使每轮有效输入从 6,736 增至 7,761。[背景增强曲线](https://swanlab.cn/@NayukiChiba/data-intelligence-work/runs/20261202T133943Z_3689aaa9) · [独立训练曲线](https://swanlab.cn/@NayukiChiba/data-intelligence-work/runs/20261202T134644Z_50623012)

### 错误案例与迭代

| 案例 | 观察与处理 |
| --- | --- |
| 第 48 集 58.95 秒 | 玛拉妮的最高分角色是多莉，置信度 0.9752，低于分组阈值 0.9806，返回待确认。 |
| 第 48 集 63.72 秒 | 玛拉妮仍被识别为多莉，置信度 0.9922。这是当前唯一接受的已标注剧情错误。 |
| 第 4 集芭芭拉片段 | 五处最高分角色有误，置信度为 0.2007 至 0.7166，均低于全局阈值 0.7595。 |
| 无对白窗口 | 三个对照之一误报菲林斯。环境声触发的误报仍需单独评估。 |

原始观测枢快照提取 18 个同配音演员分组，共 38 个角色。玛拉妮与多莉的中文配音均为王晓彤。专项训练提升了分组验证表现，最终权重组合采用分组阈值校准来控制剧情误报。阈值仅使用正式验证集中的相关预测拟合，目标为已接受样本正确率至少 99.5%，实际接受 642 个正确、3 个错误。[玛拉妮官方 PV](https://www.bilibili.com/video/BV1n4421S7o8/) · [多莉官方资料](https://ys.mihoyo.com/main/character/sumeru?char=2)

频响一致性和韵律模板在独立验证中提供了诊断证据，正式剧情仍是 30 个正确和 2 个误判。分组阈值将其改为 29 个正确和 1 个误判。干净 Macro-F1 和剧情最高分准确率显示，更多角色及播放环境仍有改进空间。

## 复现和调用

在仓库根目录使用 `uv sync --locked`，依次执行 `collect`、`split-dialogues`、`analyze-quality`、`prepare-samples` 和 `analyze-data`，命令前缀均为 `uv run --locked -m main`。复跑基线用 `train-cam-speaker`。自研对照从 `train-custom-speaker --validation-only` 开始，实验参数、来源权重和指纹随各运行的 `validation_metrics.json` 保存。固定剧情使用标注文件 `outputs/reports/speaker_story_eval/external_story_windows.json`。

使用两份已完成的权重复现最终校准时执行以下命令。

```powershell
$env:DATA_INTELLIGENCE_CUSTOM_ENSEMBLE_SAME_ACTOR_PRECISION = '0.995'
uv run --locked -m main combine-custom-speaker 20261202T133943Z_3689aaa9 20261202T134644Z_50623012
uv run --locked -m main evaluate-custom-speaker <新生成的运行标识>
```

验收通过后，用 `uv run -m main` 启动 Windows 悬浮窗和本地 API。`POST /api/speaker/live` 接收内存 PCM，返回角色标签、置信度及实际模型版本。本次用派蒙的验证音频调用，返回 `Paimon` 和版本 `20261202T145919Z_ef1823b1`。[实时说话人接口](../api/http.md#实时说话人识别)

逐轮曲线、融合比例图和固定测试状态分别位于 `outputs/figures/speaker_custom/` 和 `outputs/reports/speaker_custom/`。最终的 `benchmark.json` 保存三项检查、两模型在同一音轨的逐窗口输出和发布决定。SwanLab 中的融合验证点、测试和剧情计数与同一运行的 `swanlab_steps.json` 对应。

武汉大学课程报告的 LaTeX 源码位于 `outputs/whu-reports/`，编译后的 PDF 位于 `outputs/whu-reports/build/course_report.pdf`。
