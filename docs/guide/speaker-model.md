# 说话人模型设计与训练

## 模型分工

| 模型 | 训练方式 | 用途 |
| --- | --- | --- |
| CAM++ | 冻结预训练声纹编码器，在本项目的训练集上拟合分类头 | 评估基线和默认实时识别 |
| 自研时频模型 | 使用 Log-Mel、时频残差卷积、注意力统计池化和余弦分类头，从随机参数开始训练 | 通过评估门槛后用于实时识别 |

模型实现位于 `src/infrastructure/training/cam/` 和 `src/infrastructure/training/custom/`。音频解码、基准混音、权重读写和指标记录由 `training/shared/` 提供。早期 CNN 的训练方式可在 [Git 历史中的模型文档](https://github.com/NayukiChiba/DataIntelligenceWork/blob/9bfa7cf/docs/guide/speaker-model.md)查阅。

## 训练与验收

在仓库根目录安装锁定依赖后执行。

```powershell
uv sync --locked
uv run --locked -m main train-cam-speaker
uv run --locked -m main train-custom-speaker --validation-only
uv run --locked -m main evaluate-custom-speaker <run_id>
```

两条路线都从正式样本清单获取训练、验证和测试数据。自研模型使用 16 kHz、最长三秒的音频，训练时随机裁剪，加上可复现的合成背景与时频遮挡。模型只使用随机初始化的参数和角色标签训练。CAM++ 权重见[实时说话人配置](./configuration.md#实时说话人配置)。

`--validation-only` 在验证集选最佳轮次和置信阈值。默认按干净与混音的平均 Macro-F1 排序，也可以用 `checkpoint_metric` 优先比较干净准确率。选定运行后执行 `evaluate-custom-speaker`，对照固定的干净、模拟混音及剧情窗口。剧情评估依赖 `outputs/reports/speaker_story_eval/external_story_windows.json` 中的人工标注时间，在线读取 B 站公开音轨。

短语音训练实验可以通过 `short_window_probability` 让较长录音随机提供更短的训练窗口。也可以通过 `--initialize-from RUN_ID` 使用已经完成的同源自研权重继续训练。新运行单独保存曲线并记录来源运行、轮次和权重 SHA-256。

`short_sample_repeats` 增加训练集中原始短台词的采样次数。每次采样单独执行随机增强，记录的 `train_samples` 和 `train_windows_per_epoch` 分别表示正式训练样本数和每轮训练窗口数。

`background_context_probability` 将短台词放入随机位置的完整三秒背景窗口。台词之外的区间保留背景，信噪比按台词区间计算，模拟悬浮窗遇到的语音间隔。

`contrastive_weight` 大于 `0` 时，将同角色的两条台词排进同一批，并联合训练分类损失和监督对比损失。两种损失共享同一次时频编码，对比损失单独生成训练曲线。[监督对比学习论文](https://proceedings.neurips.cc/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html)

`same_actor_loss_weight` 大于 `0` 时，从原始观测枢快照的「角色CV」和英文名映射中确定同演员角色。模型在全体角色分类之外，还要在同一演员的角色之间独立分类，并记录专门的训练损失和验证准确率。

剧情验收将同一份内存音轨交给自研模型和 CAM++，同时保存本次重放和历史基线指标。门槛为干净测试至少 885／962 正确、模拟混音至少 814／962 正确、43 个剧情窗口至少 29 个正确且至多 1 个误判。评估通过时发布该自研权重，日常识别默认使用已经发布的权重。

## 自研权重融合

融合两份经过训练和校准的自研时频权重时，运行以下命令。

```powershell
uv run --locked -m main combine-custom-speaker <reference_run> <independent_run>
uv run --locked -m main evaluate-custom-speaker <ensemble_run>
```

两份权重各用原有的 Log-Mel 特征参数处理同一个三秒窗口。融合比例按干净验证正确数选择，分数相同时比较混音验证。选中后单独校准阈值，并记录来源标识、权重指纹及各比例的验证分数。固定测试和真实剧情沿用相同门槛。各比例的对照图在融合运行的 `validation_options.png` 中，SwanLab 也保存对应验证点。

启用 `frequency_consistency_weight` 时，在同一窗口构造两种轻微频响变化。变化后的角色预测越不稳定，融合分数的整体缩放越大。拒识阈值用缩放后的验证得分重新校准，角色排名来自原窗口。

启用 `same_actor_precision` 时，从观测枢快照识别同配音演员角色。校准在验证集预测为这些角色的样本中进行，使用独立于全局阈值的接受门槛。实时窗口、音频文件和固定验收共用这一规则。

## 产物

| 位置 | 内容 |
| --- | --- |
| `outputs/weights/speaker_live/camplus.npz` | CAM++ 分类头 |
| `outputs/reports/speaker_realtime_eval/camplus_calibrated.json` | CAM++ 固定评估 |
| `outputs/weights/speaker_custom/<run_id>/best.pt` | 自研最佳轮次与校准参数 |
| `outputs/figures/speaker_custom/<run_id>/` | 自研训练与验证曲线 |
| `outputs/reports/speaker_custom/<run_id>/` | 逐轮记录与验证报告，执行验收后包含固定测试和剧情评估 |

SwanLab 和本地曲线使用同一份逐轮指标。本地曲线在首轮、每五轮和训练结束时更新。使用 WAV、MP3 或逐句时间轴的方法见[模型调用](./speaker-inference.md)。
