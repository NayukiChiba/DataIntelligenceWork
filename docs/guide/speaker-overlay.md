# 实时说话人悬浮窗

在 Windows 播放中文配音内容时，悬浮窗显示当前音频窗口的预测角色和置信度。Rust 通过 WASAPI 采集默认播放设备的系统混音，FastAPI 使用现有说话人模型，Vue 3 通过 Tauri 桥接显示结果。音频窗口在内存中处理。

## 启动

需要 Windows 10 或 11、WebView2、Rust MSVC 工具链、Visual Studio C++ 构建工具、Node.js 和 uv。在仓库根目录运行。

```powershell
uv run -m main
```

首次启动会按锁文件安装前端依赖并构建悬浮窗，可能需要下载依赖。后续启动复用可用的构建产物。启动器会在终端显示本地 API 的临时环回地址，并在关闭窗口后停止服务。在窗口顶部可暂停、继续或关闭，拖动标题栏空白处或底部手柄可移动位置。

实时 API 优先加载已发布的 `outputs/weights/speaker_live/camplus.npz`。尚未生成该权重时，使用 `outputs/weights/speaker_cnn/latest.json` 指向的 CNN。可用 `uv run -m main serve` 启动独立的浏览器 API 服务。[HTTP API](../api/http.md#实时说话人识别)

## 如何解读结果

默认使用 3 秒窗口，每收到 1 秒新音频做一次预测。因此角色切换可能出现数秒延迟。多个应用同时发声、多人重叠对白、配乐和训练集外的说话人都可能导致误判。切换默认播放设备后，可暂停再继续，重新连接设备。

「等待系统播放」表示采集端尚未收到完整的音频窗口。「静音或音量过低」表示已经收到音频帧，但窗口音量低于 [`rms_floor`](./configuration.md#实时说话人配置)，因此跳过本次识别。

## 实时分类头训练与结果

将官方 CAM++ ONNX 模型放入数据集的 `interim/models/campplus/`。加载时按运行配置校验模型指纹。正式样本清单发布后，运行下列命令，从训练集拟合角色分类头、在验证集选型与校准，最后发布本地权重。[官方预训练模型](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx)

```powershell
uv run -m main train-live-speaker
```

在同一固定测试集的 962 条音频上截取最多三秒做对照。模拟混音使用固定合成背景声和 3 dB 信噪比。表中准确率统计全部样本，覆盖率统计通过阈值的比例。

| 条件 | CNN 准确率 | CAM++ 准确率 | CAM++ 覆盖率 | CAM++ 已接受结果准确率 |
| --- | ---: | ---: | ---: | ---: |
| 干净三秒音频 | 81.70% | 92.00% | 90.54% | 97.82% |
| 三秒模拟混音 | 3.22% | 84.62% | 82.12% | 92.66% |

模拟混音中，克洛琳德的 6 条样本有 4 条返回正确角色，另 2 条待确认。实际剧情的播放混音需要用带时间轴和角色标注的独立音频评估。本地对比记录位于 `outputs/reports/speaker_realtime_eval/cnn_vs_camplus.json`。
