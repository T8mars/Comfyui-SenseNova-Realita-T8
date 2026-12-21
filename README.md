# SenseNova Realita for ComfyUI

**简体中文** · [English](README.en.md)　|　**By T8star**

[ComfyUI Registry](https://registry.comfy.org/nodes/comfyui-sensenova-realita-t8) · [模型下载](https://huggingface.co/t8star/Comfy-SenseNova-Realita) · [示例工作流](example_workflows) · [Windows 工作台](https://github.com/T8mars/Comfyui-SenseNova-Realita-T8/releases/latest)

一张参考图，三种有声视频生成方式。8 个原生节点在 ComfyUI 进程内执行推理，支持实时预览、分段动作、批量生成和中途停止。也可以独立运行粉白色的 Realita Studio。

| 工作流 | 需要准备 | 生成结果 |
| --- | --- | --- |
| [Ref2VA](example_workflows/Ref2VA.json) | 图片、动作与台词 | 同步生成画面和声音 |
| [RefA2V](example_workflows/RefA2V.json) | 图片、驱动录音 | 角色按原录音说话 |
| [RefA2VA](example_workflows/RefA2VA.json) | 图片、音色参考、新台词 | 用参考音色说新台词 |

## 在 ComfyUI 中使用

1. 在节点管理器搜索 `comfyui-sensenova-realita-t8`，确认发布者为 `t8star`，安装后重启。需要 NVIDIA CUDA、匹配的 PyTorch 和 torchvision，以及支持 VIDEO 的 ComfyUI。
2. 在节点目录用 ComfyUI 的 Python 执行以下命令。[Hugging Face 模型仓库](https://huggingface.co/t8star/Comfy-SenseNova-Realita) 支持直接下载，无需登录或申请。Q4_0 约需 41.12 GB 磁盘空间。

```shell
python install_models.py --source t8star --precision Q4_0
```

3. 打开上表中的工作流，换成自己的图片和录音。选择模型，填写动作和台词，运行后用 `SaveVideo` 保存 24 fps 有声视频。

<details><summary>手动安装和模型目录</summary>

在 ComfyUI 根目录执行，便携版请换成自带的 Python。

```shell
git clone https://github.com/T8mars/Comfyui-SenseNova-Realita-T8.git custom_nodes/Comfyui-SenseNova-Realita-T8
cd custom_nodes/Comfyui-SenseNova-Realita-T8
python -m pip install -r requirements.txt
```

默认下载到 `ComfyUI/models/sensenova_realita/`。已有权重可直接选择含 `transformer_realita` 的基础目录，量化目录与之并列。下载脚本支持 `Q4_0`、`Q6_K`、`Q8_0`、`FP8`、`BF16`，默认来源为上游。用 `--check` 查看缺失文件，`--verify` 校验并修复。详见[使用指南](docs/guide.zh.md)。

</details>

## 肤色稳定

三种视频生成节点和批量清单节点均可开启「肤色稳定」(`skin_stabilization`)。工作台在「模型与设置」中保存后对新任务生效。默认关闭，旧工作流无需修改。强度 `skin_strength` 取 0 到 1.25，建议从 1 开始。数值越低，保留的自然色彩变化越多，0 跳过处理。

适合人物居中、深色背景、照明固定的单人连续镜头。首先保留一秒原始画面作为基准，再逐段估算脸部和肩颈亮区的色偏，平滑色度变化。预览与成片同步处理，音频保持原有流程。首秒取样不足或片长不超过一秒时跳过，查看运行信息里的 `skin_warning` 和处理帧数 `skin_adjusted_frames`。固定区域不会跟踪人脸，换景、多人、人物偏离中心或有意变换光色时建议关闭。

使用完整仓库的 `tools/run_samples.py` 时，添加 `--skin-stabilization --skin-strength 1.0`。已有恒定帧率的 Realita MP4 可在完整仓库或 GitHub 节点 ZIP 的解压目录使用以下命令，输出路径须为新文件。

```shell
python tools/stabilize_portrait.py input.mp4 output.mp4 --strength 1.0
```

独立工具先分析整条视频再重新编码画面，直接复制原音轨。在线生成只用当前片段和之前的统计信息，两种结果在片段边界可能略有不同。

## 推理加速

在模型加载节点选择 `speed_mode`。已有工作流缺省为 `auto`。三档都保留输入分辨率、帧率、时间线与四步采样。

| 选项 | 行为 |
| --- | --- |
| `auto` | 优先保持原有结果。按显存余量预取历史数据、缓存 GGUF 解码权重，复用相同素材的参考编码。只导出开头时，音画齐备即可结束。 |
| `turbo` | 实验选项。额外尝试同尺寸图块批量解码和 cuDNN 注意力。相同种子的画面和声音也可能变化。 |
| `off` | 对照路径。保留原有 GGUF 融合解码与 FP8 选项。 |

建议先用 `resident_gib=-1`。显存不足时设为 0，可减少额外缓存。不同显卡和依赖版本可用的优化不同。生成节点返回的 JSON 中，`acceleration` 列出实际使用的优化，`elapsed_seconds` 和 `first_preview_seconds` 分别记录推理总耗时和首次有声预览耗时。关闭预览时后者为空。

### 本地实验精度

默认的自动选择仍然优先使用 Q4_0。只有手动选择 `INT8_ConvRot`、`NVFP4` 或带 `+INT8_VAE` 的精度时才会使用额外权重。需要 Q4_0 基础包、对应的本地转换目录和带 CUDA 扩展的 comfy-kitchen（实测版本 0.2.43）。NVFP4 需要 Blackwell 或更新架构。节点下载器不包含实验权重，工作台自动更新也不会安装额外依赖。

先准备完整的未量化主模型和视频 VAE 分片。在[完整源码](https://github.com/T8mars/Comfyui-SenseNova-Realita-T8)或 GitHub 节点 ZIP 解压目录中运行以下命令，将模型路径换为实际基础目录。转换和推理各自使用的 Python 环境都需要匹配的 CUDA 扩展。

```shell
python tools/convert_realita.py --model models/SenseNova-Realita-V1.0 --format NVFP4 --format VAE_INT8
```

此组合另需约 12.35 GiB 磁盘空间。生成的 `SenseNova-Realita-V1.0-TensorCore` 与基础目录并列。已有的转换目录会保留。加载时仍选择基础目录，精度选择 `NVFP4+INT8_VAE`，建议 `resident_gib=-1`。如果只转换 INT8 主模型，可单独运行 `--format INT8_ConvRot`。常规 Q4_0 与 FP8 用户可以跳过转换。

主模型和视频解码器各自替换注意力与前馈网络的线性层。量化会影响输出，不同显存容量与分辨率下速度也可能下降。先用相同种子对照短片，再决定是否用于长视频。查看运行信息的 `weight_kernels` 可核对实际内核。

从 GitHub 克隆完整仓库后，也可在仓库根目录使用命令行。将示例中的模型目录和清单路径换成本机路径，使用新的输出目录。对照测试请保持显存预算、种子和素材一致。以下命令使用 Python 3.11 或更高版本。

```shell
python tools/run_samples.py --model models/SenseNova-Realita-V1.0 --manifest examples.json --precision Q4_0 --resident-gib -1 --speed-mode auto --out results/auto
python tools/run_samples.py --model models/SenseNova-Realita-V1.0 --manifest examples.json --precision Q4_0 --resident-gib -1 --speed-mode off --out results/off
python tools/compare_samples.py results/off results/auto --strict
```

严格对比会逐帧检查 RGB 像素、时间戳和双声道音频采样。跨显卡或依赖版本时，结果可能有差异。

## 独立工作台

首次使用请获取 **T8star 单独分发的完整 Windows 整合包**，完整解压后双击「启动工作台.cmd」。在「模型与设置」选择已有模型或下载权重，再点「快速试片」。

[GitHub Releases](https://github.com/T8mars/Comfyui-SenseNova-Realita-T8/releases/latest) 仅提供节点和工作台程序更新，不含 Python 运行环境或模型。点击工作台左上角「By T8star」即可检查更新。自动更新会在下次启动时生效，保留模型、草稿和输出。旧版工作台可在退出后将 `Realita-Studio-Windows-App.zip` 内的文件覆盖到已有整合包根目录，保留 `runtime`、`models` 和 `data`。

在 RTX 5090 Laptop 24 GiB 上实测 Q4_0 与 Triton。显存紧张时可将 `resident_gib` 设为 0，改用逐块加载。

## 来源与许可

基于 [OpenSenseNova](https://github.com/OpenSenseNova/SenseNova-Realita) 的推理实现，兼容 [LightX2V](https://huggingface.co/lightx2v) 量化权重。代码遵循 [Apache-2.0](LICENSE) 和 [NOTICE](NOTICE)。模型另受 [MiniMax H3 社区许可](MiniMax-H3-LICENSE.txt) 约束，许可地域排除欧盟、英国、韩国和美国。使用前请阅读第 V 节及附件 A。请仅使用获授权的肖像与声音，公开发布时明确标注 AI 生成。[反馈问题](https://github.com/T8mars/Comfyui-SenseNova-Realita-T8/issues)

## T8star

[B站](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API](https://api.seedance.nz/sign-up?aff=5f4w) · [免费画廊](https://www.openzhenzhen.com) · [在线AI应用](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI整合包](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)

API 和在线应用链接含推广参数。
