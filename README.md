# SenseNova Realita for ComfyUI

**简体中文** · [English](README.en.md)　|　**By T8star**

[ComfyUI Registry](https://registry.comfy.org/nodes/comfyui-sensenova-realita-t8) · [模型下载](https://huggingface.co/t8star/Comfy-SenseNova-Realita) · [加速权重下载](#tensorcore) · [示例工作流](example_workflows) · [Windows 工作台](https://github.com/T8mars/Comfyui-SenseNova-Realita-T8/releases/latest)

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

### TensorCore

**RTX 50 系用户已有完整 Q4_0 包时，可直接下载 [NVFP4 主模型和 INT8 视频解码器的加速权重](https://huggingface.co/t8star/Comfy-SenseNova-Realita/tree/main/SenseNova-Realita-V1.0-TensorCore)，共 13.26 GB。** 无需下载 BF16 或自行转换。常规 Q4_0、FP8 和肤色稳定都可以跳过这一步。

这些是 T8star 从原始权重转换的注意力和前馈层权重，需配合完整的 Q4_0 包使用。首次安装请先按上文运行 `python install_models.py --source t8star --precision Q4_0`。该脚本只下载基础包。NVFP4 需要 Blackwell 或更新架构。所有下列选项都需要推理环境中的 comfy-kitchen 支持 CUDA（实测 0.2.43），工作台自动更新不会安装此扩展。

| `precision` | 需要下载的子目录 | 额外下载量 |
| --- | --- | ---: |
| **`NVFP4+INT8_VAE`** | [`dit_NVFP4`](https://huggingface.co/t8star/Comfy-SenseNova-Realita/tree/main/SenseNova-Realita-V1.0-TensorCore/dit_NVFP4) + [`vae_INT8_ConvRot`](https://huggingface.co/t8star/Comfy-SenseNova-Realita/tree/main/SenseNova-Realita-V1.0-TensorCore/vae_INT8_ConvRot) | **13.26 GB** |
| `NVFP4` | `dit_NVFP4` | 10.84 GB |
| `Q4_0+INT8_VAE` | `vae_INT8_ConvRot` | 2.42 GB |
| `INT8_ConvRot` | [`dit_INT8_ConvRot`](https://huggingface.co/t8star/Comfy-SenseNova-Realita/tree/main/SenseNova-Realita-V1.0-TensorCore/dit_INT8_ConvRot) | 19.28 GB |
| `INT8_ConvRot+INT8_VAE` | `dit_INT8_ConvRot` + `vae_INT8_ConvRot` | 21.70 GB |

**下载示例**　在 PowerShell 中运行下面的命令。需要先安装 [Hugging Face 命令行工具](https://huggingface.co/docs/huggingface_hub/guides/cli)（`hf`）。把 `$models` 换成已有模型的上级目录，Studio 用户填整合包下的 `models`。其他组合按表调整前两个 `--include`，保留许可、声明和[校验清单](https://huggingface.co/t8star/Comfy-SenseNova-Realita/blob/main/SenseNova-Realita-V1.0-TensorCore/SHA256SUMS.txt)。已有完整转换包可直接复用。

```powershell
$models = "D:\ComfyUI\models\sensenova_realita"
$tc = "SenseNova-Realita-V1.0-TensorCore"
hf download t8star/Comfy-SenseNova-Realita --local-dir "$models" --include "$tc/dit_NVFP4/*" --include "$tc/vae_INT8_ConvRot/*" --include "$tc/LICENSE" --include "$tc/NOTICE" --include "$tc/SHA256SUMS.txt"
```

```text
models/sensenova_realita/  (ComfyUI)  ·  models/  (Studio)
├── SenseNova-Realita-V1.0/
├── SenseNova-Realita-V1.0-GGUF/
└── SenseNova-Realita-V1.0-TensorCore/
    ├── dit_NVFP4/        (index.json + 00…49.safetensors)
    └── vae_INT8_ConvRot/ (index.json + 00…35.safetensors)
```

**启用**　在「Realita · 加载模型」或 Studio「模型与设置」中仍选 `SenseNova-Realita-V1.0` 基础目录，手动将 `precision` 设为 `NVFP4+INT8_VAE`，建议先用 `resident_gib=-1`。`Auto` 仍优先 Q4_0，单开 `turbo` 不会切换精度。运行后查看 `weight_kernels` 确认实际使用的内核。量化可能改变画面或声音，提速幅度取决于显卡、显存和分辨率，建议用相同素材与种子先试短片。

<details><summary>可选：从原始权重自行转换</summary>

准备未量化的主模型和视频 VAE 分片，在完整仓库或 GitHub 节点 ZIP 解压目录执行下方命令。替换为实际基础目录，转换环境也需要带 CUDA 的 comfy-kitchen。

```shell
python tools/convert_realita.py --model models/SenseNova-Realita-V1.0 --format NVFP4 --format VAE_INT8
```

只转换 INT8 主模型可改用 `--format INT8_ConvRot`。转换器会在基础目录旁创建 `-TensorCore` 目录，若目标子目录已存在则停止。

</details>

### 命令行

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
