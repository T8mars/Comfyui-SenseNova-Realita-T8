# SenseNova Realita for ComfyUI

[简体中文](README.md) · **English**　|　**By T8star**

[ComfyUI Registry](https://registry.comfy.org/nodes/comfyui-sensenova-realita-t8) · [Model files](https://huggingface.co/t8star/Comfy-SenseNova-Realita) · [Example workflows](example_workflows) · [Windows Studio](https://github.com/T8mars/Comfyui-SenseNova-Realita-T8/releases/latest)

Animate a reference image with speech and motion. Eight native nodes run inference inside ComfyUI with live previews, editable motion segments, batch generation and interruption support. Realita Studio also runs independently on Windows.

| Workflow | Inputs | Result |
| --- | --- | --- |
| [Ref2VA](example_workflows/Ref2VA.json) | Image, motion and dialogue | Generate video and audio together |
| [RefA2V](example_workflows/RefA2V.json) | Image and driving audio | Animate the speaker to the original recording |
| [RefA2VA](example_workflows/RefA2VA.json) | Image, reference voice and new lines | Speak new lines in the reference voice |

## Quick start

1. In ComfyUI Manager, search for `comfyui-sensenova-realita-t8` by `t8star`. Install it and restart ComfyUI. Use a VIDEO-capable ComfyUI build with an NVIDIA GPU and matching CUDA builds of PyTorch and torchvision.
2. Download directly from [Hugging Face](https://huggingface.co/t8star/Comfy-SenseNova-Realita) without signing in or requesting access. Run the following command in the node directory using ComfyUI’s Python. Allow 41.12 GB of disk space for Q4_0.

```shell
python install_models.py --source t8star --precision Q4_0
```

3. Load an example from the table, select your image and any audio, choose the model and edit the motion and dialogue. Run the graph and connect the VIDEO output to `SaveVideo` for a 24 fps video with sound.

<details><summary>Manual installation and model paths</summary>

From the ComfyUI root, using the Python interpreter that runs ComfyUI, run

```shell
git clone https://github.com/T8mars/Comfyui-SenseNova-Realita-T8.git custom_nodes/Comfyui-SenseNova-Realita-T8
cd custom_nodes/Comfyui-SenseNova-Realita-T8
python -m pip install -r requirements.txt
```

The installer writes to `ComfyUI/models/sensenova_realita/`. For existing weights, point the loader to the base folder containing `transformer_realita`. Keep the quantized folders beside it. The installer supports Q4_0, Q6_K, Q8_0, FP8 and BF16. The default source is upstream. Use `--check` to list missing files or `--verify` to verify and repair them.

</details>

## Portrait color stabilization

Enable `skin_stabilization` on a video generation or manifest node, or save the option in Studio settings before queuing new jobs. It defaults to off for existing workflows. Start with `skin_strength=1.0` and adjust between 0 and 1.25. Zero bypasses the correction.

Use a single continuous shot with a centered subject, dark background and steady lighting. The live filter leaves the first second unchanged, then estimates changes in face and shoulder chroma from fixed bright regions. Preview and output use the same correction. Audio processing is unchanged. Check `skin_adjusted_frames` and `skin_warning` in the receipt. Shots up to one second or without reliable reference samples are skipped. Disable it for scene cuts, multiple people or deliberate lighting changes.

For new renders add `--skin-stabilization --skin-strength 1.0` to `tools/run_samples.py` in the full repository. For an existing constant-rate Realita MP4, run this command from the repository or the extracted GitHub node ZIP. Choose a new output path.

```shell
python tools/stabilize_portrait.py input.mp4 output.mp4 --strength 1.0
```

The standalone tool analyzes the full clip before re-encoding the video and stream-copying its audio. Live generation only sees current and previous blocks, so results may differ near block boundaries.

## Inference speed

Select `speed_mode` in the model loader. Existing workflows default to `auto`. All modes preserve the input resolution, timeline, frame rate and four sampling steps.

| Mode | Behavior |
| --- | --- |
| `auto` | Prioritizes matching the reference output. Reuses reference encodings, prefetches attention history and caches packed GGUF decoder weights when memory permits. Prefix exports stop once the requested video and audio are available. |
| `turbo` | Experimental. Also tries batched tile decoding and cuDNN attention on supported GPUs. Both video and audio may differ at the same seed. |
| `off` | Reference path. Existing GGUF and FP8 controls remain independent. |

Start with `resident_gib=-1`. Use 0 to limit additional caching on smaller GPUs. The generation receipt lists the active optimizations in `acceleration`. Compare `elapsed_seconds` and `first_preview_seconds` with the same inputs, seed, VRAM budget and preview setting. The preview time is null when no preview is produced.

### Optional local quantization

Auto still prefers Q4_0. The experimental `NVFP4`, `INT8_ConvRot` and `+INT8_VAE` options require the Q4_0 bundle and extra projection weights. Use a CUDA-enabled build of comfy-kitchen in both the conversion and inference environments (tested with 0.2.43). NVFP4 requires Blackwell or newer. Studio updates leave the Python runtime unchanged.

To prepare `NVFP4+INT8_VAE`, obtain the original unquantized transformer and video VAE shards. From the full repository or the extracted GitHub node ZIP, substitute the path of your base model and run the following command.

```shell
python tools/convert_realita.py --model models/SenseNova-Realita-V1.0 --format NVFP4 --format VAE_INT8
```

Allow about 12.35 GiB of extra disk space. The converter creates a sibling folder ending in `-TensorCore` and refuses to overwrite existing packs. Select the original base folder and the new precision in Studio or ComfyUI. For the INT8 transformer alone, use `--format INT8_ConvRot`. The optional packs replace attention and feed-forward projections. They can change the generated video and audio. Check `weight_kernels` in the receipt to identify the active kernels.

### Command line

For command-line use, clone the full GitHub repository. Run these commands from its root with Python 3.11 or later. Substitute your model and manifest paths, use fresh output directories and keep the same seed and memory budget.

```shell
python tools/run_samples.py --model models/SenseNova-Realita-V1.0 --manifest examples.json --precision Q4_0 --resident-gib -1 --speed-mode auto --out results/auto
python tools/run_samples.py --model models/SenseNova-Realita-V1.0 --manifest examples.json --precision Q4_0 --resident-gib -1 --speed-mode off --out results/off
python tools/compare_samples.py results/off results/auto --strict
```

Strict comparison checks every decoded RGB frame, stream timestamps and stereo audio samples. Results may vary across GPUs and dependency versions.

## Standalone Studio

For a first installation, obtain the **full Windows bundle distributed separately by T8star**. Extract it and run `启动工作台.cmd`. Select or download weights in **模型与设置** (Models & settings), then click **快速试片** (Quick preview).

[GitHub Releases](https://github.com/T8mars/Comfyui-SenseNova-Realita-T8/releases/latest) contains the nodes and application updates only. Python runtime and weights are excluded. Click **By T8star** in Studio to check for an update. Automatic updates take effect on the next launch and keep models, drafts and outputs. To upgrade an older installation, close Studio, extract the contents of `Realita-Studio-Windows-App.zip` into its root and keep `runtime`, `models` and `data`.

Q4_0 with Triton was tested on an RTX 5090 Laptop GPU with 24 GiB of VRAM. Set `resident_gib` to 0 to load weights block by block when VRAM is tight.

## Credits and terms

Based on [OpenSenseNova](https://github.com/OpenSenseNova/SenseNova-Realita) with [LightX2V](https://huggingface.co/lightx2v) quantization support. See [Apache-2.0](LICENSE) and [NOTICE](NOTICE) for code. Model files are governed separately by the [MiniMax H3 Community License](MiniMax-H3-LICENSE.txt), including Section V and Exhibit A. The EU, UK, Republic of Korea and USA are outside its licensed territory. Use authorized likenesses and voices and clearly label public AI-generated content. [Report an issue](https://github.com/T8mars/Comfyui-SenseNova-Realita-T8/issues)

## T8star

[Bilibili](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API](https://api.seedance.nz/sign-up?aff=5f4w) · [Free gallery](https://www.openzhenzhen.com) · [Online AI apps](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI bundle](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)

API and online app links include referral codes.
