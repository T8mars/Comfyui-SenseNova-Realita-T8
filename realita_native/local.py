"""Single-process, single-device Realita inference using original checkpoint keys."""
from __future__ import annotations

import gc
import hashlib
from pathlib import Path

import torch
from accelerate import init_empty_weights
from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
from torch import nn
from transformers import Qwen2TokenizerFast, Qwen3VLConfig, Qwen3VLModel, Qwen3VLProcessor

from .config import InferenceConfig, InputConfig, ModelConfig
from .memory import auto_budget, device_memory
from .conditions import Conditions, image_key
from .models.text_encoder import PromptEncoder, TextEncoderRoot
from .models.transformer import CausalTransformer
from .models.vae import VAEHandler
from .pipeline import REFERENCE_NOISE_AUGMENTATION, SenseNovaRealitaPipeline
from .speed import validate_speed_mode
from .tensorpack import overlays
from .weights import BlockPlacement, Checkpoint, find_quantized


class CachedModulation(nn.Module):
    """An exact AdaLN table for each distinct timestep vector on this model."""
    def __init__(self, original):
        super().__init__()
        self.linear = original.linear
        self.hidden_size = original.hidden_size
        self.compute = type(original).forward
        self.step_key = None
        self.tables = {}
        self.pending = None

    def forward(self, temb):
        if self.pending is not None:
            keys, embeddings = self.pending
            values = self.compute(self, embeddings)
            modalities = values[0].shape[0] // embeddings.shape[0]
            offset = 0
            for key in keys:
                end = offset + len(key) * modalities
                self.tables[key] = tuple(table[offset:end] for table in values)
                offset = end
            self.pending = None
        if self.step_key not in self.tables:
            if len(self.tables) >= 16:
                self.tables.pop(next(iter(self.tables)))
            self.tables[self.step_key] = self.compute(self, temb)
        return self.tables[self.step_key]


class LocalPromptEncoder(PromptEncoder):
    @torch.no_grad()
    def encode_reference_prompt(self, prompt, reference_images, num_audio_references):
        key = ("global", prompt, image_key(reference_images), num_audio_references)
        cached = self.conditions.get(key, self.device)
        if cached is not None:
            return cached
        value = super().encode_reference_prompt(prompt, reference_images, num_audio_references)
        self.conditions.put(key, value)
        return value

    @torch.no_grad()
    def encode_texts(self, prompts):
        # Group short motions so each offloaded decoder block crosses PCIe once
        # for several cues. Limit padded tokens to keep activation memory bounded.
        results = {}
        missing = []
        for text in dict.fromkeys(prompts):
            value = self.conditions.get(("motion", text), self.device)
            if value is None:
                ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
                missing.append((text, ids))
            else:
                results[text] = value
        missing.sort(key=lambda pair: len(pair[1]))
        while missing:
            group = [missing.pop(0)]
            while missing and len(group)<8 and (len(group)+1)*len(missing[0][1])<=1024:
                group.append(missing.pop(0))
            if len(group)==1:
                text, ids = group[0]
                results[text] = self._forward(ids, [1]*len(ids))
            else:
                count = max(len(ids) for _,ids in group)
                tokens = torch.full((len(group), count), self.tokenizer.pad_token_id or 0,
                                    dtype=torch.long, device=self.device)
                mask = torch.zeros_like(tokens)
                for i, (_, ids) in enumerate(group):
                    tokens[i, :len(ids)] = torch.tensor(ids,device=self.device)
                    mask[i, :len(ids)] = 1
                hidden = self.encoder(input_ids=tokens, attention_mask=mask,
                    mm_token_type_ids=torch.zeros_like(tokens), use_cache=False)
                for i,(text, ids) in enumerate(group):
                    results[text] = (hidden[i:i+1,:len(ids)].to(self.dtype),
                                     torch.ones(len(ids), dtype=torch.long, device=self.device))
            for text,_ in group:
                self.conditions.put(("motion",text), results[text])
        return [results[text] for text in prompts]


class LocalPipeline(SenseNovaRealitaPipeline):
    def __init__(self, root, precision="BF16", device="cuda", resident_gib=0, progress=None,
                 fast_weights=True, interrupt=None, fp8_gemm=False):
        root = Path(root).expanduser().resolve()
        self.config = InferenceConfig(model=ModelConfig(repo_path=root),
                                      input=InputConfig(manifests=[Path("memory")]), sp_size=1)
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.placements = []
        self.precision = precision
        self.interrupt = interrupt
        self.root = root
        report = progress or (lambda message: None)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("此模型需要可用的 NVIDIA CUDA 显卡。")
        available, total = device_memory(self.device)
        self.initial_free = available
        self.external_usage = max(0, torch.cuda.mem_get_info(self.device)[0] - available)
        self.budget = auto_budget(resident_gib, available, total)
        if self.budget != resident_gib:
            report(f"当前可用显存 {available/2**30:.1f} GiB，自动改用逐块加载")
        resident_gib = self.budget
        packs = overlays(precision)
        if packs:
            from .tensorcore import replace_linears, place_packed
        quant = {key: find_quantized(root, "Q4_0" if packs else precision, key)
                 for key in ("dit", "text_encoder", "video_vae")}
        try:
            report("加载分词器与视觉文本编码器")
            encoder = LocalPromptEncoder.__new__(LocalPromptEncoder)
            encoder.conditions = Conditions()
            encoder.dtype, encoder.device = self.dtype, self.device
            encoder.tokenizer = Qwen2TokenizerFast.from_pretrained(
                str(root / "tokenizer"), local_files_only=True)
            encoder.processor = Qwen3VLProcessor.from_pretrained(
                str(root / "processor"), tokenizer_type="qwen2", local_files_only=True)
            config = Qwen3VLConfig.from_pretrained(str(root / "text_encoder"), local_files_only=True)
            # H3 consumes hidden_states[50], before the final model norm.
            if config.text_config.num_hidden_layers <= encoder.hidden_state_index:
                raise ValueError("Unexpected H3 text encoder depth")
            config.text_config.num_hidden_layers = encoder.hidden_state_index
            config._attn_implementation = "sdpa"
            with init_empty_weights():
                qwen = Qwen3VLModel(config)
            qwen.language_model.norm = nn.Identity()
            text_source = Checkpoint(root / "text_encoder", quant["text_encoder"], fast_weights=fast_weights)
            vocab = text_source.host_embedding("model.language_model.embed_tokens.weight",
                                               qwen.language_model.embed_tokens.weight.shape)
            if vocab is not None:
                qwen.language_model.embed_tokens = vocab
            group_names = ([f"visual.blocks.{i}" for i in range(len(qwen.visual.blocks))]
                           + [f"language_model.layers.{i}" for i in range(len(qwen.language_model.layers))])
            self.placements.append(BlockPlacement(
                qwen, text_source,
                group_names, self.device, self.dtype, prefix="model.", before_load=self.check_interrupt,
                fp8_gemm=fp8_gemm, external_usage=self.external_usage))
            encoder.encoder = TextEncoderRoot(qwen.eval())
            self.prompt_encoder = encoder

            report("加载音频与视频 VAE")
            handler = VAEHandler.__new__(VAEHandler)
            vc = AutoencoderKLMiniMaxH3.load_config(str(root / "vae"))
            with init_empty_weights():
                vae = AutoencoderKLMiniMaxH3.from_config(vc)
            groups = [f"decoder.transformer_blocks.{i}" for i in range(len(vae.decoder.transformer_blocks))]
            video_source = Checkpoint(root / "vae", quant["video_vae"], fast_weights=fast_weights)
            if "video_vae" in packs:
                packed_vae = replace_linears(vae, video_source, root, packs["video_vae"], "video_vae", self.device)
                groups = []
            self.placements.append(BlockPlacement(
                vae, video_source, groups,
                self.device, torch.float32, before_load=self.check_interrupt))
            self.video_placement = self.placements[-1]
            if "video_vae" in packs:
                place_packed(self.video_placement, packed_vae, -1 if self.budget == -1 else 0, self.external_usage)
            handler.vae = vae.eval()
            handler.audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
                str(root / "audio_vae"), local_files_only=True, torch_dtype=torch.float32
            ).to(self.device).eval().requires_grad_(False)
            self.vae = handler

            report("加载 Realita 因果扩散模型")
            tc = CausalTransformer.load_config(str(root / "transformer_realita"))
            with init_empty_weights():
                transformer = CausalTransformer.from_config(tc)
            groups = [f"transformer_blocks.{i}" for i in range(len(transformer.transformer_blocks))]
            transformer.cache_modulation = True
            for block in transformer.transformer_blocks:
                block.adaln_proj = CachedModulation(block.adaln_proj)
            dit_source = Checkpoint(root / "transformer_realita", quant["dit"], fast_weights=fast_weights)
            modulation = [name + ".adaln_proj.linear" for name in groups]
            if "dit" in packs:
                packed_dit = replace_linears(transformer, dit_source, root, packs["dit"], "dit", self.device)
                groups = []
            groups.extend(modulation)
            self.placements.append(BlockPlacement(
                transformer, dit_source, groups,
                self.device, self.dtype, keep_bytes=None if resident_gib == -1 else int(resident_gib * 2**30),
                before_load=self.check_interrupt,
                fp8_gemm=fp8_gemm, external_usage=self.external_usage))
            if "dit" in packs:
                place_packed(self.placements[-1], packed_dit, self.budget, self.external_usage)
            if precision == "FP8" and fast_weights and self.budget == -1:
                # Windows pread would otherwise read every non-resident layer
                # from disk again for every denoising step and decode tile.
                dit_source.host_limit = 12 << 30
                video_source.host_limit = 3 << 30
            self.transformer = transformer.eval()
            self.set_speed_mode("off")
        except BaseException:
            self.close()
            raise

    def check_interrupt(self):
        if self.interrupt:
            self.interrupt()

    def set_speed_mode(self, mode):
        # Run-scoped controls and counters. Switching modes never changes the
        # checkpoint or requires reloading the model between jobs.
        self.speed_mode = validate_speed_mode(mode)
        self.accelerate = mode != "off"
        self.acceleration = set()
        self.prefetched_kv_bytes = 0
        self.offloaded_kv_bytes = 0
        self.last_kv_gpu_blocks = None
        self.prefetch_kv = False
        self.transformer.speed_mode = mode
        self.transformer.acceleration = self.acceleration
        self.vae.tile_batch = 1
        self.vae.compact_overlap = self.accelerate
        self.vae.acceleration = self.acceleration
        if not self.accelerate:
            self._reference_image = None
            self._reference_audio = None
            source = self.video_placement.source
            source.packed.clear()
            source.packed_bytes = 0

    def _encode_reference_images(self, images):
        # Reference sampling has a fixed, independent generator. Retain only
        # one CPU copy, indexed by prepared RGB pixels rather than a filename.
        if not self.accelerate:
            return super()._encode_reference_images(images)
        key = image_key(images)
        saved = self._reference_image
        if saved is not None and saved[0] == key:
            self.acceleration.add("reference-image")
            return saved[1].to(self.device), list(saved[2])
        rows, geometry = super()._encode_reference_images(images)
        if rows.nbytes <= 16 << 20:
            self._reference_image = (key, rows.detach().to("cpu", copy=True), tuple(geometry))
        return rows, geometry

    def _encode_reference_audio(self, batch):
        # Driving audio is streamed independently and never enters this cache.
        audio = batch.get("ref_audio_array")
        if (not self.accelerate or not torch.is_tensor(audio) or audio.device.type != "cpu"
                or audio.dtype != torch.float32 or not audio.is_contiguous() or audio.nbytes > 32 << 20):
            return super()._encode_reference_audio(batch)
        key = (tuple(audio.shape), hashlib.sha256(audio.detach().numpy()).digest())
        saved = self._reference_audio
        if saved is not None and saved[0] == key:
            self.acceleration.add("reference-audio")
            return saved[1].to(self.device)
        rows = super()._encode_reference_audio(batch)
        if rows.nbytes <= 16 << 20:
            self._reference_audio = (key, rows.detach().to("cpu", copy=True))
        return rows

    def _cache_decoder(self, available):
        """Cache packed video decoder weights once, across spatial tiles and clips."""
        placement = self.video_placement
        source = placement.source
        if self.budget != -1 or not source.fast_weights or not source.gguf:
            return 0
        previous = source.packed_bytes
        # The limit includes already cached weights. A smaller budget can
        # occur if other models have started since the last video.
        if previous > available:
            source.packed.clear()
            source.packed_bytes = 0
        if not source.packed_bytes and available > 0:
            # Never compete with the memory reserved for the live activations.
            # Cache a bounded prefix on smaller cards. Never modify the mmap.
            try:
                for entries in placement.blocks:
                    self.check_interrupt()
                    source.cache_quantized(entries, self.device, min(available, 2 << 30))
            except torch.OutOfMemoryError:
                source.packed.clear()
                source.packed_bytes = 0
            except BaseException:
                source.packed.clear()
                source.packed_bytes = 0
                raise
        if source.packed_bytes:
            self.acceleration.add("vae-packed")
        return source.packed_bytes - previous

    def prepare_modulation(self, scheduler):
        # Precompute the fixed four-step tables with a single transfer of each
        # block's large AdaLN weight, including the clean-audio variant.
        pairs = [[1.0], [REFERENCE_NOISE_AUGMENTATION], [REFERENCE_NOISE_AUGMENTATION, 1.0]]
        for v, a in zip(scheduler.video_sigmas[:-1].tolist(), scheduler.audio_sigmas[:-1].tolist()):
            pairs.extend(([1-v, 1-a], [1-v, 1.0]))
        keys = tuple(dict.fromkeys(tuple(torch.tensor(pair, dtype=torch.float32).unique().tolist()) for pair in pairs))
        if getattr(self, "_modulation_keys", None) == keys:
            return
        model = self.transformer
        dtype = model.time_embedder.linear_1.weight.dtype
        embeddings = torch.cat([model.time_embedder(model.time_proj(
            torch.tensor(key, device=self.device, dtype=torch.float32)).to(dtype)) for key in keys])
        for block in model.transformer_blocks:
            block.adaln_proj.tables.clear()
            block.adaln_proj.pending = (keys, embeddings)
        self._modulation_keys = keys

    def kv_gpu_blocks(self, plan):
        # Leave room for block conversion, attention workspace and VAE decoding.
        # A persistent Studio or ComfyUI engine may share the board with
        # different applications on each render. Refresh physical headroom.
        free, total = device_memory(self.device)
        cfg = self.transformer.config
        chunk_rows = plan.rows_per_frame * self.config.attention.chunk_size
        fixed = sum(x.shape[0] for x in (plan.global_position_ids, plan.reference_position_ids))
        prompt = max(tags.numel() for tags in plan.prompt_token_tags)
        history = min(plan.num_chunks, self.config.attention.latest_chunk_num + 2)
        rows = fixed + prompt + history * (chunk_rows + 64) + 64 * self.config.attention.audio_latest_chunk_num
        per_block = rows * cfg.num_attention_heads * cfg.attention_head_dim * 2 * self.dtype.itemsize
        reserve = min(8 * 2**30, total // 3)
        self.prefetch_kv = False
        if self.accelerate and self.budget != 0:
            # Small decoder matrices can reuse split segments left over from
            # text encoding. Only count whole segments for the large KV slabs.
            stats = torch.cuda.memory_stats(self.device)
            cached = (stats.get("reserved_bytes.all.current", 0)
                      - stats.get("active_bytes.all.current", 0))
            free = max(0, free + max(0, cached))
            if free >= max(4 << 30, reserve * 3 // 4) + (512 << 20):
                self.prefetch_kv = True
                free -= 512 << 20
            # At the standard H3 canvas on a 24 GiB board, the whole Q4
            # decoder is only 1.27 GiB packed. Keep at least 6.5 GiB for
            # activations after staging. Leave the larger KV reserve intact
            # and keep the conservative limit for larger spatial/context sizes.
            decoder_reserve = reserve
            if (self.precision in ("Q4_0", "NVFP4") and self.budget == -1 and total >= 22 << 30
                    and self.initial_free >= 21 << 30 and plan.rows_per_frame <= 1024
                    and per_block <= 768 << 20):
                decoder_reserve = 13 << 29
            limit = max(0, free + self.video_placement.source.packed_bytes - decoder_reserve)
            free -= self._cache_decoder(limit)
            if self.speed_mode == "turbo" and free >= 6 * 2**30:
                self.vae.tile_batch = 4
            free -= stats.get("inactive_split_bytes.all.current", 0)
            # Small previews need far less attention workspace. Keep some
            # full BF16 history on-device rather than re-uploading all 50
            # layers each denoising step. Never apply to a shared board.
            if (self.precision == "Q4_0" and self.budget == -1 and total >= 22 << 30
                    and self.initial_free >= 21 << 30 and plan.rows_per_frame <= 160
                    and per_block <= 144 << 20):
                reserve = 5 << 30
                if free > reserve + per_block:
                    self.acceleration.add("small-canvas-kv")
        self.last_kv_gpu_blocks = max(0, min(cfg.num_layers, (free - reserve) // max(1, per_block)))
        return self.last_kv_gpu_blocks

    def close(self):
        self._reference_image = self._reference_audio = None
        for placement in self.placements:
            placement.close()
        self.placements.clear()
        for name in ("transformer", "vae", "prompt_encoder", "video_placement"):
            if hasattr(self, name):
                delattr(self, name)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
