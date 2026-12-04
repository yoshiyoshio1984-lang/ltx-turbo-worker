# LTX-2.3 Uncensored Turbo v1.4 worker — build notes

Test worker (created 2026-12-05) to compare Tiersay/ChrisColeTech's
LTX-2.3 Uncensored Turbo v1.4 against 10Eros and PinkCherry, especially
for I2V face preservation (the checkpoint has TenStrip's DMD distilled
LoRA pre-merged, which the author claims improves facial preservation
and instruction following).

## Recipe (from the author's README + v1.4 example workflows)

- Checkpoint: `ltxv23_uncensored_v1.4_fp8mixed.safetensors` (29.16GB,
  Tiersay/LTX-2.3-uncensored-v1.4-FP8, split/diffusion_models/).
  Full checkpoint (transformer + video/audio VAEs), same composition
  and size as 10Eros's fp8mixed it is derived from.
- Text encoder: TenStrip's `gemma-3-12b-it-ablit-norms-biproj-fp8mixed`
  (12.78GB, the 10Eros worker's encoder). Tiersay's own encoder is a
  GGUF biproj that needs the custom "comfyui-gguf-loader" node pack;
  this worker uses core nodes only, and the safetensors biproj is the
  same abliterated encoder lineage.
- Sampler: euler_ancestral, 8 steps, CFG 3.5 (README recommended;
  CFG 1.0 = slow/sensual variant). Sigma curve via core LTXVScheduler
  (max_shift 2.05, base_shift 0.95, stretch, terminal 0.1) as the
  equivalent of the author's custom-node "dmd (8 steps)" preset.
- Single stage at full resolution; no latent upscale / refine pass.
- Bake total ~41.9GB. RunPod builds have a hard 30-min limit; a bake
  this size is marginal (the ~43.5GB PinkCherry bake failed twice,
  the ~44.5GB original succeeded once in ~27 min). Builds are free.

## Fallbacks if the first test job fails or looks wrong

- If CheckpointLoaderSimple errors on missing keys, the fp8mixed file
  is a bare diffusion model: switch to DiffusionModelLoader + the
  split VAEs from the same repo (video 1.45GB / audio 0.365GB) and
  VAELoader / LTXVAudioVAELoader wiring.
- If motion/identity looks off, the sigma curve is the suspect: try
  ManualSigmas with a DMD-style 8-step curve, or steps 9 (README's
  I2V heading) before touching anything else.
- If prompts are refused/diluted, the encoder pairing is the suspect:
  the fallback is adding the GGUF loader node pack and Tiersay's own
  gemma biproj GGUF + projections files (larger change).

- Build retry 2026-12-05: first build hit the 30-min limit during model download; retrying the same bake.

- Switched to Turbo v1.5 fp8_scaled checkpoint (21.1GB) 2026-12-05: v1.4 fp8mixed (29.2GB) bake failed the 30-min build limit twice during model download. Bake is now ~33.9GB total.
