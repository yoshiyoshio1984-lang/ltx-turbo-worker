#!/bin/bash
# Downloads the model files for the LTX-2.3 Uncensored Turbo v1.4 workflow.
# Idempotent: files that already exist are skipped.
# Total ~41.9GB, baked into the image by the Dockerfile.
set -e

M=/comfyui/models
mkdir -p "$M/checkpoints" "$M/text_encoders"

dl() {
  # $1 = url, $2 = destination
  if [ ! -f "$2" ]; then
    echo "Downloading $2"
    wget -q -O "$2.part" "$1" && mv "$2.part" "$2"
  else
    echo "Already present: $2"
  fi
}

# Tiersay LTX-2.3 Uncensored Turbo v1.4, FP8 mixed (full checkpoint:
# transformer with Eros10 + DMD distilled + IC-LoRA Detailer baked in,
# plus video/audio VAEs), ~29.2GB
dl "https://huggingface.co/Tiersay/LTX-2.3-uncensored-v1.4-FP8/resolve/main/split/diffusion_models/ltxv23_uncensored_v1.4_fp8mixed.safetensors" \
   "$M/checkpoints/ltxv23_uncensored_v1.4_fp8mixed.safetensors"

# Abliterated Gemma 3 12B text encoder for LTX-2.3 with LTX projections
# (biproj, FP8 mixed) -- the encoder pairing of the 10Eros lineage this
# checkpoint is built on (Tiersay's own encoder release is GGUF-only and
# needs a custom GGUF loader node pack; this safetensors is the same
# abliterated biproj encoder in core-node format), ~12.8GB
dl "https://huggingface.co/TenStrip/LTX2.3-10Eros/resolve/main/text_encoders/gemma-3-12b-it-ablit-norms-biproj-fp8mixed.safetensors" \
   "$M/text_encoders/gemma-3-12b-it-ablit-norms-biproj-fp8mixed.safetensors"

echo "All models ready."
