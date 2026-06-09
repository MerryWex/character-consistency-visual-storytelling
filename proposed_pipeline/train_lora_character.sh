#!/usr/bin/env bash
set -e

CHAR_ID=$1

if [ -z "$CHAR_ID" ]; then
  echo "Usage: bash train_lora_character.sh <character_id>"
  exit 1
fi

export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export MODEL_NAME="stabilityai/stable-diffusion-xl-base-1.0"
export TRAIN_DIR="data/lora_train/${CHAR_ID}"
export OUTPUT_DIR="loras/${CHAR_ID}"

accelerate launch third_party/diffusers/examples/text_to_image/train_text_to_image_lora_sdxl.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --train_data_dir=$TRAIN_DIR \
  --caption_column="text" \
  --resolution=768 \
  --center_crop \
  --train_batch_size=1 \
  --num_train_epochs=15 \
  --checkpointing_steps=250 \
  --learning_rate=5e-5 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --mixed_precision="bf16" \
  --rank=16 \
  --validation_prompt="${CHAR_ID} cartoon character, clean 2D cartoon style" \
  --num_validation_images=4 \
  --validation_epochs=3 \
  --output_dir=$OUTPUT_DIR