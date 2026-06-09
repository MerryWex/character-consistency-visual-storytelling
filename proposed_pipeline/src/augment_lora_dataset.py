import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageOps


IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".webp"]


def load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def save_image_and_caption(
    image: Image.Image,
    out_dir: Path,
    idx: int,
    caption: str,
):
    image_name = f"aug_{idx:04d}.png"
    txt_name = f"aug_{idx:04d}.txt"

    image_path = out_dir / image_name
    txt_path = out_dir / txt_name

    image.save(image_path)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(caption)

    return image_name, caption


def square_pad(image: Image.Image, size: int = 1024, fill=(255, 255, 255)) -> Image.Image:
    image = image.convert("RGB")
    w, h = image.size

    scale = min(size / w, size / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (size, size), fill)
    x = (size - new_w) // 2
    y = (size - new_h) // 2
    canvas.paste(resized, (x, y))

    return canvas


def random_brightness_contrast_color(image: Image.Image) -> Image.Image:
    brightness = random.uniform(0.92, 1.08)
    contrast = random.uniform(0.92, 1.08)
    color = random.uniform(0.92, 1.08)

    image = ImageEnhance.Brightness(image).enhance(brightness)
    image = ImageEnhance.Contrast(image).enhance(contrast)
    image = ImageEnhance.Color(image).enhance(color)

    return image


def random_small_rotation(image: Image.Image) -> Image.Image:
    angle = random.uniform(-2, 2)
    return image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(255, 255, 255))


def random_zoom_crop(image: Image.Image, out_size: int = 1024) -> Image.Image:
    w, h = image.size

    zoom = random.uniform(0.94, 1.0)
    crop_w = int(w * zoom)
    crop_h = int(h * zoom)

    left = random.randint(0, max(0, w - crop_w))
    top = random.randint(0, max(0, h - crop_h))

    cropped = image.crop((left, top, left + crop_w, top + crop_h))
    return cropped.resize((out_size, out_size), Image.Resampling.LANCZOS)


# def horizontal_flip(image: Image.Image) -> Image.Image:
#     return ImageOps.mirror(image)


def crop_center(image: Image.Image, crop_ratio: float, out_size: int = 1024) -> Image.Image:
    w, h = image.size

    crop_w = int(w * crop_ratio)
    crop_h = int(h * crop_ratio)

    left = (w - crop_w) // 2
    top = max(0, int((h - crop_h) * 0.25))  # crop spre partea de sus

    cropped = image.crop((left, top, left + crop_w, top + crop_h))
    return cropped.resize((out_size, out_size), Image.Resampling.LANCZOS)


def make_face_like_crop(image: Image.Image, out_size: int = 1024) -> Image.Image:
    w, h = image.size

    crop_w = int(w * 0.65)
    crop_h = int(h * 0.55)

    left = (w - crop_w) // 2
    top = int(h * 0.05)

    cropped = image.crop((left, top, left + crop_w, top + crop_h))
    return cropped.resize((out_size, out_size), Image.Resampling.LANCZOS)


def maybe_apply_light_blur(image: Image.Image) -> Image.Image:
    if random.random() > 0.15:
        return image

    arr = np.array(image)
    arr = cv2.GaussianBlur(arr, (3, 3), 0)
    return Image.fromarray(arr)


def augment_variant(image: Image.Image, out_size: int = 1024) -> Image.Image:
    img = image.copy()

    # if random.random() < 0.10:
    #     img = horizontal_flip(img)

    img = random_small_rotation(img)
    img = random_brightness_contrast_color(img)
    img = random_zoom_crop(img, out_size=out_size)
    img = maybe_apply_light_blur(img)

    return img


def build_metadata_jsonl(out_dir: Path):
    rows = []

    for img_path in sorted(out_dir.glob("*.png")):
        txt_path = img_path.with_suffix(".txt")
        if not txt_path.exists():
            continue

        with open(txt_path, "r", encoding="utf-8") as f:
            caption = f.read().strip()

        rows.append({
            "file_name": img_path.name,
            "text": caption
        })

    with open(out_dir / "metadata.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[INFO] metadata.jsonl created with {len(rows)} rows")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--token", type=str, default="mblchar")
    parser.add_argument("--character_name", type=str, default="Mabel Pines")
    parser.add_argument("--style", type=str, default="Gravity Falls style")
    parser.add_argument("--outfit", type=str, default="pink sweater with rainbow star symbol on chest, purple skirt, white socks, black shoes")
    parser.add_argument("--num_aug_per_image", type=int, default=8)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1234)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    images = [
        p for p in sorted(input_dir.iterdir())
        if p.suffix.lower() in IMAGE_EXTS
    ]

    if len(images) == 0:
        raise ValueError(f"No images found in {input_dir}")

    print(f"[INFO] Found {len(images)} source images")

    idx = 0

    base_caption = (
        f"{args.token}, {args.character_name} cartoon character, "
        f"{args.outfit}, {args.style}"
    )

    face_caption = (
        f"{args.token}, close-up face, {args.character_name} cartoon character, "
        f"big round eyes, long brown hair, pink headband, {args.style}"
    )

    half_caption = (
        f"{args.token}, half body, {args.character_name} cartoon character, "
        f"{args.outfit}, long brown hair, pink headband, {args.style}"
    )

    full_caption = (
        f"{args.token}, full body, {args.character_name} cartoon character, "
        f"{args.outfit}, long brown hair, pink headband, {args.style}"
    )

    for src_path in images:
        src = load_image(src_path)

        # 1. canonical img square
        img = square_pad(src, size=args.size)
        save_image_and_caption(img, output_dir, idx, base_caption)
        idx += 1

        # 2. full body / canonical variants
        for _ in range(args.num_aug_per_image):
            img = square_pad(src, size=args.size)
            img = augment_variant(img, out_size=args.size)
            save_image_and_caption(img, output_dir, idx, full_caption)
            idx += 1

        # 3. half body crops
        for _ in range(max(2, args.num_aug_per_image // 2)):
            img = square_pad(src, size=args.size)
            img = crop_center(img, crop_ratio=0.75, out_size=args.size)
            img = random_brightness_contrast_color(img)
            save_image_and_caption(img, output_dir, idx, half_caption)
            idx += 1

        # 4. face-ish crops
        for _ in range(max(2, args.num_aug_per_image // 2)):
            img = square_pad(src, size=args.size)
            img = make_face_like_crop(img, out_size=args.size)
            img = random_brightness_contrast_color(img)
            save_image_and_caption(img, output_dir, idx, face_caption)
            idx += 1

    build_metadata_jsonl(output_dir)

    print(f"[INFO] Done. Created {idx} training images in {output_dir}")


if __name__ == "__main__":
    main()