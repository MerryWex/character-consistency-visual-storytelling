from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


TABLES_DIR = Path("results_clean_ablation/tables")
OUT_DIR = Path("results_clean_ablation/collages")

METHOD_ORDER = [
    "sdxl_pure",
    "sdxl_best_of_k",
    "sdxl_best_of_k_ip_control",
    "full_lora_ip_control",
]

METHOD_LABELS = {
    "sdxl_pure": "SDXL pure",
    "sdxl_best_of_k": "SDXL + Best-of-K",
    "sdxl_best_of_k_ip_control": "SDXL + BoK + IP + ControlNet",
    "full_lora_ip_control": "Full: LoRA + IP + ControlNet",
}


def load_font(size=24):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]

    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size)

    return ImageFont.load_default()


def method_label(method):
    return METHOD_LABELS.get(method, method)


def make_grid(group, output_path, thumb_size=220):
    font = load_font(20)
    small_font = load_font(16)

    methods = [m for m in METHOD_ORDER if m in group["method"].unique()]
    frame_ids = sorted(group["frame_id"].unique())

    left_label_w = 260
    top_label_h = 60
    cell_w = thumb_size
    cell_h = thumb_size + 35

    width = left_label_w + len(frame_ids) * cell_w
    height = top_label_h + len(methods) * cell_h

    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    for j, frame_id in enumerate(frame_ids):
        x = left_label_w + j * cell_w
        draw.text((x + 65, 20), f"Frame {frame_id}", fill="black", font=font)

    for i, method in enumerate(methods):
        y = top_label_h + i * cell_h
        draw.text((10, y + 85), method_label(method), fill="black", font=font)

        for j, frame_id in enumerate(frame_ids):
            row = group[(group["method"] == method) & (group["frame_id"] == frame_id)]
            if row.empty:
                continue

            img_path = Path(row.iloc[0]["output_path"])
            score = row.iloc[0]["final"]

            if not img_path.exists():
                continue

            img = Image.open(img_path).convert("RGB")
            img.thumbnail((thumb_size, thumb_size))

            x = left_label_w + j * cell_w
            img_x = x + (thumb_size - img.width) // 2
            img_y = y

            canvas.paste(img, (img_x, img_y))
            draw.text((x + 50, y + thumb_size + 5), f"score={score:.3f}", fill="black", font=small_font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TABLES_DIR / "all_frame_metrics.csv")

    grouped = df.groupby(["character_id", "difficulty", "story_name"])

    count = 0

    for (character_id, difficulty, story_name), group in grouped:
        methods_present = set(group["method"].unique())

        if not all(m in methods_present for m in METHOD_ORDER):
            continue

        output_path = OUT_DIR / f"{character_id}_{difficulty}_{story_name}_comparison.png"
        make_grid(group, output_path)
        count += 1

    print(f"[OK] Saved {count} comparison collages to: {OUT_DIR}")


if __name__ == "__main__":
    main()
