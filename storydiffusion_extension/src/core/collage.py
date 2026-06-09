from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import textwrap


def load_font(size=22):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]

    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)

    return ImageFont.load_default()


def wrap_text(text, font, max_width):
    words = text.split()
    lines = []
    current = ""

    dummy = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(dummy)

    for word in words:
        test = f"{current} {word}".strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        width = bbox[2] - bbox[0]

        if width <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word

    if current:
        lines.append(current)

    return lines


def create_story_collage(frame_paths, prompts, output_path, thumb_size=384, cols=None):
    frame_paths = [Path(p) for p in frame_paths]
    output_path = Path(output_path)

    font = load_font(20)

    n_frames = len(frame_paths)
    cols = n_frames
    rows = 1

    text_band_height = 170
    cell_w = thumb_size
    cell_h = thumb_size + text_band_height

    collage_w = cols * cell_w
    collage_h = rows * cell_h

    collage = Image.new("RGB", (collage_w, collage_h), "white")
    draw = ImageDraw.Draw(collage)

    for idx, path in enumerate(frame_paths):
        img = Image.open(path).convert("RGB")
        img.thumbnail((thumb_size, thumb_size))

        x0 = idx * cell_w
        y0 = 0

        img_x = x0 + (thumb_size - img.width) // 2
        img_y = y0 + (thumb_size - img.height) // 2

        collage.paste(img, (img_x, img_y))

        prompt = prompts[idx] if idx < len(prompts) else ""
        caption = f"Frame {idx + 1}: {prompt}"

        lines = wrap_text(caption, font, max_width=cell_w - 20)

        text_y = thumb_size + 8

        for line in lines[:6]:
            draw.text((x0 + 10, text_y), line, fill="black", font=font)
            text_y += 24

    output_path.parent.mkdir(parents=True, exist_ok=True)
    collage.save(output_path)
    return output_path