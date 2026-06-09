from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import textwrap


def wrap_text(text: str, width: int = 32) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def create_story_collage(frames, frame_paths, output_path: str | Path):
    output_path = Path(output_path)

    thumb_w = 384
    thumb_h = 384
    text_h = 120
    padding = 24

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
        title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    except Exception:
        font = ImageFont.load_default()
        title_font = ImageFont.load_default()

    n = len(frame_paths)
    collage_w = n * thumb_w + (n + 1) * padding
    collage_h = thumb_h + text_h + 2 * padding

    collage = Image.new("RGB", (collage_w, collage_h), "white")
    draw = ImageDraw.Draw(collage)

    for i, (frame, img_path) in enumerate(zip(frames, frame_paths)):
        img = Image.open(img_path).convert("RGB")
        img.thumbnail((thumb_w, thumb_h))

        x = padding + i * (thumb_w + padding)
        y = padding

        # fundal alb pentru imagine
        img_box = Image.new("RGB", (thumb_w, thumb_h), "white")
        img_x = (thumb_w - img.width) // 2
        img_y = (thumb_h - img.height) // 2
        img_box.paste(img, (img_x, img_y))

        collage.paste(img_box, (x, y))

        caption = frame.get("caption") or frame.get("text", "")
        caption = wrap_text(caption, width=34)

        text_y = y + thumb_h + 12
        draw.text(
            (x, text_y),
            f"Cadru {frame['frame_id']}",
            fill="black",
            font=title_font,
        )

        draw.text(
            (x, text_y + 28),
            caption,
            fill="black",
            font=font,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    collage.save(output_path)
    return output_path