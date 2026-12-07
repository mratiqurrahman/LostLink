from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

LOST_DIR = Path(r"D:\LostLink\test_images\lost")
FOUND_DIR = Path(r"D:\LostLink\test_images\found")
OUTPUT = Path(r"D:\LostLink\test_images\results\global_error_contact_sheet.jpg")

pairs = [
    ("29.3.jpeg", "30.3.jpeg", "FALSE POSITIVE", 0.656089),
    ("23.4.jpeg", "35.1.jpeg", "FALSE POSITIVE", 0.655865),
    ("36.5.jpeg", "23.1.jpeg", "FALSE POSITIVE", 0.609654),
    ("3.2.jpg", "3.4.jpg", "FALSE NEGATIVE", 0.491386),
    ("3.2.jpg", "3.5.jpg", "FALSE NEGATIVE", 0.491386),
    ("3.2.jpg", "3.3.jpg", "FALSE NEGATIVE", 0.506582),
    ("1.4.jpg", "1.3.jpg", "FALSE NEGATIVE", 0.514325),
    ("1.5.jpg", "1.3.jpg", "FALSE NEGATIVE", 0.552289),
    ("6.4.jpg", "6.3.jpg", "FALSE NEGATIVE", 0.562768),
]

CELL_W = 340
IMAGE_H = 210
LABEL_H = 42
ROW_H = IMAGE_H + LABEL_H + 18
MARGIN = 20
GAP = 16

canvas = Image.new(
    "RGB",
    (MARGIN * 2 + CELL_W * 2 + GAP, MARGIN * 2 + ROW_H * len(pairs)),
    "white",
)
draw = ImageDraw.Draw(canvas)

try:
    font = ImageFont.truetype("arial.ttf", 15)
except OSError:
    font = ImageFont.load_default()

def load_thumbnail(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((CELL_W, IMAGE_H))
        return image.copy()

for index, (lost_name, found_name, label, score) in enumerate(pairs):
    y = MARGIN + index * ROW_H

    for column, (folder, filename, role) in enumerate([
        (LOST_DIR, lost_name, "LOST"),
        (FOUND_DIR, found_name, "FOUND"),
    ]):
        x = MARGIN + column * (CELL_W + GAP)
        image = load_thumbnail(folder / filename)

        draw.rectangle(
            (x, y, x + CELL_W, y + IMAGE_H),
            outline="gray",
            width=1,
        )

        image_x = x + (CELL_W - image.width) // 2
        image_y = y + (IMAGE_H - image.height) // 2
        canvas.paste(image, (image_x, image_y))

        draw.text(
            (x, y + IMAGE_H + 4),
            f"{role}: {filename}",
            fill="black",
            font=font,
        )

    draw.text(
        (MARGIN, y + IMAGE_H + LABEL_H),
        f"Pair {index + 1} | {label} | Global Similarity: {score:.6f}",
        fill="black",
        font=font,
    )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
canvas.save(OUTPUT, quality=92)

print("Contact sheet created successfully.")
print(f"Pair count: {len(pairs)}")
print(f"Output: {OUTPUT}")
