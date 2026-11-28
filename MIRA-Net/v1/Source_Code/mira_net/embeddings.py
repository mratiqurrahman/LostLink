import importlib
import os

import numpy as np

from .features import clean_description, cosine_matrix, detect_language, record_distance, record_time_difference

DEFAULT_IMAGE_MODEL = "facebook/dinov2-base"
DEFAULT_TEXT_MODEL = "intfloat/multilingual-e5-base"
DEFAULT_BACKGROUND_MODEL = "isnet-general-use"
IMAGE_SIZE = 224
MAX_SIDE = 1600
MIN_OBJECT_SHARE = 0.02
SQUARE_MARGIN = 0.05
TEXT_MAX_TOKENS = 128


def require_module(name, hint):
    try:
        return importlib.import_module(name)
    except ImportError as error:
        raise ImportError("%s is required for this step. Install it with: %s" % (name, hint)) from error


def pick_device(torch_module, requested=None):
    if requested:
        return requested
    return "cuda" if torch_module.cuda.is_available() else "cpu"


class ImageEmbedder:
    def __init__(self, model_name=DEFAULT_IMAGE_MODEL, device=None, remove_background=True, background_model=DEFAULT_BACKGROUND_MODEL):
        self.torch = require_module("torch", "pip install torch")
        transformers = require_module("transformers", "pip install transformers")
        self.pil = require_module("PIL.Image", "pip install pillow")
        self.pil_ops = require_module("PIL.ImageOps", "pip install pillow")
        self.device = pick_device(self.torch, device)
        self.processor = transformers.AutoImageProcessor.from_pretrained(model_name)
        self.model = transformers.AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.session = None
        self.rembg = None
        if remove_background:
            self.rembg = require_module("rembg", "pip install rembg")
            self.session = self.rembg.new_session(background_model)

    def to_square(self, image):
        side = max(image.size)
        margin = int(side * SQUARE_MARGIN)
        canvas_size = side + 2 * margin
        canvas = self.pil.new("RGB", (canvas_size, canvas_size), (255, 255, 255))
        canvas.paste(image, ((canvas_size - image.size[0]) // 2, (canvas_size - image.size[1]) // 2))
        resample = getattr(self.pil, "Resampling", self.pil).BICUBIC
        return canvas.resize((IMAGE_SIZE, IMAGE_SIZE), resample)

    def prepare(self, path):
        image = self.pil_ops.exif_transpose(self.pil.open(path)).convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        if self.session is None:
            return self.to_square(image)
        cutout = self.rembg.remove(image, session=self.session).convert("RGBA")
        alpha = np.asarray(cutout.getchannel("A"))
        mask = alpha > 10
        if mask.mean() < MIN_OBJECT_SHARE:
            return self.to_square(image)
        rows, columns = np.where(mask)
        box = (int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1)
        canvas = self.pil.new("RGB", cutout.size, (255, 255, 255))
        canvas.paste(cutout, mask=cutout.getchannel("A"))
        return self.to_square(canvas.crop(box))

    def embed(self, paths):
        images = [self.prepare(path) for path in paths]
        inputs = self.processor(images=images, return_tensors="pt", do_resize=False, do_center_crop=False)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.no_grad():
            hidden = self.model(**inputs).last_hidden_state[:, 0]
        hidden = self.torch.nn.functional.normalize(hidden, dim=-1)
        return hidden.cpu().numpy().astype(np.float64)


class TextEmbedder:
    def __init__(self, model_name=DEFAULT_TEXT_MODEL, device=None):
        self.torch = require_module("torch", "pip install torch")
        transformers = require_module("transformers", "pip install transformers")
        self.device = pick_device(self.torch, device)
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
        self.model = transformers.AutoModel.from_pretrained(model_name).to(self.device).eval()

    def embed(self, texts, prefix="query: "):
        cleaned = [prefix + clean_description(text) for text in texts]
        batch = self.tokenizer(cleaned, padding=True, truncation=True, max_length=TEXT_MAX_TOKENS, return_tensors="pt")
        batch = {key: value.to(self.device) for key, value in batch.items()}
        with self.torch.no_grad():
            hidden = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        pooled = self.torch.nn.functional.normalize(pooled, dim=-1)
        return pooled.cpu().numpy().astype(np.float64)


def pair_needs_images(pair):
    if "features" in pair:
        return False
    return bool(pair["lost"].get("images")) and bool(pair["found"].get("images"))


def pair_needs_text(pair):
    if "features" in pair:
        return False
    lost = pair["lost"]
    found = pair["found"]
    has_description = pair.get("mode", "normal") != "direct_claim" and bool(lost.get("description")) and bool(found.get("description"))
    has_item_name = bool(lost.get("item_name")) and bool(found.get("item_name"))
    return has_description or has_item_name


def build_record(pair, base_directory, image_embedder=None, text_embedder=None):
    if "features" in pair:
        return dict(pair["features"])
    lost = pair["lost"]
    found = pair["found"]
    mode = pair.get("mode", "normal")
    geometry = {
        "lost_lat": lost["lat"],
        "lost_lng": lost["lng"],
        "found_lat": found["lat"],
        "found_lng": found["lng"],
        "lost_timestamp": lost["timestamp"],
        "found_timestamp": found["timestamp"],
    }
    record = {
        "mode": mode,
        "lost_main_category": lost["main_category"],
        "found_main_category": found["main_category"],
        "lost_subcategory": lost["subcategory"],
        "found_subcategory": found["subcategory"],
        "distance_km": record_distance(geometry),
        "time_difference_hours": record_time_difference(geometry),
    }
    lost_images = [os.path.join(base_directory, name) for name in lost.get("images", [])]
    found_images = [os.path.join(base_directory, name) for name in found.get("images", [])]
    if lost_images and found_images:
        if image_embedder is None:
            raise ValueError("an image embedder is required for pairs that contain images")
        matrix = cosine_matrix(image_embedder.embed(lost_images), image_embedder.embed(found_images))
        record["image_similarity_max"] = float(matrix.max())
        record["lost_image_count"] = len(lost_images)
        record["found_image_count"] = len(found_images)
    else:
        record["lost_image_count"] = 0
        record["found_image_count"] = len(found_images)
    lost_description = lost.get("description")
    found_description = found.get("description")
    if mode != "direct_claim" and lost_description and found_description:
        if text_embedder is None:
            raise ValueError("a text embedder is required for pairs that contain descriptions")
        vectors = text_embedder.embed([lost_description, found_description])
        record["description_similarity"] = float(vectors[0] @ vectors[1])
        record["lost_description_language"] = detect_language(lost_description)
        record["found_description_language"] = detect_language(found_description)
    if lost.get("item_name") and found.get("item_name"):
        if text_embedder is None:
            raise ValueError("a text embedder is required for pairs that contain item names")
        vectors = text_embedder.embed([lost["item_name"], found["item_name"]])
        record["item_name_similarity"] = float(vectors[0] @ vectors[1])
    return record


def build_pair_file(manifest, base_directory, image_embedder=None, text_embedder=None):
    pairs = []
    for pair in manifest["pairs"]:
        pairs.append({
            "name": pair["name"],
            "kind": pair["kind"],
            "label": int(pair["label"]),
            "record": build_record(pair, base_directory, image_embedder, text_embedder),
        })
    return {"pairs": pairs}
