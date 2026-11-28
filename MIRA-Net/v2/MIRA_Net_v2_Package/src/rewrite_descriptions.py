from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DEFAULT_INPUT = DATA / "MIRA_Net_v2_dataset.csv"
DEFAULT_OUTPUT = DATA / "MIRA_Net_v2_dataset.csv"
SEED = 20261128
MAX_CHARS = 60

# Short, everyday wording inspired by the earlier LostLink training CSV and
# the user's approved 50-pair examples. No secret attributes are generated.
LOST_EN = [
    "Lost: my {item}", "my {item} is missing", "Can't find my {item}",
    "Looking for my {item}", "Has anyone seen my {item}?", "I lost my {item}",
    "Missing my {item}", "Anyone seen my {item}?", "I think I left my {item} somewhere",
    "Still looking for my {item}", "I can't seem to find my {item}",
    "Where did I leave my {item}?", "Trying to find my {item}",
    "Have you seen my {item}?", "I seem to have misplaced my {item}",
    "My {item} went missing", "Please let me know if you see my {item}",
    "Can't locate the {item} I had", "Looking everywhere for my {item}",
    "I can't find the {item}", "Missing: {item}", "Anyone come across my {item}?",
    "I seem to have lost a {item}", "My {item} is nowhere to be found",
]
FOUND_EN = [
    "Found: {item}", "I found {article_item}", "{article_item} was found",
    "Someone left {article_item} here", "Anyone missing {article_item}?",
    "Is this your {item}?", "Found one {item}", "This {item} was left behind",
    "Did someone lose {article_item}?", "I came across {article_item}",
    "Found {article_item}; looking for its owner", "Owner of this {item}, please message me",
    "{article_item} was left here", "Please contact me if this {item} is yours",
    "Has anyone lost {article_item}?", "Picked up {article_item}",
    "Found this {item}. Is it yours?", "The owner of this {item} can reach out",
    "Anyone looking for {article_item}?", "Found {article_item}, please claim it",
    "There was {article_item} left behind", "Does this {item} belong to anyone?",
    "One {item} turned up here", "Found: {item}; owner can contact me",
]
LOST_BN = [
    "আমার {item}টা হারিয়ে গেছে", "{item}টা খুঁজে পাচ্ছি না", "হারিয়েছে: {item}",
    "কেউ কি আমার {item} দেখেছেন?", "আমার {item}টা কোথায় যেন হারিয়েছে",
    "সঙ্গে থাকা {item}টা পাচ্ছি না", "হারানো {item}টার খোঁজ করছি",
    "{item}টা আর খুঁজে পাচ্ছি না", "আমার {item}টা নেই", "একটা {item} হারিয়েছি",
    "{item}টা কোথায় রেখেছি মনে নেই", "আমার {item}টা খুঁজছি",
    "{item} হারিয়ে ফেলেছি", "আমার {item}টা কেউ দেখেছেন?",
    "কেউ কি {item}টা দেখেছেন?", "আমার হারানো {item}টা দরকার",
    "{item}টা পাচ্ছি না, কেউ পেলে জানাবেন", "হারানো {item}টির খোঁজ করছি",
    "আমার {item}টি হারিয়ে গেছে", "কেউ আমার {item} পেয়ে থাকলে জানাবেন",
    "{item}টা কোথাও ফেলে এসেছি মনে হয়", "আমার {item}টি খুঁজে পাচ্ছি না",
    "হারিয়েছে আমার {item}", "{item}টা হারিয়েছি, খুঁজছি",
]
FOUND_BN = [
    "একটা {item} পাওয়া গেছে", "{item}টা পেয়েছি", "কেউ কি এই {item} হারিয়েছেন?",
    "{item} পড়ে থাকতে দেখলাম", "মালিক হলে যোগাযোগ করুন: {item}",
    "একটি {item} কুড়িয়ে পেয়েছি", "এখানে {item}টা পাওয়া গেছে",
    "কারও {item} হারিয়েছে?", "কেউ কি {item} খুঁজছেন?", "একটা {item} পড়ে ছিল",
    "পাওয়া গেছে: {item}", "যার {item}, তিনি যোগাযোগ করুন",
    "{item}টা পেয়েছি, মালিক খুঁজছি", "কেউ {item} ফেলে গেছেন",
    "একটি {item} পাওয়া গেছে, মালিক জানাবেন", "এই {item}টির মালিক কে?",
    "{item}টি পেয়েছি, মালিক যোগাযোগ করুন", "একটা {item} কুড়িয়ে পাওয়া গেছে",
    "এখানে একটি {item} পড়ে ছিল", "মালিকের খোঁজ করছি: {item}",
    "কেউ কি হারানো {item}টি খুঁজছেন?", "{item}টি পাওয়া গেছে",
    "এই {item}টি কেউ ফেলে গেছেন", "একটি {item} পেয়েছি",
]
LOST_MIXED = [
    "আমার {en}টা হারিয়ে গেছে", "{en}টা খুঁজে পাচ্ছি না", "হারিয়েছে: {en}",
    "কেউ কি আমার {en} দেখেছেন?", "আমার {en}টা কোথায়?", "Lost: আমার {en}",
    "আমার {en}টা আর পাচ্ছি না", "কেউ {en}টা দেখেছেন?", "my {en}টা খুঁজছি",
    "{en}টা missing, কেউ পেলে জানাবেন", "আমি আমার {en}টা খুঁজছি",
    "কোথায় যে {en}টা রাখলাম!", "আমার {en}টা হারিয়েছে, please জানাবেন",
    "Looking for my {en}", "Can't find my {en}", "Missing: আমার {en}",
    "{en}টা হারিয়েছি, কেউ দেখেছেন?", "আমার হারানো {en}টার খোঁজ করছি",
    "কেউ কি {en}টা পেয়েছেন?", "Still looking for my {en}",
]
FOUND_MIXED = [
    "Found: {en}", "একটা {en} পাওয়া গেছে", "{en}টা পেয়েছি, মালিক যোগাযোগ করুন",
    "কেউ কি এই {en}টা হারিয়েছেন?", "{en}টা পড়ে ছিল", "মালিক হলে যোগাযোগ করুন: {en}",
    "একটা {en} কুড়িয়ে পেয়েছি", "কারও {en}টা হারিয়েছে?", "কেউ {en}টা খুঁজছেন?",
    "{en}টা এখানে পাওয়া গেছে", "Found one {en}", "একটি {en} পাওয়া গেছে",
    "{en} পেয়েছি, মালিক জানাবেন", "কেউ {en} ফেলে গেছেন", "এখানে {en}টা পেয়েছি",
    "Found: {en}; মালিক যোগাযোগ করুন", "Anyone looking for {en}?",
    "একটা {en} পড়ে ছিল", "{en}টা পেয়েছি, is it yours?",
    "The owner can contact me about this {en}",
]

OTHER_LOST_EN = [
    "I lost something I had with me", "Can't find one of my things",
    "One of my belongings is missing", "Looking for something I seem to have lost",
    "Has anyone seen an item I was carrying?", "I think I left something behind",
    "Something of mine has gone missing", "Please let me know if you find my item",
    "Can't seem to find one of my belongings", "Trying to locate something I lost",
    "Missing: one of my things", "I misplaced one of my belongings",
]
OTHER_FOUND_EN = [
    "Found an item", "Found something here", "Someone left an item behind",
    "Is anyone missing something?", "Trying to find the owner of an item",
    "A lost item was found", "I found something", "This item was left here",
    "Found: an item", "Does anyone own this?", "An item was left behind",
    "Please contact me if this belongs to you",
]
OTHER_LOST_BN = [
    "একটা জিনিস হারিয়েছি", "আমার জিনিসটি খুঁজছি", "একটি জিনিস হারিয়েছে",
    "কিছু একটা খুঁজে পাচ্ছি না", "আমার একটি জিনিস নেই", "হারিয়েছে: একটি জিনিস",
    "কেউ কি আমার জিনিস দেখেছেন?", "একটি জিনিস কোথাও হারিয়েছি",
    "আমার হারানো জিনিসটি খুঁজছি", "সঙ্গে থাকা জিনিসটি পাচ্ছি না",
    "কোথায় রেখেছি মনে নেই, জিনিসটি খুঁজছি", "একটা জিনিস কোথাও ফেলে এসেছি মনে হয়",
]
OTHER_FOUND_BN = [
    "একটি জিনিস পাওয়া গেছে", "একটা জিনিস পেয়েছি", "কেউ একটি জিনিস ফেলে গেছেন",
    "জিনিসটির মালিক খুঁজছি", "কারও কিছু হারিয়েছে?", "পাওয়া গেছে: একটি জিনিস",
    "এখানে কিছু একটা পড়ে ছিল", "একটি জিনিস কুড়িয়ে পেয়েছি",
    "মালিক হলে যোগাযোগ করুন", "যার জিনিস, তিনি যোগাযোগ করবেন",
    "কেউ কি কোনো জিনিস খুঁজছেন?", "পাওয়া জিনিসটির মালিক জানাবেন",
]
OTHER_LOST_MIXED = [
    "আমার একটা item হারিয়েছে", "Can't find one of my things",
    "কোনো একটা জিনিস missing", "Looking for something I lost",
    "আমার জিনিসটা খুঁজে পাচ্ছি না", "Lost: একটা জিনিস",
    "I misplaced something", "কেউ কি আমার item দেখেছেন?",
]
OTHER_FOUND_MIXED = [
    "Found: একটা item", "কেউ একটা জিনিস ফেলে গেছেন", "Someone left something here",
    "একটা জিনিস পাওয়া গেছে", "Found something, owner please contact",
    "কারও কিছু হারিয়েছে?", "I found an item", "জিনিসটির owner খুঁজছি",
]


def stable_rng(key: str) -> random.Random:
    digest = hashlib.sha256(f"{SEED}|{key}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def allocate_languages(post_ids: list[str], weights: dict[str, float], key: str) -> dict[str, str]:
    ids = sorted(post_ids)
    rng = stable_rng("language-order|" + key)
    rng.shuffle(ids)
    raw = {lang: len(ids) * weight for lang, weight in weights.items()}
    quotas = {lang: int(value) for lang, value in raw.items()}
    remaining = len(ids) - sum(quotas.values())
    order = sorted(weights, key=lambda lang: (raw[lang] - quotas[lang], lang), reverse=True)
    for lang in order[:remaining]:
        quotas[lang] += 1
    assignment = {}
    start = 0
    for lang in weights:
        for post_id in ids[start:start + quotas[lang]]:
            assignment[post_id] = lang
        start += quotas[lang]
    return assignment


def english_article(noun: str) -> str:
    import generate_dataset as gen
    lower = noun.lower().strip()
    plural = {"headphones", "earphones", "earbuds", "sunglasses", "glasses", "spectacles", "trousers", "pants", "jeans", "shorts", "scissors", "pliers"}
    if lower.startswith(("pair of ", "deck of ")):
        return "a " + noun
    if lower in plural:
        return "a pair of " + noun
    return gen.article_for(noun) + " " + noun


def choose_terms(subcategory_id: int, rng: random.Random) -> tuple[str, str, bool]:
    import generate_dataset as gen  # loaded from this package's src directory by the CLI
    sub = gen.SUBCATEGORIES[int(subcategory_id)]
    if sub["is_other"]:
        return "জিনিস", "item", True
    en_base = gen.english_noun(sub["subcategory_name"])
    en_aliases = [en_base] + list(gen.EN_ALIASES.get(sub["subcategory_name"], []))
    bn_base = gen.BN_NOUNS[sub["subcategory_name"]]
    bn_aliases = [bn_base] + list(gen.BN_ALIASES.get(sub["subcategory_name"], []))
    return rng.choice(bn_aliases), rng.choice(en_aliases), False


def render(kind: str, subcategory_id: int, language: str, rng: random.Random) -> str:
    import generate_dataset as gen
    bn, en, is_other = choose_terms(subcategory_id, rng)
    if is_other:
        pools = {
            ("lost", "bn"): OTHER_LOST_BN, ("found", "bn"): OTHER_FOUND_BN,
            ("lost", "en"): OTHER_LOST_EN, ("found", "en"): OTHER_FOUND_EN,
            ("lost", "mixed"): OTHER_LOST_MIXED, ("found", "mixed"): OTHER_FOUND_MIXED,
        }
        result = rng.choice(pools[(kind, language)])
    elif language == "bn":
        pool = LOST_BN if kind == "lost" else FOUND_BN
        result = rng.choice(pool).format(item=bn)
    elif language == "en":
        pool = LOST_EN if kind == "lost" else FOUND_EN
        item = en.lower() if rng.random() < 0.6 else en
        article_item = english_article(item)
        result = rng.choice(pool).format(item=item, article_item=article_item)
    else:
        pool = LOST_MIXED if kind == "lost" else FOUND_MIXED
        result = rng.choice(pool).format(bn=bn, en=en)

    result = " ".join(result.split())
    # Small natural punctuation variation; case variation is independent of label.
    if language == "en" and result and rng.random() < 0.28:
        result = result[0].lower() + result[1:]
    if result and result[-1] not in ".!?।" and rng.random() < 0.32:
        result += "." if language != "en" else "."
    if len(result) > MAX_CHARS:
        fallbacks = {
            ("lost", "bn"): f"{bn}টা হারিয়েছে",
            ("found", "bn"): f"{bn} পাওয়া গেছে",
            ("lost", "en"): f"Lost: {en}",
            ("found", "en"): f"Found: {en}",
            ("lost", "mixed"): f"Lost: {bn}",
            ("found", "mixed"): f"Found: {bn}",
        }
        result = fallbacks[(kind, language)]
    if len(result) > MAX_CHARS:
        # Generic but still natural fallback for unusually long taxonomy labels.
        result = "জিনিসটি খুঁজছি" if kind == "lost" else "জিনিসটি পাওয়া গেছে"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Rewrite LostLink v2 post descriptions in a concise, natural Lost/Found style.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--taxonomy", type=Path, default=DATA / "taxonomy_reference_map.csv")
    args = parser.parse_args()

    # Import the canonical taxonomy and safe, non-secret item-class vocabulary.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import generate_dataset as gen
    if args.taxonomy.resolve() != (DATA / "taxonomy_reference_map.csv").resolve():
        # The generator imports its packaged taxonomy; reject an unverified alternate map.
        raise ValueError("Use the package's canonical data/taxonomy_reference_map.csv")

    with args.input.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames
    required = {"lost_item_id", "found_item_id", "lost_subcategory_id", "found_subcategory_id", "lost_item_name", "found_item_name", "lost_short_description", "found_short_description", "item_name_similarity_e5_cosine", "text_similarity_e5_cosine"}
    if not fieldnames or not required.issubset(fieldnames):
        raise ValueError(f"Input dataset is missing required columns: {sorted(required - set(fieldnames or []))}")
    if not rows or len(fieldnames) != 29:
        raise ValueError(f"Expected a non-empty 29-column dataset; found {len(rows)} x {len(fieldnames)}")

    lost_meta: dict[str, int] = {}
    found_meta: dict[str, int] = {}
    for row in rows:
        lid, fid = row["lost_item_id"], row["found_item_id"]
        lsub, fsub = int(row["lost_subcategory_id"]), int(row["found_subcategory_id"])
        if lid in lost_meta and lost_meta[lid] != lsub:
            raise ValueError(f"Lost post {lid} has inconsistent subcategory values")
        if fid in found_meta and found_meta[fid] != fsub:
            raise ValueError(f"Found post {fid} has inconsistent subcategory values")
        lost_meta[lid] = lsub
        found_meta[fid] = fsub

    # Approximate the previous v1 CSV's observed Bengali/English/mixed balance.
    lost_lang = allocate_languages(list(lost_meta), {"bn": 0.405, "en": 0.354, "mixed": 0.241}, "lost")
    found_lang = allocate_languages(list(found_meta), {"bn": 0.369, "en": 0.300, "mixed": 0.331}, "found")
    avoid_path = DATA / "description_rewrite_avoidlist.json"
    avoid = json.loads(avoid_path.read_text(encoding="utf-8")) if avoid_path.exists() else {"lost": {}, "found": {}}

    def render_avoiding_previous(kind: str, post_id: str, sub_id: int, language: str) -> str:
        text = render(kind, sub_id, language, stable_rng(f"{kind}-post|{post_id}"))
        previous = avoid.get(kind, {}).get(post_id)
        if previous is not None and text == previous:
            # Deterministic alternate wording for rare exact collisions with the old v2 text.
            for attempt in range(1, 20):
                candidate = render(kind, sub_id, language, stable_rng(f"{kind}-post-alt|{post_id}|{attempt}"))
                if candidate != previous:
                    return candidate
            raise ValueError(f"Could not avoid previous description for {post_id}")
        return text

    lost_text: dict[str, str] = {}
    for post_id, sub_id in lost_meta.items():
        lost_text[post_id] = render_avoiding_previous("lost", post_id, sub_id, lost_lang[post_id])
    found_text: dict[str, str] = {}
    for post_id, sub_id in found_meta.items():
        found_text[post_id] = render_avoiding_previous("found", post_id, sub_id, found_lang[post_id])

    # Preserve all non-description columns and keep E5 columns blank until the user's E5 pass.
    for row in rows:
        row["lost_short_description"] = lost_text[row["lost_item_id"]]
        row["found_short_description"] = found_text[row["found_item_id"]]
        row["item_name_similarity_e5_cosine"] = ""
        row["text_similarity_e5_cosine"] = ""

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    # Independent post-rewrite audit.
    lost_consistency = len({(r["lost_item_id"], r["lost_short_description"]) for r in rows}) == len(lost_meta)
    found_consistency = len({(r["found_item_id"], r["found_short_description"]) for r in rows}) == len(found_meta)
    private_leaks = 0
    for row in rows:
        for name_col, desc_col in (("lost_item_name", "lost_short_description"), ("found_item_name", "found_short_description")):
            name = (row[name_col] or "").strip().casefold()
            desc = (row[desc_col] or "").casefold()
            if name and len(name) >= 4 and name in desc:
                private_leaks += 1
    audit = {
        "rows": len(rows), "columns": len(fieldnames),
        "unique_lost_posts": len(lost_meta), "unique_found_posts": len(found_meta),
        "unique_lost_descriptions": len(set(lost_text.values())),
        "unique_found_descriptions": len(set(found_text.values())),
        "lost_description_language_assignment": dict(Counter(lost_lang.values())),
        "found_description_language_assignment": dict(Counter(found_lang.values())),
        "lost_description_length_max": max(map(len, lost_text.values())),
        "found_description_length_max": max(map(len, found_text.values())),
        "lost_description_length_mean": round(sum(map(len, lost_text.values())) / max(1, len(lost_text)), 2),
        "found_description_length_mean": round(sum(map(len, found_text.values())) / max(1, len(found_text)), 2),
        "lost_post_description_consistency": lost_consistency,
        "found_post_description_consistency": found_consistency,
        "private_other_item_name_leak_occurrences": private_leaks,
        "e5_derived_columns_blank": all(not r["item_name_similarity_e5_cosine"] and not r["text_similarity_e5_cosine"] for r in rows),
        "all_descriptions_within_60_chars": all(len(r["lost_short_description"]) <= 60 and len(r["found_short_description"]) <= 60 for r in rows),
        "generation_seed": SEED,
        "previous_description_exact_collisions_avoided": {"lost": len(avoid.get("lost", {})), "found": len(avoid.get("found", {}))},
        "language_weights_lost": {"bn": 0.405, "en": 0.354, "mixed": 0.241},
        "language_weights_found": {"bn": 0.369, "en": 0.300, "mixed": 0.331},
        "note": "Synthetic, human-post-style descriptions. Not authored by actual users and not to be represented as real records.",
    }
    audit["checks_passed"] = all([
        audit["rows"] == len(rows), audit["columns"] == 29,
        lost_consistency, found_consistency, private_leaks == 0,
        audit["e5_derived_columns_blank"], audit["all_descriptions_within_60_chars"],
    ])
    audit_path = args.output.parent / "description_generation_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if not audit["checks_passed"]:
        raise SystemExit("Description rewrite audit failed")


if __name__ == "__main__":
    main()
