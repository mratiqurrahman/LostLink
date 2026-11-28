from __future__ import annotations

import csv
import json
import math
import random
from datetime import datetime, timezone, timedelta
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)
SEED = 20261128
rng = random.Random(SEED)

BASE_COLUMNS = [
    "pair_id", "lost_item_id", "found_item_id", "lost_physical_item_id", "found_physical_item_id",
    "lost_category_id", "found_category_id", "lost_subcategory_id", "found_subcategory_id",
    "lost_item_name", "found_item_name", "lost_short_description", "found_short_description",
    "item_name_comparison_available", "location_distance_km", "location_available",
    "time_difference_hours", "time_available", "image_modality_available",
    "image_global_similarity", "image_local_similarity", "image_local_match_coverage",
    "image_visible_conflict_score", "image_quality_score", "image_view_availability", "pair_type", "label",
]
DERIVED_COLUMNS = ["item_name_similarity_e5_cosine", "text_similarity_e5_cosine"]
ALL_COLUMNS = BASE_COLUMNS + DERIVED_COLUMNS
MODEL_INPUT_COLUMNS = [
    "item_name_comparison_available", "item_name_similarity_e5_cosine", "text_similarity_e5_cosine",
    "location_distance_km", "location_available", "time_difference_hours", "time_available",
    "image_modality_available", "image_global_similarity", "image_local_similarity",
    "image_local_match_coverage", "image_visible_conflict_score", "image_quality_score",
    "image_view_availability",
]

# Safe, ordinary item-type translations. These are public item-class nouns, not secret details.
BN_NOUNS = {
    "Mobile Phone":"মোবাইল ফোন", "Laptop":"ল্যাপটপ", "Tablet":"ট্যাবলেট", "Digital Camera":"ডিজিটাল ক্যামেরা",
    "Headphones":"হেডফোন", "Earbuds":"ইয়ারবাড", "Charger":"চার্জার", "Charging Cable":"চার্জিং ক্যাবল",
    "Power Bank":"পাওয়ার ব্যাংক", "Smartwatch":"স্মার্টওয়াচ", "Speaker":"স্পিকার", "USB Flash Drive":"পেনড্রাইভ",
    "Memory Card":"মেমোরি কার্ড", "External Hard Drive":"এক্সটার্নাল হার্ড ড্রাইভ", "Computer Mouse":"কম্পিউটার মাউস",
    "Computer Keyboard":"কিবোর্ড", "Computer Monitor":"কম্পিউটার মনিটর", "Remote Control":"রিমোট কন্ট্রোল",
    "Adapter":"অ্যাডাপ্টার", "SIM Card":"সিম কার্ড", "Mobile Phone Case":"ফোনের কভার", "Screen Protector":"স্ক্রিন প্রটেক্টর",
    "Tripod":"ট্রাইপড", "Gaming Console":"গেমিং কনসোল",
    "Backpack":"ব্যাকপ্যাক", "Handbag":"হাতব্যাগ", "School Bag":"স্কুল ব্যাগ", "Laptop Bag":"ল্যাপটপ ব্যাগ",
    "Suitcase":"স্যুটকেস", "Travel Bag":"ভ্রমণের ব্যাগ", "Duffel Bag":"ডাফল ব্যাগ", "Briefcase":"ব্রিফকেস",
    "Tote Bag":"টোট ব্যাগ", "Gym Bag":"জিম ব্যাগ", "Pouch":"পাউচ", "Luggage Tag":"লাগেজ ট্যাগ",
    "Wristwatch":"হাতঘড়ি", "Sunglasses":"সানগ্লাস", "Prescription Eyeglasses":"চশমা", "Belt":"বেল্ট",
    "Headwear":"টুপি", "Umbrella":"ছাতা", "Wallet":"মানিব্যাগ", "Cufflink":"কাফলিংক", "Handkerchief":"রুমাল",
    "Ring":"আংটি", "Necklace":"নেকলেস", "Earring":"কানের দুল", "Bracelet":"ব্রেসলেট", "Pendant":"লকেট",
    "Anklet":"নূপুর", "Brooch":"ব্রোচ", "Nose Ring":"নাকফুল",
    "Shirt":"শার্ট", "T-shirt":"টি-শার্ট", "Trouser":"প্যান্ট", "Jeans":"জিন্স", "Shorts":"শর্টস",
    "Jacket":"জ্যাকেট", "Coat":"কোট", "Sweater":"সোয়েটার", "Hoodie":"হুডি", "Dress":"পোশাক",
    "Skirt":"স্কার্ট", "Blazer":"ব্লেজার", "Uniform":"ইউনিফর্ম", "Raincoat":"রেইনকোট", "Shoe":"জুতা",
    "Sandal":"স্যান্ডেল", "Slipper":"স্লিপার", "Boot":"বুট", "Sock":"মোজা", "Scarf":"স্কার্ফ",
    "Glove":"গ্লাভস", "Necktie":"টাই",
    "National ID Card":"জাতীয় পরিচয়পত্র", "Student ID Card":"শিক্ষার্থী পরিচয়পত্র", "Employee ID Card":"কর্মপরিচয়পত্র",
    "Driving License":"ড্রাইভিং লাইসেন্স", "Passport":"পাসপোর্ট", "Birth Certificate":"জন্মসনদ",
    "Academic Certificate":"একাডেমিক সনদ", "Debit Card":"ডেবিট কার্ড", "Credit Card":"ক্রেডিট কার্ড",
    "Business Card":"ভিজিটিং কার্ড", "Access Card":"অ্যাক্সেস কার্ড", "Membership Card":"সদস্যপদ কার্ড",
    "Insurance Card":"ইনস্যুরেন্স কার্ড", "Vehicle Registration Document":"গাড়ির রেজিস্ট্রেশন কাগজ",
    "Library Card":"লাইব্রেরি কার্ড", "Ticket":"টিকিট", "Boarding Pass":"বোর্ডিং পাস",
    "House Key":"বাসার চাবি", "Car Key":"গাড়ির চাবি", "Motorcycle Key":"মোটরসাইকেলের চাবি",
    "Bicycle Key":"সাইকেলের চাবি", "Office Key":"অফিসের চাবি", "Locker Key":"লকারের চাবি",
    "Padlock Key":"তালার চাবি", "Keychain":"চাবির রিং", "Key Fob":"কী-ফব", "Padlock":"তালা",
    "Book":"বই", "Textbook":"পাঠ্যবই", "Notebook":"খাতা", "Diary":"ডায়েরি", "Pen":"কলম", "Pencil":"পেন্সিল",
    "Marker":"মার্কার", "Highlighter":"হাইলাইটার", "Eraser":"রাবার", "Sharpener":"শার্পনার", "Ruler":"স্কেল",
    "Calculator":"ক্যালকুলেটর", "Geometry Box":"জ্যামিতি বক্স", "File":"ফাইল", "Folder":"ফোল্ডার",
    "Stapler":"স্ট্যাপলার", "Pencil Case":"পেন্সিল বক্স", "Scissors":"কাঁচি", "Glue Stick":"আঠার স্টিক",
    "Adhesive Tape":"আঠালো টেপ", "Compass":"কম্পাস", "Protractor":"প্রোট্র্যাক্টর", "Correction Pen":"কারেকশন পেন",
    "Banknote":"টাকার নোট", "Coin":"কয়েন", "Cheque Book":"চেকবই", "Money Clip":"মানি ক্লিপ", "Bank Passbook":"ব্যাংক পাসবই",
    "Water Bottle":"পানির বোতল", "Thermos Flask":"থার্মোস ফ্লাস্ক", "Lunch Box":"টিফিন বক্স", "Food Container":"খাবারের পাত্র",
    "Cup":"কাপ", "Plate":"প্লেট", "Bowl":"বাটি", "Spoon":"চামচ", "Fork":"কাঁটাচামচ", "Table Knife":"টেবিলের ছুরি",
    "Kitchen Utensil":"রান্নাঘরের সরঞ্জাম", "Towel":"তোয়ালে", "Blanket":"কম্বল", "Pillow":"বালিশ", "Bedsheet":"বিছানার চাদর",
    "Football":"ফুটবল", "Cricket Bat":"ক্রিকেট ব্যাট", "Cricket Ball":"ক্রিকেট বল", "Badminton Racket":"ব্যাডমিন্টন র‍্যাকেট",
    "Shuttlecock":"শাটলকক", "Tennis Racket":"টেনিস র‍্যাকেট", "Tennis Ball":"টেনিস বল", "Basketball":"বাস্কেটবল",
    "Volleyball":"ভলিবল", "Table Tennis Bat":"টেবিল টেনিস ব্যাট", "Table Tennis Ball":"টেবিল টেনিস বল",
    "Hockey Stick":"হকি স্টিক", "Baseball Glove":"বেসবল গ্লাভস", "Yoga Mat":"যোগব্যায়ামের ম্যাট",
    "Dumbbell":"ডাম্বেল", "Skipping Rope":"স্কিপিং রোপ", "Gym Glove":"জিম গ্লাভস",
    "Screwdriver":"স্ক্রু ড্রাইভার", "Wrench":"রেঞ্চ", "Hammer":"হাতুড়ি", "Pliers":"প্লাস",
    "Measuring Tape":"মাপার ফিতা", "Spirit Level":"স্পিরিট লেভেল", "Drill":"ড্রিল মেশিন", "Tool Kit":"টুল কিট",
    "Utility Knife":"কাটার", "Allen Key":"অ্যালেন কি", "Handsaw":"করাত",
    "Medicine Bottle":"ওষুধের বোতল", "Medicine Packet":"ওষুধের প্যাকেট", "Pill Organizer":"ওষুধ রাখার বক্স",
    "Thermometer":"থার্মোমিটার", "Blood Pressure Monitor":"রক্তচাপ মাপার যন্ত্র", "Glucose Meter":"গ্লুকোমিটার",
    "Inhaler":"ইনহেলার", "Hearing Aid":"হিয়ারিং এইড", "First Aid Kit":"প্রাথমিক চিকিৎসার বাক্স", "Crutch":"ক্রাচ",
    "Walking Stick":"হাঁটার লাঠি", "Medical Brace":"মেডিকেল ব্রেস", "Nebulizer":"নেবুলাইজার", "Pulse Oximeter":"পালস অক্সিমিটার",
    "Wheelchair":"হুইলচেয়ার",
    "Toy":"খেলনা", "Doll":"পুতুল", "Teddy Bear":"টেডি বিয়ার", "Toy Car":"খেলনা গাড়ি", "Board Game":"বোর্ড গেম",
    "Puzzle":"পাজল", "Playing Cards":"তাস", "Video Game Disc":"ভিডিও গেম ডিস্ক", "Game Cartridge":"গেম কার্টিজ",
    "Building Block Set":"ব্লক সেট", "Action Figure":"অ্যাকশন ফিগার", "Yo-yo":"ইয়ো-ইয়ো",
    "Guitar":"গিটার", "Electronic Keyboard":"ইলেকট্রনিক কিবোর্ড", "Flute":"বাঁশি", "Violin":"বেহালা", "Drum":"ড্রাম",
    "Harmonica":"হারমোনিকা", "Microphone":"মাইক্রোফোন", "Musical Tuner":"মিউজিক টিউনার", "Music Stand":"মিউজিক স্ট্যান্ড",
    "Guitar Pick":"গিটার পিক", "Guitar Strap":"গিটার স্ট্র্যাপ", "Instrument Case":"বাদ্যযন্ত্রের কেস",
    "Helmet":"হেলমেট", "Number Plate":"নাম্বার প্লেট", "Car Cover":"গাড়ির কভার", "Car Mat":"গাড়ির ম্যাট",
    "Side Mirror":"সাইড মিরর", "Dashboard Camera":"ড্যাশবোর্ড ক্যামেরা", "Tire Inflator":"টায়ার ইনফ্লেটর",
    "GPS Navigator":"জিপিএস নেভিগেটর", "Jump Starter":"জাম্প স্টার্টার",
    "Baby Bottle":"শিশুর বোতল", "Baby Bag":"শিশুর ব্যাগ", "Stroller":"বেবি স্ট্রলার", "Pacifier":"প্যাসিফায়ার",
    "Baby Blanket":"শিশুর কম্বল", "Baby Clothing":"শিশুর পোশাক", "Baby Toy":"শিশুর খেলনা", "Baby Bib":"শিশুর বিব",
    "Baby Carrier":"বেবি ক্যারিয়ার", "Diaper":"ডায়াপার",
    "Comb":"চিরুনি", "Hairbrush":"হেয়ারব্রাশ", "Hair Clip":"চুলের ক্লিপ", "Hairband":"হেয়ারব্যান্ড",
    "Hair Tie":"চুল বাঁধার ব্যান্ড", "Makeup Kit":"মেকআপ কিট", "Lipstick":"লিপস্টিক", "Perfume":"পারফিউম",
    "Cosmetic Pouch":"কসমেটিকস পাউচ", "Toothbrush":"টুথব্রাশ", "Toothpaste":"টুথপেস্ট", "Toiletry Bag":"টয়লেট্রিজ ব্যাগ",
    "Razor":"রেজর", "Nail Clipper":"নখ কাটার যন্ত্র", "Hair Dryer":"হেয়ার ড্রায়ার", "Deodorant":"ডিওডোরেন্ট",
    "Nail Polish":"নেইল পলিশ", "Makeup Brush":"মেকআপ ব্রাশ", "Soap Case":"সাবানের কেস", "Shaving Kit":"শেভিং কিট",
    "Hand Sanitizer":"হ্যান্ড স্যানিটাইজার", "Face Mask":"মুখের মাস্ক",
}

# English phrases use natural count nouns; plural-only objects are represented as a pair.
EN_NOUN_OVERRIDES = {
    "Sunglasses":"pair of sunglasses", "Prescription Eyeglasses":"pair of glasses", "Headphones":"pair of headphones",
    "Earbuds":"pair of earbuds", "Shorts":"pair of shorts", "Jeans":"pair of jeans", "Trouser":"pair of trousers",
    "Scissors":"pair of scissors", "Pliers":"pair of pliers", "Playing Cards":"deck of playing cards",
    "Trousers":"pair of trousers", "Headwear":"hat",
}

# These are unclassified item types for the v4.1 Other subcategories. Each name is deliberately generic and non-secret.
OTHER_ITEMS_BY_CATEGORY = {
    1: [("USB hub", "ইউএসবি হাব"), ("HDMI splitter", "এইচডিএমআই স্প্লিটার"), ("phone stand", "ফোন রাখার স্ট্যান্ড")],
    2: [("luggage strap", "লাগেজ স্ট্র্যাপ"), ("bag organizer", "ব্যাগ অর্গানাইজার"), ("bag rain cover", "ব্যাগের রেইন কভার")],
    3: [("lanyard", "ল্যানইয়ার্ড"), ("badge reel", "ব্যাজ রিল"), ("shoe horn", "জুতার হর্ন")],
    4: [("jewelry box", "গয়নার বাক্স"), ("jewelry stand", "গয়না রাখার স্ট্যান্ড"), ("necklace organizer", "নেকলেস অর্গানাইজার")],
    5: [("tie clip", "টাই ক্লিপ"), ("garment clip", "কাপড়ের ক্লিপ"), ("sleeve garter", "হাতার গার্টার")],
    6: [("certificate tube", "সনদ রাখার টিউব"), ("document sleeve", "কাগজ রাখার স্লিভ"), ("card sleeve", "কার্ড স্লিভ")],
    7: [("key cover", "চাবির কভার"), ("key tag", "চাবির ট্যাগ"), ("key organizer", "চাবি রাখার অর্গানাইজার")],
    8: [("bookmark", "বুকমার্ক"), ("book stand", "বই রাখার স্ট্যান্ড"), ("page holder", "পাতা ধরে রাখার ক্লিপ")],
    9: [("coin pouch", "কয়েন রাখার পাউচ"), ("money envelope", "টাকা রাখার খাম"), ("cash tray", "টাকা রাখার ট্রে")],
    10: [("coaster set", "কাপের কোস্টার"), ("hand fan", "হাতপাখা"), ("incense holder", "ধূপদানি")],
    11: [("ball pump", "বল পাম্প"), ("sports whistle", "খেলার বাঁশি"), ("score counter", "স্কোর কাউন্টার")],
    12: [("cable tester", "ক্যাবল টেস্টার"), ("work light", "কাজের লাইট"), ("tool belt", "টুল বেল্ট")],
    13: [("hot water bag", "গরম পানির ব্যাগ"), ("medical tape", "মেডিকেল টেপ"), ("ice pack", "আইস প্যাক")],
    14: [("spinning top", "লাটিম"), ("marble set", "মার্বেলের সেট"), ("toy storage mat", "খেলনা রাখার ম্যাট")],
    15: [("sheet music binder", "গানের নোট রাখার ফোল্ডার"), ("instrument cleaning kit", "বাদ্যযন্ত্র পরিষ্কারের কিট"), ("music book holder", "গানের বই রাখার স্ট্যান্ড")],
    16: [("car sunshade", "গাড়ির সানশেড"), ("tire pressure gauge", "টায়ারের চাপ মাপার যন্ত্র"), ("car phone mount", "গাড়ির ফোন স্ট্যান্ড")],
    17: [("stroller organizer", "স্ট্রলার অর্গানাইজার"), ("baby monitor stand", "বেবি মনিটর স্ট্যান্ড"), ("teething ring holder", "দাঁত ওঠার রিং রাখার হোল্ডার")],
    18: [("shower cap", "শাওয়ার ক্যাপ"), ("nail file", "নখ ঘষার ফাইল"), ("cotton pad case", "কটন প্যাড রাখার কেস")],
}
OTHER_ITEMS = [(cat_id, en, bn) for cat_id, items in OTHER_ITEMS_BY_CATEGORY.items() for en, bn in items]
OTHER_ITEMS += [
    (19, "souvenir magnet", "স্মারক চুম্বক"), (19, "decorative keepsake", "স্মারক সামগ্রী"),
    (19, "foldable hand fan", "ভাঁজ করা হাতপাখা"), (19, "small display stand", "ছোট ডিসপ্লে স্ট্যান্ড"),
]

# The style intentionally follows the earlier v1 CSV: short, direct, everyday
# phrases that look like ordinary Lost/Found posts rather than explanatory templates.
# Text is synthetic, but should read naturally. No secret attributes are included.
# Natural, concise Lost/Found post wording. Variations are sampled independently
# of pair labels and pair difficulty. No private identifying attributes are used.
LOST_EN = [
    "Lost my {item}",
    "Can't find my {item}",
    "Has anyone seen my {item}?",
    "My {item} is missing",
    "Looking for my {item}",
    "I've misplaced my {item}",
    "Missing: my {item}",
    "I lost my {item}",
    "Please help me find my {item}",
    "My missing {item}",
    "Where did I leave my {item}?",
    "I can't locate my {item}",
    "Trying to find my {item}",
    "Anyone seen my {item}?",
    "I seem to have lost my {item}",
    "My {item} went missing",
    "Still looking for my {item}",
    "I can't find the {item} I had",
    "Have you seen my {item}?",
    "Please let me know if you find my {item}",
]
FOUND_EN = [
    "Found: {item}",
    "I found {article_item}",
    "Found this {item}",
    "Anyone missing {article_item}?",
    "Is this your {item}?",
    "Someone left {article_item} here",
    "Owner of this {item}, please message me",
    "Picked up {article_item}",
    "Found {article_item}; looking for its owner",
    "This {item} was left behind",
    "{article_item} was found",
    "Found one {item}; please claim it",
    "Did someone lose {article_item}?",
    "Please contact me if this {item} is yours",
    "The owner of this {item} can reach out",
    "I came across {article_item}",
    "Found {article_item}. Is it yours?",
    "Anyone looking for {article_item}?",
    "A lost {item} has been found",
    "Found {item}; owner can contact me",
]
LOST_BN = [
    "আমার {item} হারিয়েছে",
    "{item}টা খুঁজছি",
    "হারিয়েছে: {item}",
    "কেউ কি আমার {item} দেখেছেন?",
    "{item}টা পাচ্ছি না",
    "হারানো {item}টি খুঁজছি",
    "আমার {item}টি নেই",
    "মনে হয় {item}টা হারিয়েছি",
    "আমার {item}টা কোথায়?",
    "{item}টি হারিয়ে ফেলেছি",
    "একটা {item} হারিয়েছি",
    "আমার হারানো {item}টা",
    "কেউ আমার {item} পেয়ে থাকলে জানাবেন",
    "{item}টি খুঁজে পাচ্ছি না",
    "আমার {item}টা কেউ দেখেছেন?",
    "{item} হারিয়ে গেছে, খুঁজছি",
    "সঙ্গে থাকা {item}টা পাচ্ছি না",
    "কেউ কি {item}টি দেখেছেন?",
    "হারানো {item}টির খোঁজ করছি",
    "আমার {item}টি হারিয়ে গেছে",
]
FOUND_BN = [
    "পাওয়া গেছে: {item}",
    "একটি {item} পেয়েছি",
    "{item}টি পাওয়া গেছে",
    "কেউ কি এই {item}টি হারিয়েছেন?",
    "মালিক খুঁজছি: {item}",
    "এই {item}টি পড়ে ছিল",
    "{item}টি পেয়েছি, মালিক যোগাযোগ করুন",
    "একটি {item} কুড়িয়ে পেয়েছি",
    "কারও {item} হারিয়েছে?",
    "মালিক হলে যোগাযোগ করুন: {item}",
    "এখানে {item}টি পাওয়া গেছে",
    "হারানো {item}টির মালিক খুঁজছি",
    "কেউ এই {item}টি ফেলে গেছেন",
    "যার {item}টি, তিনি যোগাযোগ করবেন",
    "একটা {item} পাওয়া গেছে",
    "এই {item}টির মালিক কে?",
    "কেউ কি {item}টি খুঁজছেন?",
    "{item}টি পেয়েছি, মালিকের অপেক্ষায় আছি",
    "পড়ে থাকা {item}টি পেয়েছি",
    "একটি {item} পাওয়া গেছে, মালিক জানাবেন",
]
OTHER_LOST_EN = [
    "Lost something of mine", "Can't find one of my things", "My item is missing",
    "Looking for a lost item", "I've misplaced something", "Missing: one of my things",
    "Has anyone seen my missing item?", "I lost one of my belongings",
    "Trying to find something I lost", "One of my things has gone missing",
]
OTHER_FOUND_EN = [
    "Found an item", "Found something here", "Someone left an item behind",
    "Is anyone missing something?", "Trying to find the owner", "A lost item was found",
    "I found something", "This item was left here", "Found: an item",
    "Does anyone own this?",
]
OTHER_LOST_BN = [
    "একটা জিনিস হারিয়েছি", "আমার জিনিসটি খুঁজছি", "একটি জিনিস হারিয়েছে",
    "কিছু একটা খুঁজে পাচ্ছি না", "আমার একটি জিনিস নেই", "হারিয়েছে: একটি জিনিস",
    "কেউ কি আমার জিনিস দেখেছেন?", "একটি জিনিস কোথাও হারিয়েছি",
    "আমার হারানো জিনিসটি খুঁজছি", "সঙ্গে থাকা জিনিসটি পাচ্ছি না",
]
OTHER_FOUND_BN = [
    "একটি জিনিস পাওয়া গেছে", "একটা জিনিস পেয়েছি", "কেউ একটি জিনিস ফেলে গেছেন",
    "জিনিসটির মালিক খুঁজছি", "কারও কিছু হারিয়েছে?", "পাওয়া গেছে: একটি জিনিস",
    "এখানে কিছু একটা পড়ে ছিল", "একটি জিনিস কুড়িয়ে পেয়েছি",
    "কেউ কি এই জিনিসটি খুঁজছেন?", "মালিক হলে যোগাযোগ করুন",
]

EN_ALIASES = {
    "Mobile Phone": ["phone", "mobile", "cell phone"],
    "Laptop": ["laptop", "notebook computer"],
    "Digital Camera": ["camera", "digital camera"],
    "Headphones": ["headphones", "headset"],
    "Earbuds": ["earbuds", "earphones"],
    "Charging Cable": ["charging cable", "phone cable"],
    "Power Bank": ["power bank", "portable charger"],
    "USB Flash Drive": ["USB drive", "flash drive", "pen drive"],
    "Memory Card": ["memory card", "SD card"],
    "Computer Mouse": ["computer mouse", "mouse"],
    "Computer Keyboard": ["computer keyboard", "keyboard"],
    "Backpack": ["backpack", "rucksack"],
    "Suitcase": ["suitcase", "luggage case"],
    "Wristwatch": ["wristwatch", "watch"],
    "Prescription Eyeglasses": ["glasses", "spectacles", "eyeglasses"],
    "Sunglasses": ["sunglasses", "sun glasses"],
    "T-shirt": ["T-shirt", "tee"],
    "Trouser": ["trousers", "pants"],
    "Student ID Card": ["student ID", "student card"],
    "National ID Card": ["national ID", "NID card"],
    "Debit Card": ["debit card", "bank card"],
    "House Key": ["house key", "home key"],
    "Notebook": ["notebook", "exercise book"],
    "USB Flash Drive": ["USB drive", "flash drive", "pen drive"],
    "Water Bottle": ["water bottle", "drinking bottle"],
    "Thermos Flask": ["thermos", "flask"],
    "Lunch Box": ["lunch box", "tiffin box"],
    "Football": ["football", "soccer ball"],
    "Helmet": ["helmet", "safety helmet"],
    "Toy Car": ["toy car", "small toy vehicle"],
    "Video Game Disc": ["video game disc", "game disc"],
    "Game Cartridge": ["game cartridge", "game cart"],
    "Hair Dryer": ["hair dryer", "blow dryer"],
    "Toothbrush": ["toothbrush", "tooth brush"],
}
BN_ALIASES = {
    "Mobile Phone": ["মোবাইল", "ফোন", "মোবাইল ফোন"],
    "Laptop": ["ল্যাপটপ", "নোটবুক কম্পিউটার"],
    "Digital Camera": ["ক্যামেরা", "ডিজিটাল ক্যামেরা"],
    "Headphones": ["হেডফোন", "হেডসেট"],
    "Earbuds": ["ইয়ারবাড", "ইয়ারফোন"],
    "Charging Cable": ["চার্জিং ক্যাবল", "ফোনের চার্জার ক্যাবল"],
    "Power Bank": ["পাওয়ার ব্যাংক", "পোর্টেবল চার্জার"],
    "USB Flash Drive": ["পেনড্রাইভ", "ইউএসবি ড্রাইভ"],
    "Memory Card": ["মেমোরি কার্ড", "এসডি কার্ড"],
    "Computer Mouse": ["মাউস", "কম্পিউটার মাউস"],
    "Computer Keyboard": ["কিবোর্ড", "কম্পিউটার কিবোর্ড"],
    "Backpack": ["ব্যাকপ্যাক", "পিঠের ব্যাগ"],
    "Suitcase": ["স্যুটকেস", "লাগেজ"],
    "Wristwatch": ["ঘড়ি", "হাতঘড়ি"],
    "Prescription Eyeglasses": ["চশমা", "চোখের চশমা"],
    "Sunglasses": ["সানগ্লাস", "রোদচশমা"],
    "T-shirt": ["টি-শার্ট", "টিশার্ট"],
    "Trouser": ["প্যান্ট", "ট্রাউজার"],
    "Student ID Card": ["স্টুডেন্ট আইডি", "শিক্ষার্থী পরিচয়পত্র"],
    "National ID Card": ["জাতীয় পরিচয়পত্র", "এনআইডি কার্ড"],
    "Debit Card": ["ডেবিট কার্ড", "ব্যাংক কার্ড"],
    "House Key": ["বাসার চাবি", "ঘরের চাবি"],
    "Notebook": ["খাতা", "নোটবুক"],
    "Water Bottle": ["পানির বোতল", "পানির ফ্লাস্ক"],
    "Thermos Flask": ["থার্মোস", "ফ্লাস্ক"],
    "Lunch Box": ["টিফিন বক্স", "লাঞ্চ বক্স"],
    "Football": ["ফুটবল", "সকার বল"],
    "Helmet": ["হেলমেট", "মাথার হেলমেট"],
    "Toy Car": ["খেলনা গাড়ি", "খেলনা কার"],
    "Video Game Disc": ["ভিডিও গেম ডিস্ক", "গেম ডিস্ক"],
    "Game Cartridge": ["গেম কার্টিজ", "গেম কার্ট্রিজ"],
    "Hair Dryer": ["হেয়ার ড্রায়ার", "চুল শুকানোর ড্রায়ার"],
    "Toothbrush": ["টুথব্রাশ", "দাঁত মাজার ব্রাশ"],
}

OTHER_LOST_EN = [
    "I can't find one of my things.", "I've misplaced something I had with me.",
    "One of my belongings is missing.", "Looking for something I seem to have lost.",
    "Has anyone seen an item I was carrying?", "I think I left one of my things behind.",
    "Something of mine has gone missing.", "Please let me know if you find my missing item.",
    "Can't seem to find one of my belongings.", "I'm trying to locate something I lost.",
]
OTHER_FOUND_EN = [
    "I found something that may belong to someone.", "Someone left an item behind.",
    "Is anyone missing one of their belongings?", "I'm trying to find the owner of an item.",
    "An item was left here. The owner can contact me.", "Found something; please message me if it's yours.",
    "Does anyone know who owns the item I found?", "Something was left behind here.",
    "I came across an item and would like to return it.", "The owner of a lost item can get in touch.",
]
OTHER_LOST_BN = [
    "আমার একটি জিনিস খুঁজে পাচ্ছি না।", "সঙ্গে থাকা একটি জিনিস হারিয়ে গেছে।",
    "আমার কোনো একটি জিনিস হারিয়েছি, খুঁজছি।", "কেউ কি আমার জিনিসটি দেখেছেন?",
    "একটি জিনিস কোথাও ফেলে এসেছি মনে হচ্ছে।", "আমার হারানো জিনিসটির খোঁজ করছি।",
    "একটা জিনিস পাচ্ছি না, কেউ দেখে থাকলে জানাবেন।", "আমার একটি জিনিস হারিয়ে গেছে।",
    "কোথায় রেখেছি মনে নেই, জিনিসটি খুঁজছি।", "হারানো জিনিসটি পেলে জানাবেন।",
]
OTHER_FOUND_BN = [
    "একটি জিনিস পাওয়া গেছে, মালিক যোগাযোগ করুন।", "কেউ একটি জিনিস ফেলে গেছেন মনে হচ্ছে।",
    "একটি জিনিস পেয়েছি, মালিকের খোঁজ করছি।", "কারও কোনো জিনিস হারিয়ে গেলে জানাবেন।",
    "এখানে একটি জিনিস পড়ে ছিল।", "পাওয়া জিনিসটির মালিক যোগাযোগ করুন।",
    "কেউ কি কোনো জিনিস খুঁজছেন?", "একটি জিনিস কুড়িয়ে পেয়েছি।",
    "যার জিনিস, তিনি যোগাযোগ করে নিয়ে যাবেন।", "একটি হারানো জিনিসের মালিক খুঁজছি।",
]

EN_CASE_OVERRIDES = {
    "usb flash drive": "USB flash drive", "sim card": "SIM card", "id card": "ID card",
    "gps navigator": "GPS navigator", "hdmi splitter": "HDMI splitter", "usb hub": "USB hub",
    "usb cable": "USB cable", "led lamp": "LED lamp", "student id card": "student ID card",
    "employee id card": "employee ID card", "national id card": "national ID card",
    "id card": "ID card", "sim card": "SIM card",
}



def load_taxonomy():
    path = DATA / "taxonomy_reference_map.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Build it from the canonical v4.1 database/categories.json before generating the dataset."
        )
    cats = {}
    subs = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cid = int(row["category_id"])
            sid = int(row["subcategory_id"])
            cats[cid] = row["category_name"]
            subs[sid] = {
                "category_id": cid,
                "category_name": row["category_name"],
                "subcategory_name": row["subcategory_name"],
                "is_other": row["is_other"].strip().lower() in {"1", "true", "yes"},
            }
    if len(cats) != 19 or len(subs) != 272:
        raise ValueError(f"Expected canonical v4.1 taxonomy (19/272); found {len(cats)}/{len(subs)}")
    return cats, subs


CATEGORIES, SUBCATEGORIES = load_taxonomy()
CATEGORY_IDS = sorted(CATEGORIES)
SUBS_BY_CATEGORY = {
    cid: sorted([sid for sid, s in SUBCATEGORIES.items() if s["category_id"] == cid])
    for cid in CATEGORY_IDS
}
OTHER_SUB_BY_CATEGORY = {
    cid: next(sid for sid in SUBS_BY_CATEGORY[cid] if SUBCATEGORIES[sid]["is_other"])
    for cid in CATEGORY_IDS
}


def article_for(phrase: str) -> str:
    p = phrase.strip().lower()
    if p.startswith(("usb ", "uniform", "utility ", "university ", "user ", "euro ", "one-")):
        return "a"
    if p.startswith(("id ", "hour ", "heir ", "honest ", "umbrella", "external ", "academic ", "access ", "electronic ", "adapter", "inhaler", "anklet", "earring", "eraser", "instrument ", "oximeter", "led ")):
        return "an"
    if p.startswith(("sim ", "gps ", "hdmi ")):
        return "a"
    return "an" if p[:1] in "aeiou" else "a"


def english_noun(subcategory_name: str) -> str:
    base = EN_NOUN_OVERRIDES.get(subcategory_name, subcategory_name.lower())
    return EN_CASE_OVERRIDES.get(base.lower(), base)


def text_noun(subcategory_id: int, lang: str, other_item: tuple[int, str, str] | None = None) -> str:
    sub = SUBCATEGORIES[subcategory_id]
    if sub["is_other"]:
        if other_item is None:
            raise ValueError("Other subcategory requires an item-name record for description generation.")
        # Private Other Item Name is never copied into the public short description.
        return "item" if lang == "en" else "জিনিস"
    en_name = sub["subcategory_name"]
    if lang == "en":
        base = english_noun(en_name)
        aliases = EN_ALIASES.get(en_name, [])
        plural_pair_terms = {"headphones", "earphones", "earbuds", "sunglasses", "glasses", "spectacles", "trousers", "pants", "jeans", "shorts", "scissors", "pliers"}
        aliases = [f"pair of {a}" if a.lower() in plural_pair_terms else a for a in aliases]
        plural_pair_terms = {"headphones", "earphones", "earbuds", "sunglasses", "glasses", "spectacles", "trousers", "pants", "jeans", "shorts", "scissors", "pliers"}
        aliases = [f"pair of {a}" if a.lower() in plural_pair_terms else a for a in aliases]
    else:
        base = BN_NOUNS.get(en_name)
        if not base:
            raise ValueError(f"Missing Bengali noun translation for {en_name!r}")
        aliases = BN_ALIASES.get(en_name, [])
    # Alias selection is independent of label and pair difficulty.
    return rng.choice([base] + aliases)


def english_article_item(noun: str) -> str:
    lower = noun.lower()
    plural_pair_terms = {"headphones", "earphones", "earbuds", "sunglasses", "glasses", "spectacles", "trousers", "pants", "jeans", "shorts", "scissors", "pliers"}
    if lower.startswith("pair of "):
        return "a " + noun
    if lower in plural_pair_terms:
        return "a pair of " + noun
    return article_for(noun) + " " + noun


def render_description(kind: str, subcategory_id: int, lang: str, other_item=None) -> str:
    sub = SUBCATEGORIES[subcategory_id]
    noun = text_noun(subcategory_id, lang, other_item)
    if sub["is_other"]:
        candidates = OTHER_LOST_EN if kind == "lost" and lang == "en" else \
                    OTHER_FOUND_EN if kind == "found" and lang == "en" else \
                    OTHER_LOST_BN if kind == "lost" else OTHER_FOUND_BN
        rendered = rng.choice(candidates)
    elif lang == "en":
        if kind == "lost":
            candidates = [t.format(item=noun) for t in LOST_EN]
        else:
            article_item = english_article_item(noun)
            candidates = [t.format(item=noun, article_item=article_item) for t in FOUND_EN]
        valid = [value for value in candidates if len(value) <= 60]
        if not valid:
            fallback = f"I lost my {noun}." if kind == "lost" else f"Found {english_article_item(noun)}."
            if len(fallback) > 60:
                raise ValueError(f"Cannot fit description under 60 chars for {subcategory_id}: {fallback}")
            rendered = fallback
        else:
            rendered = rng.choice(valid)
    else:
        templates = LOST_BN if kind == "lost" else FOUND_BN
        candidates = [t.format(item=noun) for t in templates]
        valid = [value for value in candidates if len(value) <= 60]
        if not valid:
            fallback = f"আমার {noun} হারিয়েছে।" if kind == "lost" else f"একটি {noun} পাওয়া গেছে।"
            if len(fallback) > 60:
                raise ValueError(f"Cannot fit description under 60 chars for {subcategory_id}: {fallback}")
            rendered = fallback
        else:
            rendered = rng.choice(valid)

    # Casual but restrained variation: casing and punctuation are independent of labels.
    if lang == "en" and rendered and rng.random() < 0.55:
        rendered = rendered[0].lower() + rendered[1:]
    if rendered and rendered[-1] not in ".!?।" and len(rendered) < 60:
        punctuation_roll = rng.random()
        if punctuation_roll < 0.24:
            rendered += "." if lang == "en" else "।"
        elif punctuation_roll < 0.31:
            rendered += "!"
    return rendered

def choose_language() -> str:
    return "bn" if rng.random() < 0.5 else "en"


def draw_image_scores(pair_type: str):
    # These are deliberately synthetic, overlapping class-conditional proxies—not DINOv2 outputs.
    params = {
        "standard_positive": ((7.0, 2.6), (6.0, 2.7), (6.0, 2.7), (1.8, 7.0)),
        "hard_positive": ((5.0, 3.6), (4.4, 3.5), (4.2, 3.5), (2.5, 5.5)),
        "weak_positive": ((3.8, 4.4), (3.5, 4.3), (3.3, 4.4), (3.0, 4.8)),
        "hard_negative": ((4.8, 3.6), (4.5, 3.5), (4.0, 3.8), (5.3, 2.5)),
        "easy_negative": ((2.5, 5.5), (2.6, 5.2), (2.5, 5.0), (4.1, 3.7)),
    }
    (ga, gb), (la, lb), (ca, cb), (xa, xb) = params[pair_type]
    global_s = rng.betavariate(ga, gb)
    local_s = rng.betavariate(la, lb)
    coverage = rng.betavariate(ca, cb)
    conflict = rng.betavariate(xa, xb)
    quality = rng.betavariate(5.2, 2.4)
    views = rng.betavariate(4.0, 2.0)
    # Add score overlap/noise so classes are not perfectly separable.
    if rng.random() < 0.10:
        global_s = rng.betavariate(2.8, 4.0)
    if rng.random() < 0.08:
        local_s = rng.betavariate(3.0, 4.0)
    if rng.random() < 0.08:
        conflict = rng.betavariate(4.5, 2.6)
    return [round(v, 6) for v in (global_s, local_s, coverage, conflict, quality, views)]


def random_synthetic_post_context():
    """Create a private synthetic Bangladesh-region point and event timestamp.

    Coordinates/timestamps are generator internals only. The CSV stores only
    Haversine distance and absolute event-time difference.
    """
    lat = rng.uniform(20.6, 26.7)
    lon = rng.uniform(88.0, 92.7)
    start = datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp()
    end = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()
    epoch = rng.uniform(start, end)
    return lat, lon, epoch


def destination_point(lat, lon, distance_km, bearing_rad):
    radius = 6371.0088
    angular = distance_km / radius
    lat1, lon1 = math.radians(lat), math.radians(lon)
    lat2 = math.asin(math.sin(lat1) * math.cos(angular) + math.cos(lat1) * math.sin(angular) * math.cos(bearing_rad))
    lon2 = lon1 + math.atan2(
        math.sin(bearing_rad) * math.sin(angular) * math.cos(lat1),
        math.cos(angular) - math.sin(lat1) * math.sin(lat2),
    )
    return math.degrees(lat2), ((math.degrees(lon2) + 540) % 360) - 180


def haversine_km(lat1, lon1, lat2, lon2):
    radius = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(min(1.0, math.sqrt(a)))


def draw_context(lost_context, is_positive: bool, negative_pair_type: str | None = None):
    """Simulate separate post events, then calculate distance/time features.

    Positive subtype (standard/hard/weak) does not control location/time.
    Negative hard/easy cases use separate latent post-generation scenarios;
    class overlap is retained. All values remain synthetic, not real user data.
    """
    lost_lat, lost_lon, lost_epoch = lost_context
    if is_positive:
        # Same physical item can be found after a short delay or a longer journey.
        distance = min(180.0, rng.gammavariate(1.9, 6.0))
        time_delta = min(24.0 * 180, rng.gammavariate(1.8, 22.0))
        if rng.random() < 0.12:
            distance = rng.uniform(20.0, 130.0)
        if rng.random() < 0.12:
            time_delta = rng.uniform(72.0, 24.0 * 30)
        bearing = rng.uniform(0, 2 * math.pi)
        found_lat, found_lon = destination_point(lost_lat, lost_lon, distance, bearing)
        found_epoch = lost_epoch + time_delta * 3600.0
    elif negative_pair_type == "hard_negative":
        # Different objects can still be found nearby and around the same time.
        distance = min(180.0, rng.gammavariate(1.8, 8.5))
        time_delta = min(24.0 * 90, rng.gammavariate(1.8, 30.0))
        if rng.random() < 0.18:
            distance = rng.uniform(12.0, 95.0)
        if rng.random() < 0.18:
            time_delta = rng.uniform(36.0, 24.0 * 10)
        bearing = rng.uniform(0, 2 * math.pi)
        found_lat, found_lon = destination_point(lost_lat, lost_lon, distance, bearing)
        sign = -1.0 if rng.random() < 0.12 else 1.0
        found_epoch = lost_epoch + sign * time_delta * 3600.0
    else:
        # Easy negatives come from a broad independent event distribution.
        found_lat, found_lon, found_epoch = random_synthetic_post_context()
        # Some unrelated items are still temporally close, preserving overlap.
        if rng.random() < 0.16:
            found_epoch = lost_epoch + rng.uniform(-72.0, 72.0) * 3600.0

    distance_value = haversine_km(lost_lat, lost_lon, found_lat, found_lon)
    time_value = abs(found_epoch - lost_epoch) / 3600.0
    loc_ok = 0 if rng.random() < 0.035 else 1
    time_ok = 0 if rng.random() < 0.025 else 1
    return (
        round(distance_value, 4) if loc_ok else None, loc_ok,
        round(time_value, 4) if time_ok else None, time_ok,
    )

def category_gate(lost_cat: int, lost_sub: int, found_cat: int, found_sub: int) -> bool:
    lost_other_main = lost_cat == 19
    found_other_main = found_cat == 19
    lost_sub_other = SUBCATEGORIES[lost_sub]["is_other"]
    found_sub_other = SUBCATEGORIES[found_sub]["is_other"]
    if lost_other_main and found_other_main:
        return True
    if lost_other_main:
        return found_sub_other
    if found_other_main:
        return lost_sub_other
    return lost_cat == found_cat and lost_sub == found_sub


def choose_other_item_for_lost(category_id: int):
    if category_id == 19:
        return rng.choice(OTHER_ITEMS)
    pool = [(category_id, en, bn) for en, bn in OTHER_ITEMS_BY_CATEGORY[category_id]]
    return rng.choice(pool)


def choose_found_other_candidate(lost_category_id: int, lost_item, pair_type: str, is_positive: bool):
    if is_positive:
        if lost_category_id == 19:
            # The Main Other category may match an Other subcategory in any regular category.
            return lost_item[0], OTHER_SUB_BY_CATEGORY[lost_item[0]], lost_item
        # A regular category's Other subcategory may match itself or Main Other.
        if rng.random() < 0.78:
            return lost_category_id, OTHER_SUB_BY_CATEGORY[lost_category_id], lost_item
        return 19, OTHER_SUB_BY_CATEGORY[19], lost_item

    # For hard negatives, deliberately include same-name but different-physical-item cases.
    same_name = pair_type == "hard_negative" and rng.random() < 0.62
    if same_name:
        chosen = lost_item
        if lost_category_id == 19:
            return chosen[0], OTHER_SUB_BY_CATEGORY[chosen[0]], chosen
        if rng.random() < 0.55:
            return lost_category_id, OTHER_SUB_BY_CATEGORY[lost_category_id], chosen
        return 19, OTHER_SUB_BY_CATEGORY[19], chosen

    if lost_category_id == 19:
        # Main Other accepts any regular-category Other subcategory or Main Other.
        choices = OTHER_ITEMS
        chosen = rng.choice([x for x in choices if x[1:] != lost_item[1:]])
        return chosen[0], OTHER_SUB_BY_CATEGORY[chosen[0]], chosen

    # A regular Other query can compare with same-category Other or Main Other.
    if rng.random() < 0.55:
        alternatives = [
            (lost_category_id, en, bn)
            for en, bn in OTHER_ITEMS_BY_CATEGORY[lost_category_id]
            if (en, bn) != (lost_item[1], lost_item[2])
        ]
        chosen = rng.choice(alternatives)
        return lost_category_id, OTHER_SUB_BY_CATEGORY[lost_category_id], chosen
    chosen = rng.choice([x for x in OTHER_ITEMS if x[1:] != lost_item[1:]])
    return 19, OTHER_SUB_BY_CATEGORY[19], chosen


def balanced_groups(n: int, offset: int):
    counts = Counter()
    groups = []
    for i in range(n):
        cat_id = CATEGORY_IDS[(i + offset) % len(CATEGORY_IDS)]
        subs = SUBS_BY_CATEGORY[cat_id]
        local_index = counts[cat_id] % len(subs)
        counts[cat_id] += 1
        sub_id = subs[local_index]
        groups.append((cat_id, sub_id))
    return groups


def allocate_largest_remainder(n: int, proportions=(0.50, 0.30, 0.20)):
    raw = [n * p for p in proportions]
    counts = [int(math.floor(x)) for x in raw]
    remainder = n - sum(counts)
    order = sorted(range(len(raw)), key=lambda i: (raw[i] - counts[i], -i), reverse=True)
    for i in order[:remainder]:
        counts[i] += 1
    return counts


def assign_query_modes_and_positive_types(groups):
    """Randomized stratification by split, category and image mode.

    Image availability is balanced within category. Positive types are then
    allocated across category x image-mode strata while exact 50/30/20 totals
    are preserved for each image mode in this split (largest-remainder matrix).
    """
    image_modes = [1] * len(groups)
    by_category = defaultdict(list)
    for idx, (cat_id, _sub_id) in enumerate(groups):
        by_category[cat_id].append(idx)
    cat_keys = sorted(by_category)
    cat_sizes = [len(by_category[cat_id]) for cat_id in cat_keys]
    no_image_target = int(round(len(groups) * 0.25))
    no_image_counts = [int(math.floor(n * 0.25)) for n in cat_sizes]
    remaining_no_image = no_image_target - sum(no_image_counts)
    remainders = sorted(
        range(len(cat_keys)),
        key=lambda i: ((cat_sizes[i] * 0.25) - no_image_counts[i], rng.random()),
        reverse=True,
    )
    for i in remainders[:remaining_no_image]:
        no_image_counts[i] += 1
    for cat_id, no_image_count in zip(cat_keys, no_image_counts):
        indices = list(by_category[cat_id])
        rng.shuffle(indices)
        for idx in indices[:no_image_count]:
            image_modes[idx] = 0

    # Build category counts inside each availability mode.
    strata = defaultdict(list)
    for idx, (cat_id, _sub_id) in enumerate(groups):
        strata[(image_modes[idx], cat_id)].append(idx)

    positive_types = [None] * len(groups)
    names = ["standard_positive", "hard_positive", "weak_positive"]
    proportions = (0.50, 0.30, 0.20)
    for mode in (0, 1):
        cat_keys = sorted(k for k in strata if k[0] == mode)
        sizes = [len(strata[k]) for k in cat_keys]
        total_target = allocate_largest_remainder(sum(sizes), proportions)
        # Integer allocation matrix: row sums equal category stratum sizes;
        # column sums equal exact per-mode 50/30/20 totals.
        matrix = [[int(math.floor(n * p)) for p in proportions] for n in sizes]
        row_remaining = [sizes[i] - sum(matrix[i]) for i in range(len(sizes))]
        col_remaining = [total_target[j] - sum(matrix[i][j] for i in range(len(sizes))) for j in range(3)]
        fractions = [[(sizes[i] * proportions[j]) - matrix[i][j] for j in range(3)] for i in range(len(sizes))]
        while any(value > 0 for value in row_remaining):
            candidates = [(fractions[i][j] + rng.random() * 1e-6, i, j)
                          for i in range(len(sizes)) if row_remaining[i] > 0
                          for j in range(3) if col_remaining[j] > 0]
            if not candidates:
                raise RuntimeError("Could not reconcile category-stratified positive-type quotas.")
            _score, i, j = max(candidates)
            matrix[i][j] += 1
            row_remaining[i] -= 1
            col_remaining[j] -= 1
        if any(value != 0 for value in col_remaining):
            raise RuntimeError("Positive-type quotas do not sum to the mode total.")

        for row_i, key in enumerate(cat_keys):
            indices = list(strata[key])
            rng.shuffle(indices)
            cursor = 0
            for col_j, name in enumerate(names):
                count = matrix[row_i][col_j]
                for idx in indices[cursor:cursor + count]:
                    positive_types[idx] = name
                cursor += count
    if any(x is None for x in positive_types):
        raise RuntimeError("Positive pair-type stratification left unassigned query groups.")
    return image_modes, positive_types

def pair_rows(split: str, n_groups: int, candidates_per_group: int, split_code: str, split_offset: int):
    rows = []
    manifest = []
    groups = balanced_groups(n_groups, split_offset)
    image_modes, assigned_positive_types = assign_query_modes_and_positive_types(groups)

    for qi, (lost_cat, lost_sub) in enumerate(groups, 1):
        lost_item_id = f"LOST-{split_code}-{qi:05d}"
        lost_phys = f"ITEM-{split_code}-L{qi:05d}"
        image_available = image_modes[qi - 1]
        lost_context = random_synthetic_post_context()
        lost_lang = choose_language()
        lost_is_other = SUBCATEGORIES[lost_sub]["is_other"]
        lost_other_item = choose_other_item_for_lost(lost_cat) if lost_is_other else None
        lost_name = (lost_other_item[1] if lost_lang == "en" else lost_other_item[2]) if lost_is_other else None
        lost_desc = render_description("lost", lost_sub, lost_lang, lost_other_item)

        positive_type = assigned_positive_types[qi - 1]
        n_negative = candidates_per_group - 1
        n_hard = n_negative // 2 + (1 if n_negative % 2 and (qi + split_offset) % 2 else 0)
        n_easy = n_negative - n_hard
        candidate_types = [positive_type] + ["hard_negative"] * n_hard + ["easy_negative"] * n_easy
        rng.shuffle(candidate_types)
        group_rows = []

        for ci, pair_type in enumerate(candidate_types, 1):
            is_positive = pair_type in {"standard_positive", "hard_positive", "weak_positive"}
            if lost_is_other:
                found_cat, found_sub, found_other_item = choose_found_other_candidate(
                    lost_cat, lost_other_item, pair_type, is_positive
                )
                found_is_other = True
                if is_positive:
                    found_phys = lost_phys
                    found_item_id = f"FOUND-{split_code}-{qi:05d}-P"
                else:
                    found_phys = f"ITEM-{split_code}-N{qi:05d}-{ci:02d}"
                    found_item_id = f"FOUND-{split_code}-{qi:05d}-N{ci:02d}"
                found_lang = choose_language()
                found_name = found_other_item[1] if found_lang == "en" else found_other_item[2]
            else:
                found_cat, found_sub = lost_cat, lost_sub
                found_is_other = False
                found_other_item = None
                found_name = None
                found_lang = choose_language()
                if is_positive:
                    found_phys = lost_phys
                    found_item_id = f"FOUND-{split_code}-{qi:05d}-P"
                else:
                    found_phys = f"ITEM-{split_code}-N{qi:05d}-{ci:02d}"
                    found_item_id = f"FOUND-{split_code}-{qi:05d}-N{ci:02d}"

            found_desc = render_description("found", found_sub, found_lang, found_other_item)
            loc_dist, loc_ok, time_diff, time_ok = draw_context(
                lost_context, is_positive, None if is_positive else pair_type
            )
            img_scores = draw_image_scores(pair_type) if image_available else [None] * 6
            name_available = int(lost_is_other and found_is_other and bool(lost_name) and bool(found_name))

            row = {
                "pair_id": f"PAIR-{split_code}-{qi:05d}-{ci:02d}",
                "lost_item_id": lost_item_id,
                "found_item_id": found_item_id,
                "lost_physical_item_id": lost_phys,
                "found_physical_item_id": found_phys,
                "lost_category_id": lost_cat,
                "found_category_id": found_cat,
                "lost_subcategory_id": lost_sub,
                "found_subcategory_id": found_sub,
                "lost_item_name": lost_name,
                "found_item_name": found_name,
                "lost_short_description": lost_desc,
                "found_short_description": found_desc,
                "item_name_comparison_available": name_available,
                "location_distance_km": loc_dist,
                "location_available": loc_ok,
                "time_difference_hours": time_diff,
                "time_available": time_ok,
                "image_modality_available": image_available,
                "image_global_similarity": img_scores[0],
                "image_local_similarity": img_scores[1],
                "image_local_match_coverage": img_scores[2],
                "image_visible_conflict_score": img_scores[3],
                "image_quality_score": img_scores[4],
                "image_view_availability": img_scores[5],
                "pair_type": pair_type,
                "label": int(is_positive),
                "item_name_similarity_e5_cosine": None,
                "text_similarity_e5_cosine": None,
            }
            if not category_gate(lost_cat, lost_sub, found_cat, found_sub):
                raise ValueError(f"Internal Category Gate error: {lost_cat}/{lost_sub} -> {found_cat}/{found_sub}")
            group_rows.append(row)

        rng.shuffle(group_rows)
        rows.extend(group_rows)
        manifest.append({
            "lost_item_id": lost_item_id,
            "split": split,
            "lost_physical_item_id": lost_phys,
            "lost_category_id": lost_cat,
            "lost_subcategory_id": lost_sub,
            "candidate_count": candidates_per_group,
            "positive_count": 1,
            "image_modality_available": image_available,
        })
    return rows, manifest


def main():
    rows, manifest = [], []
    # Approved expanded benchmark: 7,600 queries in each held-out split,
    # with exactly 400 queries per main category (100 No-image + 300 Image-present).
    # Train is the 70% query allocation after integer rounding.
    configs = [
        ("train", 35467, 10, "TR", 0),
        ("validation", 7600, 15, "VA", 7),
        ("test", 7600, 15, "TE", 13),
    ]
    for config in configs:
        part_rows, part_manifest = pair_rows(*config)
        rows.extend(part_rows)
        manifest.extend(part_manifest)
    rng.shuffle(rows)

    with (DATA / "MIRA_Net_v2_dataset.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ALL_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    manifest_fields = list(manifest[0].keys())
    with (DATA / "split_manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=manifest_fields)
        w.writeheader()
        w.writerows(manifest)

    # E5 preparation uses the exact canonical v4.1 category/subcategory IDs.
    with (DATA / "taxonomy_reference_map.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["category_id", "category_name", "subcategory_id", "subcategory_name", "is_other"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for sid, info in sorted(SUBCATEGORIES.items()):
            w.writerow({
                "category_id": info["category_id"],
                "category_name": info["category_name"],
                "subcategory_id": sid,
                "subcategory_name": info["subcategory_name"],
                "is_other": int(info["is_other"]),
            })

    column_descriptions = {
        "pair_id": "Unique identifier for one Lost–Found candidate pair.",
        "lost_item_id": "Lost post/query identifier; used for ranking groups, never as a model input.",
        "found_item_id": "Found post/candidate identifier; never a model input.",
        "lost_physical_item_id": "Physical identity of the lost object; used only for labels and leakage-free splitting.",
        "found_physical_item_id": "Physical identity of the found object; used only for labels and leakage-free splitting.",
        "lost_category_id": "Canonical v4.1 main category ID; used by the pre-model Category Gate.",
        "found_category_id": "Canonical v4.1 main category ID; used by the pre-model Category Gate.",
        "lost_subcategory_id": "Canonical v4.1 subcategory ID; used by the pre-model Category Gate.",
        "found_subcategory_id": "Canonical v4.1 subcategory ID; used by the pre-model Category Gate.",
        "lost_item_name": "Private Other-subcategory item name only; no secret attributes.",
        "found_item_name": "Private Other-subcategory item name only; no secret attributes.",
        "lost_short_description": "Natural, concise Lost-post-style text; <=60 chars; excludes secret details.",
        "found_short_description": "Natural, concise Found-post-style text; <=60 chars; excludes secret details.",
        "item_name_comparison_available": "1 only when both sides are Other subcategories and both private item names are available.",
        "location_distance_km": "Derived geographic distance in kilometres; NULL when unavailable.",
        "location_available": "Location availability mask: 1 available, 0 unavailable.",
        "time_difference_hours": "Absolute event-time difference in hours; NULL when unavailable.",
        "time_available": "Time availability mask: 1 available, 0 unavailable.",
        "image_modality_available": "Image modality mask: 1 Lost and Found image evidence available, 0 no usable Lost image.",
        "image_global_similarity": "Synthetic global image similarity proxy in [0,1]; NULL when unavailable.",
        "image_local_similarity": "Synthetic local/region similarity proxy in [0,1]; NULL when unavailable.",
        "image_local_match_coverage": "Synthetic comparable-region coverage proxy in [0,1]; NULL when unavailable.",
        "image_visible_conflict_score": "Synthetic visible conflict proxy in [0,1]; higher means more conflict.",
        "image_quality_score": "Synthetic image quality proxy in [0,1]; higher means more usable.",
        "image_view_availability": "Synthetic comparable-view availability proxy in [0,1].",
        "pair_type": "Pair difficulty subtype for sampling and evaluation only; never a model input.",
        "label": "1 means confirmed same physical item; 0 means confirmed different physical items.",
        "item_name_similarity_e5_cosine": "Derived E5 cosine similarity; intentionally blank until E5 preparation.",
        "text_similarity_e5_cosine": "Derived E5 cosine similarity for safe short descriptions; intentionally blank until E5 preparation.",
    }
    with (DATA / "column_dictionary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["column_name", "role", "is_model_input", "description"])
        w.writeheader()
        for c in ALL_COLUMNS:
            role = "derived_feature" if c in DERIVED_COLUMNS else "base_dataset"
            w.writerow({"column_name": c, "role": role, "is_model_input": int(c in MODEL_INPUT_COLUMNS), "description": column_descriptions[c]})

    schema = {
        "dataset_name": "MIRA-Net v2 synthetic Lost-Found candidate-pair dataset",
        "row_unit": "one Lost–Found candidate pair",
        "base_columns": BASE_COLUMNS,
        "derived_columns": DERIVED_COLUMNS,
        "total_columns": len(ALL_COLUMNS),
        "model_input_columns": MODEL_INPUT_COLUMNS,
        "non_model_columns": [c for c in ALL_COLUMNS if c not in MODEL_INPUT_COLUMNS],
        "category_gate": {
            "source": "LostLink v4.1 MatchingService.categoryGate",
            "normal_pair": "same canonical category_id and subcategory_id",
            "main_other_pair": "Main Category Other can match Main Category Other or any regular-category subcategory marked is_other",
            "regular_other_pair": "a regular-category Other subcategory can match itself or Main Category Other",
            "category_and_subcategory_ids_are_model_inputs": False,
        },
        "other_item_name_rule": "Item Name is populated only for is_other subcategories. E5 comparison is available only when both sides have a private Other item name.",
        "text_generation": {
            "style_reference": "Earlier user-provided v1 CSV style: short everyday Lost/Found post voice; revised v2 uses varied natural Bengali/English sentences and safe taxonomy synonyms.",
            "languages": ["bn", "en"],
            "max_characters": 60,
            "secret_detail_policy": "No secret prompts, answers, brand, model number, color, material, scratch, sticker, damage, serial number, or finder follow-up content.",
            "template_selection": "Templates, safe taxonomy synonyms, language and punctuation are sampled independently of pair labels and pair difficulty.",
            "human_authorship": "Synthetic human-post-style examples; not actual user-authored text and not claimed to be indistinguishable from every human post.",
            "other_item_name_is_not_copied_into_public_short_description": True,
        },
        "e5_method": {
            "model": "intfloat/multilingual-e5-base",
            "prefix": "query: ",
            "max_tokens": 128,
            "normalized_embeddings": True,
            "derived_columns": DERIVED_COLUMNS,
        },
        "context_feature_generation": {
            "method": "Synthetic private Lost/Found coordinates and event timestamps are generated; the CSV stores only Haversine distance_km and absolute event-time difference_hours.",
            "pair_type_dependency": "Positive subtype does not control location/time. Positive Found events are generated relative to the Lost event; hard negatives are sampled from a near/recent scenario and easy negatives from a broad independent scenario, with deliberate overlap.",
            "interpretation": "These are simulated features, not real users, real map measurements, or observed production distributions.",
        },
        "image_features": {
            "type": "synthetic numeric proxies; not DINOv2 outputs",
            "range": "0 to 1",
            "higher_is_better": ["image_global_similarity", "image_local_similarity", "image_local_match_coverage", "image_quality_score", "image_view_availability"],
            "higher_means_more_conflict": ["image_visible_conflict_score"],
            "no_image_rule": "image_modality_available=0 and all six image score columns NULL, not zero",
        },
        "source_column_policy": "No data_origin, synthetic/original indicator, image path, image URL, raw image vector or raw embedding column in the training CSV. Synthetic generation is documented outside the CSV.",
        "split_design": {
            "train_rows": 21000, "validation_rows": 4500, "test_rows": 4500,
            "train_queries": 2100, "validation_queries": 300, "test_queries": 300,
            "candidates_per_query": {"train": 10, "validation": 15, "test": 15},
            "grouping": "one positive candidate per lost_item_id query group",
        "positive_pair_type_stratification": "Randomized approximately 50/30/20 standard/hard/weak positive within each split x main-category x image-mode stratum; small strata use largest-remainder integer allocation.",
        "image_mode_stratification": "Exactly 25% no-image queries overall within each split; per-category counts use largest-remainder allocation to remain as close to 25% as integer counts allow.",
            "physical_item_split": "physical item identities are disjoint across all splits",
        },
        "training_ratio_experiments": [0.25, 0.40, 0.50],
        "direct_claim": "Not included in this normal candidate-pair dataset; evaluated separately.",
        "seed": SEED,
    }
    (DATA / "schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")

    # Independent integrity audit.
    by_split = defaultdict(Counter)
    by_split_type = defaultdict(Counter)
    by_split_mode = defaultdict(Counter)
    split_map = {m["lost_item_id"]: m["split"] for m in manifest}
    physical_by_split = defaultdict(set)
    pair_ids, found_ids = set(), set()
    duplicate_pair_ids = duplicate_found_ids = 0
    category_gate_errors = label_identity_errors = image_null_errors = item_name_errors = 0
    pair_type_label_errors = context_mask_errors = e5_unexpected_values = 0
    missing_description = long_description = 0
    secret_text_hits = 0
    other_name_leaks = 0
    forbidden_item_name_hits = 0
    max_desc = 0
    other_pairs = cross_other_pairs = 0
    lost_description_languages = Counter()
    found_description_languages = Counter()
    e5_pending = 0
    forbidden_patterns = ["brand", "model number", "colour", "color", "material", "scratch", "sticker", "damage", "serial number"]
    for r in rows:
        split = split_map[r["lost_item_id"]]
        by_split[split]["rows"] += 1
        by_split[split]["positive" if r["label"] == 1 else "negative"] += 1
        by_split_type[split][r["pair_type"]] += 1
        by_split_mode[split]["image_present" if r["image_modality_available"] == 1 else "no_image"] += 1
        physical_by_split[split].add(r["lost_physical_item_id"])
        physical_by_split[split].add(r["found_physical_item_id"])
        if r["pair_id"] in pair_ids: duplicate_pair_ids += 1
        pair_ids.add(r["pair_id"])
        if r["found_item_id"] in found_ids: duplicate_found_ids += 1
        found_ids.add(r["found_item_id"])
        if not category_gate(int(r["lost_category_id"]), int(r["lost_subcategory_id"]), int(r["found_category_id"]), int(r["found_subcategory_id"])):
            category_gate_errors += 1
        if (r["label"] == 1 and r["lost_physical_item_id"] != r["found_physical_item_id"]) or \
           (r["label"] == 0 and r["lost_physical_item_id"] == r["found_physical_item_id"]):
            label_identity_errors += 1
        expected_label = int(r["pair_type"] in {"standard_positive", "hard_positive", "weak_positive"})
        if int(r["label"]) != expected_label:
            pair_type_label_errors += 1
        for mask_col, value_col in (("location_available", "location_distance_km"), ("time_available", "time_difference_hours")):
            mask_value = int(r[mask_col])
            value = r[value_col]
            if mask_value not in (0, 1) or (mask_value == 0 and value is not None) or \
               (mask_value == 1 and (value is None or float(value) < 0)):
                context_mask_errors += 1
        image_cols = ["image_global_similarity", "image_local_similarity", "image_local_match_coverage", "image_visible_conflict_score", "image_quality_score", "image_view_availability"]
        if r["image_modality_available"] == 0 and any(r[c] is not None for c in image_cols): image_null_errors += 1
        if r["image_modality_available"] == 1 and any(r[c] is None or not (0 <= float(r[c]) <= 1) for c in image_cols): image_null_errors += 1
        lost_other = SUBCATEGORIES[int(r["lost_subcategory_id"])]["is_other"]
        found_other = SUBCATEGORIES[int(r["found_subcategory_id"])]["is_other"]
        should_compare_name = int(lost_other and found_other)
        if int(r["item_name_comparison_available"]) != should_compare_name:
            item_name_errors += 1
        if should_compare_name and (not r["lost_item_name"] or not r["found_item_name"]):
            item_name_errors += 1
        if not lost_other and r["lost_item_name"] is not None: item_name_errors += 1
        if not found_other and r["found_item_name"] is not None: item_name_errors += 1
        for name_col, desc_col in (("lost_item_name", "lost_short_description"), ("found_item_name", "found_short_description")):
            private_name = r[name_col]
            description = (r[desc_col] or "").casefold()
            if private_name and str(private_name).casefold() in description:
                other_name_leaks += 1
            if private_name:
                name_low = str(private_name).casefold()
                if any(term in name_low for term in forbidden_patterns):
                    forbidden_item_name_hits += 1
        if lost_other and found_other:
            other_pairs += 1
            if int(r["lost_category_id"]) != int(r["found_category_id"]): cross_other_pairs += 1
        for desc_col, language_counter in (("lost_short_description", lost_description_languages), ("found_short_description", found_description_languages)):
            val = r[desc_col] or ""
            if any("\u0980" <= ch <= "\u09FF" for ch in val):
                language_counter["bn"] += 1
            else:
                language_counter["en"] += 1
            if not val: missing_description += 1
            if len(val) > 60: long_description += 1
            max_desc = max(max_desc, len(val))
            low = val.lower()
            if any(pat in low for pat in forbidden_patterns):
                secret_text_hits += 1
        if r["item_name_similarity_e5_cosine"] is None and r["text_similarity_e5_cosine"] is None:
            e5_pending += 1
        elif r["item_name_similarity_e5_cosine"] is not None or r["text_similarity_e5_cosine"] is not None:
            e5_unexpected_values += 1

    split_names = list(physical_by_split)
    overlaps = []
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            overlaps.extend(physical_by_split[split_names[i]] & physical_by_split[split_names[j]])
    group_rows = defaultdict(list)
    for r in rows: group_rows[r["lost_item_id"]].append(r)
    group_errors = []
    manifest_by_split = defaultdict(list)
    for m in manifest:
        manifest_by_split[m["split"]].append(m)
    image_mode_quota_errors = 0
    for split_name, split_groups in manifest_by_split.items():
        observed_no_image = sum(int(m["image_modality_available"]) == 0 for m in split_groups)
        expected_no_image = int(round(len(split_groups) * 0.25))
        if observed_no_image != expected_no_image:
            image_mode_quota_errors += 1
    positive_type_mode_quota_errors = 0
    for qid, qrows in group_rows.items():
        expected = 10 if split_map[qid] == "train" else 15
        if len(qrows) != expected or sum(x["label"] for x in qrows) != 1:
            group_errors.append(qid)

    positive_type_by_mode = defaultdict(Counter)
    positive_type_by_split_mode = defaultdict(Counter)
    positive_type_by_split_category_mode = defaultdict(Counter)
    for r in rows:
        if int(r["label"]) == 1:
            mode = "image_present" if int(r["image_modality_available"]) == 1 else "no_image"
            split = split_map[r["lost_item_id"]]
            positive_type_by_mode[mode][r["pair_type"]] += 1
            positive_type_by_split_mode[f"{split}|{mode}"][r["pair_type"]] += 1
            positive_type_by_split_category_mode[f"{split}|{r['lost_category_id']}|{mode}"][r["pair_type"]] += 1

    for split_name in ("train", "validation", "test"):
        for mode_name in ("image_present", "no_image"):
            current = positive_type_by_split_mode.get(f"{split_name}|{mode_name}", Counter())
            total_current = sum(current.values())
            expected_current = allocate_largest_remainder(total_current, (0.50, 0.30, 0.20))
            observed_current = [current.get(name, 0) for name in ("standard_positive", "hard_positive", "weak_positive")]
            if observed_current != expected_current:
                positive_type_mode_quota_errors += 1

    context_summary = {}
    for label_value, label_name in ((1, "positive"), (0, "negative")):
        selected = [r for r in rows if int(r["label"]) == label_value]
        locs = sorted(float(r["location_distance_km"]) for r in selected if r["location_distance_km"] is not None)
        times = sorted(float(r["time_difference_hours"]) for r in selected if r["time_difference_hours"] is not None)
        context_summary[label_name] = {
            "location_distance_median_km": round(locs[len(locs)//2], 4) if locs else None,
            "time_difference_median_hours": round(times[len(times)//2], 4) if times else None,
        }

    audit = {
        "generation_seed": SEED,
        "rows": len(rows), "columns": len(ALL_COLUMNS), "base_columns": len(BASE_COLUMNS), "derived_columns": len(DERIVED_COLUMNS),
        "split_rows": {k: dict(v) for k, v in by_split.items()},
        "pair_type_counts": {k: dict(v) for k, v in by_split_type.items()},
        "positive_pair_type_distribution_by_image_mode": {k: dict(v) for k, v in positive_type_by_mode.items()},
        "positive_pair_type_distribution_by_split_and_image_mode": {k: dict(v) for k, v in positive_type_by_split_mode.items()},
        "positive_pair_type_distribution_by_split_category_and_image_mode": {k: dict(v) for k, v in positive_type_by_split_category_mode.items()},
        "image_mode_counts": {k: dict(v) for k, v in by_split_mode.items()},
        "synthetic_context_medians_by_label": context_summary,
        "split_query_counts": dict(Counter(m["split"] for m in manifest)),
        "category_coverage": {"main_categories": len(set(int(r["lost_category_id"]) for r in rows)),
                              "subcategories": len(set(int(r["lost_subcategory_id"]) for r in rows))},
        "physical_item_id_overlap_across_splits": len(overlaps),
        "category_gate_violations": category_gate_errors,
        "label_physical_identity_violations": label_identity_errors,
        "pair_type_label_violations": pair_type_label_errors,
        "location_time_mask_violations": context_mask_errors,
        "image_missingness_violations": image_null_errors,
        "other_item_name_rule_violations": item_name_errors,
        "other_subcategory_pair_rows": other_pairs,
        "cross_category_other_gate_rows": cross_other_pairs,
        "duplicate_pair_ids": duplicate_pair_ids,
        "duplicate_found_post_ids": duplicate_found_ids,
        "query_groups_with_wrong_candidate_count_or_positive_count": len(group_errors),
        "image_mode_quota_errors": image_mode_quota_errors,
        "positive_pair_type_split_mode_quota_errors": positive_type_mode_quota_errors,
        "missing_short_descriptions": missing_description,
        "descriptions_over_60_chars": long_description,
        "max_description_chars": max_desc,
        "description_secret_term_hits": secret_text_hits,
        "other_item_name_leaks_into_short_description": other_name_leaks,
        "forbidden_terms_in_other_item_name": forbidden_item_name_hits,
        "unique_lost_short_descriptions": len({r["lost_short_description"] for r in rows}),
        "unique_found_short_descriptions": len({r["found_short_description"] for r in rows}),
        "description_length_stats": {
            "lost": {
                "mean_chars": round(sum(len(r["lost_short_description"]) for r in rows) / len(rows), 2),
                "median_chars": sorted(len(r["lost_short_description"]) for r in rows)[len(rows) // 2],
                "max_chars": max(len(r["lost_short_description"]) for r in rows),
            },
            "found": {
                "mean_chars": round(sum(len(r["found_short_description"]) for r in rows) / len(rows), 2),
                "median_chars": sorted(len(r["found_short_description"]) for r in rows)[len(rows) // 2],
                "max_chars": max(len(r["found_short_description"]) for r in rows),
            },
        },
        "lost_description_language_counts": dict(lost_description_languages),
        "found_description_language_counts": dict(found_description_languages),
        "e5_rows_pending": e5_pending,
        "unexpected_precomputed_e5_values": e5_unexpected_values,
        "canonical_v4_1_taxonomy": {"main_categories": len(CATEGORIES), "subcategories": len(SUBCATEGORIES)},
    }
    checks = [
        len(rows) == 582670, len(ALL_COLUMNS) == 29, len(CATEGORIES) == 19, len(SUBCATEGORIES) == 272,
        not overlaps, category_gate_errors == 0, label_identity_errors == 0, pair_type_label_errors == 0,
        image_mode_quota_errors == 0, positive_type_mode_quota_errors == 0,
        context_mask_errors == 0, image_null_errors == 0,
        item_name_errors == 0, duplicate_pair_ids == 0, duplicate_found_ids == 0, not group_errors,
        missing_description == 0, long_description == 0, secret_text_hits == 0, max_desc <= 60,
        cross_other_pairs > 0, other_name_leaks == 0, forbidden_item_name_hits == 0,
        e5_pending == len(rows), e5_unexpected_values == 0,
    ]
    audit["checks_passed"] = all(checks)
    (DATA / "dataset_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if not audit["checks_passed"]:
        raise SystemExit("Dataset integrity audit failed. Do not train this dataset.")


if __name__ == "__main__":
    main()
