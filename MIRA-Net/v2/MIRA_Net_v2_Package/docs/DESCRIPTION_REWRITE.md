# MIRA-Net v2 — Short Description Rewrite Report

## Scope
Both `lost_short_description` and `found_short_description` were rewritten for the entire 582,670-row Dataset. All other 27 columns were preserved exactly. The rewrite follows the earlier MIRA-Net v1 CSV's concise, item-centred Lost/Found post style and the user's approved 50-pair preview.

## Post-level consistency
- Lost posts: 50,667 unique `lost_item_id` values, each assigned one stable Lost description.
- Found posts: 582,670 unique `found_item_id` values, each assigned one stable Found description.
- Text selection is independent of `label` and `pair_type`; descriptions are not made easier or harder based on the target label.

## Style
The text includes short first-person Lost wording, direct questions, simple noun-led phrases, and ordinary Found notices. Bengali, English and natural code-switched forms are used. The language proportions approximately follow the earlier CSV.

Examples:
- Lost: `আমার পেনড্রাইভটা কোথায়?`
- Lost: `Can't find my bank passbook`
- Lost: `কেউ কি আমার car key দেখেছেন?`
- Found: `একটি গ্লুকোমিটার কুড়িয়ে পেয়েছি`
- Found: `Someone left a puzzle here`
- Found: `Found: house key`

## Privacy constraints
No brand, model number, color, material, scratch, sticker, damage, serial number, Secret Detail prompt/answer, Finder follow-up content, or private Other Item Name is copied into Short Description. `Other` descriptions remain generic so that private Item Name information is not exposed.

## Audit summary
- Dataset: 582,670 rows × 29 columns.
- Unique Lost descriptions: 24,097 / 50,667.
- Unique Found descriptions: 43,495 / 582,670.
- Maximum description length: 58 Lost / 60 Found characters.
- Lost post consistency: PASS.
- Found post consistency: PASS.
- Private Other Item Name leaks: 0.
- E5 derived columns remain blank.
- Both E5-derived columns remain blank for later E5 feature generation.

## Research transparency
These are synthetic descriptions written to resemble concise everyday Lost/Found posts. They are not human-authored records, and no guarantee is made that every sentence is indistinguishable from human writing. The dataset and research paper must disclose the synthetic text generation method.
