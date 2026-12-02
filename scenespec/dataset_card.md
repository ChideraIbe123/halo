# Scene spec dataset (draft, not published)

Made for the White Circle Halo Competition. This card is a draft kept in the private repo; nothing is published.

## Size references

The checker judges whether an object or target has a plausible real-life size against a range per name
(`data/sizes_v3_reviewed.json`). A size must lie inside its range; there is no tolerance.

- These ranges were **reviewed by the participant with Claude's help from general knowledge of object sizes**.
  They are **not measured**.
- The ranges first scraped from the web with Firecrawl, and the sites they came from, are kept beside the reviewed
  ones in `data/sizes_v1_review.csv`. The review found the scraped reading usable for 29 of 78 names.
- Each name carries a confidence mark (high, medium or low). Tasks whose object or target is low confidence are
  scored but left out of the headline number.
- Four names are excluded from v0 by the review: lid, chip, band and stick.

## Known limits of spec v0

- Every object is a box.
- A target is at most 0.30 m across and an object at most 0.30 m long, so large trays, mats, boards, crates, bins,
  boxes, pots, baskets and pans, and long spatulas and ladles, can only be written at the small end of their real
  range.
- Nothing is thinner than 5 mm, which is the thin end of a straw, a chopstick and a fork.
- For cup, mug, glass and jar used as a target, the range is the inner opening (cup 5.5 to 9 cm, mug 7 to 9,
  glass 5.5 to 8.5, jar 5 to 9), a reviewed change of 2026-12-02.
- Two ranges were widened on 2026-12-02 for every method: a bowl is up to 30 cm across (large mixing and serving
  bowls are 28 to 30), and a spoon is up to 6 cm wide (serving spoons, which the length range already allowed).
- A ball is unsupported until the spec has a sphere; no ball is written as a cube.
- The simulated gripper cannot hold a lying rod under about 10 mm wide, so the controller stage gives no verdict
  for pen, pencil, straw and chopstick.

## Training rows

`data/sft_v2.jsonl`: answers that pass every checker stage they can be judged on, up to three per task. Written by
`openai: gpt-6.2-sol`, by `google/gemma-4-26B-A4B-it` with a few-shot prompt, and by that model with our earlier
adapter. `data/sft_v2_verified.jsonl` records which wrote each row (`proposer`) and which stages it was checked on
(`checked_stages`): 1-4, or 1-3 for the 616 pen, pencil, straw and chopstick rows, which the controller stage cannot judge.

## Training rows v3 (built, not yet trained on)

`data/sft_v3.jsonl`: 4,346 rows over 147 object names, at most 60 rows per name. 108 names are new: object names
from DROID task strings, LVIS categories and the YCB object table, each with a size range reviewed by the
participant (`data/sizes_v3_names_reviewed.json`). 2,585 rows use sentences made by swapping a new name into a real
DROID training sentence; `data/sft_v3_verified.jsonl` marks those `synthetic` and records, per row, the proposer,
the stages it was checked on, and the evidence level of the object's size range (sources, one_source,
reviewer_only, ycb_published). Written by `openai: gpt-6.2-sol` and by `google/gemma-4-26B-A4B-it` with a
few-shot prompt or with our earlier adapters. Fifteen names are held out as a second dev set and have no row.
