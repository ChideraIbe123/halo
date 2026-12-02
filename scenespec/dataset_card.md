# Scene spec dataset (draft, not published)

Made for the White Circle Halo Competition. This card is a draft kept in the private repo; nothing is published.

## Size references

The checker judges whether an object or target has a plausible real-life size against a range per name
(`data/sizes_v1_reviewed.json`).

- These ranges were **reviewed by the participant with Claude's help from general knowledge of object sizes**.
  They are **not measured**.
- The ranges first scraped from the web with Firecrawl, and the sites they came from, are kept beside the reviewed
  ones in `data/sizes_v1_review.csv`. The review found the scraped reading usable for 29 of 78 names.
- Each name carries a confidence mark (high, medium or low). Tasks whose object or target is low confidence are
  scored but left out of the headline number.
- Four names are excluded from v0 by the review: lid, chip, band and stick.

## Known limits of spec v0

- Every object is a box. A ball is a cube of its diameter.
- A target is at most 0.30 m across and an object at most 0.30 m long, so large trays, mats, boards, crates, bins,
  boxes, pots, baskets and pans, and long spatulas and ladles, can only be written at the small end of their real
  range.
- Nothing is thinner than 5 mm, which is the thin end of a straw, a chopstick and a fork.
