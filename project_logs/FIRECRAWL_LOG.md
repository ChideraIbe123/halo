# Firecrawl log

Track: firecrawl. One entry per scrape or search.

## Running total

| Calls | Credits used | Credits remaining |
|---|---|---|
| 0 | 0 | 11,000 (participant's figure, 2026-12-01, not checked against the account) |

## Planned role (nothing run yet)

Scrape real dimensions for the object names in the task labels. The values are frozen into the dataset so the
eval needs no Firecrawl key, and every value keeps its source URL and a licence note.

Sources are split into two pools by URL, and a URL is in one pool only (see DECISIONS.md, 2026-12-01,
"No circularity in the plausibility rule"):

- **teacher pool**: may feed training targets.
- **checker pool**: feeds the checker's size bounds only. For held-out objects, bounds come only from this pool.

Object names to cover come from `scenespec/data/split_v0.json`: 291 distinct object names, 57 of them held out.

## Entries

None yet.
