# Firecrawl log

Track: firecrawl. One entry per scrape or search.

## Running total

| Calls | Credits used | Credits remaining |
|---|---|---|
| 58 | 380 | 10,620 (read from the API after the run, 2026-12-01) |

## Role

Scrape real dimensions for the object names in the task labels. The values are frozen into the dataset so the
eval needs no Firecrawl key, and every value keeps its source URL and a licence note.

Sources are split into two pools by web domain, and a domain is in one pool only (see DECISIONS.md, 2026-12-01,
"No circularity in the plausibility rule"):

- **teacher pool**: may feed training targets.
- **checker pool**: feeds the checker's size bounds only. For held-out objects, bounds come only from this pool.

Object names to cover come from `scenespec/data/split_v0.json`. Only the 20 pilot tasks' names are scraped so far.

## Entries

### 2026-12-01, 20:19 to about 20:33 CST, `sizes_pilot_v0`

- Started by: Claude Code, on the participant's go (hard cap 600 credits).
- Feature: search with page content (`POST /v2/search`, `limit: 5`, `scrapeOptions: {formats: [markdown],
  onlyMainContent: true}`). No extract mode.
- Script and command: `python -m scenespec.sizes.scrape --queries scenespec/data/size_queries_pilot_v0.json
  --raw ../firecrawl_raw --max_credits 590`, with the key read from the environment.
- Queries: 29 names (20 pilot objects, 9 pilot targets), two searches each. Teacher pool wording:
  "<phrase> dimensions length width height cm". Checker pool wording: "<phrase> typical size specifications mm".
  The phrases are in the queries file. The very first call used a slightly different teacher wording for "fork"
  ("dinner fork dimensions length width cm") and was kept as that name's teacher search.
- Real cost per call: the first call cost 6 credits (balance 11,000 to 10,994). Over all 58 searches the cost
  was 5 to 11 credits each, 380 in total, about 6.6 per search. Balance after: 10,620.
- What came back: 290 results, 251 of them with page text.
- Cleaning (`python -m scenespec.sizes.extract`): 50 teacher-pool pages were dropped because the checker pool
  returned the same domain for that name. 240 pages were searched for dimension patterns, giving 1,252
  candidates. I read the checker-pool candidates and kept values by hand.
- Kept: references for 16 object names and 9 target names, from 43 source pages, in
  `scenespec/data/sizes_pilot_v0.json`. Each entry lists its source URLs.
- Thrown out, with reasons:
  - doll: results were dollhouse scale tables. No size.
  - lid: results were about flask manufacturing. No lid size.
  - pen: results gave refill lengths, not pen sizes.
  - toothbrush: results gave brush head sizes only.
  - "sauce bottle" label-size tables (label dimensions, not bottles); carton and case-pack sizes for cups;
    battery sizes on a remote-control page; a 10 inch plush duck for "rubber duck".
  - platform was not searched: "silver platform" names no real product.
- Partial references (a dimension left unchecked because no value was found): book thickness, fork width and
  thickness, plush (longest dimension only), remote thickness, straw length, plate thickness.
- Weak references to know about: marker, sauce bottle and remote each rest on one product. "ball" is a tennis
  ball and "stick" a craft stick because the labels say no more; "toy" uses rubber duck listings because the
  pilot label is a rubber duck toy.
- Licence note: only numbers and source URLs are kept. No page text is in the repo. The raw responses are in
  `~/Documents/Halo-Competition/firecrawl_raw/` (4.4 MB, outside the repo). Sources include retailer listings
  (ebay.com, amazon.com), manufacturer and trade pages, dimensions.com and Wikipedia (CC BY-SA). Dimensions are
  facts; each site's terms have not been reviewed one by one.
- Downstream use: checker bounds only (stage 2 `object_size_plausible` and `target_size_plausible`, with a 20
  percent tolerance). The teacher-pool pages have not been used for anything yet.
- Problems: generic searches gave no usable size for 4 of 20 objects and only partial sizes for 6 more. A second,
  targeted pass (scraping pages known to carry full dimensions) is the fix, and needs a new go.
- Not yet enforced: the domain split is per name. `ebay.com` and `amazon.com` supply checker bounds for "toy" and
  "duck"; before any teacher-pool value is used, those domains must be excluded from the teacher pool globally.
