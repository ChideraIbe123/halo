# Firecrawl log

Track: firecrawl. One entry per scrape or search.

## Running total

| Calls | Credits used | Credits remaining |
|---|---|---|
| 575 | 6,269 | 4,731 (read from the API after the LVIS run, 2026-12-02) |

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

### 2026-12-01, 20:37 to 20:38 CST, `sizes_pilot_v0`, second pass

- Started by: Claude Code, on the participant's go (hard cap 150 credits).
- Feature: the same search with page content. Command: `python -m scenespec.sizes.scrape --queries
  scenespec/data/size_queries_pilot_v0_pass2.json --raw ../firecrawl_raw --max_credits 150`.
- Queries: 10 targeted searches, all checker pool, for pen, toothbrush, doll, lid, book, fork, plush, remote,
  straw and plate. The wording of each is in the queries file.
- Cost: 66 credits, 5 to 7 per search. Balance 10,620 to 10,554.
- What came back: 50 results, 44 with page text. With both passes, 296 pages gave 1,547 candidates.
- Kept: pen (length and diameter from a table of pens), lid (one flask stopper, one tumbler lid), book spine
  thickness, fork width and thickness (one product), remote thickness (two values), plate height (two products).
- Thrown out, with reasons: doll results were packaging box sizes, not the doll; toothbrush results had no overall
  size; plush results were all large plush toys; straw results gave diameters again and no length; test-tube and
  flask-glassware sizes on a lab supplier page returned for "lid".
- State of `scenespec/data/sizes_pilot_v0.json` after this pass: 18 object names and 9 target names have a
  reference. No reference: doll, toothbrush, platform. Still partial: plush (longest dimension only), straw
  (diameter only).
- Downstream use: checker bounds only.

### 2026-12-01, teacher-pool table `sizes_teacher_pilot_v0` (no new credits)

- Built by hand from the first pass's teacher-pool pages: `scenespec/data/sizes_teacher_pilot_v0.json`. One
  typical size for 7 object names and 7 target names, each with its source URLs.
- Domains that supply checker bounds for a held-out object are excluded from this table for every name: amazon,
  ebay, blurb.com, nishienterprise.com, jaxbin.com, chinawood.com, dimensions.com, thehouseland.com,
  hedonist-style.com, glasses-case.cn. That removed the teacher values for block (partly) and duck.
- Nothing usable in the teacher pool for: bottle as an object, lid, marker, pen, duck, basket, flask.
- Downstream use: the lookup baseline (`scenespec/lookup.py`). Not used for training yet.

### 2026-12-01, about 20:50 to 21:05 CST, `sizes_v1`

- Started by: Claude Code, on the participant's go (hard cap 1,200 credits; the script was given 1,190).
- Feature: the same search with page content. Command: `python -m scenespec.sizes.scrape --queries
  scenespec/data/size_queries_v1.json --raw ../firecrawl_raw --max_credits 1190`.
- Names: 79, being the object names with 10 or more labels and the target names with 10 or more labels. The
  search phrase for each is in the queries file. Skipped for having no real-world referent: tool, pack, square,
  cylinder, fruit (objects); pack, platform, gameboard (targets).
- Searches run: 106.
  - 53 checker searches for names not searched before, 10 results each ("<phrase> typical size specifications
    mm"): 710 credits, 13.4 on average, from 9 to 44. Pages that are long documents cost more.
  - 26 second checker searches for the pilot's names, 5 results each ("<phrase> product dimensions length width
    height inches"): 162 credits, 6.2 on average.
  - 27 teacher searches, 3 results each ("<phrase> dimensions length width height cm"): 145 credits.
- Cost: 1,017 credits. Balance 10,554 to 9,537.
- What came back: 741 results, 614 with page text. Raw responses are in `~/Documents/Halo-Competition/firecrawl_raw/`
  (29 MB, outside the repo).
- Problem: the run stopped on `HTTP 429 Too Many Requests` before 26 teacher searches for the least common
  names (brush, pod, pencil, scissors, band, car, jug, orange, apple, tin, animal, carrot, hanger, ladle, bucket,
  lemon, glasses, calculator, sweet, candy, chopstick, tongs, tomato, strawberry, glue, teapot). They have not
  been retried. Every checker search ran.
- Cleaning (`python -m scenespec.sizes.build_reference`): each page gives one reading (a written
  "l x w x h" triple, else a diameter with a length, else an "a x b" pair, else a lone diameter or length). Each
  web domain contributes one value per dimension. A domain's value more than 2.5 times above or below the median
  across domains is dropped as an outlier. The range is the lowest to the highest value kept. National
  storefronts of one retailer count as one domain.
- Frozen output: `scenespec/data/sizes_v1.json` (78 names, with source URLs per name) and the review file
  `scenespec/data/sizes_v1_review.csv`. One name searched gave nothing readable (teapot).
- Confidence: 41 names are `ok` (3 or more domains, and at least 2 for each of the three dimensions). 37 are
  `low_confidence`.
- **Quality warning.** The reading is done by pattern matching and is wrong for many names. Examples: marker,
  spoon and knife have a length in the "middle" column, so the gripper rule wrongly calls them too wide; candy,
  pod, bar, apple and orange picked up packaging or unrelated sizes. `scenespec/data/sizes_v1_flags.json` lists
  32 rows that look wrong to Claude from general knowledge, and the review file carries them in a `suspect`
  column. The flags are pointers for the hand review, not corrections. `sizes_v1` is not used by any result yet.
- Circularity rule on the teacher pool (`scenespec/data/sizes_teacher_v1.json`): of 84 teacher domains over 38
  names, 40 were removed for also bounding the same name and 13 for bounding a held-out object. 13 names are left
  with no teacher source (banana, basket, board, can, chip, container, cube, cup, duck, kettle, lid, mug, spoon).
  25 names keep one or two; only one name keeps three. The rule was not relaxed.
- Licence note: only numbers and source URLs are kept in the repo.
- Downstream use: after the participant's review, checker bounds and the gripper rule for the full split.

### 2026-12-01, about 22:50 to 22:58 CST, `sizes_test_v0` (references for names only the test set needs)

- Started by: Claude Code, on the participant's go (hard cap 700 credits).
- Feature: search with **structured JSON extraction** (`scrapeOptions.formats: [{type: json, prompt, schema}]`).
  The schema asks for item, length, width, height and diameter in centimetres and a source quote. The prompt and
  schema are in `scenespec/data/size_queries_test_v0.json`.
- Command: `python -m scenespec.sizes.scrape --queries scenespec/data/size_queries_test_v0.json --raw
  ../firecrawl_raw --max_credits 668`, after one call made by hand to check the cost.
- Real cost: the first call cost 22 credits for 4 results (balance 9,537 to 9,515), against about 6 for a
  5-result markdown search. All 28 searches: 585 credits. Balance after: 8,952.
- Names: 27 object names and 1 target name (thermocup), of the 40 and 11 without a reference in the test set.
  Not searched, with the reason in the queries file: 13 object names and 10 target names that have no single
  real-world referent, are furniture, or are deformable (fruit, tool, disc, hoop, package, jersey, backrest, ...).
- What came back: 112 pages, 46 of them with three usable sizes. Only 5 names have three or more such sources
  (ring, dispenser, broccoli, saltshaker, nut). No usable source for plum, bread, bear, pliers and teaspoon.
- Output for the blind review: `scenespec/data/sizes_test_v0_sources.csv` (one row per page, with the quote and
  URL) and `scenespec/data/sizes_test_v0_review.csv` (one row per name, empty `corr_*` columns).
- Quality notes from reading the first result only: the extraction is clean per page, but pages often describe
  the wrong thing (a whole stacking toy for "ring", wholesale cases for corn). The review has to decide.
- Blindness: built from the task list and the web only. No model has been run on the test set.
- Downstream use: after review, checker bounds for the frozen test set.

### 2026-12-02. Extraction faults found by the blind review, and the fix (no credits used)

- Faults in the structured extraction of the test names, reported by the participant: millimetre tables read as
  centimetres (bolt, nut); inches converted wrongly (potato); the plant or tree measured instead of the fruit or
  vegetable; a diameter repeated into all three extents (coaster); the wrong item (ring, teaspoon, bear).
- Fix, in code, before any further scrape: `scenespec/sizes/quoted.py`. The page reader must give a verbatim
  quote for every number, say what item was measured and whether it is the item itself. The code checks the
  quote is on the page, reads the unit from the quote (or a quoted table heading), does the conversion itself,
  rejects plants, sets and other items, and treats a diameter as two extents only. Six tests cover the faults
  (`scenespec/tests/test_quoted.py`).
- The same diameter fault is fixed in `build_test_review.py`. That script was not rerun; the reviewed CSV stands.
- No Firecrawl or OpenAI call was made. Balance unchanged: 8,952 credits.

### 2026-12-02, 10:53 to 11:35 CST. References for new training names (name_pool_v3)

- Started by: Claude Code, on the participant's go (up to 2,500 credits; reading up to 15 dollars of OpenAI).
- What: plain `/v2/search` with page text (markdown, main content only), 5 results, two wordings per name:
  "<phrase> dimensions length width height cm" and "<phrase> typical size specifications mm". Queries file
  `scenespec/data/size_queries_v3.json` (314 searches for 157 names). Raw pages are outside the repo in
  `~/Documents/Halo-Competition/firecrawl_raw_v3/`.
- Credits: balance before 8,952, after 6,565. Used 2,387. The run stopped at its cap with 211 of 314 searches done.
  That is 11.3 credits per search. My estimate of 6 to 7 was wrong: it came from the first 21 searches (7.4 each);
  later searches returned more PDFs and long pages, which cost more.
- Coverage: 117 names have at least one search; 40 names have none (the lowest-ranked ones). 43 names show
  `pages_read = 0` in the review file: those 40 and 3 whose pages held no size. 1,055 pages returned, 904 with text.
- Problems: the first run was sequential and slow (2 searches a minute); six parallel copies were refused with
  HTTP 429; three copies with retry and backoff worked. No credits were lost to the 429s.
- Reading: `scenespec/sizes/read_pages.py` sent the parts of 528 pages that hold a number with a length unit to
  `gpt-6.2-sol` (the other 376 pages have none and were not sent). Cost by token count: 1.74 dollars. Each number
  needs a verbatim quote; units and conversion are done by `scenespec/sizes/quoted.py`.
- What the reader kept: 135 pages with three supported sizes; 169 pages rejected as not the item itself (a Dodge
  Charger for "charger", a keyboard for "key"); 24 measurements refused for no unit in the quote.
- One fault found and fixed after the read, at no cost: the unit check refused "37 mm in diameter" (it took "in"
  for inches) and "4.83 inches (12.27 cm)". The unit printed next to the number now wins; a test covers it.
- Result for the review: `scenespec/data/sizes_names_v3_review.csv` (one row per name: proposed ranges, quotes,
  source count, YCB's published size where the name is in Table II, empty `corr_*` columns) and
  `scenespec/data/sizes_names_v3_sources.csv` (one row per page read).
  62 names have at least one source with three sizes (36 have two or more); 37 of them look graspable by the
  middle-size rule and 25 look too wide. 95 names have no three-size source.
- Downstream use: after the participant's review, checker ranges for new training names and for a second,
  held-out dev set.

### 2026-12-02, afternoon. References for LVIS training names (name_pool_v3_lvis)

- Started by: Claude Code, on the participant's instruction (one search per name that passes the sol filter, a
  second only when the first gives no full size, cap 2,000 credits).
- Names: 791 single-word LVIS categories; 277 dropped by the exclusion rule; 514 judged by `gpt-6.2-sol`; 99 kept
  (single solid object, guessed middle size at most 7.5 cm); padlock then dropped because it is in the YCB file.
  98 names searched.
- What: plain `/v2/search`, page text, 5 results. First search "<name> dimensions length width height cm" for all
  98; second search "<name> typical size specifications mm" for the 64 names with no three-size page after the
  first. Queries file `scenespec/data/size_queries_v3_lvis.json`. Raw pages outside the repo in
  `~/Documents/Halo-Competition/firecrawl_raw_v3_lvis/`.
- Credits: before 6,565, after the first pass 5,764 (801 used, 8.2 per search), after the second 4,731 (1,033 used,
  16.1 per search). Total 1,834 of the 2,000 cap. 162 searches.
- Reading: 423 pages sent to the quote-checked reader, 1.41 dollars by token count. 89 pages have three supported
  sizes; 205 were rejected as not the item itself.
- Result for the review: `scenespec/data/sizes_names_v3_lvis_review.csv` and `..._lvis_sources.csv`. 45 names have
  at least one three-size source (20 have two or more), 32 have partial sizes only, 21 have nothing. Sol's guessed
  sizes are in their own column, marked as a guess.
- Downstream use: after review, references for training-only names.

### 2026-12-03, afternoon. Web size table, step 1: vocabulary and pilot on the 146 training names

- Started by: Claude Code, on the participant's instruction (cap 600 credits for the pilot; OpenAI reported).
- Goal: a public table of real object sizes that the system looks up at answer time as a fourth voter.
- Vocabulary, chosen blind (`scenespec/sizes/web_vocab.py`, `scenespec/data/web_size_vocab_v0.json`): every name
  in LVIS v1 (1,198), THINGS (1,823) and the Open Images boxable classes (601), 2,479 distinct names, through the
  graspable filter of the LVIS list (`gpt-6.2-sol`: a single solid object whose guessed middle extent is at most
  7.5 cm). 517 names pass (LVIS 259, THINGS 413, Open Images 83; 404 one-word names; 450 distinct last words).
  Dev, dev2 and test names were neither used nor removed. OpenAI: 1.49 dollars by token count.
- Pilot (`scenespec/sizes/web_table_pilot.py`, `scenespec/data/web_size_pilot_v0.json`), the 146 names of v3u,
  query "<name> dimensions length width height cm". Raw responses outside the repo in
  `~/Documents/Halo-Competition/firecrawl_raw_web_pilot/`.
  - One test call: `/v2/search`, 10 results, no page text: 2 credits (balance 4,731 to 4,729).
  - Pass 1, snippets: 146 searches without page text, 292 credits (2 each). The quote-checked reader saw each
    result's title and snippet where it holds a number with a length unit: 629 of 1,460. Reading 1.37 dollars.
    68 names got at least one source with three sizes; 30 of the 68 medians lie inside the reviewed range.
  - Pass 2, pages: for the 78 names without a size, the top two result pages scraped with `/v2/scrape`: 155
    planned, 122 fetched (the rest refused or failed, facebook among them), 128 credits. 63 pages held a size-like
    number and were read, 0.21 dollars. 4 more names got a size, 2 of them inside the range.
  - Total: 422 credits (balance 4,731 to 4,309), 2.9 per name. OpenAI reading 1.58 dollars, 0.011 per name.
- Result: coverage 72 of 146 names (49.3 percent). Inside the reviewed range on all three extents: 32 of 72
  (44.4 percent). With two or more sources: 18 of 34; with one source: 14 of 38. Of the 40 outside, 36 have an
  extent above its range and 8 one below: pages describe another sense or a bigger variant (a concrete block for
  "block", a storage pod for "pod", a chef's knife's handle height for "knife") or mix units ("hamburger").
- Estimate for the full vocabulary of 517 names at the pilot's rates: about 1,500 credits (1,034 for searches,
  about 450 for pages) and about 5.60 dollars of OpenAI reading. Not run. Stopped here as instructed.

### 2026-12-03, evening. Evidence pages for the fresh set and the v10 hand-check sample

- Started by: Claude Code, on the participant's instruction (cap 2,200 credits for the block).
- Fresh set, 40 held-out names: about 337 credits (balance 4,309 to 3,972). 22 names have three pages stating a
  size; 65 pages were rejected by the reader as a different thing with the same name.
- Hand-check sample of the v10 labels, 60 names: 546 credits. 30 names have a three-size page; the web median is
  inside the label's range for 5 of them.
- Total 883 credits. Balance 3,426. Raw pages outside the repo in `~/Documents/Halo-Competition/broad_v10/`.

### 2026-12-04. Held-out set v1 evidence: not started

- No Firecrawl call was made. The page reader needs the OpenAI key, which is rejected (401 token_invalidated).
  Balance read: 3,426 credits. Plan when the key works: evidence only for names kept by the agreement rule,
  `--max_credits 1400` (the fresh set cost about 8.4 credits per name).

### 2026-12-04. Held-out set v1 evidence

- Started by Claude Code within the participant's cap for this block (2,000 credits; 1,400 set for this part).
- `scenespec.sizes.fresh_refs` on the names kept by the agreement rule: one search per name (2 credits), then up
  to ten scrapes. Pilot on 10 names: 108 credits (10.8 a name), so all 187 would need about 2,020. Run for as many
  names as fit, in a seeded random order: 154 names searched, 1,031 pages scraped, 33 names not searched.
- Credits: 3,426 before, 2,003 after, 1,423 used. That is 23 over the 1,400 set for this part: the script counts
  one credit per scrape as a guess, and five processes ran side by side with split caps.
- Problems: the first pilot stopped its page reader early because the dollar cap was set on the budget line that
  already held the reference calls; rerun on its own line from the cached pages. Firecrawl answered slowly (about
  1.5 names a minute).
- Result: 52 names with at least one page stating three sizes, 48 with a partial page only, 54 with none; 341
  pages were about a different thing. Raw pages and readings are outside the repo
  (`~/Documents/Halo-Competition/heldout_v1/pages`).
