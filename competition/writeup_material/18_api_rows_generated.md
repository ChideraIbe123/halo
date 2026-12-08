# One set for the comparison: the 1,000 generated items of seed 20261208 (checker stages 1 to 3)

| system | passed of 1,000 | seen names of 500 | unseen names of 500 |
|---|---|---|---|
| Base Gemma 4 26B, plain prompt | 156 | 110 | 46 |
| Ours: the entry (adapter with the donor vote) | 690 | 452 | 238 |
| Ours: the same adapter alone | 687 | 452 | 235 |
| gpt-6.2-sol, few-shot prompt | 677 | 411 | 266 |
| grok-4.7, few-shot prompt (first answer per task; see DECISIONS.md) | 567 | 346 | 221 |

On unseen names sol passes 266 of 500 and the entry 238 of 500.

Test scenes: written by each listed model for the 1,000 task sentences our generator made with seed 20261208 (half with names from the size table's held-out part). API costs: sol 9.71 dollars, grok 12.68 for the counted answers.
Sources: scenespec/results/modal/m_g8_base.json, m_gate_g8.json, scenespec/results/frontier_sol_fewshot_v1_gen8_scored.json, frontier_grok_fewshot_v1_gen8_scored.json.
