| run | training seconds | dev alone of 257 | dev self-splice | dev donor vote | note |
|---|---|---|---|---|---|
| v11 seed 0, submitted adapter (four donors at the time) |  | 194 | 203 | 213 | 194, 203, 214 with three fast donors (project_logs/MODAL_LOG.md, job m_dev_f) |
| v11 seed 0, retrained from the clean branch (621b63f7), job m_re | 1453.3 | 195 | 203 | 212 | full-strength answers identical: 85 of 257; pass or fail changes alone: 17 |
| v12 seed 0, submitted adapter, eval command on Modal (job m_v12s0) | 3115.9 | 192 | 203 | 213 | scenespec/results/v12_v0.json |
| v12 seed 0, clean rerun from a fresh clone (job m_clean3) |  | 192 | 203 | 213 | full-strength answers identical: 257 of 257 |
| v12 seed 0, retrained from the clean branch (job m_re2) | 3186.9 | 189 | 210 | 221 | full-strength answers identical: 73 of 257; pass or fail changes with the donor vote: 10; scenespec/results/rehearsal_v12_v0.json |

Test scenes: written by each adapter for the 257 dev task sentences.
Source: scenespec/results/generated_1000_v0.json (rehearsal block), scenespec/results/v12_v0.json, project_logs/MODAL_LOG.md
