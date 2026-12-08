"""The yield comparison's table for the writeup folder and its block for the result file (no simulator, no model).

    python scenespec/policy/yield_table.py <scratch folder with policy/yield_rows.json, the two checks.json, yield_training.json and scale/pack/scenes.jsonl>
"""
import collections
import csv
import json
import sys

S = sys.argv[1]
rows = json.load(open(S + '/policy/yield_rows.json'))
by = {json.loads(l)['id']: json.loads(l) for l in open(S + '/scale/pack/scenes.jsonl')}
ids = [json.loads(l)['id'] for l in open('scenespec/policy/yield_tasks_v0.jsonl')]


def counts(checks):
    out = {k: sum(r[k] is True for r in checks) for k in ('stage1', 'reference_free_geometry', 'stage3', 'verified', 'stage4')}
    out['stage4_judged'] = sum(r['stage4'] is not None for r in checks)
    return out


OURS = 'our model (v11 seed 0 adapter, fast donors; the scale run)'
ch = {'base Gemma, plain prompt': json.load(open(S + '/policy/yield_plain/checks.json')), 'base Gemma, few-shot prompt': json.load(open(S + '/policy/yield_few/checks.json')), OURS: [by[i] for i in ids]}
key = {'base Gemma, plain prompt': 'base_plain', 'base Gemma, few-shot prompt': 'base_fewshot', OURS: 'ours'}
tr = json.load(open(S + '/policy/yield_weights2/yield_training.json'))
tr['ours'] = {'recordings': 1773, 'pairs': 284599, 'seconds': 49.6}
out = {"note": "Yield comparison (information only, no rule): the same 2,000 task sentences answered once by each system; a usable recording is an answer that passes stage 1, the stage 2 checks that need no size reference, stage 3, and the scripted controller (stage 4). The reference-free checks do not test whether a size is real. One policy per pile (same network and settings, seed 0), tested once on test set one, whose scenes were written by our model.", "sentences": 2000, "systems": {}}
for name, c in ch.items():
    mine = [r for r in rows if r['policy'] == key[name]]
    out["systems"][name] = dict(checks=counts(c), usable_recordings=tr[key[name]]['recordings'], pairs_after_idle_frames_are_left_out=tr[key[name]]['pairs'],
                                test_set_one=dict(passed=sum(r['success'] for r in mine), of=len(mine), percent=round(100 * sum(r['success'] for r in mine) / len(mine), 1)),
                                failed_checks=dict(collections.Counter(f for r in mine for f in r['failed'])))
out["generation"] = dict(job="p_y", gpu="H100", seconds=3067.8, plain_generate_s=899.7, fewshot_generate_s=2094.0)
json.dump(out, open(S + '/policy/yield.json', 'w'), indent=1)
hdr = ["system", "sentences", "usable recordings", "policy success on test set one (scenes our model laid out), percent", "passed of 500"]
lines = [[n, 2000, v['usable_recordings'], v['test_set_one']['percent'], v['test_set_one']['passed']] for n, v in out['systems'].items()]
with open('competition/writeup_material/10_policy_yield.csv', 'w', newline='') as f:
    csv.writer(f).writerows([hdr] + lines)
text = ["The policy numbers here were measured on scenes our model laid out; not a scaling result. The comparison to quote is in 17_policy_retest.md.", "", "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + ["| " + " | ".join(str(x) for x in l) + " |" for l in lines]
text += ["", 'Withdrawn (2026-12-07): the earlier claim that the scenes our model writes train a usable policy. These numbers were measured on scenes our model laid out; the neutral tests are the ones that count.']
text += ["", "Usable recording: the answer passes stage 1, the stage 2 checks that need no size reference and stage 3, and the scripted controller does the task. Test set one was written by our model. Information only.", "Where the test scenes came from: test set one is 500 scale-run scenes written by our own model (the v11 adapter with the fast donors) in which the scripted controller succeeded. That favours the policy trained on our model's pile; the neutral test (14_policy_neutral.md), on scenes no model wrote, is the comparison that counts.", "Source: scenespec/results/policy_v0.json, under `more` (scenespec/policy/yield_table.py)."]
open('competition/writeup_material/10_policy_yield.md', 'w').write("\n".join(text) + "\n")
print(json.dumps({n: (v['checks'], v['usable_recordings'], v['test_set_one']) for n, v in out['systems'].items()}))
