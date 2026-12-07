"""Task sentences for spec v1 from a small grammar, and the parser that reads them back. Standard library only.

Two kinds. A clutter sentence names what is on the table and then gives one task in a v0 form:
    "On the table there are a cup, a spoon and a pen. Put the spoon in the bowl."
A two object sentence gives one task for two objects:
    "put the cup and the spoon in the bowl"   /   "pick up the cup and the spoon and put them in the bowl"
"""
import re

from scenespec.tasks.parse import PICK, PLACE, REL, normalize, parse

LEADS = ("On the table there are {list}.", "The table holds {list}.", "There are {list} on the table.")
LEAD_FORMS = (re.compile(r"^on the table there are (?P<list>.+)$"), re.compile(r"^the table holds (?P<list>.+)$"), re.compile(r"^there are (?P<list>.+) on the table$"))
NAME = r"[a-z0-9' -]+?"
TWO_PLACE = re.compile(rf"^{PLACE} the (?P<a>{NAME}) and the (?P<b>{NAME}) {REL} the (?P<tgt>[a-z0-9' -]+)$")
TWO_PICK = re.compile(rf"^{PICK} the (?P<a>{NAME}) and the (?P<b>{NAME})(?: from the (?:table|counter|desk))?(?:,? and then|,? and|,? then) {PLACE} them {REL} the (?P<tgt>[a-z0-9' -]+)$")
PLACE_WORDS = ("put", "place", "move", "drop", "set", "transfer", "lay", "position", "keep")
PICK_WORDS = ("pick up", "take", "grab", "lift", "get")
JOIN = (" and", " and then", ", then", " then")
FROM = ("", "", " from the table", " from the counter", " from the desk")
RELATION_WORDS = dict(**{"in": ("in", "into", "inside", "inside of")}, on=("on", "onto", "on top of"))


def listing(names):
    """"a cup, a spoon and an apple"."""
    parts = [("an " if n[0] in "aeiou" else "a ") + n for n in names]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def one_task(rng, phrase, target_phrase, relation):
    word = rng.choice(RELATION_WORDS[relation])
    if rng.random() < 0.5:
        return f"{rng.choice(PICK_WORDS)} the {phrase}{rng.choice(FROM)}{rng.choice(JOIN)} {rng.choice(PLACE_WORDS)} it {word} the {target_phrase}"
    return f"{rng.choice(PLACE_WORDS)} the {phrase} {word} the {target_phrase}"


def clutter_sentence(rng, names, task, target_phrase, relation):
    clause = one_task(rng, task, target_phrase, relation)
    return rng.choice(LEADS).format(list=listing(names)) + " " + clause[0].upper() + clause[1:] + "."


def two_sentence(rng, a, b, target_phrase, relation):
    word = rng.choice(RELATION_WORDS[relation])
    if rng.random() < 0.5:
        return f"{rng.choice(PICK_WORDS)} the {a} and the {b}{rng.choice(FROM)}{rng.choice(JOIN)} {rng.choice(PLACE_WORDS)} them {word} the {target_phrase}"
    return f"{rng.choice(PLACE_WORDS)} the {a} and the {b} {word} the {target_phrase}"


def parse_v1(text):
    """dict(ok, kind, objects, task, target_phrase, target, relation) for a v1 sentence; ok False with a reason otherwise."""
    head, dot, rest = (text or "").partition(". ")
    if dot:
        lead = normalize(head)
        m = next((f.match(lead) for f in LEAD_FORMS if f.match(lead)), None)
        if not m:
            return dict(ok=False, reason="no_clutter_lead")
        names = [re.sub(r"^(?:a|an) ", "", p.strip()) for p in re.split(r", | and ", m.group("list"))]
        read = parse(rest)
        if not read.ok:
            return dict(ok=False, reason="task_clause:" + read.reason)
        if not 2 <= len(names) <= 4 or len(set(names)) != len(names) or read.object_phrase not in names:
            return dict(ok=False, reason="bad_object_list")
        return dict(ok=True, kind="clutter", objects=names, task=[read.object_phrase], target_phrase=read.target_phrase, target=read.target, relation=read.relation)
    t = normalize(text)
    m = TWO_PLACE.match(t) or TWO_PICK.match(t)
    if not m:
        return dict(ok=False, reason="no_v1_form")
    reads = [parse(f"put the {m.group(k)} {m.group('rel')} the {m.group('tgt')}") for k in ("a", "b")]
    if not all(r.ok for r in reads):
        return dict(ok=False, reason="task_clause:" + next(r.reason for r in reads if not r.ok))
    if reads[0].object_phrase == reads[1].object_phrase or any(r.object_phrase != m.group(k) for r, k in zip(reads, ("a", "b"))):
        return dict(ok=False, reason="bad_object_pair")
    return dict(ok=True, kind="two", objects=[r.object_phrase for r in reads], task=[r.object_phrase for r in reads], target_phrase=reads[0].target_phrase, target=reads[0].target, relation=reads[0].relation)
