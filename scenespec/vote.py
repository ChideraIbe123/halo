"""The size vote: an inference wrapper around the tuned adapter that uses no size reference. Standard library only.

For a task whose object name the main adapter did not train on, three answers vote on the object size: the main
adapter's, the base model's with the few-shot prompt, and a second adapter's. Each size is sorted and the median
is taken per extent (two readable sizes: their geometric mean; one: that one). The voted size is put into an
answer rank for rank on that answer's own axes. The first of the main, second-adapter and few-shot answers that,
with the voted size, passes every check that needs no size reference is returned; if none does, or the name is a
training name, the main adapter's plain answer is returned.
"""
import json
import math

from scenespec.geometry import check_geometry
from scenespec.spec import SpecError, dump_spec, parse_spec

SIZE_CHECKS = ("object_size_plausible", "target_size_plausible")


def read_size(text):
    """The sorted object size an answer wrote, or None. Lenient: the answer need not pass stage 1 as a whole."""
    try:
        size = json.loads(text)["object"]["size_m"]
        ok = len(size) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 and math.isfinite(v) for v in size)
    except (ValueError, TypeError, KeyError, IndexError):
        return None
    return sorted(float(v) for v in size) if ok else None


def vote(sizes):
    """Per sorted extent, over the readable sizes: the median of an odd number, the geometric mean of the two middle
    values of an even number, the single one, or None."""
    readable = [s for s in sizes if s]
    if not readable:
        return None
    if len(readable) == 1:
        return readable[0]
    out = []
    for k in range(3):
        values = sorted(s[k] for s in readable)
        middle = len(values) // 2
        out.append(values[middle] if len(values) % 2 else round(math.sqrt(values[middle - 1] * values[middle]), 4))
    return out


def put_in(text, voted):
    """The answer with the voted size, rank for rank on its own axes, as JSON text; None when the answer is unreadable."""
    try:
        spec = json.loads(dump_spec(parse_spec(text)))
    except SpecError:
        return None
    order = sorted(range(3), key=lambda k: (spec["object"]["size_m"][k], k))
    for rank, k in enumerate(order):
        spec["object"]["size_m"][k] = voted[rank]
    return json.dumps(spec)


def passes_reference_free(text, contract, sim=None):
    """Stage 1, every stage 2 check except the two size-plausibility checks, and stage 3 when `sim` is given
    (`sim(spec, relation)` returns ({check: bool}, detail))."""
    try:
        spec = parse_spec(text or "")
    except SpecError:
        return False
    checks = check_geometry(spec, contract, {"objects": {}, "targets": {}})      # empty references: no size reference is read
    if not all(value is True for name, value in checks.items() if name not in SIZE_CHECKS):
        return False
    return sim is None or all(sim(spec, contract.relation)[0].values())


def choose(hosts, voters, contract, sim=None):
    """(answer text, step) for one task. `hosts` are the answers tried in order, the main adapter's first; `voters`
    the answers whose sizes vote. Step 1 to len(hosts): that host's answer with the voted size; 0: the plain main
    answer, because nothing voted or nothing passed."""
    voted = vote([read_size(text) for text in voters])
    if voted:
        for step, text in enumerate(hosts, 1):
            proposal = put_in(text, voted)
            if proposal and passes_reference_free(proposal, contract, sim):
                return proposal, step
    return hosts[0], 0


def choose_self_splice(main, donor, contract, sim=None):
    """(answer text, step) for the self-splice: `main` is the adapter's answer at full strength, `donor` the same
    adapter's answer at reduced strength. Step 1: the donor's object size in the main scene, rank for rank, if it
    passes the reference-free check; 2: the donor's answer as written if that passes; 0: the main answer."""
    try:
        size = sorted(parse_spec(donor).object.size_m)
    except SpecError:
        size = None
    proposal = put_in(main, size) if size else None
    if proposal and passes_reference_free(proposal, contract, sim):
        return proposal, 1
    if passes_reference_free(donor, contract, sim):
        return donor, 2
    return main, 0


def choose_donor_vote(main, half, sizes, contract, sim=None):
    """(answer text, step) for the donor vote: `sizes` are the sorted object sizes of the donors that finished (None
    for one that did not). Step 1: the voted size in the main scene, rank for rank, if it passes the reference-free
    check; 2: the reduced-strength answer `half` as written if that passes; 0: the main answer."""
    voted = vote(sizes)
    proposal = put_in(main, voted) if voted else None
    if proposal and passes_reference_free(proposal, contract, sim):
        return proposal, 1
    if passes_reference_free(half, contract, sim):
        return half, 2
    return main, 0
