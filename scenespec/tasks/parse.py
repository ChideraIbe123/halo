"""Rule-based reading of a robot task label into (object, target, relation).

Scope v0: tabletop pick and place of ONE object into or onto ONE container or surface. Everything else is
rejected with a reason. Standard library only: the official eval and the template baseline both import this.

    parse("Pick up the blue marker from the table and put it in the cup")
    -> Parsed(ok=True, object_phrase="blue marker", object="marker", target_phrase="cup", target="cup",
              relation="in", reason="")
"""
import re
from dataclasses import dataclass

DET = r"(?:the|a|an|one)"
PLACE = r"(?:put|place|move|drop|set|insert|keep|transfer|throw|toss|lay|position)"
PICK = r"(?:pick up|pick|take|get|grab|lift|remove)"
REL = r"(?P<rel>inside of|inside|into|in|on top of|onto|on)"
SRC = r"(?: (?:from|off of|off|out of|out|in|on|inside)(?: of)? " + DET + r" (?P<src>[a-z0-9' -]+?))?"

FORM_PLACE = re.compile(rf"^{PLACE} {DET} (?P<obj>[a-z0-9' -]+?) {REL} {DET} (?P<tgt>[a-z0-9' -]+)$")
FORM_PICK_PLACE = re.compile(
    rf"^{PICK} {DET} (?P<obj>[a-z0-9' -]+?)(?: up)?{SRC}(?:,? and then|,? and|,? then|,) {PLACE}(?: it)?(?: back)? {REL} {DET} (?P<tgt>[a-z0-9' -]+)$"
)

RELATION = {"inside of": "in", "inside": "in", "into": "in", "in": "in", "on top of": "on", "onto": "on", "on": "on"}

# Trailing "where it is" words that say nothing about what the thing is.
LOCATIVE = re.compile(r" (?:on|at|to|in) the (?:far |top |bottom |front |back )?(?:left|right|middle|centre|center|table|counter|countertop|desk)(?: side)?$")
# Words that mean the phrase holds more than one thing or one step.
BAD_WORDS = {"and", "then", "to", "from", "with", "while", "next", "near", "beside", "behind", "under", "between", "of", "in", "on", "into", "onto", "inside", "it", "them", "that", "which", "up", "down", "off", "out", "outside", "above", "below", "over", "around", "towards", "toward", "by", "at", "after", "before", "without"}

SPELLING = {"folk": "fork", "bowel": "bowl", "plushy": "plush", "plushie": "plush", "sharpie": "marker", "remote control": "remote", "glue stick": "gluestick", "trash can": "trashcan", "garbage can": "trashcan", "mug cup": "mug", "teddy bear": "teddy", "bell pepper": "pepper"}
SINGULAR_S = {"scissors", "pliers", "tongs", "sunglasses", "glasses", "headphones", "tweezers", "lens", "canvas", "asparagus", "cactus", "octopus", "bus", "citrus", "hummus", "swiss", "chips"}
# toy / block / container / fruit are NOT vague: they are category names a label really uses.
VAGUE = {"object", "item", "thing", "stuff", "contents", "something", "one", "piece"}
DEFORMABLE = {"cloth", "towel", "rag", "napkin", "tissue", "paper", "serviette", "blanket", "clothes", "clothing", "shirt", "t-shirt", "sock", "glove", "pants", "trousers", "shorts", "jeans", "rope", "cable", "cord", "wire", "string", "bag", "sachet", "packet", "wrapper", "pillow", "cushion", "sheet", "scarf", "hat", "cap", "sweater", "jacket", "dress", "ribbon", "lace", "shoelace", "foil", "wipe", "duster", "handkerchief", "tablecloth", "washcloth", "dishcloth", "fabric", "curtain", "mask", "bib", "apron", "mitt", "mitten", "beanie", "hoodie", "top", "bra", "underwear", "belt", "tie", "plastic", "nylon", "polythene"}
FIXTURE = {"arm", "drawer", "cabinet", "cupboard", "fridge", "refrigerator", "freezer", "microwave", "oven", "sink", "shelf", "rack", "dishwasher", "washer", "machine", "sofa", "couch", "bed", "chair", "floor", "stove", "toaster", "drainer", "hook", "railing", "rail", "wall", "door", "window", "windowsill", "stool", "bench", "ottoman", "carpet", "rug", "ground", "dryer", "burner", "hob", "cooker", "trash", "trashcan", "dustbin", "wardrobe", "closet", "locker", "hanger", "stand", "holder", "dispenser", "printer", "laptop", "keyboard", "tap", "faucet", "basin", "bathtub", "tub", "toilet", "seat", "armrest", "cushion", "pillow", "mattress", "nightstand", "dresser", "bookshelf", "compartment", "slot", "hole", "socket", "outlet", "airfryer", "fryer", "grill", "griddle", "island", "ledge", "sill", "step", "stair", "stairs", "podium", "stovetop", "dishrack", "maker", "backpack"}
# Directions and arrangements a label uses after "in" / "on" that are not a thing to put something in or on.
NOT_A_THING = {"left", "right", "upright", "position", "back", "forward", "forwards", "backward", "backwards", "sideways", "slightly", "front", "middle", "center", "centre", "side", "top", "bottom", "edge", "corner", "rest", "place", "spot", "way", "air", "stack", "tower", "pile", "row", "line", "opening", "order", "properly", "too", "directly", "bottom-down", "upside-down", "correctly", "carefully", "gently", "set", "above", "below"}
# Objects scope v0 leaves out, with the reason reported. A lid goes on an open rim and a ball is a sphere; v0 can
# build neither, and a ball is not written as a cube.
EXCLUDED_OBJECTS = {"lid": "lid_needs_open_rim", "ball": "ball_needs_sphere_shape"}
TABLE = {"table", "counter", "countertop", "desk", "tabletop", "worktop", "surface"}


@dataclass(frozen=True)
class Parsed:
    ok: bool
    reason: str = ""
    object_phrase: str = ""
    object: str = ""
    target_phrase: str = ""
    target: str = ""
    relation: str = ""
    form: str = ""
    source: str = ""


def normalize(text):
    """Lowercase, one space between words, no trailing full stop."""
    return re.sub(r"\s+", " ", (text or "").lower()).strip().rstrip(". ").strip()


def head_noun(phrase):
    """The word a phrase is about: its last word, after known spellings and two-word names are folded."""
    for many, one in SPELLING.items():
        if phrase == many or phrase.endswith(" " + many):
            return one
    return phrase.split()[-1]


def is_plural(noun):
    return noun.endswith("s") and not noun.endswith("ss") and noun not in SINGULAR_S


def _clean(phrase):
    previous = None
    while previous != phrase:
        previous, phrase = phrase, LOCATIVE.sub("", phrase)
    return phrase.strip()


def require_supported(text):
    """The parsed label, or ValueError naming why scope v0 cannot express it. Nothing downstream may rewrite an
    unsupported task into a supported one."""
    parsed = parse(text)
    if not parsed.ok:
        raise ValueError(f"task is outside scope v0 ({parsed.reason}): {text!r}")
    return parsed


def parse(text):
    """Read one task label. `ok` is False with a `reason` when the label is outside scope v0."""
    t = normalize(text)
    m, form = FORM_PLACE.match(t), "place"
    if not m:
        m, form = FORM_PICK_PLACE.match(t), "pick_place"
    if not m:
        return Parsed(False, "no_pick_place_form")
    obj, tgt = _clean(m.group("obj")), _clean(m.group("tgt"))
    if not obj or not tgt:
        return Parsed(False, "empty_phrase")
    if set(obj.split()) & BAD_WORDS:
        return Parsed(False, "object_phrase_not_simple")
    if set(tgt.split()) & BAD_WORDS:
        return Parsed(False, "target_phrase_not_simple")
    o, g = head_noun(obj), head_noun(tgt)
    rel = RELATION[m.group("rel")]
    src = _clean(m.groupdict().get("src") or "")
    fields = dict(object_phrase=obj, object=o, target_phrase=tgt, target=g, relation=rel, form=form, source=src)
    if src and head_noun(src) not in TABLE | NOT_A_THING:
        # the object starts in or on another thing; scope v0 starts every object on the table
        return Parsed(False, "object_starts_on_or_in_something", **fields)
    if o in EXCLUDED_OBJECTS:
        return Parsed(False, EXCLUDED_OBJECTS[o], **fields)
    if o in VAGUE:
        return Parsed(False, "vague_object", **fields)
    if g in VAGUE:
        return Parsed(False, "vague_target", **fields)
    if o in NOT_A_THING | TABLE:
        return Parsed(False, "object_not_a_thing", **fields)
    if is_plural(o):
        return Parsed(False, "plural_object", **fields)
    if is_plural(g):
        return Parsed(False, "plural_target", **fields)
    if o in DEFORMABLE:
        return Parsed(False, "deformable_object", **fields)
    if g in NOT_A_THING:
        return Parsed(False, "target_not_a_thing", **fields)
    if g in TABLE:
        return Parsed(False, "target_is_table", **fields)
    if g in FIXTURE:
        return Parsed(False, "target_is_fixture", **fields)
    if g in DEFORMABLE:
        return Parsed(False, "deformable_target", **fields)
    if o == g:
        return Parsed(False, "object_equals_target", **fields)
    return Parsed(True, "", **fields)
