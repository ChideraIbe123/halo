"""Turn a model's reading of one web page into object extents, trusting only what a verbatim quote from the page
supports. Standard library only; nothing here calls a model or the web.

The page reader (a language model) returns, per page:

    {"item_measured": "one stacking ring", "is_the_item_itself": true,
     "measurements": [{"dimension": "diameter", "value": "3 1/2", "quote": "3 1/2 in. diameter", "unit_quote": ""}, ...]}

and this module decides what to keep. It exists because the first extraction pass made five kinds of mistake:

- a millimetre table read as centimetres: the unit is now read by this code from the quote (or from `unit_quote`,
  for a table whose unit is in its heading), never taken from the model;
- inches converted wrongly: the model does no arithmetic, it copies the number as printed and this code converts;
- the size of the plant or tree given for the fruit, or of a set or another item for the thing asked about: the
  reader must say what was measured and whether that is the item itself, and anything else is rejected;
- a diameter repeated into all three extents: a diameter stands for the two extents across, never for the third.
"""
import re

TO_CM = {"mm": 0.1, "cm": 1.0, "m": 100.0, "in": 2.54, "ft": 30.48}
UNIT_WORDS = (("mm", r"mm\b|millimet(?:er|re)s?\b"), ("cm", r"cm\b|centimet(?:er|re)s?\b"), ("in", r"in(?:ch(?:es)?)?\b\.?|[\"”″]"), ("ft", r"ft\b|feet\b|foot\b"),
              ("m", r"m\b|met(?:er|re)s?\b"))
NUMBER = re.compile(r"(?:(\d+)[ -])?(\d+)[/⁄](\d+)|(\d+(?:\.\d+)?)")
DIMENSIONS = ("length", "width", "height", "thickness", "diameter")


class Rejected(ValueError):
    """Why a reading was not kept."""


def _flat(text):
    return re.sub(r"\s+", " ", text or "").strip().lower()


def parse_numbers(printed):
    """The numbers in a value as printed: "12", "2.5", "3 1/2", or a range "10 - 12" / "10 to 12" as two numbers."""
    values = []
    for whole, top, bottom, plain in NUMBER.findall(str(printed)):
        values.append(float(plain) if plain else (float(whole or 0) + float(top) / float(bottom)))
    if not values or len(values) > 2:
        raise Rejected(f"cannot read the value {printed!r}")
    return values


def unit_in(quote):
    """The one length unit a quote names, or None when it names none or several. "in" counts as inches only right
    after a number, so "37 mm in diameter" is millimetres."""
    flat = _flat(quote)
    found = []
    for unit, pattern in UNIT_WORDS:
        strict = r"in(?:ch(?:es)?)\b|inch\b" if unit == "in" else pattern
        if re.search(rf"\d[\s-]*(?:{pattern})", flat) or re.search(rf"(?<![a-z])(?:{strict})", flat):
            found.append(unit)
    if "m" in found and ("mm" in found or "cm" in found):
        found.remove("m")
    return found[0] if len(found) == 1 else None


def unit_after(printed, quote):
    """The unit printed straight after the value in the quote, as in "4.83 inches (12.27 cm)": inches. None if
    no unit follows it."""
    flat, value = _flat(quote), re.escape(_flat(printed))
    for unit, pattern in UNIT_WORDS:
        if re.search(rf"{value}[\s-]*(?:{pattern})", flat):
            return unit
    return None


def measurement_cm(measurement, page_text):
    """(dimension, [low_cm, high_cm]) of one measurement, or Rejected. The quote must be in the page, must hold the
    number as printed, and it (or the unit quote) must name the unit."""
    page, quote, printed = _flat(page_text), _flat(measurement.get("quote")), str(measurement.get("value", "")).strip()
    if measurement.get("dimension") not in DIMENSIONS:
        raise Rejected(f"unknown dimension {measurement.get('dimension')!r}")
    if not quote or quote not in page:
        raise Rejected("quote_not_in_page")
    if _flat(printed) not in quote:
        raise Rejected("value_not_in_quote")
    unit = unit_after(printed, quote) or unit_in(quote)
    if unit is None:
        heading = _flat(measurement.get("unit_quote"))
        if not heading or heading not in page:
            raise Rejected("no_unit_in_quote")
        unit = unit_in(heading)
        if unit is None:
            raise Rejected("no_unit_in_quote")
    values = [round(v * TO_CM[unit], 3) for v in parse_numbers(printed)]
    return measurement["dimension"], [min(values), max(values)]


def page_extents_cm(reading, page_text):
    """{"extents_cm": three sorted [low, high] ranges or None, "known": how many extents the page supports,
    "item_measured", "rejected": [reasons]} for one page's reading."""
    out = dict(item_measured=reading.get("item_measured", ""), extents_cm=None, known=0, rejected=[])
    if reading.get("is_the_item_itself") is not True:
        out["rejected"].append("not_the_item")          # a plant, a tree, a set, a pack, or a different thing
        return out
    kept = {}
    for measurement in reading.get("measurements", []):
        try:
            dimension, span = measurement_cm(measurement, page_text)
        except Rejected as error:
            out["rejected"].append(str(error))
            continue
        kept.setdefault(dimension, span)
    spans = [kept[d] for d in ("length", "width", "height", "thickness") if d in kept]
    if "diameter" in kept:
        # a diameter is the two extents across; it never fills in the third
        spans = [kept["diameter"]] * 2 + [kept[d] for d in ("height", "thickness", "length") if d in kept][:1]
    out["known"] = min(3, len(spans))
    if len(spans) >= 3:
        out["extents_cm"] = sorted(spans[:3], key=lambda span: (span[0] + span[1]) / 2)
    return out
