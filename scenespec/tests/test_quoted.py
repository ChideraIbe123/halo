"""The five extraction faults of the first pass, each as a page the quoted reader must now handle."""
from scenespec.sizes.quoted import page_extents_cm, parse_numbers, unit_in

BOLT = "Hex bolt M8. Dimensions (mm)\n| Thread | Head width | Head height | Length |\n| M8 | 13 | 5.3 | 40 |"


def reading(*measurements, item="the item", itself=True):
    return dict(item_measured=item, is_the_item_itself=itself, measurements=[dict(dimension=d, value=v, quote=q, unit_quote=u) for d, v, q, u in measurements])


def test_millimetre_table_is_not_read_as_centimetres():
    got = page_extents_cm(reading(("width", "13", "| M8 | 13 | 5.3 | 40 |", "Dimensions (mm)"), ("height", "5.3", "| M8 | 13 | 5.3 | 40 |", "Dimensions (mm)"),
                                  ("length", "40", "| M8 | 13 | 5.3 | 40 |", "Dimensions (mm)")), BOLT)
    assert got["extents_cm"] == [[0.53, 0.53], [1.3, 1.3], [4.0, 4.0]]


def test_a_number_without_a_unit_is_refused():
    got = page_extents_cm(reading(("length", "40", "| M8 | 13 | 5.3 | 40 |", "")), BOLT)
    assert got["known"] == 0 and got["rejected"] == ["no_unit_in_quote"]


def test_inches_are_converted_here_including_fractions():
    page = "A medium potato is about 2 1/4 to 3 1/4 inches in diameter and 4 inches long."
    got = page_extents_cm(reading(("diameter", "2 1/4 to 3 1/4", "2 1/4 to 3 1/4 inches in diameter", ""), ("length", "4", "4 inches long", "")), page)
    assert got["extents_cm"] == [[5.715, 8.255], [5.715, 8.255], [10.16, 10.16]]
    assert parse_numbers("3 1/2") == [3.5] and unit_in('3.5"') == "in"


def test_the_plant_is_not_the_fruit():
    page = "Plum trees grow 5 m tall and 4 m wide."
    got = page_extents_cm(reading(("height", "5", "5 m tall", ""), item="plum tree", itself=False), page)
    assert got["extents_cm"] is None and got["rejected"] == ["not_the_item"]


def test_a_diameter_alone_is_two_extents_not_three():
    page = "Round coaster, 10 cm diameter."
    assert page_extents_cm(reading(("diameter", "10", "10 cm diameter", "")), page)["known"] == 2
    page = "Round coaster, 10 cm diameter, 5 mm thick."
    got = page_extents_cm(reading(("diameter", "10", "10 cm diameter", ""), ("thickness", "5", "5 mm thick", "")), page)
    assert got["extents_cm"] == [[0.5, 0.5], [10.0, 10.0], [10.0, 10.0]]


def test_a_quote_that_is_not_on_the_page_is_refused():
    got = page_extents_cm(reading(("length", "19", "19 cm long", "")), "A toothbrush.")
    assert got["rejected"] == ["quote_not_in_page"]


def test_the_unit_next_to_the_number_wins():
    page = "The can is 4.83 inches (12.27 cm) tall and 37 mm in diameter, 25mm thick at the rim."
    got = page_extents_cm(reading(("height", "4.83", "4.83 inches (12.27 cm) tall", ""), ("diameter", "37", "37 mm in diameter", "")), page)
    assert got["extents_cm"] == [[3.7, 3.7], [3.7, 3.7], [12.268, 12.268]]
    assert unit_in("25mm thick") == "mm" and unit_in("| C | 26 | 46 |") is None
