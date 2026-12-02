"""Scope v0 reads the labels it supports and refuses the rest with a reason."""
import pytest

from scenespec.tasks.parse import parse, require_supported


def test_plain_label_is_read():
    p = parse("Pick up the blue marker from the table and put it in the cup.")
    assert (p.ok, p.object, p.object_phrase, p.target, p.relation) == (True, "marker", "blue marker", "cup", "in")


@pytest.mark.parametrize("text, reason", [
    ("remove the cooking stick from the pot on the left and put it inside the pot on the right", "object_starts_on_or_in_something"),
    ("put the remote on the sofa arm", "target_is_fixture"),
    ("put the cup on the table", "target_is_table"),
    ("put the forks in the bowl", "plural_object"),
    ("put the towel in the basket", "deformable_object"),
    ("put the object in the bowl", "vague_object"),
    ("put the marker in the cup and close the drawer", "target_phrase_not_simple"),
    ("put the glass lid on the pot", "lid_needs_open_rim"),
    ("put the tennis ball in the bowl", "ball_needs_sphere_shape"),
    ("open the drawer", "no_pick_place_form"),
])
def test_unsupported_label_is_refused_with_its_reason(text, reason):
    assert parse(text).reason == reason
    with pytest.raises(ValueError, match=reason):
        require_supported(text)
