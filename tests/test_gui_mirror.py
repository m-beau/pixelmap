"""Tests for the mirrored copy of a panel (pixelmap.gui.mirror).

The atlas explorer shows a copy of the probe-placement controls; these check
what makes it safe to use either: the copy is built like the original, and
the two stay in step, whichever is changed.
"""

from __future__ import annotations

import panel as pn
import pytest

from pixelmap.gui.mirror import mirror


class _Panel:
    """A small panel of the kinds of things the anatomy panel is made of."""

    def __init__(self):
        self.mode = pn.widgets.RadioButtonGroup(
            name="Coordinate entry", options=["Tip", "Insertion"], value="Tip")
        self.tip = pn.widgets.FloatInput(name="Tip AP (µm)", value=10.0, step=10.0,
                                         sizing_mode="stretch_width", margin=(5, 2))
        self.entry = pn.widgets.FloatInput(name="Entry AP (µm)", value=None, disabled=True)
        self.toggle = pn.widgets.Checkbox(name="Relative to bregma", value=True)
        self.hint = pn.widgets.TooltipIcon(value="Some help")
        self.search = pn.widgets.TextInput(placeholder="Region…")
        self.results = pn.widgets.MultiSelect(options={}, value=[], visible=False)
        self.status = pn.pane.HTML("", margin=(0, 2))
        self.button = pn.widgets.Button(name="Go")
        self.fields = pn.Row(self.tip, self.entry, sizing_mode="stretch_width")
        self.root = pn.Column(
            self.mode, self.fields, pn.Row(self.toggle, self.hint, margin=(0, 0)),
            pn.Column(self.search, self.results, self.status), self.button,
            visible=False, styles={"max-height": "none"},
        )


@pytest.fixture
def original():
    return _Panel()


def _pairs(a, b):
    """Every (original, copy) pair of two trees, depth first."""
    yield a, b
    if isinstance(a, pn.layout.ListPanel):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            yield from _pairs(x, y)


def _copy_of(root_copy, original_root, widget):
    return next(c for o, c in _pairs(original_root, root_copy) if o is widget)


class TestTheCopyIsBuiltLikeTheOriginal:
    def test_same_things_in_the_same_places(self, original):
        copy = mirror(original.root)
        for o, c in _pairs(original.root, copy):
            assert type(c) is type(o) and c is not o

    def test_same_settings_throughout(self, original):
        copy = mirror(original.root)
        for o, c in _pairs(original.root, copy):
            for name in o.param:
                if name == "objects" or (name == "name" and isinstance(o, pn.layout.ListPanel)):
                    continue
                assert getattr(c, name) == getattr(o, name), (type(o).__name__, name)


class TestTheTwoStayInStep:
    def test_a_value_typed_in_the_copy_is_typed_in_the_original(self, original):
        seen = []
        original.tip.param.watch(lambda event: seen.append(event.new), "value")
        copy = mirror(original.root)
        _copy_of(copy, original.root, original.tip).value = 250.0
        assert original.tip.value == 250.0
        assert seen == [250.0]          # its callbacks ran, once

    def test_a_value_set_on_the_original_shows_in_the_copy(self, original):
        copy = mirror(original.root)
        original.tip.value = -40.0
        assert _copy_of(copy, original.root, original.tip).value == -40.0

    def test_what_a_callback_writes_reaches_the_copy(self, original):
        """Choosing a mode in the copy greys out and renames fields in both."""
        def _on_mode(event):
            original.tip.disabled = event.new != "Tip"
            original.entry.disabled = event.new == "Tip"
            original.entry.name = "Entry AP (µm from bregma)"
            original.entry.value = 12.5

        original.mode.param.watch(_on_mode, "value")
        copy = mirror(original.root)
        _copy_of(copy, original.root, original.mode).value = "Insertion"

        tip, entry = (_copy_of(copy, original.root, w) for w in (original.tip, original.entry))
        assert original.mode.value == "Insertion"
        assert (tip.disabled, entry.disabled) == (True, False)
        assert entry.name == "Entry AP (µm from bregma)" and entry.value == 12.5

    def test_a_field_can_be_blanked(self, original):
        copy = mirror(original.root)
        original.tip.value = None
        assert _copy_of(copy, original.root, original.tip).value is None

    def test_a_search_typed_in_the_copy_lists_its_results_in_both(self, original):
        """Keystrokes arrive as ``value_input``; the results are options set on the list."""
        def _on_query(event):
            original.results.options = {"CA1 — Field CA1": 382} if event.new else {}
            original.results.visible = bool(event.new)
            original.status.object = f"1 region matches {event.new!r}"

        original.search.param.watch(_on_query, "value_input")
        copy = mirror(original.root)
        _copy_of(copy, original.root, original.search).value_input = "ca1"

        results = _copy_of(copy, original.root, original.results)
        assert results.options == {"CA1 — Field CA1": 382} and results.visible
        assert _copy_of(copy, original.root, original.status).object == "1 region matches 'ca1'"

    def test_picking_in_the_copy_is_picking_in_the_original(self, original):
        picked = []

        def _on_pick(event):
            if event.new:
                picked.append(event.new[-1])
                original.results.value = []      # deselected straight away

        original.results.options = {"CA1": 382}
        original.results.param.watch(_on_pick, "value")
        copy = mirror(original.root)
        results = _copy_of(copy, original.root, original.results)
        results.value = [382]
        assert picked == [382]
        assert results.value == [] and original.results.value == []

    def test_a_button_pressed_in_the_copy_runs_the_originals_callback(self, original):
        clicks = []
        original.button.on_click(lambda event: clicks.append(event.new))
        copy = mirror(original.root)
        _copy_of(copy, original.root, original.button).clicks += 1
        assert clicks == [1]

    def test_a_layout_follows_its_original(self, original):
        copy = mirror(original.root)
        assert copy.visible is False
        original.root.visible = True
        assert copy.visible is True

    def test_children_added_later_are_copied_and_the_others_kept(self, original):
        copy = mirror(original.root)
        before = list(copy)
        extra = pn.widgets.FloatInput(name="AP tilt°", value=13.0)
        original.root.append(extra)

        assert list(copy)[:-1] == before         # the same copies, not new ones
        added = copy[-1]
        assert isinstance(added, pn.widgets.FloatInput) and added is not extra
        added.value = 4.9
        assert extra.value == 4.9

    def test_two_copies_do_not_disturb_each_other(self, original):
        first, second = mirror(original.root), mirror(original.root)
        _copy_of(first, original.root, original.tip).value = 77.0
        assert original.tip.value == 77.0
        assert _copy_of(second, original.root, original.tip).value == 77.0
