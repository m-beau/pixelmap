"""A second copy of a piece of the GUI, kept in step with the first.

The advanced atlas explorer fills the window, and so covers the anatomy panel
that positions the probe.  Rather than a second panel written by hand, which
would drift from the first with every change to it, :func:`mirror` builds the
copy *from* the original: same widgets, same layout, same options, because it
is made by cloning each one.  The two are then tied together:

* a widget and its copy follow each other in every parameter, both ways.  A
  value typed in the copy is set on the original, whose callbacks then run as
  if it had been typed there; whatever they write (another field, a label, a
  greyed-out state) comes back to the copies the same way;
* a layout's copy follows its original one way (visibility, sizing, and its
  list of children).

Nothing in the GUI needs to know the copy exists.
"""

from __future__ import annotations

from functools import partial

from panel.layout.base import ListPanel
from panel.viewable import Viewable


def _settable(obj: Viewable) -> list[str]:
    """Names of the parameters of ``obj`` that can be assigned."""
    return [
        name for name, parameter in obj.param.objects("existing").items()
        if not (parameter.constant or parameter.readonly)
    ]


def _follow(target: Viewable, *events) -> None:
    """Set on ``target`` what just changed on the object it follows.

    Setting a parameter to the value it already has triggers nothing, which
    is what ends the exchange between a widget and its copy.

    What is set is the value the parameter has *now*, not the one the event
    announces.  A callback that answers a change by changing the same
    parameter again (the region list deselects a region as soon as it is
    picked) makes the first event stale before it gets here; passing its
    value on would undo the callback's write, on both sides, for ever.
    """
    target.param.update({event.name: getattr(event.obj, event.name) for event in events})


class _Mirror:
    """One mirrored tree: remembers the copy made of each original."""

    def __init__(self):
        # id(original) -> (original, copy).  Holding the original keeps its id
        # from being reused for as long as the entry is there.
        self._copies: dict[int, tuple[Viewable, Viewable]] = {}

    def of(self, original: Viewable) -> Viewable:
        known = self._copies.get(id(original))
        if known is not None:
            return known[1]
        if isinstance(original, ListPanel):
            copy = original.clone(*[self.of(child) for child in original.objects])
            # Not its name (a layout's is its own) nor its children (below).
            names = [n for n in _settable(original) if n not in ("name", "objects")]
            original.param.watch(partial(_follow, copy), names)
            original.param.watch(partial(self._relist, copy), "objects")
        else:
            copy = original.clone()
            names = _settable(original)  # the name included: it is a widget's label
            original.param.watch(partial(_follow, copy), names)
            copy.param.watch(partial(_follow, original), names)
        self._copies[id(original)] = (original, copy)
        return copy

    def _relist(self, copy: ListPanel, event) -> None:
        """The original's children changed: the copy holds their copies."""
        copy.objects = [self.of(child) for child in event.new]


def mirror(original: Viewable) -> Viewable:
    """A copy of ``original`` and everything in it, kept in step with it.

    Works on what the GUI's panels are made of: layouts (rows, columns),
    widgets and panes.  Callbacks registered on an original are not copied and
    need not be: they run when its copy is used, since the original changes
    with it.  JavaScript callbacks are not carried over.
    """
    return _Mirror().of(original)
