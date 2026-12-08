"""URL-shareable encoding of the GUI state.

A link holds the probe, its recording settings and the selected electrodes,
and since schema v3 the rest of what the controls show: the legacy-IMRO
toggle, the preset and textual-selection inputs, the download filename, and
the anatomy panel (atlas, probe placement, landmark, atlas transformation,
whether an overlay is computed, and the regions highlighted in the atlas
explorer). The contents of uploaded files (IMRO, activity survey) are not
part of it.

Keeping the link whole
----------------------
A link is meant to bring back *everything a user set*.  So whenever a feature
is added, or changed, that has state of its own (a new field, toggle, list or
mode: anything the user chooses and would expect to find again), that state
goes into the link in the same change:

1. here: a key for it (in ``_ANATOMY_FIELDS`` for the anatomy panel and the
   atlas explorer, or as a keyword of :func:`encode_state` and an entry of
   what :func:`decode_state` returns), optional, so that older links still
   open and older versions skip it;
2. in ``pixelmap/gui/gui.py``: written by ``build_share_link`` /
   ``_anatomy_share_state`` and read back by ``apply_url_state`` /
   ``_restore_anatomy_state``.  State that lives in the browser (the atlas
   explorer's) is first reported to the server, which is what builds the link:
   see the ``highlights`` message in ``pixelmap/gui/atlas_explorer.py``;
3. a round-trip test in ``tests/test_url_share.py`` and one through the GUI in
   ``tests/test_gui_overlays.py``;
4. the list of what a link holds, under *Shareable link* in
   ``docs/gui-guide.md``.

What is only a view of the page (zoom, scroll, an open dialog, the camera of
the 3D view) and the contents of uploaded files stay out of it.

The encoded payload is a JSON object compressed with zlib and base64-encoded
(url-safe alphabet, no padding) so it can be passed as a single query-string
value. Decoding is strict: any malformed input returns ``None`` rather than
raising, so callers can fall back to the default state cleanly.
"""

from __future__ import annotations

import base64
import json
import math
import zlib
from typing import Any

QUERY_PARAM = "cfg"

# Bump this when the on-wire schema changes incompatibly.
# v2: probe_subtype is now a part-number string (e.g. "NP2003") instead of int.
# v3: adds the optional keys below (the rest of the GUI state). A v2 payload
#     is a v3 payload without them, so links made before v3 still open.
_SCHEMA_VERSION = 3
_READABLE_VERSIONS = (2, 3)

# The anatomy panel, as ``name: (key on the wire, kind)``. Coordinates are the
# values of the fields, in the frame they are typed in. A field left blank is
# ``None``; a name that is not given is left out of the link.
_ANATOMY_FIELDS: dict[str, tuple[str, str]] = {
    "atlas": ("a", "text"),
    "overlay": ("on", "flag"),         # an overlay is computed and on screen
    "coord_mode": ("m", "text"),       # "Tip" or "Insertion"
    "tip": ("t", "triplet"),           # Tip (AP, ML, DV)
    # Insertion point (AP, ML, DV). Its DV has no field: it is the brain
    # surface, kept so that the insertion depth means the same on arrival.
    "entry": ("e", "triplet"),
    "depth": ("d", "number"),          # probe insertion depth
    "pitch": ("p", "number"),
    "yaw": ("y", "number"),
    "roll": ("r", "number"),
    "relative": ("rel", "flag"),       # coordinates relative to the landmark
    "landmark": ("lm", "triplet"),     # bregma / origin (AP, ML, DV)
    "squish": ("sq", "triplet"),       # (AP, ML, DV)
    "tilt": ("ti", "number"),
    "region_query": ("q", "text"),     # the "Move probe tip to..." search box
    # The atlas explorer's "Highlight regions" list: structure ids of the
    # atlas above, in the order they were picked.
    "highlights": ("hl", "ids"),
}

# Structure ids one link may hold (the explorer's highlight list).
MAX_IDS = 200

# Hard cap on decoded payload size to prevent zip-bomb-style abuse on the
# server. A normal payload for 384 selected electrodes is a few KB.
_MAX_DECODED_BYTES = 256 * 1024


def _wire_number(value: Any) -> int | float | None:
    """A field's number as written to the link; a blank or non-finite one is ``None``."""
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return int(number) if number.is_integer() else number  # "4000", not "4000.0"


def _encode_anatomy(anatomy: dict[str, Any]) -> dict[str, Any]:
    wire: dict[str, Any] = {}
    for name, (key, kind) in _ANATOMY_FIELDS.items():
        if name not in anatomy:
            continue
        value = anatomy[name]
        if kind == "text":
            if value is None or value == "":
                continue
            wire[key] = str(value)
        elif kind == "flag":
            wire[key] = bool(value)
        elif kind == "number":
            wire[key] = _wire_number(value)
        elif kind == "ids":
            ids = [int(v) for v in value][:MAX_IDS]
            if ids:  # an empty list is left out, like an empty text
                wire[key] = ids
        else:  # triplet
            if len(value) != 3:
                raise ValueError(f"'{name}' takes three values, got {len(value)}")
            wire[key] = [_wire_number(v) for v in value]
    return wire


def _read_number(value: Any) -> float | None:
    """A number of a decoded payload, or ``None`` for a blank.

    Raises ``TypeError`` or ``ValueError`` if it is neither.
    """
    if value is None:
        return None
    # bool is an int to Python, but ``true`` is not a coordinate.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("not a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("not a finite number")
    return number


def _decode_anatomy(wire: Any) -> dict[str, Any]:
    """The anatomy panel of a decoded payload.

    Raises ``TypeError`` or ``ValueError`` if it is malformed.

    Keys this version does not know are skipped rather than refused, so a
    link made by a later version still opens here.
    """
    if not isinstance(wire, dict):
        raise TypeError("anatomy state is not an object")
    anatomy: dict[str, Any] = {}
    for name, (key, kind) in _ANATOMY_FIELDS.items():
        if key not in wire:
            continue
        value = wire[key]
        if kind == "text":
            if not isinstance(value, str):
                raise ValueError(f"'{key}' is not text")
            anatomy[name] = value
        elif kind == "flag":
            if not isinstance(value, bool):
                raise ValueError(f"'{key}' is not true or false")
            anatomy[name] = value
        elif kind == "number":
            anatomy[name] = _read_number(value)
        elif kind == "ids":
            if not (isinstance(value, list) and len(value) <= MAX_IDS and all(
                    isinstance(v, int) and not isinstance(v, bool) for v in value)):
                raise ValueError(f"'{key}' is not a list of ids")
            anatomy[name] = tuple(value)
        else:  # triplet
            if not (isinstance(value, list) and len(value) == 3):
                raise ValueError(f"'{key}' is not three values")
            anatomy[name] = tuple(_read_number(v) for v in value)
    return anatomy


def encode_state(
    probe_type: str,
    probe_subtype: str,
    reference_id: str,
    ap_gain: float | None,
    lf_gain: float | None,
    hp_filter: int | None,
    electrodes: list[tuple[int, int]],
    *,
    legacy_imro: bool | None = None,
    preset: str | None = None,
    text_shank: int | None = None,
    electrode_text: str | None = None,
    filename: str | None = None,
    anatomy: dict[str, Any] | None = None,
) -> str:
    """Encode the GUI state into a compact URL-safe string.

    The positional arguments are the probe, its recording settings and the
    selection. The keyword arguments are the rest of the controls, each left
    out of the link when ``None`` (or empty, for text): the legacy-IMRO
    toggle, the selected preset, the shank and text of the textual selection,
    the download filename, and the anatomy panel as a ``dict`` keyed by the
    names in ``_ANATOMY_FIELDS``.
    """
    payload: dict[str, Any] = {
        "v": _SCHEMA_VERSION,
        "pt": probe_type,
        "ps": probe_subtype,
        "ref": reference_id,
        "ag": ap_gain,
        "lg": lf_gain,
        "hp": hp_filter,
        "e": [[int(s), int(e)] for s, e in electrodes],
    }
    if legacy_imro is not None:
        payload["li"] = bool(legacy_imro)
    if preset:
        payload["pr"] = str(preset)
    if text_shank is not None:
        payload["ts"] = int(text_shank)
    if electrode_text:
        payload["et"] = str(electrode_text)
    if filename:
        payload["fn"] = str(filename)
    if anatomy is not None:
        payload["an"] = _encode_anatomy(anatomy)
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(raw, level=9)
    return base64.urlsafe_b64encode(compressed).decode("ascii").rstrip("=")


def decode_state(encoded: str) -> dict[str, Any] | None:
    """Decode a URL-shared state string. Returns ``None`` if invalid."""
    if not encoded or not isinstance(encoded, str):
        return None
    try:
        padded = encoded + "=" * (-len(encoded) % 4)
        compressed = base64.urlsafe_b64decode(padded.encode("ascii"))
        decompressor = zlib.decompressobj()
        raw = decompressor.decompress(compressed, _MAX_DECODED_BYTES)
        if decompressor.unconsumed_tail:
            return None  # payload exceeds the size cap
        payload = json.loads(raw.decode("utf-8"))
    except (ValueError, zlib.error, json.JSONDecodeError, UnicodeDecodeError):
        return None

    if not isinstance(payload, dict) or payload.get("v") not in _READABLE_VERSIONS:
        return None
    if not isinstance(payload.get("pt"), str):
        return None
    ps = payload.get("ps")
    if ps is not None and not isinstance(ps, (str, int)):
        return None

    electrodes_raw = payload.get("e", [])
    if not isinstance(electrodes_raw, list):
        return None
    electrodes: list[tuple[int, int]] = []
    for item in electrodes_raw:
        if not (isinstance(item, list) and len(item) == 2):
            return None
        try:
            electrodes.append((int(item[0]), int(item[1])))
        except (TypeError, ValueError):
            return None

    # The rest of the GUI state (v3). Each is ``None`` when the link does not
    # hold it, which is every one of them for a v2 link.
    legacy_imro = payload.get("li")
    text_shank = payload.get("ts")
    if legacy_imro is not None and not isinstance(legacy_imro, bool):
        return None
    if text_shank is not None and (isinstance(text_shank, bool) or not isinstance(text_shank, int)):
        return None
    texts = {name: payload.get(key) for name, key in
             (("preset", "pr"), ("electrode_text", "et"), ("filename", "fn"))}
    if any(value is not None and not isinstance(value, str) for value in texts.values()):
        return None
    anatomy = None
    if payload.get("an") is not None:
        try:
            anatomy = _decode_anatomy(payload["an"])
        except (TypeError, ValueError):
            return None

    return {
        "probe_type": payload["pt"],
        "probe_subtype": payload.get("ps"),
        "reference_id": payload.get("ref"),
        "ap_gain": payload.get("ag"),
        "lf_gain": payload.get("lg"),
        "hp_filter": payload.get("hp"),
        "electrodes": electrodes,
        "legacy_imro": legacy_imro,
        "text_shank": text_shank,
        **texts,
        "anatomy": anatomy,
    }
