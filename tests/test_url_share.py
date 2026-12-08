"""Round-trip and robustness tests for the URL-share encoding."""

import pytest

from pixelmap.utils import url_share


def _sample_state():
    return {
        "probe_type": "2.0-4shanks",
        "probe_subtype": 24,
        "reference_id": "External",
        "ap_gain": 500.0,
        "lf_gain": 250.0,
        "hp_filter": 1,
        "electrodes": [(s, e) for s in range(4) for e in range(96)],
    }


class TestRoundTrip:
    def test_full_state_round_trips(self):
        state = _sample_state()
        encoded = url_share.encode_state(**state)
        decoded = url_share.decode_state(encoded)

        assert decoded is not None
        assert decoded["probe_type"] == state["probe_type"]
        assert decoded["probe_subtype"] == state["probe_subtype"]
        assert decoded["reference_id"] == state["reference_id"]
        assert decoded["ap_gain"] == state["ap_gain"]
        assert decoded["lf_gain"] == state["lf_gain"]
        assert decoded["hp_filter"] == state["hp_filter"]
        assert decoded["electrodes"] == state["electrodes"]

    def test_empty_electrode_selection_round_trips(self):
        encoded = url_share.encode_state(
            probe_type="1.0",
            probe_subtype=0,
            reference_id="External",
            ap_gain=None,
            lf_gain=None,
            hp_filter=None,
            electrodes=[],
        )
        decoded = url_share.decode_state(encoded)

        assert decoded is not None
        assert decoded["electrodes"] == []
        assert decoded["ap_gain"] is None
        assert decoded["hp_filter"] is None

    def test_encoded_payload_is_url_safe(self):
        encoded = url_share.encode_state(**_sample_state())
        # urlsafe_b64encode uses [A-Za-z0-9_-]; we strip padding.
        assert all(c.isalnum() or c in "-_" for c in encoded)

    def test_encoded_payload_is_compact_for_full_selection(self):
        # A typical 384-electrode selection should comfortably fit in a URL.
        full = [(s, e) for s in range(4) for e in range(96)]
        encoded = url_share.encode_state(
            probe_type="2.0-4shanks",
            probe_subtype=24,
            reference_id="External",
            ap_gain=None,
            lf_gain=None,
            hp_filter=None,
            electrodes=full,
        )
        assert len(encoded) < 1500


def _sample_anatomy():
    return {
        "atlas": "allen_mouse_25um",
        "overlay": True,
        "coord_mode": "Insertion",
        "tip": (-1200.0, 812.5, 4000.0),
        "entry": (-1200.0, 800.0, 37.5),
        "depth": 3500.0,
        "pitch": 12.0,
        "yaw": -7.5,
        "roll": 45.0,
        "relative": True,
        "landmark": (5400.0, 5700.0, 440.0),
        "squish": (1.031, 0.952, 0.885),
        "tilt": 5.0,
        "region_query": "primary visual",
        "highlights": (549, 385, 1089),
    }


def _sample_ui_state():
    return {
        "legacy_imro": True,
        "preset": "tips_all",
        "text_shank": 2,
        "electrode_text": "1-5,7",
        "filename": "my_channelmap",
        "anatomy": _sample_anatomy(),
    }


def _pack(payload: dict) -> str:
    """Encode an arbitrary payload the way ``encode_state`` does."""
    import base64
    import json
    import zlib

    raw = json.dumps(payload).encode("utf-8")
    return base64.urlsafe_b64encode(zlib.compress(raw)).decode("ascii").rstrip("=")


class TestWholeGuiStateRoundTrip:
    """Schema v3: the controls beyond the probe, its settings and the selection."""

    def test_every_control_round_trips(self):
        ui = _sample_ui_state()
        decoded = url_share.decode_state(url_share.encode_state(**_sample_state(), **ui))

        assert decoded is not None
        for name, value in ui.items():
            assert decoded[name] == value, name

    def test_blank_fields_round_trip_as_blank(self):
        # Before the atlas has been read there is no insertion point.
        anatomy = {**_sample_anatomy(), "entry": (None, None, None), "depth": None}
        decoded = url_share.decode_state(
            url_share.encode_state(**_sample_state(), anatomy=anatomy))

        assert decoded["anatomy"]["entry"] == (None, None, None)
        assert decoded["anatomy"]["depth"] is None

    def test_a_non_finite_number_is_sent_as_blank(self):
        anatomy = {**_sample_anatomy(), "tilt": float("nan")}
        decoded = url_share.decode_state(
            url_share.encode_state(**_sample_state(), anatomy=anatomy))

        assert decoded["anatomy"]["tilt"] is None

    def test_controls_left_out_decode_as_none(self):
        decoded = url_share.decode_state(url_share.encode_state(**_sample_state()))

        for name in _sample_ui_state():
            assert decoded[name] is None, name

    def test_empty_search_text_is_left_out_of_the_link(self):
        anatomy = {**_sample_anatomy(), "region_query": ""}
        decoded = url_share.decode_state(
            url_share.encode_state(**_sample_state(), anatomy=anatomy))

        assert "region_query" not in decoded["anatomy"]

    def test_highlighted_regions_keep_their_order(self):
        decoded = url_share.decode_state(
            url_share.encode_state(**_sample_state(), anatomy=_sample_anatomy()))

        assert decoded["anatomy"]["highlights"] == (549, 385, 1089)

    def test_an_empty_highlight_list_is_left_out_of_the_link(self):
        anatomy = {**_sample_anatomy(), "highlights": ()}
        decoded = url_share.decode_state(
            url_share.encode_state(**_sample_state(), anatomy=anatomy))

        assert "highlights" not in decoded["anatomy"]

    def test_a_link_holds_no_more_ids_than_it_reads(self):
        anatomy = {**_sample_anatomy(), "highlights": range(url_share.MAX_IDS + 50)}
        decoded = url_share.decode_state(
            url_share.encode_state(**_sample_state(), anatomy=anatomy))

        assert decoded["anatomy"]["highlights"] == tuple(range(url_share.MAX_IDS))

    def test_the_whole_state_still_fits_in_a_url(self):
        encoded = url_share.encode_state(**_sample_state(), **_sample_ui_state())
        assert len(encoded) < 2000

    def test_a_link_made_before_v3_still_opens(self):
        v2 = _pack({"v": 2, "pt": "1.0", "ps": "NP1000", "ref": "External",
                    "ag": 500.0, "lg": 250.0, "hp": 1, "e": [[0, 1], [0, 2]]})
        decoded = url_share.decode_state(v2)

        assert decoded is not None
        assert decoded["probe_subtype"] == "NP1000"
        assert decoded["electrodes"] == [(0, 1), (0, 2)]
        assert decoded["anatomy"] is None
        assert decoded["filename"] is None

    def test_keys_of_a_later_version_are_ignored(self):
        encoded = _pack({"v": 3, "pt": "1.0", "e": [], "an": {"a": "x", "zz": [1, 2]}})
        decoded = url_share.decode_state(encoded)

        assert decoded["anatomy"] == {"atlas": "x"}

    @pytest.mark.parametrize("anatomy", [
        "not an object",
        {"a": 3},                    # atlas is text
        {"on": "yes"},               # flags are true / false
        {"t": [1, 2]},               # three coordinates
        {"t": [1, 2, "3"]},
        {"p": True},                 # true is not an angle
        {"sq": [1, 1, float("inf")]},
        {"hl": 549},                 # ids are a list...
        {"hl": [549, "385"]},        # ...of whole numbers
        {"hl": [549, 1.5]},
        {"hl": [True]},
        {"hl": list(range(url_share.MAX_IDS + 1))},
    ])
    def test_malformed_anatomy_returns_none(self, anatomy):
        encoded = _pack({"v": 3, "pt": "1.0", "e": [], "an": anatomy})
        assert url_share.decode_state(encoded) is None

    @pytest.mark.parametrize("extra", [
        {"li": 1}, {"pr": 3}, {"ts": "2"}, {"ts": True}, {"et": ["1-5"]}, {"fn": 12},
    ])
    def test_malformed_controls_return_none(self, extra):
        encoded = _pack({"v": 3, "pt": "1.0", "e": [], **extra})
        assert url_share.decode_state(encoded) is None


class TestInvalidInput:
    @pytest.mark.parametrize("bad", ["", "   ", "not_base64!!!", "AAAA", "_____"])
    def test_garbage_strings_return_none(self, bad):
        assert url_share.decode_state(bad) is None

    def test_none_returns_none(self):
        assert url_share.decode_state(None) is None  # type: ignore[arg-type]

    def test_wrong_schema_version_returns_none(self):
        import base64
        import json
        import zlib

        bad_payload = {"v": 999, "pt": "1.0", "ps": 0, "ref": "External", "e": []}
        raw = json.dumps(bad_payload).encode("utf-8")
        encoded = base64.urlsafe_b64encode(zlib.compress(raw)).decode("ascii").rstrip("=")

        assert url_share.decode_state(encoded) is None

    def test_malformed_electrodes_list_returns_none(self):
        import base64
        import json
        import zlib

        bad_payload = {
            "v": 1,
            "pt": "1.0",
            "ps": 0,
            "ref": "External",
            "e": [[1, 2, 3]],  # wrong tuple length
        }
        raw = json.dumps(bad_payload).encode("utf-8")
        encoded = base64.urlsafe_b64encode(zlib.compress(raw)).decode("ascii").rstrip("=")

        assert url_share.decode_state(encoded) is None
