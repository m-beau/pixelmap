# Notes for Claude sessions working on PixelMap

## The shareable link holds everything the user set

*Get shareable link* is meant to bring back the whole state of the interface.
Whenever you add or change a feature that has state of its own (a field, a
toggle, a list, a mode: anything the user chooses and would expect to find
again on opening a link), put that state in the link **in the same change**.
Do not leave it for later, and do not wait to be asked.

1. `pixelmap/utils/url_share.py`: give it a key. Anatomy-panel and
   atlas-explorer state goes in `_ANATOMY_FIELDS`; anything else is a keyword
   of `encode_state` and an entry of what `decode_state` returns. Keep the key
   optional, so older links still open, and validate it strictly on decoding.
   The module docstring (*Keeping the link whole*) has the details.
2. `pixelmap/gui/gui.py`: write it in `build_share_link` /
   `_anatomy_share_state`, read it back in `apply_url_state` /
   `_restore_anatomy_state`.
3. State that lives in the browser (the atlas explorer in
   `pixelmap/gui/atlas_explorer.js`) is not seen by the server, which is what
   builds the link. Report it to the server when it changes, and hand it back
   with the scene when the explorer opens. The highlighted regions are the
   example to copy: the `highlights` message, `ChannelmapGUI._highlighted_region_ids`,
   `ExplorerRequest.highlighted`, and `scene.highlights`.
4. Tests: a round trip in `tests/test_url_share.py` (plus malformed values in
   the strict-decoding list) and one through the GUI in
   `tests/test_gui_overlays.py`.
5. Docs: the list of what a link holds, under *Shareable link* in
   `docs/gui-guide.md`, and the changelog.

Left out on purpose: what is only a view of the page (zoom, scroll, an open
dialog, whether the atlas explorer is open, its cross and the camera of its 3D
view) and the contents of uploaded files. If you are unsure whether something
new is state or view, ask.
