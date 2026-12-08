# Changelog

Notable changes to PixelMap. Releases up to v1.6.5 are described in the
[GitHub release notes](https://github.com/m-beau/pixelmap/releases).

## Unreleased

### Added

- Two rat atlases that ship with PixelMap, holding the same regions:
  `rat_waxholm_enhanced_warped_Beau2026`, drawn in the flat-skull stereotaxic
  frame of the rat (coordinates typed from bregma are exact there), and
  `rat_waxholm_enhanced_Beau2026`, drawn on a mirror-symmetric version of the
  Waxholm Space MRI template. They are not in BrainGlobe's registry: their
  files (14 MB) are part of the package, so both are in the atlas dropdown
  from the start, with nothing to download or install. Selecting either fills
  in its bregma, squish and tilt. See *Rat atlases provided by PixelMap* in
  the GUI guide.
- `scripts/check_atlas_reference.py` measures a reference entry (bregma,
  squish, tilt) against a file of calibration points.
- **Advanced atlas explorer.** A button under the locator figure opens a
  window-filling orthogonal view of the atlas with the probe in place: drag
  the cross on any of the three views to move through the atlas, hover to read
  a region's name and coordinates, scroll to zoom (the views sharpen to the
  atlas's own resolution once the view is still), `Ctrl` + scroll to move
  through the sections of a view (AP on the coronal one), `Shift`-drag to pan. Seen
  from afar the shanks are lines; once the view is about a centimetre across
  they are drawn to scale (70 µm wide, 24 µm thick), with the tip and the
  electrodes, the selected ones in red. The browser draws it from a light copy
  of the atlas sent once per opening (0.3 to 0.8 MB), so dragging, zooming and
  hovering ask nothing of the server; only the sharpening does, a few tens of
  milliseconds off the event loop, at most three at a time across all users.
  The explorer carries a copy of the anatomy panel's probe-placement controls
  (same fields, same layout, tied to the originals; without the atlas dropdown
  and the Compute / Clear buttons), so the probe and the atlas transformation
  can be changed from inside it, and a **Move probe tip to cross** button that
  puts the tip where the cross is. Its legend quotes the coordinates of the
  tip and of the insertion point, like the locator figure's. Under the
  controls, and only in the explorer, **Highlight regions** searches the atlas
  like *Move probe tip to...* does and adds the regions picked to a list, each
  outlined in blue on the three views until it is crossed off the list. A
  **3D view** button swaps the sections for the whole brain in 3D, drawn by
  the browser with WebGL from the atlas it already holds: the brain's major
  divisions as see-through surfaces in the atlas's colours, the highlighted
  regions more opaque, and the probe solid, to scale, with its tip, base and
  electrodes. Drag to rotate, drag from outside the circle to turn the brain in
  the plane of the screen, right-drag to pan, scroll to zoom. See
  *The advanced atlas explorer* in the GUI guide.

### Changed

- **Shareable links hold the whole state of the interface.** On top of the
  probe, its recording settings and the selected electrodes, a link now
  carries the *legacy IMRO* tick box, the selected preset, the shank and text
  of the textual selection, the download filename, and the anatomy panel:
  atlas, tip / insertion mode and coordinates, insertion depth, pitch, yaw and
  roll, the *relative to bregma* toggle and the landmark, the squishes and
  tilt, the region search text, the regions highlighted in the atlas
  explorer, and whether an overlay is computed (opening such a link computes
  it again). Not included: the contents of uploaded
  files (IMRO, activity survey) and view-only state (plot zoom and scroll,
  the atlas explorer). Links made with earlier versions still open, and
  restore what they held. See *Shareable link* in the GUI guide.

- **Locator figure: sharper, and larger when clicked.** Region borders are
  drawn as smooth lines instead of voxel staircases, in the side panel and in
  the enlarged figure, which now fills the browser window and is drawn at
  600 dpi (it was 300 dpi, at most 90 % of the window's width). The large
  image is only made when the figure is clicked, so updating the overlay sends
  less than before.

- **Waxholm rat atlases (`whs_sd_*`): new default bregma, tilt and squish.**
  The defaults are now a least-squares fit to a registration of the flat-skull
  stereotaxic frame onto the Waxholm MRI: bregma (14682, 10439, 2876) µm,
  AP tilt 4.9°, ML squish 0.96, DV squish 0.94, shown as an estimate (median
  error 0.2 mm, 95 % within 0.5 mm). Until now they were the bregma published
  with the Waxholm atlas (Papp et al. 2014), (14469, 10374, 2808) µm, with no
  tilt or squish, shown as defined; by the same measure that put coordinates
  0.9 mm off (median). **Coordinates typed relative to bregma on these atlases
  therefore land in a different place than in v1.6.5 and earlier.** To get the
  earlier placement back, type the earlier values into the bregma fields and
  set the squishes to 1 and the tilt to 0. IMRO files and shareable links made
  with v1.6.5 and earlier are not affected: they hold the probe, its settings
  and the selected electrodes, and nothing about the atlas or the probe's
  position in it. (Links made from now on do hold them, landmark and
  transformation included, so they reopen as they were made.) An electrode
  table or PDF exported earlier keeps the regions it was computed with.
