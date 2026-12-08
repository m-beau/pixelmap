// The advanced atlas explorer (see atlas_explorer.py for the protocol).
//
// Everything interactive happens here, in the browser: the server sends the
// atlas once when the explorer opens (whole if it is small enough, subsampled
// otherwise), and is asked again only for full-resolution labels of what is
// on screen once the view has come to rest, where the copy held here is
// coarser than that. Dragging the cross, panning and zooming therefore cost
// it nothing.
//
// Beside the views sits a copy of the anatomy panel's probe-placement
// controls: Panel widgets, rendered by Panel and only placed here. Whatever
// they change comes back as a "pose" message, and the probe is redrawn.
//
// Below them, and only here, is "Highlight regions": a search answered by the
// server (the one behind "Move probe tip to...") whose picks pile up in a
// list, each outlined on the three views until it is crossed off the list.
//
// A button swaps the three sections for a 3D view of the brain (open3D,
// below), drawn here too, from the same atlas: the probe in a translucent
// brain, in which the highlighted regions stand out.
//
// Coordinates are (AP, ML, DV) µm in the stereotaxic frame: the brain as the
// locator figure draws it, in which the probe is straight. A view holds one
// of them fixed (`fixed`) and shows the other two (`x` across, `y` down).

const VIEWS = [
  { name: "Sagittal", fixed: 1, x: 0, y: 2, edges: ["A", "P", "D", "V"] },
  { name: "Coronal", fixed: 0, x: 1, y: 2, edges: ["R", "L", "D", "V"] },
  { name: "Horizontal", fixed: 2, x: 1, y: 0, edges: ["R", "L", "A", "P"] },
];
const AXES = ["AP", "ML", "DV"];

const PROBE = "#d62728";
const ENTRY = "#1f77b4";
const REGION_ALPHA = 0.6; // as in the locator figure
const EDGE_RGB = [58, 58, 70];
const SETTLE_MS = 180; // stillness before asking the server for detail
const FULL_PIXELS = 1500000; // per view, at rest
// While a view is moving it is drawn with as many pixels as keep the brain's
// share of a frame between these two costs on this machine, from
// MOVING_PIXELS_MIN up to what it has at rest (see draw).
const MOVING_PIXELS_MIN = 260000, MOVING_PIXELS_START = 700000; // per view
const BRAIN_MS_SLOW = 18, BRAIN_MS_QUICK = 9;
const MAX_DETAIL_PIXELS = 1400000; // per view, asked of the server
const MIN_SCALE = 0.4; // µm per CSS pixel at the deepest zoom
// Ctrl + scroll moves the cross through a view: by this many pixels of the
// two other views per pixel scrolled (a notch of a mouse wheel is about 100),
// and by no less than one voxel of the atlas per notch.
const SLICE_PX_PER_PX = 0.1, WHEEL_NOTCH = 100;
const SHANK_AT_SCALE_PX = 2.5; // shanks are drawn to scale once this wide
// The outline of a highlighted region: its colour, and its width in CSS
// pixels (no thinner than two pixels of the picture, when that is coarser).
// A saturated blue: atlases paint regions in pale greens, blues, yellows and
// a great many pinks and reds, on which a red outline is faint, and red is
// the probe's colour.
const HIGHLIGHT_RGB = [0, 84, 255];
const HIGHLIGHT = `rgb(${HIGHLIGHT_RGB.join(", ")})`;
const HIGHLIGHT_PX = 2.6;
const SEARCH_MS = 120; // stillness of the keyboard before a search is sent

// The 3D view. Surfaces are made on grids of the atlas of about this many
// voxels: one for the whole brain, and one per highlighted region, over the
// box that region is in (so a small region is as fine as the atlas).
const BG_CELLS = 1600000, REGION_CELLS = 1500000;
const BG_GROUPS = 18;   // the major divisions the brain is drawn as, at most
const SMOOTHING = 10;   // passes that take the voxels' steps out of a surface
// How opaque a surface is, face on: the brain's divisions, the same when a
// region is highlighted, and a highlighted region.
const ALPHA_BRAIN = 0.1, ALPHA_BRAIN_BEHIND = 0.055, ALPHA_REGION = 0.5;
const ALPHA_PROBE_THROUGH = 0.3; // the probe, seen through whatever is in front of it
const PIXELS_3D = 5000000;       // of the picture at rest, before it is scaled to the screen
const ORBIT_RADIUS = 0.42;       // of the circle, as a part of the view's smaller side
const PROBE_RGB = [0.84, 0.153, 0.157], PROBE_BASE_RGB = [0.2, 0.2, 0.24], ENTRY_RGB = [0.122, 0.467, 0.706];
const SITE_ON_RGB = [1, 0.95, 0.7], SITE_OFF_RGB = [0.5, 0.07, 0.08];
// The base a probe's shanks hang from: width (at least), length, thickness, µm.
const PROBE_BASE_UM = [1200, 6000, 120];
const PROBE_REACH_UM = 18000; // how far from the brain a probe can reach, base included
const TURN_CURSOR = `url("data:image/svg+xml,${encodeURIComponent(
  '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">'
  + '<path d="M19 12a7 7 0 1 1-2.6-5.4" fill="none" stroke="#fff" stroke-width="4.5" stroke-linecap="round"/>'
  + '<path d="M19 12a7 7 0 1 1-2.6-5.4" fill="none" stroke="#1c1c22" stroke-width="2" stroke-linecap="round"/>'
  + '<path d="M18 2v6h-6z" fill="#1c1c22" stroke="#fff" stroke-width="1"/></svg>')}") 12 12, alias`;

const CSS = `
.pxm-ex { position: fixed; inset: 0; z-index: 10000; display: flex; flex-direction: column;
  background: rgba(18, 20, 26, 0.94); color: #1c1c22; font: 13px/1.35 system-ui, sans-serif;
  user-select: none; -webkit-user-select: none; }
.pxm-ex-bar { display: flex; align-items: center; gap: 8px; padding: 8px 12px; color: #f2f2f5; }
.pxm-ex-bar b { font-size: 15px; margin-right: auto; }
.pxm-ex-bar button { font: inherit; color: #f2f2f5; background: rgba(255,255,255,0.12);
  border: 1px solid rgba(255,255,255,0.25); border-radius: 5px; padding: 4px 10px; cursor: pointer; }
.pxm-ex-bar button:hover { background: rgba(255,255,255,0.22); }
.pxm-ex-bar button:disabled { opacity: 0.45; cursor: default; }
.pxm-ex-bar button.pxm-ex-act { background: #0072b5; border-color: #2f8fc9; }
.pxm-ex-bar button.pxm-ex-act:hover:not(:disabled) { background: #0a84cf; }
.pxm-ex-body { flex: 1; min-height: 0; display: flex; }
/* The anatomy panel's own box: same grey, same padding, same inner width
   (340px), so the copied controls wrap exactly as they do there. */
.pxm-ex-side { flex: none; width: 360px; box-sizing: border-box; margin: 0 0 8px 8px;
  padding: 10px; background: #e6e6e6; border-radius: 6px; overflow-y: auto;
  user-select: text; -webkit-user-select: text; }
.pxm-ex-side h3 { margin: 0 0 2px; font-size: 19px; font-weight: 600; }
.pxm-ex-side-atlas { color: #55555f; font-size: 12px; margin-bottom: 6px; }
.pxm-ex-hl { margin: 12px 0 4px; font-size: 12px; }
.pxm-ex-hl-title { font-weight: bold; margin-bottom: 4px; }
.pxm-ex-hl input { display: block; width: 100%; box-sizing: border-box; font: inherit;
  min-height: 31px; padding: 6px 12px; color: #1c1c22; background: #fff;
  border: 1px solid #ccc; border-radius: 4px; }
.pxm-ex-hl input:focus { outline: 0; border-color: #66afe9;
  box-shadow: inset 0 1px 1px rgba(0,0,0,0.075), 0 0 8px rgba(102,175,233,0.6); }
.pxm-ex-hl input:disabled { background: #eee; cursor: not-allowed; }
.pxm-ex-hl-results { margin-top: 4px; max-height: 156px; overflow-y: auto; background: #fff;
  border: 1px solid #ccc; border-radius: 4px; user-select: none; -webkit-user-select: none; }
.pxm-ex-hl-result { display: flex; align-items: baseline; gap: 6px; padding: 3px 8px; cursor: pointer; }
.pxm-ex-hl-result:hover { background: #e6f0fa; }
.pxm-ex-hl-result i { flex: none; width: 10px; font-style: normal; font-weight: 700; color: HIGHLIGHT; }
.pxm-ex-hl-status { font-size: 11px; color: #555; padding: 2px 0; min-height: 0; }
.pxm-ex-hl-list { display: flex; flex-direction: column; gap: 3px; margin-top: 4px; }
.pxm-ex-hl-chip { display: flex; align-items: center; gap: 6px; padding: 2px 3px 2px 7px;
  background: #fff; border: 1px solid #d0d0d6; border-left: 4px solid HIGHLIGHT; border-radius: 4px; }
.pxm-ex-hl-chip > span:nth-child(2) { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap; }
.pxm-ex-hl-chip button { flex: none; width: 18px; height: 18px; padding: 0; border: 0; border-radius: 50%;
  background: none; color: #77778a; font: inherit; font-size: 12px; line-height: 18px; cursor: pointer; }
.pxm-ex-hl-chip button:hover { background: #ececf1; color: #1c1c22; }
.pxm-ex-3d { position: absolute; inset: 0 8px 8px 8px; display: none; background: #fff;
  border-radius: 6px; overflow: hidden; }
.pxm-ex-3d canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
.pxm-ex-3d canvas.pxm-ex-3d-over { cursor: grab; touch-action: none; }
.pxm-ex-3d-note { position: absolute; left: 0; right: 0; top: 34px; text-align: center; color: #55555f;
  pointer-events: none; }
.pxm-ex-3d-help { position: absolute; left: 8px; bottom: 6px; max-width: calc(100% - 150px); color: #66667a;
  font-size: 12px; pointer-events: none; background: rgba(255,255,255,0.8); padding: 2px 8px; border-radius: 4px; }
.pxm-ex-3d-help kbd { font: inherit; border: 1px solid #c9c9d3; border-radius: 3px; padding: 0 4px; background: #f4f4f7; }
.pxm-ex-grid { flex: 1; min-width: 0; min-height: 0; display: grid; gap: 6px; padding: 0 8px 8px;
  position: relative; }
.pxm-ex-cell { position: relative; background: #fff; border-radius: 6px; overflow: hidden;
  min-width: 0; min-height: 0; }
.pxm-ex-cell canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
.pxm-ex-cell canvas.pxm-ex-over { cursor: crosshair; touch-action: none; }
.pxm-ex-title { position: absolute; left: 8px; top: 6px; font-weight: 600; pointer-events: none;
  background: rgba(255,255,255,0.8); padding: 1px 6px; border-radius: 4px; }
.pxm-ex-edge { position: absolute; color: #8a8a96; font-size: 11px; font-weight: 600;
  pointer-events: none; }
.pxm-ex-info { background: #fff; border-radius: 6px; padding: 10px 14px; overflow: auto;
  min-width: 0; min-height: 0; user-select: text; -webkit-user-select: text; }
.pxm-ex-info h4 { margin: 10px 0 3px; font-size: 11px; text-transform: uppercase;
  letter-spacing: 0.05em; color: #77778a; font-weight: 600; }
.pxm-ex-info h4:first-child { margin-top: 0; }
.pxm-ex-region { display: flex; align-items: baseline; gap: 6px; min-height: 1.4em; }
.pxm-ex-swatch { flex: none; width: 11px; height: 11px; border-radius: 2px;
  border: 1px solid rgba(0,0,0,0.3); align-self: center; }
.pxm-ex-coords { font-variant-numeric: tabular-nums; color: #44444f; }
.pxm-ex-help { color: #66667a; font-size: 12px; }
.pxm-ex-help kbd { font: inherit; border: 1px solid #c9c9d3; border-radius: 3px; padding: 0 4px;
  background: #f4f4f7; }
.pxm-ex-tip { position: fixed; z-index: 10001; pointer-events: none; background: rgba(28,28,34,0.92);
  color: #fff; padding: 3px 8px; border-radius: 4px; font-size: 12px; max-width: 340px;
  display: none; align-items: center; gap: 6px; }
.pxm-ex-wait { position: absolute; inset: 0; display: flex; align-items: center;
  justify-content: center; color: #f2f2f5; font-size: 15px; pointer-events: none; }
.pxm-ex-legend { display: grid; grid-template-columns: 18px auto; gap: 4px 6px; align-items: start; }
.pxm-ex-legend > span:nth-child(odd) { height: 1.35em; display: flex; align-items: center; }
.pxm-ex-sub { color: #44444f; font-size: 12px; font-variant-numeric: tabular-nums; }
`.replaceAll("HIGHLIGHT", HIGHLIGHT);

function bytes(data) {
  // Bokeh delivers Python `bytes` as an ArrayBuffer; be lenient about views.
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  if (ArrayBuffer.isView(data)) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  if (data && data.buffer instanceof ArrayBuffer) return new Uint8Array(data.buffer);
  throw new Error("atlas data arrived in an unexpected form");
}

async function labels16(data, gzipped) {
  let raw = bytes(data);
  if (gzipped) {
    const stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"));
    raw = new Uint8Array(await new Response(stream).arrayBuffer());
  } else if (raw.byteOffset % 2) {
    raw = raw.slice();
  }
  return new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength >> 1);
}

// The label carrying the most bilinear weight among four neighbours: what
// makes a magnified region border a smooth line instead of a staircase.
function vote(a, b, c, d, fx, fy) {
  if (a === b && a === c && a === d) return a;
  const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
  const sa = w00 + (b === a ? w10 : 0) + (c === a ? w01 : 0) + (d === a ? w11 : 0);
  const sb = w10 + (a === b ? w00 : 0) + (c === b ? w01 : 0) + (d === b ? w11 : 0);
  const sc = w01 + (a === c ? w00 : 0) + (b === c ? w10 : 0) + (d === c ? w11 : 0);
  const sd = w11 + (a === d ? w00 : 0) + (b === d ? w10 : 0) + (c === d ? w01 : 0);
  let best = a, score = sa;
  if (sb > score) { best = b; score = sb; }
  if (sc > score) { best = c; score = sc; }
  if (sd > score) best = d;
  return best;
}

function hull(points) {
  // Convex hull (monotone chain) of [x, y] points.
  const p = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const turn = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [], upper = [];
  for (const q of p) {
    while (lower.length >= 2 && turn(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop();
    lower.push(q);
  }
  for (let i = p.length - 1; i >= 0; i--) {
    const q = p[i];
    while (upper.length >= 2 && turn(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop();
    upper.push(q);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

function niceLength(um) {
  // The largest of 1, 2, 5 × 10^n µm not above `um`.
  const power = Math.pow(10, Math.floor(Math.log10(um)));
  const lead = um / power;
  return (lead >= 5 ? 5 : lead >= 2 ? 2 : 1) * power;
}

function lengthText(um) {
  return um >= 1000 ? `${+(um / 1000).toFixed(2)} mm` : `${+um.toFixed(1)} µm`;
}

function make(tag, className, parent, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  if (parent) parent.appendChild(node);
  return node;
}

// The element in focus, looked for through the shadow roots Panel's widgets
// live in.
function focused() {
  let node = document.activeElement;
  while (node && node.shadowRoot && node.shadowRoot.activeElement) node = node.shadowRoot.activeElement;
  return node;
}

const isField = (node) => !!node && (node.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(node.tagName));

// ---- the 3D view: surfaces ------------------------------------------------
//
// The 3D view draws regions as surfaces, which the browser makes itself from
// the atlas it already holds: nothing is asked of the server, and it works
// for any atlas, with or without meshes of its own.

// The surface of the voxels of a grid whose label is `inside` (a table over
// labels). `labels` holds n[0] × n[1] × n[2] samples along (AP, ML, DV), ML
// running fastest, then DV; corner (i, j, k) of the grid is at
// origin + (i, j, k) × cell, in µm. The faces between a voxel inside and one
// outside are joined at the corners of the grid, then smoothed (Taubin: no
// staircase left, and no shrinking). Returns positions, normals and triangle
// indices, or null if no voxel is inside.
let cornerOf = new Int32Array(0);
function surfaceOf(labels, n, inside, origin, cell) {
  const n0 = n[0], n1 = n[1], n2 = n[2], c1 = n1 + 1, c2 = n2 + 1, slab = n1 * n2;
  const corners = (n0 + 1) * c1 * c2;
  if (cornerOf.length < corners) cornerOf = new Int32Array(corners);
  cornerOf.fill(-1, 0, corners);
  const at = [], quads = [];
  const vertex = (i0, i1, i2) => {
    const k = (i0 * c2 + i2) * c1 + i1;
    let v = cornerOf[k];
    if (v < 0) { v = cornerOf[k] = at.length / 3; at.push(i0, i1, i2); }
    return v;
  };
  for (let i0 = 0, o = 0; i0 < n0; i0++) {
    for (let i2 = 0; i2 < n2; i2++) {
      for (let i1 = 0; i1 < n1; i1++, o++) {
        if (!inside[labels[o]]) continue;
        // One quad per side that looks outside, wound to face it.
        if (i0 === 0 || !inside[labels[o - slab]]) {
          quads.push(vertex(i0, i1, i2), vertex(i0, i1, i2 + 1), vertex(i0, i1 + 1, i2 + 1), vertex(i0, i1 + 1, i2));
        }
        if (i0 === n0 - 1 || !inside[labels[o + slab]]) {
          quads.push(vertex(i0 + 1, i1, i2), vertex(i0 + 1, i1 + 1, i2), vertex(i0 + 1, i1 + 1, i2 + 1), vertex(i0 + 1, i1, i2 + 1));
        }
        if (i1 === 0 || !inside[labels[o - 1]]) {
          quads.push(vertex(i0, i1, i2), vertex(i0 + 1, i1, i2), vertex(i0 + 1, i1, i2 + 1), vertex(i0, i1, i2 + 1));
        }
        if (i1 === n1 - 1 || !inside[labels[o + 1]]) {
          quads.push(vertex(i0, i1 + 1, i2), vertex(i0, i1 + 1, i2 + 1), vertex(i0 + 1, i1 + 1, i2 + 1), vertex(i0 + 1, i1 + 1, i2));
        }
        if (i2 === 0 || !inside[labels[o - n1]]) {
          quads.push(vertex(i0, i1, i2), vertex(i0, i1 + 1, i2), vertex(i0 + 1, i1 + 1, i2), vertex(i0 + 1, i1, i2));
        }
        if (i2 === n2 - 1 || !inside[labels[o + n1]]) {
          quads.push(vertex(i0, i1, i2 + 1), vertex(i0 + 1, i1, i2 + 1), vertex(i0 + 1, i1 + 1, i2 + 1), vertex(i0, i1 + 1, i2 + 1));
        }
      }
    }
  }
  if (!quads.length) return null;
  const count = at.length / 3, pos = Float32Array.from(at);
  // Each vertex is drawn towards the mean of its neighbours along the quads'
  // sides, then pushed back by a little more (the two factors of a pass).
  const sum = new Float32Array(3 * count), degree = new Float32Array(count);
  for (let q = 0; q < quads.length; q++) degree[quads[q]] += 2;
  for (let pass = 0; pass < 2 * SMOOTHING; pass++) {
    const factor = pass % 2 ? -0.53 : 0.5;
    sum.fill(0);
    for (let q = 0; q < quads.length; q += 4) {
      const a = 3 * quads[q], b = 3 * quads[q + 1], c = 3 * quads[q + 2], d = 3 * quads[q + 3];
      for (let k = 0; k < 3; k++) {
        const ac = pos[a + k] + pos[c + k], bd = pos[b + k] + pos[d + k];
        sum[a + k] += bd; sum[c + k] += bd; sum[b + k] += ac; sum[d + k] += ac;
      }
    }
    for (let v = 0, i = 0; v < count; v++) {
      const weight = factor / degree[v];
      for (let k = 0; k < 3; k++, i++) pos[i] += weight * sum[i] - factor * pos[i];
    }
  }
  for (let i = 0; i < pos.length; i++) pos[i] = origin[i % 3] + cell[i % 3] * pos[i];
  // A vertex's normal: its quads' normals, each weighing as much as its area.
  const normals = new Float32Array(3 * count), indices = new Uint32Array(1.5 * quads.length);
  for (let q = 0, t = 0; q < quads.length; q += 4) {
    const va = quads[q], vb = quads[q + 1], vc = quads[q + 2], vd = quads[q + 3];
    const a = 3 * va, b = 3 * vb, c = 3 * vc, d = 3 * vd;
    const ux = pos[c] - pos[a], uy = pos[c + 1] - pos[a + 1], uz = pos[c + 2] - pos[a + 2];
    const wx = pos[d] - pos[b], wy = pos[d + 1] - pos[b + 1], wz = pos[d + 2] - pos[b + 2];
    const nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
    normals[a] += nx; normals[a + 1] += ny; normals[a + 2] += nz;
    normals[b] += nx; normals[b + 1] += ny; normals[b + 2] += nz;
    normals[c] += nx; normals[c + 1] += ny; normals[c + 2] += nz;
    normals[d] += nx; normals[d + 1] += ny; normals[d + 2] += nz;
    indices[t++] = va; indices[t++] = vb; indices[t++] = vc;
    indices[t++] = va; indices[t++] = vc; indices[t++] = vd;
  }
  return { positions: pos, normals, indices };
}

// Which voxels of a grid (as surfaceOf's) are in a set of regions, tidied:
// a voxel is kept if most of the 27 around it are in the set. What is thinner
// than two voxels goes (a sheet of fibres, a speck), which on a grid as coarse
// as the whole brain's would only show as shreds. Returns 0 or 1 per voxel.
function tidyMask(labels, n, inside) {
  const n1 = n[1], slab = n[1] * n[2], cells = labels.length;
  let a = new Uint8Array(cells), b = new Uint8Array(cells);
  for (let o = 0; o < cells; o++) a[o] = inside[labels[o]];
  // Sums over three voxels, along each axis in turn. A row's end borrows from
  // the next row's start, which only matters at the faces of the atlas, where
  // there is no brain.
  for (const step of [1, n1, slab]) {
    for (let o = 0; o < cells; o++) b[o] = a[o] + (o >= step ? a[o - step] : 0) + (o + step < cells ? a[o + step] : 0);
    [a, b] = [b, a];
  }
  for (let o = 0; o < cells; o++) a[o] = a[o] >= 14 ? 1 : 0;
  return a;
}
const IN_MASK = Uint8Array.of(0, 1);

// The brain's major divisions, from the hierarchy: the structures at the top,
// one of them replaced by its parts again and again for as long as
// that leaves no more than BG_GROUPS (and one more surface for what is left
// over). `size` is the voxels of each region,
// `parents` the region each one is part of (0: none). Returns, for each
// division, { node, inside }: the region it is drawn in the colour of (-1 for
// what is left over), and a table over regions of what is in it.
function majorDivisions(size, parents, count) {
  const parent = (i) => {
    const p = parents ? parents[i] | 0 : 0;
    return p > 0 && p < count && p !== i ? p : 0;
  };
  const depth = new Int32Array(count), kids = Array.from({ length: count }, () => []);
  for (let i = 1; i < count; i++) {
    let d = 0;
    for (let p = parent(i); p && d < 64; p = parent(p)) d += 1;
    depth[i] = d;
    if (parent(i)) kids[parent(i)].push(i);
  }
  // Voxels of each region and of everything below it: deepest first.
  const total = Float64Array.from(size);
  const order = Array.from({ length: count - 1 }, (_, i) => i + 1).sort((a, b) => depth[b] - depth[a]);
  for (const i of order) if (parent(i) && depth[i] < 64) total[parent(i)] += total[i];
  let brain = 0;
  for (let i = 1; i < count; i++) brain += size[i];
  const part = (node, own) => ({ node, own, total: own ? size[node] : total[node] });
  let parts = [];
  const leftovers = []; // the few voxels a split structure has of its own
  for (let i = 1; i < count; i++) if (!parent(i) && total[i] > 0) parts.push(part(i, false));
  for (;;) {
    // The one whose parts would be the largest, among those that can be
    // split within the budget: thalamus from hypothalamus before the cortex
    // into its twenty areas.
    let best = -1, pieces = null, gain = 0;
    parts.forEach((p, k) => {
      if (p.own || p.total < 0.05 * brain) return; // small enough as it is
      const into = kids[p.node].filter((kid) => total[kid] > 0).map((kid) => part(kid, false));
      if (!into.length || p.total / into.length <= gain) return;
      // Voxels of its own, if it has many, are a part like its children.
      if (size[p.node] >= 0.015 * brain) into.push(part(p.node, true));
      if (parts.length - 1 + into.length > BG_GROUPS && parts.length > 1) return;
      best = k; pieces = into; gain = p.total / into.length;
    });
    if (best < 0) break;
    const split = parts[best].node;
    if (size[split] > 0 && size[split] < 0.015 * brain) leftovers.push(part(split, true));
    parts.splice(best, 1, ...pieces);
  }
  // Too many all the same (an atlas without a hierarchy), or too small to be
  // seen: the smallest are drawn as one.
  parts.sort((a, b) => b.total - a.total);
  const kept = parts.filter((p, k) => k < BG_GROUPS && p.total >= 0.0005 * brain);
  const rest = parts.slice(kept.length).concat(leftovers);
  const mark = (inside, p) => {
    if (p.own) { inside[p.node] = 1; return; }
    const stack = [p.node];
    while (stack.length) {
      const i = stack.pop();
      inside[i] = 1;
      if (depth[i] < 64) stack.push(...kids[i]);
    }
  };
  const groups = kept.map((p) => {
    const inside = new Uint8Array(count);
    mark(inside, p);
    return { node: p.node, inside };
  });
  if (rest.length) {
    const inside = new Uint8Array(count);
    for (const p of rest) mark(inside, p);
    groups.push({ node: rest.length === 1 ? rest[0].node : -1, inside });
  }
  return groups;
}

// ---- the 3D view: small matrices -------------------------------------------
// 3 × 3, as arrays of nine numbers, row by row.

const mul3 = (a, b) => {
  const out = new Array(9);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) out[3 * r + c] = a[3 * r] * b[c] + a[3 * r + 1] * b[3 + c] + a[3 * r + 2] * b[6 + c];
  }
  return out;
};
const apply3 = (m, v) => [0, 3, 6].map((r) => m[r] * v[0] + m[r + 1] * v[1] + m[r + 2] * v[2]);
const transpose3 = (m) => [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
function inverse3(m) {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h, B = f * g - d * i, C = d * h - e * g;
  const det = a * A + b * B + c * C || 1;
  return [A, c * h - b * i, b * f - c * e, B, a * i - c * g, c * d - a * f, C, b * g - a * h, a * e - b * d].map((x) => x / det);
}
// Turns about the axes of the screen: x to the right, y up, z towards the eye.
const turnX = (t) => [1, 0, 0, 0, Math.cos(t), -Math.sin(t), 0, Math.sin(t), Math.cos(t)];
const turnY = (t) => [Math.cos(t), 0, Math.sin(t), 0, 1, 0, -Math.sin(t), 0, Math.cos(t)];
const turnZ = (t) => [Math.cos(t), -Math.sin(t), 0, Math.sin(t), Math.cos(t), 0, 0, 0, 1];
// A rotation again, after many small turns have each left a little error.
function orthonormal(m) {
  const unit = (v) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
  const cross = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const x = unit([m[0], m[1], m[2]]), z = unit(cross(x, [m[3], m[4], m[5]])), y = cross(z, x);
  return [...x, ...y, ...z];
}

// ---- the 3D view -------------------------------------------------------------
//
// The brain as translucent surfaces, one per major division, in the atlas's
// colours; the highlighted regions among them, each a surface of its own and
// more opaque; and the probe, solid. Drawn with WebGL 2, and only when
// something changes.
//
// Translucent surfaces are blended without being sorted ("weighted blended"
// transparency: one pass over them, whatever their number and wherever the
// eye is), over the probe, which is drawn first and hides what is behind it.
// The picture is drawn larger than the screen and scaled down, which smooths
// its edges; while the view moves, only as large as keeps it fluid.
//
// `source`: { scene(), volume(), highlights } — what the explorer holds.

const VERTEX_3D = `#version 300 es
layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
uniform mat4 uMatrix;   // to the screen
uniform mat3 uNormal;   // normals, to the axes of the screen
uniform float uNear;    // depth, to "how near the eye": 1 in front of the brain, 0 behind it
out vec3 vNormal;
out float vNear;
void main() {
  gl_Position = uMatrix * vec4(aPosition, 1.0);
  vNormal = uNormal * aNormal;
  vNear = clamp(0.5 - gl_Position.z * uNear, 0.0, 1.0);
}`;

const LIGHT_3D = `
const vec3 LIGHT = vec3(0.3310, 0.5200, 0.7093);
vec3 facing() {            // the normal, on the side of the eye
  vec3 n = normalize(vNormal);
  return n.z < 0.0 ? -n : n;
}`;

const SOLID_3D = `#version 300 es
precision highp float;
in vec3 vNormal;
in float vNear;
uniform vec3 uColor;
uniform float uAlpha;
out vec4 oColor;
${LIGHT_3D}
void main() {
  vec3 n = facing();
  float shine = pow(max(dot(n, normalize(LIGHT + vec3(0.0, 0.0, 1.0))), 0.0), 30.0);
  oColor = vec4(uColor * (0.5 + 0.55 * max(dot(n, LIGHT), 0.0)) + 0.22 * shine, uAlpha);
}`;

// A translucent surface: more opaque where it is seen edge-on, which is what
// draws the shape of something one can see through.
const GLASS_3D = (blended) => `#version 300 es
precision highp float;
in vec3 vNormal;
in float vNear;
uniform vec3 uColor;
uniform float uAlpha;
uniform float uRim;
${blended ? "layout(location = 0) out vec4 oSum;\nlayout(location = 1) out vec4 oWeight;" : "out vec4 oColor;"}
${LIGHT_3D}
void main() {
  vec3 n = facing();
  vec3 colour = uColor * (0.66 + 0.4 * max(dot(n, LIGHT), 0.0));
  float alpha = clamp(uAlpha * (1.0 + uRim * pow(1.0 - n.z, 2.5)), 0.0, 0.96);
  ${blended ? `float weight = alpha * exp(5.0 * vNear);   // the nearer, the more it counts
  oSum = vec4(colour * weight, alpha);
  oWeight = vec4(weight, 0.0, 0.0, 0.0);` : "oColor = vec4(colour, alpha);"}
}`;

const SCREEN_3D = `#version 300 es
out vec2 vAt;
void main() {
  vAt = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(vAt * 2.0 - 1.0, 0.0, 1.0);
}`;

const COMPOSE_3D = `#version 300 es
precision highp float;
in vec2 vAt;
uniform sampler2D uSolid, uSum, uWeight;
uniform vec2 uUsed;      // the part of the textures that was drawn in
uniform vec2 uLast;      // and the middle of its last pixels
uniform bool uBlended;
out vec4 oColor;
void main() {
  vec2 at = min(vAt * uUsed, uLast);
  vec3 colour = texture(uSolid, at).rgb;
  if (uBlended) {
    vec4 sum = texture(uSum, at);          // rgb: colours × weights; a: what shows through
    float weight = texture(uWeight, at).r;
    colour = sum.rgb / max(weight, 1e-5) * (1.0 - sum.a) + colour * sum.a;
  }
  oColor = vec4(colour, 1.0);
}`;

function open3D(host, source) {
  const cell = make("div", "pxm-ex-3d", host);
  const canvas = make("canvas", null, cell), over = make("canvas", "pxm-ex-3d-over", cell);
  const title = make("div", "pxm-ex-title", cell, "3D view");
  const note = make("div", "pxm-ex-3d-note", cell, "");
  const help = make("div", "pxm-ex-3d-help", cell);
  help.innerHTML = "<b>Drag</b> to rotate; from <b>outside the circle</b>, to turn the brain in the plane of the screen."
    + " &nbsp;<b>Right button</b> (or Shift + drag) to pan. &nbsp;<b>Scroll</b> to zoom. &nbsp;<kbd>F</kbd> whole brain";
  const pen = over.getContext("2d");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const gl = canvas.getContext("webgl2", {
    antialias: true, alpha: false, depth: false, stencil: false, powerPreference: "high-performance",
  });
  let shown = false, disposed = false;
  const show = (on) => { shown = on; cell.style.display = on ? "block" : "none"; if (on) resize(); };
  if (!gl) {
    note.textContent = "This browser cannot draw the 3D view (it needs WebGL 2).";
    help.style.display = "none";
    const nothing = () => {};
    return { show: (on) => { cell.style.display = on ? "block" : "none"; }, resize: nothing, poseChanged: nothing,
      regionsChanged: nothing, reset: nothing, zoomBy: nothing, dispose: () => cell.remove() };
  }

  // ---- the camera ----------------------------------------------------------
  // No perspective: a length is the same wherever it is, as on the sections.
  // `turn` takes (AP, ML, DV) to the axes of the screen; `zoom` is µm per CSS
  // pixel; (panX, panY) is where the middle of the brain is on screen, in CSS
  // pixels from the middle of the view (y down).
  const START = mul3(turnX(0.42), mul3(turnY(0.62), [1, 0, 0, 0, 0, -1, 0, 1, 0])); // from the front, the left and above
  let turn = START, zoom = 1, fitZoom = 1, panX = 0, panY = 0;
  let W = 0, H = 0;
  const pivot = [0, 0, 0]; // the middle of the brain: what the view turns about
  let reach = 1;           // half its diagonal, µm
  let mode = null, lastX = 0, lastY = 0, frame = 0, settleTimer = 0, moving = false;

  const middle = () => [W / 2 + panX, H / 2 + panY];
  const orbit = () => ORBIT_RADIUS * Math.min(W, H);

  function frameBrain() {
    const { bounds } = source.scene();
    for (let c = 0; c < 3; c++) pivot[c] = (bounds.lo[c] + bounds.hi[c]) / 2;
    reach = 0.5 * Math.hypot(...[0, 1, 2].map((c) => bounds.hi[c] - bounds.lo[c]));
    const wasFit = zoom >= fitZoom * 0.999;
    fitZoom = (1.56 * reach) / (0.92 * Math.max(40, Math.min(W, H)));
    if (wasFit) zoom = fitZoom;
    zoom = Math.min(fitZoom * 2.5, Math.max(MIN_SCALE, zoom));
  }

  function reset() {
    turn = START; panX = 0; panY = 0; zoom = fitZoom;
    changed();
  }

  function zoomAt(sx, sy, factor) {
    const next = Math.min(fitZoom * 2.5, Math.max(MIN_SCALE, zoom * factor));
    // What is under the pointer stays under it.
    panX = sx - W / 2 - ((sx - W / 2 - panX) * zoom) / next;
    panY = sy - H / 2 - ((sy - H / 2 - panY) * zoom) / next;
    zoom = next;
    changed();
  }

  // ---- WebGL: programs, surfaces, and what is drawn into --------------------

  function program(vertex, fragment, names) {
    const id = gl.createProgram();
    for (const [type, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, text);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(id, shader);
    }
    gl.linkProgram(id);
    if (!gl.getProgramParameter(id, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(id));
    const at = {};
    for (const name of names) at[name] = gl.getUniformLocation(id, name);
    return { id, at };
  }

  // Float textures can be drawn into with one of these; without, surfaces
  // are blended in the order they come, which is not as true but still reads.
  let blended = !!(gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float"));
  const MESH_UNIFORMS = ["uMatrix", "uNormal", "uNear", "uColor", "uAlpha", "uRim"];
  const solid = program(VERTEX_3D, SOLID_3D, MESH_UNIFORMS);
  let glass = program(VERTEX_3D, GLASS_3D(blended), MESH_UNIFORMS);
  const compose = program(SCREEN_3D, COMPOSE_3D, ["uSolid", "uSum", "uWeight", "uUsed", "uLast", "uBlended"]);
  const blank = gl.createVertexArray(); // the composition draws no geometry of its own

  // Positions and normals, in one buffer each or interleaved (`stride` 24).
  function geometry(positions, normals, indices) {
    const vao = gl.createVertexArray(), buffers = [];
    gl.bindVertexArray(vao);
    const attribute = (location, data, stride, offset) => {
      if (data) {
        buffers.push(gl.createBuffer());
        gl.bindBuffer(gl.ARRAY_BUFFER, buffers[buffers.length - 1]);
        gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      }
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location, 3, gl.FLOAT, false, stride, offset);
    };
    if (normals) { attribute(0, positions, 0, 0); attribute(1, normals, 0, 0); }
    else { attribute(0, positions, 24, 0); attribute(1, null, 24, 12); }
    if (indices) {
      buffers.push(gl.createBuffer());
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffers[buffers.length - 1]);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    }
    gl.bindVertexArray(null);
    return { vao, buffers, indexed: !!indices, count: indices ? indices.length : positions.length / 6 };
  }

  function discard(shape) {
    if (!shape) return;
    gl.deleteVertexArray(shape.vao);
    for (const buffer of shape.buffers) gl.deleteBuffer(buffer);
  }

  // What a frame is drawn into before it reaches the screen: the solid things
  // with their depth, then the sums of the translucent ones. As large as the
  // picture is at rest; a moving one uses a corner of it.
  let target = null, restSize = 1, movingSize = dpr, quick = 0, lastFrame = 0;

  function allocate() {
    // Twice the screen's pixels each way where that fits in PIXELS_3D, and
    // never fewer than the screen has (unless it is very large).
    const fits = (pixels) => Math.sqrt(pixels / Math.max(1, W * H));
    restSize = Math.max(1, Math.min(fits(1.6 * PIXELS_3D), Math.max(dpr, Math.min(Math.max(2, 1.5 * dpr), fits(PIXELS_3D)))));
    movingSize = Math.min(restSize, movingSize);
    const w = Math.ceil(W * restSize), h = Math.ceil(H * restSize);
    if (target && target.w === w && target.h === h) return;
    release();
    const texture = (format) => {
      const id = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, id);
      gl.texStorage2D(gl.TEXTURE_2D, 1, format, w, h);
      for (const side of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, side, gl.LINEAR);
      for (const side of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, side, gl.CLAMP_TO_EDGE);
      return id;
    };
    const depth = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
    const into = (colours) => {
      const id = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, id);
      colours.forEach((colour, k) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + k, gl.TEXTURE_2D, colour, 0));
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
      gl.drawBuffers(colours.map((_, k) => gl.COLOR_ATTACHMENT0 + k));
      return gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE ? id : null;
    };
    target = { w, h, depth, textures: [texture(gl.RGBA8)], frames: [] };
    target.solid = into([target.textures[0]]);
    target.frames.push(target.solid);
    if (blended) {
      target.textures.push(texture(gl.RGBA16F), texture(gl.R16F));
      target.glass = into([target.textures[1], target.textures[2]]);
      target.frames.push(target.glass);
      if (!target.glass) {
        // Promised by the extension, but not kept: do without.
        blended = false;
        glass = program(VERTEX_3D, GLASS_3D(false), MESH_UNIFORMS);
      }
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  function release() {
    if (!target) return;
    for (const id of target.textures) gl.deleteTexture(id);
    for (const id of target.frames) if (id) gl.deleteFramebuffer(id);
    gl.deleteRenderbuffer(target.depth);
    target = null;
  }

  // ---- what is drawn --------------------------------------------------------

  const background = [];        // the brain's major divisions: { vao, count, colour }
  const regions = new Map();    // the highlighted regions, by id: the same
  let stats = null;             // { size, lo, hi } of every region, in voxels of the atlas held
  let ready = false, syncing = false, again = false;
  const pause = () => new Promise((resolve) => setTimeout(resolve, 0));

  // How many voxels each region has, and the box they are in: one pass over
  // the atlas, a run of equal voxels at a time, a little of it per frame.
  async function measure() {
    const { vol, cdim } = source.volume();
    const count = source.scene().regions.acronyms.length;
    const [nA, nM, nD] = cdim;
    const size = new Float64Array(count), lo = new Int32Array(3 * count).fill(1 << 30), hi = new Int32Array(3 * count).fill(-1);
    let since = performance.now();
    for (let a = 0; a < nA; a++) {
      for (let d = 0; d < nD; d++) {
        const row = (a * nD + d) * nM;
        let label = vol[row], start = 0;
        for (let m = 1; m <= nM; m++) {
          const next = m < nM ? vol[row + m] : -1;
          if (next === label) continue;
          if (label) {
            const k = 3 * label;
            size[label] += m - start;
            if (a < lo[k]) lo[k] = a;
            if (a > hi[k]) hi[k] = a;
            if (start < lo[k + 1]) lo[k + 1] = start;
            if (m - 1 > hi[k + 1]) hi[k + 1] = m - 1;
            if (d < lo[k + 2]) lo[k + 2] = d;
            if (d > hi[k + 2]) hi[k + 2] = d;
          }
          label = next; start = m;
        }
      }
      if (performance.now() - since > 12) {
        await pause();
        if (disposed) return false;
        since = performance.now();
      }
    }
    stats = { size, lo, hi };
    return true;
  }

  // The labels of the atlas on a grid of it: n[c] voxels along each of (AP,
  // ML, DV) from first[c], one every `step`. With where its corners are.
  function grid(first, step, n) {
    const { vol, cstride, kStride, kHalf, res } = source.volume();
    const labels = new Uint16Array(n[0] * n[1] * n[2]);
    for (let i0 = 0, o = 0; i0 < n[0]; i0++) {
      for (let i2 = 0; i2 < n[2]; i2++) {
        const row = (first[0] + i0 * step) * cstride[0] + (first[2] + i2 * step) * cstride[2] + first[1] * cstride[1];
        for (let i1 = 0; i1 < n[1]; i1++) labels[o++] = vol[row + i1 * step * cstride[1]];
      }
    }
    const cell3 = [0, 1, 2].map((c) => step * kStride * res[c]);
    const origin = [0, 1, 2].map((c) => (first[c] * kStride + kHalf) * res[c] - cell3[c] / 2);
    return { labels, n, origin, cell: cell3 };
  }

  const colourOf = (index) => {
    const { rgb } = source.scene().regions;
    return index < 0 ? [0.72, 0.72, 0.75] : [rgb[3 * index] / 255, rgb[3 * index + 1] / 255, rgb[3 * index + 2] / 255];
  };

  function add(surface, colour) {
    if (!surface) return null;
    return { ...geometry(surface.positions, surface.normals, surface.indices), colour };
  }

  async function build() {
    try {
      note.textContent = "Reading the atlas…";
      await pause();
      if (!(await measure())) return;
      const { cdim } = source.volume(), scene = source.scene();
      const count = scene.regions.acronyms.length;
      const groups = majorDivisions(stats.size, scene.regions.parents, count);
      // One grid for all of them: the whole atlas, as coarse as it takes.
      const step = Math.max(1, Math.ceil(Math.cbrt((cdim[0] * cdim[1] * cdim[2]) / BG_CELLS) - 1e-9));
      const half = Math.floor(step / 2);
      const whole = grid([half, half, half], step, cdim.map((size) => Math.floor((size - 1 - half) / step) + 1));
      for (let k = 0; k < groups.length; k++) {
        note.textContent = `Shaping the brain… ${k + 1} / ${groups.length}`;
        const mask = tidyMask(whole.labels, whole.n, groups[k].inside);
        const shape = add(surfaceOf(mask, whole.n, IN_MASK, whole.origin, whole.cell), colourOf(groups[k].node));
        if (shape) background.push(shape);
        changed();
        await pause();
        if (disposed) return;
      }
      ready = true;
      note.textContent = "";
      regionsChanged();
    } catch (error) {
      note.textContent = `The 3D view could not be made: ${error.message}`;
    }
  }

  // The highlighted regions have a surface each, made in the box the region
  // is in: as fine as the atlas for a small one. Kept for as long as the
  // region is in the list.
  async function regionsChanged() {
    if (!ready || disposed) return;
    if (syncing) { again = true; return; }
    syncing = true;
    do {
      again = false;
      const wanted = source.highlights.regions;
      for (const [id, shape] of regions) {
        if (!wanted.some((region) => region.id === id)) { discard(shape); regions.delete(id); }
      }
      const count = source.scene().regions.acronyms.length;
      for (const region of wanted) {
        if (regions.has(region.id) || disposed) continue;
        note.textContent = `Shaping ${region.acronym}…`;
        await pause();
        const inside = new Uint8Array(count), lo = [1 << 30, 1 << 30, 1 << 30], hi = [-1, -1, -1];
        for (const index of region.indices) {
          if (!(index > 0 && index < count) || !stats.size[index]) continue;
          inside[index] = 1;
          for (let c = 0; c < 3; c++) {
            lo[c] = Math.min(lo[c], stats.lo[3 * index + c]);
            hi[c] = Math.max(hi[c], stats.hi[3 * index + c]);
          }
        }
        let shape = null;
        if (hi[0] >= lo[0]) {
          const voxels = (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1);
          const step = Math.max(1, Math.ceil(Math.cbrt(voxels / REGION_CELLS) - 1e-9));
          const first = lo.map((value, c) => value + Math.min(Math.floor(step / 2), hi[c] - value));
          const box = grid(first, step, first.map((value, c) => Math.floor((hi[c] - value) / step) + 1));
          shape = add(surfaceOf(box.labels, box.n, inside, box.origin, box.cell), colourOf(region.index));
        }
        // A region the atlas paints nowhere has no surface: remembered as
        // such, so that it is not looked for again.
        if (!disposed) regions.set(region.id, shape);
        changed();
      }
      note.textContent = "";
    } while (again && !disposed);
    syncing = false;
    changed();
  }

  // ---- the probe -------------------------------------------------------------
  // As in the sections close up, but solid: each shank a blade at its real
  // width and thickness (no thinner than can be seen from afar), with its
  // tapered tip, under the wider base it hangs from; and, close enough, the
  // electrodes on its two faces.

  let probe = null, probeKey = "", sites = null, sitesKey = null;
  const ball = (() => {       // a unit sphere, for the insertion point and the landmark
    const data = [], rings = 10, slices = 16;
    const point = (i, j) => {
      const polar = (Math.PI * i) / rings, around = (2 * Math.PI * j) / slices;
      const p = [Math.sin(polar) * Math.cos(around), Math.cos(polar), Math.sin(polar) * Math.sin(around)];
      data.push(...p, ...p);
    };
    for (let i = 0; i < rings; i++) {
      for (let j = 0; j < slices; j++) {
        point(i, j); point(i + 1, j); point(i + 1, j + 1);
        point(i, j); point(i + 1, j + 1); point(i, j + 1);
      }
    }
    return geometry(new Float32Array(data), null, null);
  })();

  // Triangles in the probe's own axes, written out in the brain's.
  function solidWriter() {
    const p = source.scene().probe, data = [];
    const place = (x, y, z) => [0, 1, 2].map((c) => p.origin[c] + x * p.ex[c] + y * p.ey[c] + z * p.ez[c]);
    const along = (x, y, z) => [0, 1, 2].map((c) => x * p.ex[c] + y * p.ey[c] + z * p.ez[c]);
    const quad = (a, b, c, d, normal) => {
      const n = along(...normal);
      for (const corner of [a, b, c, a, c, d]) data.push(...place(...corner), ...n);
    };
    return { data, quad };
  }

  function shapeProbe() {
    const p = source.scene().probe;
    // No thinner than about two pixels, so that a shank is seen from afar.
    const hw = Math.max(p.shank_width / 2, 1.1 * zoom), ht = Math.max(p.shank_thickness / 2, 0.8 * zoom);
    const key = `${hw}|${ht}`;
    if (probe && probeKey === key) return;
    discard(probe);
    const { data, quad } = solidWriter();
    const top = p.y_top, taper = Math.min(-p.electrode_size, -0.2 * p.tip_length);
    for (const xc of p.shank_centres) {
      const outline = [[xc - hw, top], [xc - hw, taper], [xc, -p.tip_length], [xc + hw, taper], [xc + hw, top]];
      for (const z of [ht, -ht]) {
        const [a, b, c, d, e] = outline.map(([x, y]) => [x, y, z]);
        quad(a, b, c, c, [0, 0, z]);   // the tip's triangle
        quad(a, c, d, e, [0, 0, z]);
      }
      outline.forEach(([x0, y0], k) => {
        const [x1, y1] = outline[(k + 1) % outline.length];
        const length = Math.hypot(x1 - x0, y1 - y0) || 1;
        quad([x0, y0, ht], [x1, y1, ht], [x1, y1, -ht], [x0, y0, -ht], [(y1 - y0) / length, (x0 - x1) / length, 0]);
      });
    }
    const shanks = data.length / 6;
    // The base: the slab the shanks are cut from, wider and thicker than they.
    const left = Math.min(...p.shank_centres), right = Math.max(...p.shank_centres);
    const halfWidth = Math.max(PROBE_BASE_UM[0], right - left + 2 * p.shank_width + 300) / 2, centre = (left + right) / 2;
    const x0 = centre - halfWidth, x1 = centre + halfWidth, y0 = top, y1 = top + PROBE_BASE_UM[1];
    const hz = Math.max(PROBE_BASE_UM[2] / 2, ht * 1.6);
    for (const z of [hz, -hz]) quad([x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z], [0, 0, z]);
    for (const [xa, ya, xb, yb, nx, ny] of [[x0, y0, x1, y0, 0, -1], [x1, y0, x1, y1, 1, 0], [x1, y1, x0, y1, 0, 1], [x0, y1, x0, y0, -1, 0]]) {
      quad([xa, ya, hz], [xb, yb, hz], [xb, yb, -hz], [xa, ya, -hz], [nx, ny, 0]);
    }
    probe = { ...geometry(new Float32Array(data), null, null), shanks };
    probeKey = key;
  }

  // The electrodes, a square each on both faces of its shank: the selected
  // ones first. Made when the view first comes close enough to show them.
  function shapeSites() {
    const p = source.scene().probe;
    if (sites && sitesKey === p) return;
    discard(sites);
    const { data, quad } = solidWriter();
    const he = p.electrode_size / 2, lift = p.shank_thickness / 2 + 0.4;
    let selected = 0;
    for (const wanted of [1, 0]) {
      for (let n = 0; n < p.x.length; n++) {
        if (p.selected[n] !== wanted) continue;
        const x = p.x[n], y = p.y[n];
        for (const z of [lift, -lift]) quad([x - he, y - he, z], [x + he, y - he, z], [x + he, y + he, z], [x - he, y + he, z], [0, 0, z]);
      }
      if (wanted) selected = data.length / 6;
    }
    sites = { ...geometry(new Float32Array(data), null, null), selected };
    sitesKey = p;
  }

  // ---- a frame ----------------------------------------------------------------

  // The 4 × 4 that takes points to the screen, for points that are `matrix`
  // × point + `shift` away from the middle of the brain, along the screen's axes.
  function toScreen(matrix, shift) {
    const sx = 2 / (W * zoom), sy = 2 / (H * zoom), sz = -1 / (reach + PROBE_REACH_UM);
    return new Float32Array([
      matrix[0] * sx, matrix[3] * sy, matrix[6] * sz, 0,
      matrix[1] * sx, matrix[4] * sy, matrix[7] * sz, 0,
      matrix[2] * sx, matrix[5] * sy, matrix[8] * sz, 0,
      shift[0] * sx + (2 * panX) / W, shift[1] * sy - (2 * panY) / H, shift[2] * sz, 1,
    ]);
  }
  const columns = (m) => new Float32Array(transpose3(m)); // as WebGL reads a matrix

  function place(shader, matrix, shift, normal) {
    gl.uniformMatrix4fv(shader.at.uMatrix, false, toScreen(matrix, shift));
    gl.uniformMatrix3fv(shader.at.uNormal, false, columns(normal));
    gl.uniform1f(shader.at.uNear, (reach + PROBE_REACH_UM) / (2 * reach));
  }

  function paint(shader, shape, colour, alpha, rim, first, count) {
    gl.uniform3fv(shader.at.uColor, colour);
    gl.uniform1f(shader.at.uAlpha, alpha);
    if (shader.at.uRim) gl.uniform1f(shader.at.uRim, rim);
    gl.bindVertexArray(shape.vao);
    if (shape.indexed) gl.drawElements(gl.TRIANGLES, shape.count, gl.UNSIGNED_INT, 0);
    else gl.drawArrays(gl.TRIANGLES, first || 0, count === undefined ? shape.count : count);
  }

  function paintProbe(alpha) {
    const scene = source.scene(), back = apply3(turn, pivot).map((value) => -value);
    gl.useProgram(solid.id);
    place(solid, turn, back, turn);
    shapeProbe();
    paint(solid, probe, PROBE_RGB, alpha, 0, 0, probe.shanks);
    paint(solid, probe, PROBE_BASE_RGB, alpha, 0, probe.shanks, probe.count - probe.shanks);
    if (scene.probe.electrode_size / zoom >= 1.5) {
      shapeSites();
      paint(solid, sites, SITE_ON_RGB, alpha, 0, 0, sites.selected);
      paint(solid, sites, SITE_OFF_RGB, alpha, 0, sites.selected, sites.count - sites.selected);
    }
    // The insertion point and the landmark: beads, the same size on screen
    // whatever the zoom.
    const bead = (point, colour) => {
      if (!point) return;
      const size = 4.5 * zoom;
      place(solid, turn.map((value) => value * size), apply3(turn, point.map((value, c) => value - pivot[c])), turn);
      paint(solid, ball, colour, alpha, 0);
    };
    bead(scene.markers.entry, ENTRY_RGB);
    bead(scene.markers.bregma, [0.05, 0.05, 0.07]);
  }

  function paintSurfaces() {
    const { to_atlas: toAtlas } = source.scene();
    // Surfaces are in the atlas's own µm: back through the transformation.
    const fromAtlas = inverse3(toAtlas.matrix), matrix = mul3(turn, fromAtlas);
    const shift = apply3(matrix, toAtlas.offset).map((value, c) => -value - apply3(turn, pivot)[c]);
    gl.useProgram(glass.id);
    place(glass, matrix, shift, mul3(turn, transpose3(toAtlas.matrix)));
    let any = false;
    for (const shape of regions.values()) any = any || !!shape;
    // The rest of the brain steps back when something is highlighted.
    for (const shape of background) paint(glass, shape, shape.colour, any ? ALPHA_BRAIN_BEHIND : ALPHA_BRAIN, 1.6);
    for (const shape of regions.values()) if (shape) paint(glass, shape, shape.colour, ALPHA_REGION, 0.5);
  }

  function render() {
    frame = 0;
    if (disposed || !shown || W < 2 || H < 2 || gl.isContextLost()) return;
    if (moving) {
      // As large as this machine draws without falling behind the mouse:
      // smaller after a slow frame, larger again after a run of quick ones.
      const now = performance.now(), took = now - lastFrame;
      if (lastFrame && took < 150) {
        if (took > 30) { movingSize = Math.max(0.6, movingSize * 0.85); quick = 0; }
        else if (took < 20 && ++quick > 12) { movingSize = Math.min(restSize, movingSize * 1.1); quick = 0; }
      }
      lastFrame = now;
    } else {
      lastFrame = 0;
    }
    const size = moving ? Math.min(movingSize, restSize) : restSize;
    const w = Math.max(2, Math.min(target.w, Math.round(W * size))), h = Math.max(2, Math.min(target.h, Math.round(H * size)));

    gl.bindFramebuffer(gl.FRAMEBUFFER, target.solid);
    gl.viewport(0, 0, w, h);
    gl.disable(gl.BLEND);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.clearColor(1, 1, 1, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    paintProbe(1);

    // The translucent surfaces: behind the probe they are not drawn, and
    // none hides another.
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    if (blended) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, target.glass);
      gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 1]);
      gl.clearBufferfv(gl.COLOR, 1, [0, 0, 0, 0]);
      // Colours and weights add up; what shows through is multiplied down.
      gl.blendFuncSeparate(gl.ONE, gl.ONE, gl.ZERO, gl.ONE_MINUS_SRC_ALPHA);
    } else {
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    }
    paintSurfaces();

    // To the screen, then the probe once more, faintly and over everything:
    // however much of the brain is in front of it, it is never lost.
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.useProgram(compose.id);
    target.textures.forEach((id, k) => { gl.activeTexture(gl.TEXTURE0 + k); gl.bindTexture(gl.TEXTURE_2D, id); });
    gl.uniform1i(compose.at.uSolid, 0);
    gl.uniform1i(compose.at.uSum, blended ? 1 : 0);
    gl.uniform1i(compose.at.uWeight, blended ? 2 : 0);
    gl.uniform1i(compose.at.uBlended, blended ? 1 : 0);
    gl.uniform2f(compose.at.uUsed, w / target.w, h / target.h);
    gl.uniform2f(compose.at.uLast, (w - 0.5) / target.w, (h - 0.5) / target.h);
    gl.bindVertexArray(blank);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    paintProbe(ALPHA_PROBE_THROUGH);
    gl.bindVertexArray(null);

    sketch();
    cell.dataset.size = size.toFixed(2);
    cell.dataset.frames = String(Number(cell.dataset.frames || 0) + 1);
    cell.dataset.triangles = String(Math.round([...background, ...regions.values()].reduce((sum, shape) => sum + (shape ? shape.count / 3 : 0), 0)));
  }

  // Over the picture: the circle that tells a rotation from a turn in the
  // plane of the screen, and which way the brain is facing.
  function sketch() {
    pen.setTransform(dpr, 0, 0, dpr, 0, 0);
    pen.clearRect(0, 0, W, H);
    const [cx, cy] = middle();
    pen.beginPath();
    pen.arc(cx, cy, orbit(), 0, 2 * Math.PI);
    pen.strokeStyle = mode === "orbit" || mode === "roll" ? "rgba(40, 60, 110, 0.5)" : "rgba(60, 60, 80, 0.22)";
    pen.lineWidth = mode === "roll" ? 2 : 1.2;
    pen.setLineDash([7, 5]);
    pen.stroke();
    pen.setLineDash([]);
    // Anterior, left and dorsal, as arrows from a corner of the view.
    const ox = W - 62, oy = H - 60, length = 36;
    const arrows = [["A", [-1, 0, 0]], ["L", [0, 1, 0]], ["D", [0, 0, -1]]]
      .map(([name, axis]) => ({ name, to: apply3(turn, axis) }))
      .sort((a, b) => a.to[2] - b.to[2]); // the one pointing away first
    pen.font = "600 12px system-ui, sans-serif";
    pen.textAlign = "center"; pen.textBaseline = "middle"; pen.lineCap = "round";
    for (const { name, to } of arrows) {
      const shade = 0.45 + 0.55 * (0.5 + 0.5 * to[2]);
      pen.strokeStyle = pen.fillStyle = `rgba(40, 40, 52, ${shade.toFixed(2)})`;
      pen.lineWidth = 2;
      pen.beginPath();
      pen.moveTo(ox, oy);
      pen.lineTo(ox + length * to[0], oy - length * to[1]);
      pen.stroke();
      pen.fillText(name, ox + (length + 10) * to[0], oy - (length + 10) * to[1]);
    }
  }

  function draw() {
    if (!frame && !disposed && shown) frame = requestAnimationFrame(render);
  }

  // Something changed: drawn light while it moves, in full once it has stopped.
  function changed() {
    moving = true;
    clearTimeout(settleTimer);
    settleTimer = setTimeout(() => { moving = false; draw(); }, SETTLE_MS);
    draw();
  }

  function resize() {
    if (!shown || disposed) return;
    W = cell.clientWidth; H = cell.clientHeight;
    if (W < 2 || H < 2) return;
    for (const node of [canvas, over]) {
      const w = Math.round(W * dpr), h = Math.round(H * dpr);
      if (node.width !== w || node.height !== h) { node.width = w; node.height = h; }
    }
    allocate();
    frameBrain();
    changed();
  }

  function poseChanged() {
    discard(probe); probe = null; // where it is, and perhaps which electrodes
    frameBrain();
    changed();
  }

  // ---- the mouse ------------------------------------------------------------

  const local = (event) => {
    const box = over.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top];
  };
  const outside = (sx, sy) => {
    const [cx, cy] = middle();
    return Math.hypot(sx - cx, sy - cy) > orbit();
  };
  over.addEventListener("pointerdown", (event) => {
    const active = focused();
    if (isField(active)) active.blur();
    try { over.setPointerCapture(event.pointerId); } catch (error) { /* not a live pointer */ }
    const [sx, sy] = local(event);
    mode = event.button !== 0 || event.shiftKey ? "pan" : outside(sx, sy) ? "roll" : "orbit";
    lastX = sx; lastY = sy;
    over.style.cursor = mode === "pan" ? "move" : mode === "roll" ? TURN_CURSOR : "grabbing";
    event.preventDefault();
    draw();
  });
  over.addEventListener("pointermove", (event) => {
    const [sx, sy] = local(event);
    if (!mode) {
      over.style.cursor = outside(sx, sy) ? TURN_CURSOR : "grab";
      return;
    }
    if (mode === "pan") {
      panX += sx - lastX; panY += sy - lastY;
    } else if (mode === "orbit") {
      // The brain follows the pointer: across the circle is about a half turn.
      const perPixel = 1.5 / orbit();
      turn = mul3(mul3(turnY((sx - lastX) * perPixel), turnX((sy - lastY) * perPixel)), turn);
    } else {
      // Round the middle of the circle, by the angle the pointer went round it.
      const [cx, cy] = middle();
      turn = mul3(turnZ(Math.atan2(cy - sy, sx - cx) - Math.atan2(cy - lastY, lastX - cx)), turn);
    }
    turn = orthonormal(turn);
    lastX = sx; lastY = sy;
    changed();
  });
  const release3 = () => { mode = null; over.style.cursor = "grab"; draw(); };
  over.addEventListener("pointerup", release3);
  over.addEventListener("pointercancel", release3);
  over.addEventListener("contextmenu", (event) => event.preventDefault());
  over.addEventListener("dblclick", reset);
  over.addEventListener("wheel", (event) => {
    event.preventDefault();
    const [sx, sy] = local(event);
    const delta = event.deltaMode === 1 ? event.deltaY * 16 : event.deltaMode === 2 ? event.deltaY * 400 : event.deltaY;
    zoomAt(sx, sy, Math.exp(Math.min(300, Math.max(-300, delta)) * 0.0018));
  }, { passive: false });
  canvas.addEventListener("webglcontextlost", (event) => {
    event.preventDefault();
    note.textContent = "The 3D view was interrupted by the browser: close the explorer and open it again.";
  });

  title.textContent = `3D view · ${source.scene().atlas}`;
  build();

  return {
    show, resize, poseChanged, regionsChanged, reset,
    zoomBy: (factor) => zoomAt(W / 2 + panX, H / 2 + panY, factor),
    dispose() {
      disposed = true;
      clearTimeout(settleTimer);
      cancelAnimationFrame(frame);
      const lose = gl.getExtension("WEBGL_lose_context");
      if (lose) lose.loseContext(); // hands the memory back now, not when the page goes
      cell.remove();
    },
  };
}

// The pixels a stroke of half width `radius` (in pixels) covers around the
// middle of the side two neighbouring pixels share, and how much of each: as
// [dx, dy, cover (0–255)] triplets from the first of the two, `across` for
// its right neighbour and `down` for the one below. Soft at the rim, so that
// the stroke of a slanted border is a line and not a staircase.
const strokes = new Map();
function strokeFor(radius) {
  const key = Math.round(radius * 8);
  let stroke = strokes.get(key);
  if (!stroke) {
    const r = key / 8, reach = Math.ceil(r + 0.5), across = [], down = [];
    for (let b = -reach; b <= reach; b++) {
      for (let a = -reach; a <= reach + 1; a++) {
        const cover = Math.round(255 * Math.min(1, r + 0.5 - Math.hypot(a - 0.5, b)));
        if (cover > 0) { across.push(a, b, cover); down.push(b, a, cover); }
      }
    }
    stroke = { across: Int16Array.from(across), down: Int16Array.from(down) };
    strokes.set(key, stroke);
  }
  return stroke;
}

// `controls`: { el, park() } — the copy of the placement controls, and how to
// put it away again — or null if there is none. `highlights`: { atlas,
// regions } — the regions being highlighted, kept by the caller so that they
// are still there when the explorer is opened again.
function openExplorer(model, controls, highlights, onClosed) {
  const root = make("div", "pxm-ex", document.body);
  make("style", null, root, CSS);
  const bar = make("div", "pxm-ex-bar", root);
  const heading = make("b", null, bar, "Atlas explorer");
  const spaceButton = make("button", null, bar, "3D view");
  spaceButton.title = "Swap the three sections for a 3D view of the brain, with the probe in it "
    + "and the highlighted regions standing out.";
  spaceButton.disabled = true;
  const sideButton = make("button", null, bar, "");
  const moveButton = make("button", "pxm-ex-act", bar, "Move probe tip to cross");
  moveButton.title = "Put the probe's tip (its lowest electrode) where the cross is. "
    + "Pitch, yaw and roll are kept.";
  moveButton.disabled = true;
  const tipButton = make("button", null, bar, "Go to probe tip");
  const fitButton = make("button", null, bar, "Whole brain");
  const closeButton = make("button", null, bar, "Close ✕");
  const body = make("div", "pxm-ex-body", root);
  const side = make("div", "pxm-ex-side", body);
  make("h3", null, side, "Anatomical overlay 🧠");
  const sideAtlas = make("div", "pxm-ex-side-atlas", side, "");
  if (controls) side.appendChild(controls.el);
  // "Highlight regions": not one of the anatomy panel's controls, so not in
  // the copy of them; it is the explorer's own.
  const hlBox = make("div", "pxm-ex-hl", side);
  const hlTitle = make("div", "pxm-ex-hl-title", hlBox, "Highlight regions 🖍️");
  hlTitle.title = "Search the atlas for a region by acronym or name, then click a result: "
    + "the region is added to the list below and outlined on the three views. "
    + "Click the cross beside a region of the list to stop highlighting it.";
  const hlInput = make("input", null, hlBox);
  hlInput.type = "text";
  hlInput.spellcheck = false;
  hlInput.autocomplete = "off";
  hlInput.placeholder = "Region acronym or name, e.g. VISp or primary visual";
  hlInput.disabled = true; // until there is an atlas to search
  const hlResults = make("div", "pxm-ex-hl-results", hlBox);
  hlResults.style.display = "none";
  const hlStatus = make("div", "pxm-ex-hl-status", hlBox);
  const hlList = make("div", "pxm-ex-hl-list", hlBox);
  let sideShown = window.innerWidth >= 1000;
  const showSide = () => {
    side.style.display = sideShown ? "" : "none";
    sideButton.textContent = sideShown ? "Hide probe controls" : "Show probe controls";
  };
  showSide();
  const grid = make("div", "pxm-ex-grid", body);
  const wait = make("div", "pxm-ex-wait", grid, "Loading the atlas…");
  const tooltip = make("div", "pxm-ex-tip", root);

  let scene = null;
  let closed = false;
  let vol = null, cdim = null, cstride = null, kStride = 1, kHalf = 0;
  let res = null, shape = null, M = null, T = null, lo = null, hi = null;
  let pal32 = null, edge32 = 0, minRes = 1;
  const cross = [0, 0, 0];
  const center = [0, 0, 0];
  let scale = 1, fitScale = 1;
  let views = [];
  let info = null;
  let interacting = false, settleTimer = 0, frame = 0, token = 0, refining = false;
  let movingPixels = MOVING_PIXELS_START;
  let minToken = 0; // detail asked for before the brain last changed shape is void
  let hover = null; // {view, label, point}
  // Highlighted regions. `hlGroup` gives, for each region index, a number
  // standing for the set of highlighted regions it belongs to (0: none): an
  // outline runs wherever two neighbouring pixels differ in it. Null while
  // nothing is highlighted.
  let hlGroup = null, hlVersion = 0, hl32 = 0;
  let hits = new Int32Array(4096), touched = new Int32Array(16384);
  let matches = [], searchToken = 0, searchTimer = 0;
  let space = null, inSpace = false; // the 3D view, once asked for, and whether it is up
  // Whether the Ctrl key itself is down. A wheel event says so too, but also
  // of a pinch on a trackpad, which has to keep zooming: the key is followed
  // from the keyboard and from the pointer, which a pinch leaves alone.
  let ctrlDown = false;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  function close() {
    if (closed) return;
    closed = true;
    clearTimeout(settleTimer);
    clearTimeout(searchTimer);
    cancelAnimationFrame(frame);
    window.removeEventListener("keydown", onKey, true);
    for (const type of ["keydown", "keyup", "blur"]) window.removeEventListener(type, onCtrl, true);
    observer.disconnect();
    if (space) space.dispose();
    if (controls) controls.park(); // before the node it sits in goes
    root.remove();
    try { model.send_msg({ type: "close" }); } catch (error) { /* session gone */ }
    onClosed();
  }

  function fail(message) {
    wait.textContent = message;
    wait.style.display = "flex";
  }

  // ---- geometry ---------------------------------------------------------

  const shown = (p) => [0, 1, 2].map((c) => scene.display.offset[c] + scene.display.sign[c] * p[c]);

  function toScreen(v, p) {
    return [(p[v.x] - center[v.x]) / scale + v.W / 2, (p[v.y] - center[v.y]) / scale + v.H / 2];
  }

  function fromScreen(v, sx, sy) {
    const p = cross.slice();
    p[v.x] = center[v.x] + (sx - v.W / 2) * scale;
    p[v.y] = center[v.y] + (sy - v.H / 2) * scale;
    return p;
  }

  function labelAt(p) {
    // Region index at a point: from a sharp view if one holds it, else coarse.
    for (const v of views) {
      const d = v.detail;
      if (!d || Math.abs(d.fixed - p[v.fixed]) > 1e-6) continue;
      const i = Math.round((p[v.x] - d.x0) / d.pitch), j = Math.round((p[v.y] - d.y0) / d.pitch);
      if (i >= 0 && i < d.w && j >= 0 && j < d.h) return d.labels[j * d.w + i];
    }
    let index = 0;
    for (let c = 0; c < 3; c++) {
      const n = Math.floor((M[3 * c] * p[0] + M[3 * c + 1] * p[1] + M[3 * c + 2] * p[2] + T[c]) / res[c] + 0.5);
      if (n < 0 || n >= shape[c]) return 0;
      index += Math.min((n / kStride) | 0, cdim[c] - 1) * cstride[c];
    }
    return vol[index];
  }

  // ---- drawing the brain ------------------------------------------------

  function sampleCoarse(v, L, w, h, sx0, sy0, step, smooth) {
    const p0 = [0, 0, 0];
    p0[v.fixed] = cross[v.fixed]; p0[v.x] = sx0; p0[v.y] = sy0;
    // Voxel coordinates are affine in the pixel: base + i * dx + j * dy.
    const b = [0, 0, 0], dx = [0, 0, 0], dy = [0, 0, 0];
    for (let c = 0; c < 3; c++) {
      b[c] = (M[3 * c] * p0[0] + M[3 * c + 1] * p0[1] + M[3 * c + 2] * p0[2] + T[c]) / res[c];
      dx[c] = (M[3 * c + v.x] * step) / res[c];
      dy[c] = (M[3 * c + v.y] * step) / res[c];
    }
    const n0 = shape[0], n1 = shape[1], n2 = shape[2];
    const c0 = cdim[0] - 1, c1 = cdim[1] - 1, c2 = cdim[2] - 1;
    const s0 = cstride[0], s1 = cstride[1], s2 = cstride[2];
    const k = kStride, half = kHalf;
    let o = 0;
    if (!smooth) {
      for (let j = 0; j < h; j++) {
        const r0 = b[0] + j * dy[0] + 0.5, r1 = b[1] + j * dy[1] + 0.5, r2 = b[2] + j * dy[2] + 0.5;
        for (let i = 0; i < w; i++, o++) {
          const a0 = Math.floor(r0 + i * dx[0]), a1 = Math.floor(r1 + i * dx[1]), a2 = Math.floor(r2 + i * dx[2]);
          if (a0 < 0 || a0 >= n0 || a1 < 0 || a1 >= n1 || a2 < 0 || a2 >= n2) { L[o] = 0; continue; }
          let q0 = (a0 / k) | 0, q1 = (a1 / k) | 0, q2 = (a2 / k) | 0;
          if (q0 > c0) q0 = c0;
          if (q1 > c1) q1 = c1;
          if (q2 > c2) q2 = c2;
          L[o] = vol[q0 * s0 + q1 * s1 + q2 * s2];
        }
      }
      return;
    }
    // Smooth: vote among the four coarse voxels around the point, in the two
    // atlas axes the view runs along; nearest along the third.
    const f = v.fixed, ax = v.x, ay = v.y;
    const nf = shape[f], nx = shape[ax], ny = shape[ay];
    const cf = cdim[f] - 1, cx = cdim[ax] - 1, cy = cdim[ay] - 1;
    const sf = cstride[f], sx = cstride[ax], sy = cstride[ay];
    for (let j = 0; j < h; j++) {
      const rf = b[f] + j * dy[f], rx = b[ax] + j * dy[ax], ry = b[ay] + j * dy[ay];
      for (let i = 0; i < w; i++, o++) {
        const vf = rf + i * dx[f], vx = rx + i * dx[ax], vy = ry + i * dx[ay];
        if (vf < -0.5 || vf >= nf - 0.5 || vx < -0.5 || vx >= nx - 0.5 || vy < -0.5 || vy >= ny - 0.5) {
          L[o] = 0; continue;
        }
        let qf = Math.floor((vf + 0.5) / k);
        if (qf > cf) qf = cf;
        const ux = (vx - half) / k, uy = (vy - half) / k;
        let x0 = Math.floor(ux), y0 = Math.floor(uy);
        let fx = ux - x0, fy = uy - y0;
        if (x0 < 0) { x0 = 0; fx = 0; } else if (x0 >= cx) { x0 = cx; fx = 0; }
        if (y0 < 0) { y0 = 0; fy = 0; } else if (y0 >= cy) { y0 = cy; fy = 0; }
        const x1 = x0 < cx ? x0 + 1 : x0, y1 = y0 < cy ? y0 + 1 : y0;
        const base = qf * sf;
        const a = vol[base + x0 * sx + y0 * sy], bb = vol[base + x1 * sx + y0 * sy];
        const c = vol[base + x0 * sx + y1 * sy], d = vol[base + x1 * sx + y1 * sy];
        L[o] = vote(a, bb, c, d, fx, fy);
      }
    }
  }

  function sampleDetail(d, L, w, sx0, sy0, step, i0, i1, j0, j1, smooth) {
    const src = d.labels, dw = d.w, dh = d.h;
    for (let j = j0; j <= j1; j++) {
      const uy = (sy0 + j * step - d.y0) / d.pitch;
      let o = j * w + i0;
      if (!smooth) {
        const row = Math.min(dh - 1, Math.max(0, Math.floor(uy + 0.5))) * dw;
        for (let i = i0; i <= i1; i++, o++) {
          const col = Math.floor((sx0 + i * step - d.x0) / d.pitch + 0.5);
          L[o] = src[row + (col < 0 ? 0 : col >= dw ? dw - 1 : col)];
        }
        continue;
      }
      let y0 = Math.floor(uy), fy = uy - y0;
      if (y0 < 0) { y0 = 0; fy = 0; } else if (y0 >= dh - 1) { y0 = dh - 1; fy = 0; }
      const rowA = y0 * dw, rowB = (y0 < dh - 1 ? y0 + 1 : y0) * dw;
      for (let i = i0; i <= i1; i++, o++) {
        const ux = (sx0 + i * step - d.x0) / d.pitch;
        let x0 = Math.floor(ux), fx = ux - x0;
        if (x0 < 0) { x0 = 0; fx = 0; } else if (x0 >= dw - 1) { x0 = dw - 1; fx = 0; }
        const x1 = x0 < dw - 1 ? x0 + 1 : x0;
        L[o] = vote(src[rowA + x0], src[rowA + x1], src[rowB + x0], src[rowB + x1], fx, fy);
      }
    }
  }

  function detailFor(v) {
    const d = v.detail;
    return d && Math.abs(d.fixed - cross[v.fixed]) < 1e-6 ? d : null;
  }

  function renderBase(v, q) {
    const w = Math.max(2, Math.round(v.W * q)), h = Math.max(2, Math.round(v.H * q));
    if (v.base.width !== w || v.base.height !== h) {
      v.base.width = w; v.base.height = h; v.image = null;
    }
    if (!v.L || v.L.length !== w * h) v.L = new Uint16Array(w * h);
    const L = v.L;
    const step = (scale * v.W) / w; // µm per rendered pixel
    const sx0 = center[v.x] - (w / 2 - 0.5) * step, sy0 = center[v.y] - (h / 2 - 0.5) * step;
    // Smooth borders wherever they would show as a staircase: a voxel of the
    // volume wider than a pixel, also in the lighter picture of a moving view.
    const smooth = q >= 1 || kStride * minRes > step * 1.2;
    const d = detailFor(v);
    let i0 = w, i1 = -1, j0 = h, j1 = -1;
    if (d) {
      i0 = Math.max(0, Math.ceil((d.x0 - sx0) / step));
      i1 = Math.min(w - 1, Math.floor((d.x0 + (d.w - 1) * d.pitch - sx0) / step));
      j0 = Math.max(0, Math.ceil((d.y0 - sy0) / step));
      j1 = Math.min(h - 1, Math.floor((d.y0 + (d.h - 1) * d.pitch - sy0) / step));
    }
    const covered = d && i0 === 0 && i1 === w - 1 && j0 === 0 && j1 === h - 1;
    if (!covered) sampleCoarse(v, L, w, h, sx0, sy0, step, smooth);
    if (d && i0 <= i1 && j0 <= j1) {
      sampleDetail(d, L, w, sx0, sy0, step, i0, i1, j0, j1, smooth && d.pitch > step * 1.2);
    }
    // Colours, with a border wherever two neighbouring pixels differ.
    const image = v.image || (v.image = v.bctx.createImageData(w, h));
    const out = new Uint32Array(image.data.buffer);
    const thick = q >= 1.5; // a one-pixel line is too faint on a dense screen
    // Where a border is also the outline of a highlighted region, noted as
    // twice the pixel's place, plus one if the border is under it and not on
    // its right.
    const group = hlGroup;
    let count = 0;
    for (let j = 0, o = 0; j < h; j++) {
      for (let i = 0; i < w; i++, o++) {
        const l = L[o];
        const right = i + 1 < w && L[o + 1] !== l, below = j + 1 < h && L[o + w] !== l;
        const edge = right || below
          || (thick && ((i > 0 && L[o - 1] !== l) || (j > 0 && L[o - w] !== l)));
        out[o] = edge ? edge32 : pal32[l];
        if (group && (right || below)) {
          if (count + 2 > hits.length) { const more = new Int32Array(2 * hits.length); more.set(hits); hits = more; }
          if (right && group[L[o + 1]] !== group[l]) hits[count++] = 2 * o;
          if (below && group[L[o + w]] !== group[l]) hits[count++] = 2 * o + 1;
        }
      }
    }
    if (count) outline(v, out, w, h, count, Math.max(2, HIGHLIGHT_PX * q) / 2);
    v.bctx.putImageData(image, 0, 0);
    v.lw = w; v.lh = h; v.q = q;
    v.key = baseKey(v);
  }

  // The outlines of the highlighted regions, stroked over the picture along
  // the `count` borders noted in `hits`.
  function outline(v, out, w, h, count, radius) {
    const stroke = strokeFor(radius);
    if (!v.cover || v.cover.length !== w * h) v.cover = new Uint8Array(w * h);
    const cover = v.cover; // how much of each pixel the strokes cover; zero between calls
    let n = 0;
    for (let k = 0; k < count; k++) {
      const o = hits[k] >> 1, i = o % w, j = (o - i) / w;
      const dabs = hits[k] & 1 ? stroke.down : stroke.across;
      if (n + dabs.length > touched.length) {
        const more = new Int32Array(2 * touched.length + dabs.length); more.set(touched); touched = more;
      }
      for (let d = 0; d < dabs.length; d += 3) {
        const x = i + dabs[d], y = j + dabs[d + 1];
        if (x < 0 || x >= w || y < 0 || y >= h) continue;
        const at = y * w + x;
        if (dabs[d + 2] > cover[at]) {
          if (!cover[at]) touched[n++] = at;
          cover[at] = dabs[d + 2];
        }
      }
    }
    const [r, g, b] = HIGHLIGHT_RGB;
    for (let k = 0; k < n; k++) {
      const at = touched[k], a = cover[at] / 255, under = out[at];
      cover[at] = 0;
      if (a >= 1) { out[at] = hl32; continue; }
      // Over what is there, channel by channel (a pixel is 0xAABBGGRR).
      const red = Math.round((under & 255) * (1 - a) + r * a);
      const green = Math.round(((under >>> 8) & 255) * (1 - a) + g * a);
      const blue = Math.round(((under >>> 16) & 255) * (1 - a) + b * a);
      out[at] = ((255 << 24) | (blue << 16) | (green << 8) | red) >>> 0;
    }
  }

  const baseKey = (v) => `${cross[v.fixed]}|${center[v.x]}|${center[v.y]}|${scale}|${v.W}|${v.H}|${v.detailId}|${hlVersion}`;

  // ---- drawing the probe, the markers and the cross ----------------------

  function probePoint(x, y, z) {
    const p = scene.probe;
    return [0, 1, 2].map((c) => p.origin[c] + x * p.ex[c] + y * p.ey[c] + z * p.ez[c]);
  }

  function drawProbe(v, g) {
    const p = scene.probe;
    const widthPx = p.shank_width / scale;
    const tip = toScreen(v, scene.markers.tip);
    if (widthPx < SHANK_AT_SCALE_PX) {
      // From afar: one line per shank over its electrodes, as in the locator.
      g.strokeStyle = PROBE; g.lineWidth = 2; g.lineCap = "round";
      g.beginPath();
      for (const xc of p.shank_centres) {
        const a = toScreen(v, probePoint(xc, 0, 0)), b = toScreen(v, probePoint(xc, p.y_max, 0));
        g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]);
      }
      g.stroke();
      if (scene.markers.entry) {
        const e = toScreen(v, scene.markers.entry);
        g.strokeStyle = ENTRY; g.lineWidth = 1.2; g.setLineDash([5, 4]);
        g.beginPath(); g.moveTo(tip[0], tip[1]); g.lineTo(e[0], e[1]); g.stroke();
        g.setLineDash([]);
      }
      return;
    }
    // Close up: each shank at its real width and thickness, tip included. A
    // shank is a flat pentagon swept through its thickness, so its outline in
    // any view is the convex hull of the pentagon's corners, front and back.
    const hw = p.shank_width / 2, ht = p.shank_thickness / 2, taper = -p.electrode_size;
    g.lineJoin = "round";
    for (const xc of p.shank_centres) {
      const outline = [[xc - hw, p.y_top], [xc - hw, taper], [xc, -p.tip_length], [xc + hw, taper], [xc + hw, p.y_top]];
      const corners = [];
      for (const [x, y] of outline) {
        corners.push(toScreen(v, probePoint(x, y, ht)), toScreen(v, probePoint(x, y, -ht)));
      }
      const shape2d = hull(corners);
      g.beginPath();
      shape2d.forEach((q, i) => (i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1])));
      g.closePath();
      g.fillStyle = "rgba(214, 39, 40, 0.16)"; g.fill();
      // The outline is drawn inside the shape (a stroke clipped to it), so the
      // outer edge on screen is the shank's own: a stroke centred on the edge
      // would add its half width on each side, half as much again as the
      // shank where shanks are first drawn to scale.
      g.save(); g.clip();
      g.strokeStyle = PROBE; g.lineWidth = 2 * 1.2; g.stroke();
      g.restore();
    }
    const sizePx = p.electrode_size / scale;
    if (sizePx < 1.2) return;
    const he = p.electrode_size / 2;
    const off = new Path2D(), on = new Path2D();
    for (let n = 0; n < p.x.length; n++) {
      const c = toScreen(v, probePoint(p.x[n], p.y[n], 0));
      if (c[0] < -30 || c[0] > v.W + 30 || c[1] < -30 || c[1] > v.H + 30) continue;
      const path = p.selected[n] ? on : off;
      const q = [[-he, -he], [he, -he], [he, he], [-he, he]].map(([dx, dy]) => toScreen(v, probePoint(p.x[n] + dx, p.y[n] + dy, 0)));
      path.moveTo(q[0][0], q[0][1]);
      for (let m = 1; m < 4; m++) path.lineTo(q[m][0], q[m][1]);
      path.closePath();
    }
    // Outlined inside their squares too, for the same reason.
    const edge = Math.min(1, Math.max(0.5, sizePx / 10));
    const paint = (path, fill, stroke) => {
      g.fillStyle = fill; g.fill(path);
      g.save(); g.clip(path);
      g.strokeStyle = stroke; g.lineWidth = 2 * edge; g.stroke(path);
      g.restore();
    };
    paint(off, "rgba(255, 255, 255, 0.9)", "rgba(40, 40, 48, 0.75)");
    paint(on, PROBE, "#7d1213");
  }

  function drawMarkers(v, g) {
    const marks = scene.markers;
    const ring = (p, colour) => {
      const s = toScreen(v, p);
      g.beginPath(); g.arc(s[0], s[1], 5, 0, 2 * Math.PI);
      g.strokeStyle = colour; g.lineWidth = 1.6; g.stroke();
    };
    ring(marks.tip, PROBE);
    if (marks.entry) {
      const s = toScreen(v, marks.entry);
      g.beginPath();
      g.moveTo(s[0], s[1] - 6); g.lineTo(s[0] + 6, s[1]); g.lineTo(s[0], s[1] + 6); g.lineTo(s[0] - 6, s[1]);
      g.closePath();
      g.strokeStyle = ENTRY; g.lineWidth = 1.6; g.stroke();
    }
    if (marks.bregma) ring(marks.bregma, "#000");
  }

  function drawCross(v, g) {
    const s = toScreen(v, cross), gap = 9;
    const lines = () => {
      g.beginPath();
      g.moveTo(0, s[1]); g.lineTo(s[0] - gap, s[1]);
      g.moveTo(s[0] + gap, s[1]); g.lineTo(v.W, s[1]);
      g.moveTo(s[0], 0); g.lineTo(s[0], s[1] - gap);
      g.moveTo(s[0], s[1] + gap); g.lineTo(s[0], v.H);
      g.stroke();
    };
    g.strokeStyle = "rgba(255, 255, 255, 0.7)"; g.lineWidth = 3; lines();
    g.strokeStyle = "rgba(15, 15, 20, 0.85)"; g.lineWidth = 1; lines();
  }

  function drawScaleBar(v, g) {
    const um = niceLength(Math.max(1e-6, 130 * scale)), px = um / scale;
    const x = 12, y = v.H - 14;
    g.strokeStyle = "rgba(255,255,255,0.85)"; g.lineWidth = 5; g.lineCap = "butt";
    g.beginPath(); g.moveTo(x, y); g.lineTo(x + px, y); g.stroke();
    g.strokeStyle = "#22222a"; g.lineWidth = 2;
    g.beginPath(); g.moveTo(x, y); g.lineTo(x + px, y); g.stroke();
    g.font = "11px system-ui, sans-serif"; g.textBaseline = "bottom";
    g.lineWidth = 3; g.strokeStyle = "rgba(255,255,255,0.85)"; g.strokeText(lengthText(um), x, y - 4);
    g.fillStyle = "#22222a"; g.fillText(lengthText(um), x, y - 4);
  }

  function drawOverlay(v) {
    const w = Math.round(v.W * dpr), h = Math.round(v.H * dpr);
    if (v.over.width !== w || v.over.height !== h) { v.over.width = w; v.over.height = h; }
    const g = v.octx;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, v.W, v.H);
    drawProbe(v, g);
    drawMarkers(v, g);
    drawCross(v, g);
    drawScaleBar(v, g);
    v.title.textContent = `${v.name} · ${AXES[v.fixed]} ${Math.round(shown(cross)[v.fixed])} µm`;
  }

  // ---- the frame loop, and asking the server for detail ------------------

  function quality(v, full) {
    const area = Math.max(1, v.W * v.H);
    return Math.min(dpr, Math.sqrt((full ? FULL_PIXELS : movingPixels) / area));
  }

  function draw() {
    frame = 0;
    if (closed || !scene || inSpace) return; // the sections are out of sight under the 3D view
    const began = performance.now();
    let brainMs = -1; // what drawing the brain cost, if any of it was redrawn
    for (const v of views) {
      if (v.W < 2 || v.H < 2) continue;
      const q = quality(v, !interacting);
      // While something moves, a view whose own picture has not changed
      // keeps its sharp rendering: only what changed is redrawn, fast.
      if (v.key !== baseKey(v) || (!interacting && v.q < q - 1e-6)) {
        const t = performance.now();
        renderBase(v, q);
        brainMs = Math.max(brainMs, 0) + performance.now() - t;
      }
      drawOverlay(v);
    }
    updateInfo();
    if (interacting && brainMs >= 0) {
      // A moving view is as sharp as this machine draws without lagging
      // behind the mouse: fewer pixels after a slow frame, more after a
      // quick one, and nothing in between so that it does not flicker. Only
      // the brain is timed: the probe costs the same however sharp that is.
      if (brainMs > BRAIN_MS_SLOW) movingPixels = Math.max(MOVING_PIXELS_MIN, movingPixels * 0.75);
      else if (brainMs < BRAIN_MS_QUICK) movingPixels = Math.min(FULL_PIXELS, movingPixels * 1.15);
    }
    // For whoever wonders how fast this is: the last frame's cost, on the node.
    root.dataset.frameMs = (performance.now() - began).toFixed(1);
    root.dataset.brainMs = brainMs.toFixed(1);
    root.dataset.movingPixels = String(Math.round(movingPixels));
    root.dataset.frames = String(Number(root.dataset.frames || 0) + 1);
    root.dataset.pitch = views.map((v) => (detailFor(v) ? v.detail.pitch.toFixed(2) : "coarse")).join(" ");
    root.dataset.scale = scale.toFixed(3);
  }

  function invalidate() {
    if (!frame && !closed) frame = requestAnimationFrame(draw);
  }

  function moved() {
    // Something is moving: draw fast now, sharpen once it has stopped.
    interacting = true;
    clearTimeout(settleTimer);
    settleTimer = setTimeout(settled, SETTLE_MS);
    invalidate();
  }

  function settled() {
    interacting = false;
    invalidate();
    if (!inSpace) requestDetail();
  }

  // The sections, or the 3D view in their place: made the first time it is
  // asked for, then kept until the explorer closes.
  function toggleSpace() {
    if (!scene) return;
    inSpace = !inSpace;
    if (inSpace && !space) {
      space = open3D(grid, {
        scene: () => scene, highlights,
        volume: () => ({ vol, cdim, cstride, kStride, kHalf, res }),
      });
    }
    space.show(inSpace);
    spaceButton.textContent = inSpace ? "Section views" : "3D view";
    // The cross is not in the 3D view: neither is what acts on it.
    moveButton.style.display = tipButton.style.display = inSpace ? "none" : "";
    hover = null; tooltip.style.display = "none";
    if (!inSpace) moved(); // the sections were not kept up to date meanwhile
  }

  function requestDetail() {
    const specs = [];
    views.forEach((v, index) => {
      if (v.W < 2 || v.H < 2) return;
      // No finer than the atlas, no finer than the screen.
      let pitch = Math.max(minRes, scale / quality(v, true));
      const x0 = Math.max(lo[v.x] - pitch, center[v.x] - 0.56 * v.W * scale);
      const x1 = Math.min(hi[v.x] + pitch, center[v.x] + 0.56 * v.W * scale);
      const y0 = Math.max(lo[v.y] - pitch, center[v.y] - 0.56 * v.H * scale);
      const y1 = Math.min(hi[v.y] + pitch, center[v.y] + 0.56 * v.H * scale);
      if (x1 <= x0 || y1 <= y0) return; // the brain is not in this view
      const pixels = ((x1 - x0) / pitch + 2) * ((y1 - y0) / pitch + 2);
      if (pixels > MAX_DETAIL_PIXELS) pitch *= Math.sqrt(pixels / MAX_DETAIL_PIXELS);
      if (pitch >= kStride * minRes) return; // the coarse volume is as fine
      const d = detailFor(v);
      if (d && d.pitch <= pitch * 1.02 && d.x0 <= x0 + pitch && d.y0 <= y0 + pitch
          && d.x0 + (d.w - 1) * d.pitch >= x1 - pitch && d.y0 + (d.h - 1) * d.pitch >= y1 - pitch) return;
      const gx = Math.floor(x0 / pitch) * pitch, gy = Math.floor(y0 / pitch) * pitch;
      specs.push({
        view: index, fixed: cross[v.fixed], x0: gx, y0: gy, pitch,
        width: Math.ceil((x1 - gx) / pitch) + 1, height: Math.ceil((y1 - gy) / pitch) + 1,
      });
    });
    if (!specs.length) return;
    token += 1;
    refining = true;
    model.send_msg({ type: "detail", token, views: specs });
    updateInfo();
  }

  async function receiveDetail(message) {
    if (message.token < minToken) return; // of the brain before it was reshaped
    for (const part of message.views || []) {
      const v = views[part.view];
      if (!v) continue;
      const labels = await labels16(part.data, part.gzip);
      if (closed || message.token < minToken || labels.length < part.width * part.height) continue;
      // The cross may have moved on while this was computed: then it is of
      // no use, and the request sent when the cross stopped is on its way.
      if (Math.abs(part.fixed - cross[v.fixed]) > 1e-6) continue;
      v.detail = { fixed: part.fixed, x0: part.x0, y0: part.y0, pitch: part.pitch, w: part.width, h: part.height, labels };
      v.detailId += 1;
    }
    if (message.token === token) refining = false;
    invalidate();
  }

  // ---- the side panel ----------------------------------------------------

  function regionRow(parent) {
    const row = make("div", "pxm-ex-region", parent);
    return { swatch: make("span", "pxm-ex-swatch", row), text: make("span", null, row), row };
  }

  function setRegion(target, label) {
    const { acronyms, names, rgb } = scene.regions;
    if (!label) {
      target.swatch.style.visibility = "hidden";
      target.text.textContent = "outside the brain";
      return;
    }
    target.swatch.style.visibility = "visible";
    target.swatch.style.background = `rgb(${rgb[3 * label]}, ${rgb[3 * label + 1]}, ${rgb[3 * label + 2]})`;
    target.text.innerHTML = "";
    make("b", null, target.text, acronyms[label]);
    target.text.appendChild(document.createTextNode(names[label] ? ` — ${names[label]}` : ""));
  }

  const coordText = (p) => shown(p).map((value, c) => `${AXES[c]} ${Math.round(value)}`).join("   ");

  function buildInfo(cell) {
    const crossHeading = make("h4", null, cell, "");
    const crossCoords = make("div", "pxm-ex-coords", cell);
    const crossRegion = regionRow(cell);
    make("h4", null, cell, "Under the mouse");
    const hoverCoords = make("div", "pxm-ex-coords", cell, "—");
    const hoverRegion = regionRow(cell);
    make("h4", null, cell, "View");
    const viewText = make("div", "pxm-ex-coords", cell);
    make("h4", null, cell, "Legend");
    const legend = make("div", "pxm-ex-legend", cell);
    make("h4", null, cell, "How to explore");
    const help = make("div", "pxm-ex-help", cell);
    help.innerHTML = "<b>Drag</b> on any view to move the cross: the two other views follow."
      + "<br><b>Scroll</b> to zoom on the mouse; the picture sharpens when you stop."
      + "<br><b>Ctrl + scroll</b> to move through the brain, across the view."
      + "<br><b>Shift + drag</b> (or right button) to pan."
      + "<br>Below about 1 cm across, shanks are drawn at their real width, with tip and electrodes."
      + "<br><kbd>F</kbd> whole brain &nbsp; <kbd>T</kbd> probe tip &nbsp; <kbd>+</kbd> <kbd>−</kbd> zoom &nbsp; <kbd>Esc</kbd> close";
    return { crossHeading, crossCoords, crossRegion, hoverCoords, hoverRegion, viewText, legend };
  }

  // What depends on the probe and on the coordinate convention: redone on
  // every pose. The two points are quoted as the coordinate fields read, like
  // in the locator figure's legend.
  function renderLegend() {
    const marks = scene.markers;
    // In capitals here rather than by the stylesheet, whose capital for "µ" is
    // the Greek "Μ": the heading would read "MM FROM BREGMA", as millimetres.
    const origin = scene.display.relative_to;
    const frameName = origin ? `µm FROM ${origin.toUpperCase()}` : "ATLAS µm";
    info.crossHeading.style.textTransform = "none";
    info.crossHeading.textContent = `CROSS (${frameName})`;
    info.legend.innerHTML = "";
    const key = (svg, text, header, coords) => {
      const icon = make("span", null, info.legend);
      icon.innerHTML = `<svg width="16" height="16" viewBox="0 0 16 16">${svg}</svg>`;
      const entry = make("span", null, info.legend, text);
      if (coords) {
        const numbers = coords.map((value) => String(Math.round(value) || 0)).join(", ");
        make("div", "pxm-ex-sub", entry, `${header} (µm): ${numbers}`);
      }
    };
    key(`<circle cx="8" cy="8" r="5" fill="none" stroke="${PROBE}" stroke-width="1.6"/>`,
      "probe tip (lowest electrode)", "AP, ML, DV", marks.tip_label);
    if (marks.entry) {
      key(`<path d="M8 2 L14 8 L8 14 L2 8 Z" fill="none" stroke="${ENTRY}" stroke-width="1.6"/>`,
        "insertion point", "AP, ML, depth along shank", marks.entry_label);
    }
    if (marks.bregma) key('<circle cx="8" cy="8" r="5" fill="none" stroke="#000" stroke-width="1.6"/>', marks.bregma_label);
    key(`<rect x="4" y="4" width="8" height="8" fill="${PROBE}" stroke="#7d1213"/>`, "selected electrode (close up)");
    key('<rect x="4" y="4" width="8" height="8" fill="#fff" stroke="#444"/>', "other electrode (close up)");
    if (highlights.regions.length) {
      key(`<path d="M3 9 C2 4 6 2 9 3 S15 6 13 10 S5 15 3 9 Z" fill="none" stroke="${HIGHLIGHT}" stroke-width="2"/>`,
        "highlighted region");
    }
  }

  // ---- highlighted regions -------------------------------------------------

  const highlighted = (id) => highlights.regions.some((region) => region.id === id);

  // What a search result or a scene says of a region, as the list keeps it.
  function listed(match) {
    const rgb = scene.regions.rgb, index = match.index;
    return {
      id: match.id, index, acronym: match.acronym, name: match.name, indices: match.indices,
      colour: `rgb(${rgb[3 * index]}, ${rgb[3 * index + 1]}, ${rgb[3 * index + 2]})`,
    };
  }

  // The list changed: the outlines, and what shows the list, are redone. The
  // server is told (unless the list is the one it has just sent): it is what
  // makes a shareable link, which holds the list. Whatever else of the
  // explorer a user sets and would expect a link to bring back is to be
  // reported the same way (see "Keeping the link whole" in
  // pixelmap/utils/url_share.py).
  function highlightsChanged(tell = true) {
    const picked = highlights.regions;
    if (tell) model.send_msg({ type: "highlights", ids: picked.map((region) => region.id) });
    hlGroup = null;
    if (picked.length && scene) {
      // Regions in the same highlighted ones, and no others, share a number.
      const count = scene.regions.acronyms.length, sets = new Array(count).fill("");
      picked.forEach((region, n) => {
        for (const index of region.indices) if (index > 0 && index < count) sets[index] += `${n},`;
      });
      const numbers = new Map([["", 0]]);
      hlGroup = new Uint16Array(count);
      for (let index = 0; index < count; index++) {
        if (!numbers.has(sets[index])) numbers.set(sets[index], numbers.size);
        hlGroup[index] = numbers.get(sets[index]);
      }
    }
    hlVersion += 1; // every view is to be drawn again
    hlList.innerHTML = "";
    for (const region of picked) {
      const chip = make("div", "pxm-ex-hl-chip", hlList);
      chip.title = region.name ? `${region.acronym} — ${region.name}` : region.acronym;
      make("span", "pxm-ex-swatch", chip).style.background = region.colour;
      const text = make("span", null, chip);
      make("b", null, text, region.acronym);
      text.appendChild(document.createTextNode(region.name ? ` — ${region.name}` : ""));
      const remove = make("button", null, chip, "✕");
      remove.title = `Stop highlighting ${region.acronym}`;
      remove.addEventListener("click", () => {
        highlights.regions = highlights.regions.filter((other) => other !== region);
        highlightsChanged();
      });
    }
    showMatches();
    if (info) renderLegend();
    if (space) space.regionsChanged();
    invalidate();
  }

  function pick(match) {
    if (highlighted(match.id)) {
      highlights.regions = highlights.regions.filter((region) => region.id !== match.id);
    } else {
      highlights.regions.push(listed(match));
    }
    highlightsChanged();
  }

  // The regions found, under the search field: a click adds one to the list,
  // or takes it off if it is there (it is ticked).
  function showMatches() {
    hlResults.innerHTML = "";
    hlResults.style.display = matches.length ? "" : "none";
    for (const match of matches) {
      const on = highlighted(match.id);
      const row = make("div", "pxm-ex-hl-result", hlResults);
      row.title = on ? "Highlighted: click to stop highlighting it" : "Click to highlight it";
      make("i", null, row, on ? "✓" : "");
      const text = make("span", null, row);
      make("b", null, text, match.acronym);
      text.appendChild(document.createTextNode(match.name ? ` — ${match.name}` : ""));
      row.addEventListener("click", () => pick(match));
    }
  }

  function search() {
    searchToken += 1; // answers to what was typed before are void
    hlStatus.textContent = "";
    if (!scene || !hlInput.value.trim()) { matches = []; showMatches(); return; }
    model.send_msg({ type: "region_search", token: searchToken, query: hlInput.value });
  }

  function receiveRegions(message) {
    if (message.token !== searchToken) return;
    matches = Array.isArray(message.matches) ? message.matches : [];
    showMatches();
    hlStatus.textContent = matches.length ? "" : "No region matches.";
  }

  hlInput.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(search, SEARCH_MS);
  });
  hlInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      // The best match, unless it is in the list already: Enter pressed
      // twice is not a wish for the next one down.
      if (matches.length && !highlighted(matches[0].id)) pick(matches[0]);
    } else if (event.key === "Escape" && hlInput.value) {
      hlInput.value = "";
      clearTimeout(searchTimer);
      search();
    }
  });

  function updateInfo() {
    if (!info) return;
    info.crossCoords.textContent = coordText(cross);
    setRegion(info.crossRegion, labelAt(cross));
    if (hover) {
      info.hoverCoords.textContent = coordText(hover.point);
      setRegion(info.hoverRegion, hover.label);
    } else {
      info.hoverCoords.textContent = "—";
      info.hoverRegion.swatch.style.visibility = "hidden";
      info.hoverRegion.text.textContent = "";
    }
    const v = views[0];
    info.viewText.textContent = `${lengthText(v.W * scale)} across the sagittal view`
      + (refining ? " · sharpening…" : "");
  }

  // ---- interaction -------------------------------------------------------

  const clamp = (value, a, b) => Math.min(b, Math.max(a, value));

  function setCross(p) {
    for (let c = 0; c < 3; c++) cross[c] = clamp(p[c], lo[c], hi[c]);
  }

  function zoomAt(v, sx, sy, factor) {
    const anchor = fromScreen(v, sx, sy);
    scale = clamp(scale * factor, MIN_SCALE, fitScale * 1.5);
    center[v.x] = anchor[v.x] - (sx - v.W / 2) * scale;
    center[v.y] = anchor[v.y] - (sy - v.H / 2) * scale;
    moved();
  }

  // Through the volume, across the view: the cross moves along the axis the
  // view holds fixed (AP on the coronal view), towards posterior, left or
  // ventral when scrolling down. The two other views keep their place and
  // show the cross moving.
  function sliceBy(v, delta) {
    const f = v.fixed;
    // One voxel of the atlas, as long as it is along this axis of the views.
    let perUm = 0;
    for (let c = 0; c < 3; c++) perUm = Math.max(perUm, Math.abs(M[3 * c + f]) / res[c]);
    const voxel = perUm > 0 ? 1 / perUm : minRes;
    const p = cross.slice();
    p[f] += delta * Math.max(scale * SLICE_PX_PER_PX, voxel / WHEEL_NOTCH);
    setCross(p);
    if (hover && hover.view === v) {
      // The mouse has not moved, but what is under it has.
      hover.point[f] = cross[f];
      hover.label = labelAt(hover.point);
    }
    moved();
  }

  function fit() {
    for (let c = 0; c < 3; c++) center[c] = (lo[c] + hi[c]) / 2;
    scale = fitScale;
    moved();
  }

  function goToTip() {
    setCross(scene.markers.tip);
    for (let c = 0; c < 3; c++) center[c] = cross[c];
    scale = Math.min(scale, fitScale / 4);
    moved();
  }

  // The cross on the probe tip at the zoom the views have, unlike "Go to probe
  // tip": for when the tip is moved from the controls. The views stay where
  // they are too, unless the cross would be out of one of them: then they are
  // centred on it, along the axes where it is.
  function crossToTip() {
    setCross(scene.markers.tip);
    for (let c = 0; c < 3; c++) {
      let half = Infinity; // of the narrowest view showing this axis, in pixels
      for (const v of views) {
        if (v.W < 2 || v.H < 2) continue;
        if (v.x === c) half = Math.min(half, v.W / 2);
        else if (v.y === c) half = Math.min(half, v.H / 2);
      }
      if (Math.abs(cross[c] - center[c]) > 0.9 * half * scale) center[c] = cross[c];
    }
    moved();
  }

  function showHover(v, event) {
    const box = v.over.getBoundingClientRect();
    const sx = event.clientX - box.left, sy = event.clientY - box.top;
    let label = 0;
    if (v.L && v.lw) {
      const i = clamp(Math.floor((sx / v.W) * v.lw), 0, v.lw - 1), j = clamp(Math.floor((sy / v.H) * v.lh), 0, v.lh - 1);
      label = v.L[j * v.lw + i];
    }
    hover = { view: v, label, point: fromScreen(v, sx, sy) };
    if (label) {
      const { acronyms, names, rgb } = scene.regions;
      tooltip.innerHTML = "";
      const swatch = make("span", "pxm-ex-swatch", tooltip);
      swatch.style.background = `rgb(${rgb[3 * label]}, ${rgb[3 * label + 1]}, ${rgb[3 * label + 2]})`;
      const text = make("span", null, tooltip);
      make("b", null, text, acronyms[label]);
      text.appendChild(document.createTextNode(names[label] ? ` — ${names[label]}` : ""));
      tooltip.style.display = "flex";
      const flip = event.clientX > window.innerWidth - 360;
      tooltip.style.left = flip ? "" : `${event.clientX + 16}px`;
      tooltip.style.right = flip ? `${window.innerWidth - event.clientX + 16}px` : "";
      tooltip.style.top = `${event.clientY + 18}px`;
    } else {
      tooltip.style.display = "none";
    }
    updateInfo();
  }

  function attach(v) {
    let mode = null, lastX = 0, lastY = 0;
    const local = (event) => {
      const box = v.over.getBoundingClientRect();
      return [event.clientX - box.left, event.clientY - box.top];
    };
    v.over.addEventListener("pointerdown", (event) => {
      // A field of the controls may hold the focus, and would keep it (the
      // default is prevented below): hand it back, which also enters its value.
      const active = focused();
      if (isField(active)) active.blur();
      try { v.over.setPointerCapture(event.pointerId); } catch (error) { /* not a live pointer */ }
      const [sx, sy] = local(event);
      mode = event.button !== 0 || event.shiftKey ? "pan" : "cross";
      lastX = sx; lastY = sy;
      tooltip.style.display = "none";
      if (mode === "cross") { setCross(fromScreen(v, sx, sy)); moved(); }
      event.preventDefault();
    });
    v.over.addEventListener("pointermove", (event) => {
      ctrlDown = event.ctrlKey;
      const [sx, sy] = local(event);
      if (mode === "cross") {
        setCross(fromScreen(v, sx, sy));
        moved();
      } else if (mode === "pan") {
        center[v.x] -= (sx - lastX) * scale;
        center[v.y] -= (sy - lastY) * scale;
        lastX = sx; lastY = sy;
        moved();
      } else {
        showHover(v, event);
      }
    });
    const release = () => { mode = null; };
    v.over.addEventListener("pointerup", release);
    v.over.addEventListener("pointercancel", release);
    v.over.addEventListener("pointerleave", () => {
      if (mode) return;
      hover = null; tooltip.style.display = "none"; updateInfo();
    });
    v.over.addEventListener("contextmenu", (event) => event.preventDefault());
    v.over.addEventListener("wheel", (event) => {
      event.preventDefault();
      const [sx, sy] = local(event);
      const delta = event.deltaMode === 1 ? event.deltaY * 16 : event.deltaMode === 2 ? event.deltaY * 400 : event.deltaY;
      tooltip.style.display = "none";
      if (ctrlDown && event.ctrlKey) sliceBy(v, clamp(delta, -300, 300));
      else zoomAt(v, sx, sy, Math.exp(clamp(delta, -300, 300) * 0.0018));
    }, { passive: false });
  }

  // Before onKey, which leaves keys typed in a field alone: Ctrl is followed
  // wherever the focus is.
  function onCtrl(event) {
    ctrlDown = event.type === "blur" ? false : event.ctrlKey;
  }

  function onKey(event) {
    // Keys typed in a field of the controls are its own: "-" starts a
    // negative coordinate, "t" a region's name.
    const target = event.composedPath ? event.composedPath()[0] : event.target;
    if (isField(target)) return;
    if (event.key === "Escape") { close(); event.stopPropagation(); return; }
    if (!scene || event.metaKey || event.ctrlKey || event.altKey) return;
    const v = views[0], zoomIn = event.key === "+" || event.key === "=", zoomOut = event.key === "-" || event.key === "_";
    if (inSpace) {
      if (event.key === "f" || event.key === "F") space.reset();
      else if (zoomIn || zoomOut) space.zoomBy(zoomIn ? 1 / 1.4 : 1.4);
      else return;
    } else if (event.key === "f" || event.key === "F") fit();
    else if (event.key === "t" || event.key === "T") goToTip();
    else if (zoomIn) zoomAt(v, v.W / 2, v.H / 2, 1 / 1.4);
    else if (zoomOut) zoomAt(v, v.W / 2, v.H / 2, 1.4);
    else return;
    event.preventDefault();
  }

  // ---- layout ------------------------------------------------------------

  function layout() {
    if (!scene) return;
    const ext = [0, 1, 2].map((c) => hi[c] - lo[c]);
    const wide = grid.clientWidth > 1.25 * grid.clientHeight;
    if (wide) {
      // Sagittal over coronal + panel, the tall horizontal view on the right.
      grid.style.gridTemplateAreas = '"sag sag hor" "cor info hor"';
      grid.style.gridTemplateColumns = `${ext[1]}fr minmax(260px, ${Math.max(ext[0] - ext[1], 0.35 * ext[0])}fr) ${ext[1]}fr`;
      grid.style.gridTemplateRows = `${ext[2]}fr ${Math.max(ext[2], ext[0] - ext[2])}fr`;
    } else {
      // As in the locator figure.
      grid.style.gridTemplateAreas = '"sag cor" "hor info"';
      grid.style.gridTemplateColumns = `${ext[0]}fr ${ext[1]}fr`;
      grid.style.gridTemplateRows = `${ext[2]}fr ${ext[0]}fr`;
    }
    let needed = 0;
    for (const v of views) {
      v.W = v.cell.clientWidth; v.H = v.cell.clientHeight;
      if (v.W > 1 && v.H > 1) needed = Math.max(needed, (hi[v.x] - lo[v.x]) / v.W, (hi[v.y] - lo[v.y]) / v.H);
    }
    const wasFit = scale >= fitScale * 0.999;
    fitScale = (needed || 1) * 1.06;
    if (wasFit) scale = fitScale;
    scale = clamp(scale, MIN_SCALE, fitScale * 1.5);
    invalidate();
  }

  const observer = new ResizeObserver(() => { layout(); if (scene) moved(); if (space) space.resize(); });

  // The transform into the atlas, the box the brain fills, and the probe's
  // third axis (through the thickness of the shanks): from the scene, and
  // again from every pose.
  function setFrame() {
    M = scene.to_atlas.matrix; T = scene.to_atlas.offset;
    lo = scene.bounds.lo; hi = scene.bounds.hi;
    const p = scene.probe;
    p.ez = [p.ex[1] * p.ey[2] - p.ex[2] * p.ey[1], p.ex[2] * p.ey[0] - p.ex[0] * p.ey[2], p.ex[0] * p.ey[1] - p.ex[1] * p.ey[0]];
  }

  // The probe, the landmark or the atlas transformation changed (from the
  // controls beside the views, or the button above them). The atlas held here
  // is the same; only how it is sampled may differ.
  function applyPose(message) {
    const before = `${M}|${T}`;
    const oldTip = scene.markers.tip;
    for (const part of ["to_atlas", "bounds", "display", "markers", "probe"]) scene[part] = message[part];
    const tip = scene.markers.tip;
    const apart = (a, b, um) => a.some((value, c) => Math.abs(value - b[c]) > um);
    setFrame();
    if (`${M}|${T}` !== before) {
      // A new squish or tilt: the sharp pictures are of the brain as it was.
      for (const v of views) { v.detail = null; v.detailId += 1; }
      token += 1; minToken = token; refining = false;
    }
    setCross(cross); // back inside the box, if it moved
    renderLegend();
    hover = null; tooltip.style.display = "none";
    layout();
    // The tip was moved (typed in, or a region picked from the search): the
    // cross follows it, at the zoom the views have. Not when it was moved to
    // the cross, which is there already (to the 0.1 µm the tip's fields are
    // rounded to): the views stay as they are.
    if (apart(tip, oldTip, 0.01) && apart(tip, cross, 0.075)) crossToTip();
    else moved();
    if (space) space.poseChanged();
  }

  async function start(message) {
    scene = message;
    heading.textContent = `Atlas explorer — ${scene.atlas}`;
    sideAtlas.textContent = `Atlas: ${scene.atlas}`;
    res = scene.resolution; shape = scene.shape;
    setFrame();
    minRes = Math.min(res[0], res[1], res[2]);
    vol = await labels16(scene.coarse.data, scene.coarse.gzip);
    if (closed) return;
    const [nA, nD, nM] = scene.coarse.shape; // the volume is laid out (AP, DV, ML)
    cdim = [nA, nM, nD];
    cstride = [nD * nM, 1, nM];
    kStride = scene.coarse.stride; kHalf = Math.floor(kStride / 2);
    if (vol.length < nA * nD * nM) throw new Error("the atlas arrived incomplete");
    // Region colours over white at the locator's opacity, packed as 0xAABBGGRR.
    const rgb = scene.regions.rgb, count = rgb.length / 3;
    pal32 = new Uint32Array(count);
    const mix = (value) => Math.round(value * REGION_ALPHA + 255 * (1 - REGION_ALPHA));
    for (let n = 0; n < count; n++) {
      pal32[n] = (255 << 24) | (mix(rgb[3 * n + 2]) << 16) | (mix(rgb[3 * n + 1]) << 8) | mix(rgb[3 * n]);
    }
    pal32[0] = 0xffffffff;
    edge32 = ((255 << 24) | (EDGE_RGB[2] << 16) | (EDGE_RGB[1] << 8) | EDGE_RGB[0]) >>> 0;
    hl32 = ((255 << 24) | (HIGHLIGHT_RGB[2] << 16) | (HIGHLIGHT_RGB[1] << 8) | HIGHLIGHT_RGB[0]) >>> 0;
    // The regions highlighted when the explorer was last open are still
    // highlighted. On its first opening, or with another atlas, the list is
    // the one the server holds: a shareable link's, or none.
    const fromServer = highlights.atlas !== scene.atlas;
    if (fromServer) {
      highlights.atlas = scene.atlas;
      highlights.regions = (scene.highlights || []).map(listed);
    }
    hlInput.disabled = false;
    wait.style.display = "none";
    const areas = ["sag", "cor", "hor"];
    views = VIEWS.map((spec, index) => {
      const cell = make("div", "pxm-ex-cell", grid);
      cell.style.gridArea = areas[index];
      const base = make("canvas", null, cell), over = make("canvas", "pxm-ex-over", cell);
      const v = { ...spec, cell, base, over, bctx: base.getContext("2d"), octx: over.getContext("2d"),
        title: make("div", "pxm-ex-title", cell), W: 0, H: 0, L: null, lw: 0, lh: 0, q: 0, key: "",
        detail: null, detailId: 0, image: null };
      const [left, right, top, bottom] = spec.edges;
      make("div", "pxm-ex-edge", cell, left).style.cssText = "left:6px;top:50%";
      make("div", "pxm-ex-edge", cell, right).style.cssText = "right:6px;top:50%";
      make("div", "pxm-ex-edge", cell, top).style.cssText = "left:50%;top:26px";
      make("div", "pxm-ex-edge", cell, bottom).style.cssText = "left:50%;bottom:4px";
      attach(v);
      return v;
    });
    const infoCell = make("div", "pxm-ex-info", grid);
    infoCell.style.gridArea = "info";
    info = buildInfo(infoCell);
    // Draws the legend too. A list kept from the last opening is told to the
    // server again, which forgets it if another atlas was selected meanwhile.
    highlightsChanged(!fromServer);
    moveButton.disabled = false;
    spaceButton.disabled = false;
    setCross(scene.markers.tip);
    for (let c = 0; c < 3; c++) center[c] = (lo[c] + hi[c]) / 2;
    scale = Infinity; // "fitted": layout() sets it
    fitScale = 0;
    layout();
    scale = fitScale;
    observer.observe(grid);
    settled();
  }

  sideButton.addEventListener("click", () => { sideShown = !sideShown; showSide(); });
  moveButton.addEventListener("click", () => {
    if (scene) model.send_msg({ type: "move_tip", point: cross.slice() });
  });
  fitButton.addEventListener("click", () => (inSpace ? space.reset() : fit()));
  spaceButton.addEventListener("click", toggleSpace);
  tipButton.addEventListener("click", goToTip);
  closeButton.addEventListener("click", close);
  window.addEventListener("keydown", onKey, true);
  for (const type of ["keydown", "keyup", "blur"]) window.addEventListener(type, onCtrl, true);

  return {
    close,
    receive(message) {
      if (closed || !message) return;
      if (message.type === "scene") {
        start(message).catch((error) => fail(`Could not show the atlas: ${error.message}`));
      } else if (message.type === "pose" && scene && views.length) {
        applyPose(message);
      } else if (message.type === "detail" && scene) {
        receiveDetail(message).catch(() => { refining = false; });
      } else if (message.type === "regions" && scene) {
        receiveRegions(message);
      } else if (message.type === "error") {
        fail(message.message || "The atlas could not be loaded.");
      }
    },
  };
}

export function render({ model, el }) {
  const button = document.createElement("button");
  button.textContent = model.label;
  button.title = "Open an interactive view of the atlas: drag a cross through the three sections, "
    + "hover for region names, scroll to zoom.";
  button.style.cssText = "width:100%;margin:6px 0 2px;padding:6px 10px;font:inherit;font-size:13px;"
    + "color:#fff;background:#0072b5;border:1px solid #005f96;border-radius:4px;cursor:pointer;";
  el.appendChild(button);

  // The copy of the placement controls. Panel renders a child once it is in
  // the page, so it waits here, out of sight but laid out at the width it
  // will have, and is moved into the explorer while that is open.
  const parking = document.createElement("div");
  parking.style.cssText = "width:340px;height:0;overflow:hidden;visibility:hidden;";
  el.appendChild(parking);
  const child = model.get_child("controls");
  const controls = child ? { el: child, park: () => parking.appendChild(child) } : null;
  if (controls) controls.park();

  // The regions highlighted in the explorer, and the atlas they are regions
  // of: kept here, so from one opening of the explorer to the next.
  const highlights = { atlas: null, regions: [] };

  let explorer = null;
  button.addEventListener("click", () => {
    if (explorer) return;
    explorer = openExplorer(model, controls, highlights, () => { explorer = null; });
    model.send_msg({ type: "open", gzip: typeof DecompressionStream !== "undefined" });
  });

  // The locator figure, enlarged: the side panel shows a small image, and the
  // page announces a click on it with the <img> it has just put up. Ask the
  // server for the full-size figure and swap it in when it arrives.
  let enlarged = null, enlargedUrl = null;
  const onZoom = (event) => {
    enlarged = event.detail && event.detail.img;
    if (enlarged) model.send_msg({ type: "figure" });
  };
  window.addEventListener("pixelmap:locator-zoom", onZoom);
  const showFigure = (message) => {
    if (!enlarged || !enlarged.isConnected) return; // closed before it arrived
    if (enlargedUrl) URL.revokeObjectURL(enlargedUrl);
    enlargedUrl = URL.createObjectURL(new Blob([bytes(message.data)], { type: message.mime }));
    enlarged.src = enlargedUrl;
  };

  model.on("msg:custom", (message) => {
    if (message && message.type === "figure") showFigure(message);
    else if (explorer) explorer.receive(message);
  });
  model.on("label", () => { button.textContent = model.label; });
  model.on("remove", () => {
    window.removeEventListener("pixelmap:locator-zoom", onZoom);
    if (enlargedUrl) URL.revokeObjectURL(enlargedUrl);
    if (explorer) explorer.close();
  });
}
