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
`;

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

// `controls`: { el, park() } — the copy of the placement controls, and how to
// put it away again — or null if there is none.
function openExplorer(model, controls, onClosed) {
  const root = make("div", "pxm-ex", document.body);
  make("style", null, root, CSS);
  const bar = make("div", "pxm-ex-bar", root);
  const heading = make("b", null, bar, "Atlas explorer");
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
  if (controls) side.appendChild(controls.el); else sideButton.style.display = "none";
  let sideShown = !!controls && window.innerWidth >= 1000;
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
  // Whether the Ctrl key itself is down. A wheel event says so too, but also
  // of a pinch on a trackpad, which has to keep zooming: the key is followed
  // from the keyboard and from the pointer, which a pinch leaves alone.
  let ctrlDown = false;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  function close() {
    if (closed) return;
    closed = true;
    clearTimeout(settleTimer);
    cancelAnimationFrame(frame);
    window.removeEventListener("keydown", onKey, true);
    for (const type of ["keydown", "keyup", "blur"]) window.removeEventListener(type, onCtrl, true);
    observer.disconnect();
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
    for (let j = 0, o = 0; j < h; j++) {
      for (let i = 0; i < w; i++, o++) {
        const l = L[o];
        const edge = (i + 1 < w && L[o + 1] !== l) || (j + 1 < h && L[o + w] !== l)
          || (thick && ((i > 0 && L[o - 1] !== l) || (j > 0 && L[o - w] !== l)));
        out[o] = edge ? edge32 : pal32[l];
      }
    }
    v.bctx.putImageData(image, 0, 0);
    v.lw = w; v.lh = h; v.q = q;
    v.key = baseKey(v);
  }

  const baseKey = (v) => `${cross[v.fixed]}|${center[v.x]}|${center[v.y]}|${scale}|${v.W}|${v.H}|${v.detailId}`;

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
    if (closed || !scene) return;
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
    requestDetail();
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
  }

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
    const v = views[0];
    if (event.key === "f" || event.key === "F") fit();
    else if (event.key === "t" || event.key === "T") goToTip();
    else if (event.key === "+" || event.key === "=") zoomAt(v, v.W / 2, v.H / 2, 1 / 1.4);
    else if (event.key === "-" || event.key === "_") zoomAt(v, v.W / 2, v.H / 2, 1.4);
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

  const observer = new ResizeObserver(() => { layout(); if (scene) moved(); });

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
    // cross follows it, as "Go to probe tip" would. Not when it was moved to
    // the cross, which is there already (to the 0.1 µm the tip's fields are
    // rounded to): the views stay as they are.
    if (apart(tip, oldTip, 0.01) && apart(tip, cross, 0.075)) goToTip();
    else moved();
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
    renderLegend();
    moveButton.disabled = false;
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
  fitButton.addEventListener("click", fit);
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

  let explorer = null;
  button.addEventListener("click", () => {
    if (explorer) return;
    explorer = openExplorer(model, controls, () => { explorer = null; });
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
