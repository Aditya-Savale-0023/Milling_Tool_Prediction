/* Tiny dependency-free SVG chart helpers (works offline). */
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const STAGE_VARS = ["--ok", "--warn", "--bad"];
  const stageColor = (k) => css(STAGE_VARS[k]);

  function el(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    for (const k in attrs || {}) node.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(node);
    return node;
  }
  function svgRoot(host, w, h) {
    host.innerHTML = "";
    return el("svg", { viewBox: `0 0 ${w} ${h}`, role: "img" }, host);
  }
  function niceTicks(min, max, n = 5) {
    if (!(max > min)) max = min + 1;
    const span = max - min, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const norm = step0 / mag, step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
    const start = Math.ceil(min / step) * step, out = [];
    for (let v = start; v <= max + step * 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  const fmtTick = (v) => (Number.isInteger(v) || Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : +v.toPrecision(3)).toString();

  /* tooltip */
  const tip = () => document.getElementById("tip");
  function tipOn(node, text) {
    node.addEventListener("mousemove", (e) => {
      const t = tip(); t.textContent = text; t.hidden = false;
      t.style.left = Math.min(e.clientX + 14, window.innerWidth - 270) + "px"; t.style.top = e.clientY + 14 + "px";
    });
    node.addEventListener("mouseleave", () => (tip().hidden = true));
  }

  /* axes frame; returns scale functions */
  function frame(svg, W, H, m, xd, yd, o) {
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const sx = (v) => m.l + ((v - xd[0]) / (xd[1] - xd[0])) * iw;
    const sy = (v) => m.t + ih - ((v - yd[0]) / (yd[1] - yd[0])) * ih;
    const g = el("g", { class: "grid" }, svg);
    niceTicks(yd[0], yd[1], 5).forEach((v) => {
      el("line", { x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v) }, g);
      const t = el("text", { x: m.l - 6, y: sy(v) + 3.5, "text-anchor": "end" }, svg); t.textContent = fmtTick(v);
    });
    if (!o.noXGrid) niceTicks(xd[0], xd[1], 6).forEach((v) => {
      const t = el("text", { x: sx(v), y: H - m.b + 15, "text-anchor": "middle" }, svg); t.textContent = fmtTick(v);
    });
    el("line", { class: "axis", x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: css("--line") }, svg);
    if (o.xLabel) { const t = el("text", { x: m.l + iw / 2, y: H - 4, "text-anchor": "middle" }, svg); t.textContent = o.xLabel; }
    if (o.yLabel) { const t = el("text", { transform: `translate(12 ${m.t + ih / 2}) rotate(-90)`, "text-anchor": "middle" }, svg); t.textContent = o.yLabel; }
    return { sx, sy, iw, ih };
  }

  /* horizontal bars: items [{label,value,color,tip}] */
  function hbar(host, items, o = {}) {
    const rowH = 24, m = { l: o.labelW || 150, r: 54, t: 6, b: 22 }, W = 520, H = m.t + m.b + items.length * rowH;
    const svg = svgRoot(host, W, H);
    const max = o.max || Math.max(...items.map((d) => d.value), 1e-9) * 1.05, min = Math.min(0, o.min || 0);
    const sx = (v) => m.l + ((v - min) / (max - min)) * (W - m.l - m.r);
    const g = el("g", { class: "grid" }, svg);
    niceTicks(min, max, 4).forEach((v) => {
      el("line", { x1: sx(v), x2: sx(v), y1: m.t, y2: H - m.b }, g);
      const t = el("text", { x: sx(v), y: H - 6, "text-anchor": "middle" }, svg); t.textContent = fmtTick(v);
    });
    items.forEach((d, i) => {
      const y = m.t + i * rowH, x0 = sx(Math.max(0, min)), x1 = sx(d.value);
      const lab = el("text", { x: m.l - 8, y: y + rowH / 2 + 4, "text-anchor": "end", class: d.bold ? "lbl" : "", "font-weight": d.bold ? 700 : 400 }, svg);
      lab.textContent = d.label;
      const r = el("rect", { x: Math.min(x0, x1), y: y + 4, width: Math.max(1, Math.abs(x1 - x0)), height: rowH - 8, rx: 3, fill: d.color || css("--c1"), opacity: d.dim ? 0.45 : 1 }, svg);
      tipOn(r, d.tip || `${d.label}: ${d.value.toFixed(3)}`);
      const v = el("text", { x: x1 + 5, y: y + rowH / 2 + 4 }, svg); v.textContent = d.value.toFixed(o.digits ?? 3);
    });
    if (o.ref) {
      el("line", { x1: sx(o.ref.value), x2: sx(o.ref.value), y1: m.t, y2: H - m.b, stroke: css("--bad"), "stroke-dasharray": "4 3" }, svg);
    }
  }

  /* scatter: pts [{x,y,color,tip}] */
  function scatter(host, pts, o = {}) {
    const W = 520, H = 360, m = { l: 46, r: 12, t: 10, b: 40 };
    const svg = svgRoot(host, W, H);
    const hi = Math.max(...pts.map((p) => Math.max(p.x, p.y)), 0.1) * 1.05;
    const f = frame(svg, W, H, m, [0, hi], [0, hi], o);
    if (o.diag) el("line", { x1: f.sx(0), y1: f.sy(0), x2: f.sx(hi), y2: f.sy(hi), stroke: css("--ink-3"), "stroke-dasharray": "5 4" }, svg);
    (o.hlines || []).forEach((v) => {
      el("line", { x1: f.sx(0), x2: f.sx(hi), y1: f.sy(v), y2: f.sy(v), stroke: css("--bad"), "stroke-width": 0.8, "stroke-dasharray": "2 3", opacity: 0.6 }, svg);
    });
    pts.forEach((p) => {
      const c = el("circle", { cx: f.sx(p.x), cy: f.sy(p.y), r: 4, fill: p.color, "fill-opacity": 0.72, stroke: css("--surface"), "stroke-width": 0.7 }, svg);
      tipOn(c, p.tip || `${p.x.toFixed(3)}, ${p.y.toFixed(3)}`);
    });
  }

  /* lines: series [{name,color,dash,pts:[[x,y]],marker}] */
  function lines(host, series, o = {}) {
    const W = o.w || 520, H = o.h || 300, m = o.m || { l: 46, r: 12, t: 10, b: 38 };
    const svg = svgRoot(host, W, H);
    const all = series.flatMap((s) => s.pts);
    let xs = all.map((p) => p[0]), ys = all.map((p) => p[1]).concat(o.hline ? [o.hline.value] : []);
    const xd = o.xd || [Math.min(...xs), Math.max(...xs) || 1], yMin = o.yMin ?? Math.min(0, ...ys);
    const yd = [yMin, Math.max(...ys) * 1.08 || 1];
    if (xd[0] === xd[1]) xd[1] = xd[0] + 1;
    const f = frame(svg, W, H, m, xd, yd, o);
    if (o.hline) {
      el("line", { x1: m.l, x2: W - m.r, y1: f.sy(o.hline.value), y2: f.sy(o.hline.value), stroke: css("--bad"), "stroke-dasharray": "4 3" }, svg);
      const t = el("text", { x: W - m.r - 2, y: f.sy(o.hline.value) - 4, "text-anchor": "end", fill: css("--bad") }, svg); t.textContent = o.hline.label; t.style.fill = css("--bad");
    }
    series.forEach((s) => {
      const d = s.pts.map((p, i) => (i ? "L" : "M") + f.sx(p[0]).toFixed(1) + " " + f.sy(p[1]).toFixed(1)).join("");
      el("path", { d, fill: "none", stroke: s.color, "stroke-width": s.w || 1.8, "stroke-dasharray": s.dash || "", "stroke-linejoin": "round" }, svg);
      if (s.marker) s.pts.forEach((p) => {
        const c = el("circle", { cx: f.sx(p[0]), cy: f.sy(p[1]), r: 3.2, fill: s.color }, svg);
        tipOn(c, `${s.name}: run ${p[0]} → ${p[1].toFixed(3)} mm`);
      });
    });
  }

  /* histogram */
  function hist(host, counts, edges, o = {}) {
    const W = 360, H = 240, m = { l: 36, r: 10, t: 10, b: 38 }, svg = svgRoot(host, W, H);
    const f = frame(svg, W, H, m, [edges[0], edges[edges.length - 1]], [0, Math.max(...counts) * 1.1 || 1], o);
    counts.forEach((c, i) => {
      const x0 = f.sx(edges[i]), x1 = f.sx(edges[i + 1]);
      const r = el("rect", { x: x0 + 0.5, y: f.sy(c), width: Math.max(1, x1 - x0 - 1), height: f.sy(0) - f.sy(c), fill: o.colorFn ? o.colorFn((edges[i] + edges[i + 1]) / 2) : css("--c1"), rx: 1.5 }, svg);
      tipOn(r, `${edges[i].toFixed(3)} to ${edges[i + 1].toFixed(3)}: ${c} runs`);
    });
    (o.vlines || []).forEach((v) => el("line", { x1: f.sx(v), x2: f.sx(v), y1: m.t, y2: H - m.b, stroke: css("--ink-2"), "stroke-dasharray": "4 3" }, svg));
  }

  /* heatmap / confusion matrix */
  function heat(host, matrix, labels) {
    const n = matrix.length, cell = 78, m = { l: 70, t: 24, b: 44, r: 6 }, W = m.l + n * cell + m.r, H = m.t + n * cell + m.b;
    const svg = svgRoot(host, W, H), max = Math.max(...matrix.flat(), 1);
    matrix.forEach((row, i) => row.forEach((v, j) => {
      const a = v / max, good = i === j, base = good ? css("--c1") : css("--bad");
      const r = el("rect", { x: m.l + j * cell + 1, y: m.t + i * cell + 1, width: cell - 2, height: cell - 2, rx: 6, fill: base, "fill-opacity": v === 0 ? 0.05 : 0.12 + 0.78 * a }, svg);
      const t = el("text", { x: m.l + j * cell + cell / 2, y: m.t + i * cell + cell / 2 + 5, "text-anchor": "middle", "font-size": 16, "font-weight": 700, class: "lbl" }, svg);
      t.textContent = v; t.style.fill = css("--ink"); t.style.fontSize = "16px";
      tipOn(r, `True ${labels[i]}, predicted ${labels[j]}: ${v} runs`);
    }));
    labels.forEach((l, k) => {
      const a = el("text", { x: m.l + k * cell + cell / 2, y: H - 26, "text-anchor": "middle" }, svg); a.textContent = l;
      const b = el("text", { x: m.l - 8, y: m.t + k * cell + cell / 2 + 4, "text-anchor": "end" }, svg); b.textContent = l;
    });
    const p = el("text", { x: m.l + (n * cell) / 2, y: H - 6, "text-anchor": "middle" }, svg); p.textContent = "Predicted stage";
    const q = el("text", { transform: `translate(10 ${m.t + (n * cell) / 2}) rotate(-90)`, "text-anchor": "middle" }, svg); q.textContent = "True";
  }

  /* wear gauge: zones + marker + error band */
  function gauge(host, vb, edges, band) {
    const W = 520, H = 70, m = { l: 8, r: 8 }, max = Math.max(1.0, edges[1] * 2.2, vb * 1.15);
    const svg = svgRoot(host, W, H), sx = (v) => m.l + (Math.min(v, max) / max) * (W - m.l - m.r);
    const zones = [[0, edges[0], 0], [edges[0], edges[1], 1], [edges[1], max, 2]];
    zones.forEach(([a, b, k]) => el("rect", { x: sx(a), y: 26, width: sx(b) - sx(a), height: 12, fill: stageColor(k), opacity: 0.28 }, svg));
    if (band) el("rect", { x: sx(Math.max(0, vb - band)), y: 22, width: sx(vb + band) - sx(Math.max(0, vb - band)), height: 20, rx: 4, fill: css("--ink"), opacity: 0.16 }, svg);
    el("line", { x1: sx(vb), x2: sx(vb), y1: 16, y2: 48, stroke: css("--ink"), "stroke-width": 3, "stroke-linecap": "round" }, svg);
    [0, edges[0], edges[1], max].forEach((v, i) => {
      const t = el("text", { x: sx(v), y: 62, "text-anchor": i === 0 ? "start" : i === 3 ? "end" : "middle" }, svg); t.textContent = (+v.toFixed(2)) + (i === 3 ? " mm" : "");
    });
  }

  window.Charts = { hbar, scatter, lines, hist, heat, gauge, stageColor, css };
})();
