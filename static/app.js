(function () {
  const $ = (id) => document.getElementById(id);
  const C = window.Charts;
  let report = null, status = null;
  const history = [];

  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const f3 = (v) => (v == null ? "–" : (+v).toFixed(3));
  const pill = (stage) => `<span class="pill ${esc(stage)}">${esc(stage)}</span>`;
  const CHANNEL_NAMES = { smcAC: "Spindle motor current AC", smcDC: "Spindle motor current DC", vib_table: "Vibration, table", vib_spindle: "Vibration, spindle", AE_table: "Acoustic emission, table", AE_spindle: "Acoustic emission, spindle" };

  /* ---------- navigation ---------- */
  function show(page) {
    document.querySelectorAll(".page").forEach((p) => p.classList.toggle("active", p.id === "page-" + page));
    document.querySelectorAll("#nav button").forEach((b) => b.classList.toggle("active", b.dataset.page === page));
    try { location.hash = page; } catch (e) {}
    if (report && page === "dashboard") drawDashboard();     // redraw: charts need a visible container
    if (report && page === "models") drawModels();
  }
  document.querySelectorAll("#nav button").forEach((b) => b.addEventListener("click", () => show(b.dataset.page)));

  /* ---------- bootstrap ---------- */
  async function init() {
    try { status = await (await fetch("/api/status")).json(); } catch (e) { status = { trained: false, message: "Cannot reach the server." }; }
    if (!status.trained) {
      $("banner").innerHTML = `<div class="banner bad"><b>No trained model yet.</b> In the project folder run <code>python train.py</code>, then reload this page.</div>`;
      $("side-foot").textContent = "not trained";
      $("kpis").innerHTML = ""; return;
    }
    report = await (await fetch("/api/report")).json();
    const m = report.meta;
    $("side-foot").innerHTML = `${m.n_labelled} labelled runs · ${m.n_cases} cases<br>trained ${esc(m.created.replace("T", " "))}`;
    fillSamples();
    show((location.hash || "#dashboard").slice(1).replace(/[^a-z]/g, "") || "dashboard");
    if (!["dashboard", "predict", "models"].includes((location.hash || "").slice(1))) show("dashboard");
  }

  /* ---------- dashboard ---------- */
  function kpi(k, v, d) { return `<div class="kpi"><div class="k">${esc(k)}</div><div class="v">${v}</div><div class="d">${d}</div></div>`; }

  function drawDashboard() {
    const R = report.regression, K = report.classification, labels = report.meta.wear_labels, edges = report.meta.wear_bin_edges;
    $("kpis").innerHTML =
      kpi("Wear model (R²)", f3(R.metrics.R2), esc(R.best_model)) +
      kpi("Typical error (MAE)", f3(R.metrics.MAE) + '<small style="font-size:14px;color:var(--ink-3)"> mm</small>', `RMSE ${f3(R.metrics.RMSE)} mm`) +
      kpi("Stage model (macro F1)", f3(K.metrics.F1_macro), esc(K.best_model)) +
      kpi("Stage accuracy", (K.metrics.Accuracy * 100).toFixed(1) + "%", `balanced ${(K.metrics.Balanced_Acc * 100).toFixed(1)}%`) +
      kpi("Healthy↔Severe mix-ups", (K.metrics.Severe_error_rate * 100).toFixed(1) + "%", "the costly mistakes");

    // scatter coloured by true stage
    const stageOf = (v) => edges.filter((e) => v >= e).length;
    C.scatter($("c-scatter"), R.predictions.map((p) => ({ x: p.actual, y: p.pred, color: C.stageColor(stageOf(p.actual)), tip: `case ${p.case}, run ${p.run}: actual ${p.actual.toFixed(3)}, predicted ${p.pred.toFixed(3)} mm` })),
      { diag: true, xLabel: "Actual VB (mm)", yLabel: "Predicted VB (mm)", hlines: edges });
    $("c-scatter").insertAdjacentHTML("beforeend", `<div class="legend">${labels.map((l, k) => `<span><i style="background:${C.stageColor(k)}"></i>${esc(l)}</span>`).join("")}<span>dashed = stage limits</span></div>`);

    // case selector
    const sel = $("case-select");
    if (!sel.options.length) {
      report.eda.cases.forEach((c) => sel.add(new Option(`case ${c.case}  (DOC ${c.DOC}, feed ${c.feed}, mat ${c.material})`, c.case)));
      sel.addEventListener("change", drawCase);
    }
    drawCase();

    C.heat($("c-cm"), K.confusion, labels);
    $("cm-sub").textContent = `Rows = true stage, columns = predicted (${K.best_model}).`;
    const pc = K.per_class;
    $("stage-table").innerHTML = `<table><tr><th>Stage</th><th>Precision</th><th>Recall</th><th>F1</th><th>Runs</th></tr>` +
      labels.map((l, k) => `<tr><td>${pill(l)}</td><td>${f3(pc.precision[k])}</td><td>${f3(pc.recall[k])}</td><td>${f3(pc.f1[k])}</td><td>${pc.support[k]}</td></tr>`).join("") + "</table>";
    const rt = K.regression_plus_thresholds;
    $("stage-note").textContent = `For comparison: predicting VB and applying the thresholds gives macro F1 ${f3(rt.F1_macro)}.`;

    const h = report.eda.vb_hist;
    C.hist($("c-hist"), h.counts, h.edges, { xLabel: "VB (mm)", vlines: edges, colorFn: (mid) => C.stageColor(stageOf(mid)) });

    const imp = R.importance.slice(0, 12);
    C.hbar($("c-imp"), imp.map((d) => ({ label: d.feature.length > 24 ? d.feature.slice(0, 23) + "…" : d.feature, value: Math.max(0, d.importance), tip: `${d.feature}: +${d.importance.toFixed(4)} mm RMSE when shuffled` })), { labelW: 170, digits: 4 });

    const res = R.predictions.map((p) => p.actual - p.pred), lo = Math.min(...res), hi = Math.max(...res), bins = 24, w = (hi - lo) / bins || 1;
    const counts = new Array(bins).fill(0); res.forEach((r) => counts[Math.min(bins - 1, Math.floor((r - lo) / w))]++);
    C.hist($("c-resid"), counts, Array.from({ length: bins + 1 }, (_, i) => lo + i * w), { xLabel: "Residual (mm)", vlines: [0] });

    $("case-table").innerHTML = `<tr><th>Case</th><th>Runs</th><th>Max VB (mm)</th><th>DOC</th><th>Feed</th><th>Material</th></tr>` +
      report.eda.cases.map((c) => `<tr><td>${c.case}</td><td>${c.n_runs}</td><td>${f3(c.VB_max)}</td><td>${c.DOC}</td><td>${c.feed}</td><td>${c.material}</td></tr>`).join("");
  }

  function drawCase() {
    const id = +$("case-select").value, rows = report.regression.predictions.filter((p) => p.case === id).sort((a, b) => a.run - b.run);
    C.lines($("c-case"), [
      { name: "Actual", color: C.css("--ink"), pts: rows.map((r) => [r.run, r.actual]), marker: true },
      { name: "Predicted", color: C.css("--c1"), pts: rows.map((r) => [r.run, r.pred]), marker: true, dash: "5 3" }],
      { xLabel: "Run number within case", yLabel: "VB (mm)", hline: { value: report.meta.wear_bin_edges[1], label: `severe ≥ ${report.meta.wear_bin_edges[1]} mm` }, noXGrid: false });
    $("c-case").insertAdjacentHTML("beforeend", `<div class="legend"><span><i style="background:${C.css("--ink")}"></i>Actual</span><span><i style="background:${C.css("--c1")}"></i>Predicted</span></div>`);
  }

  /* ---------- models page ---------- */
  function table(id, rows, cols, bestName, baseName, defaultSort) {
    const t = $(id); let sortKey = defaultSort.key, asc = defaultSort.asc;
    const render = () => {
      const data = rows.slice().sort((a, b) => (asc ? 1 : -1) * ((a[sortKey] ?? -1e9) > (b[sortKey] ?? -1e9) ? 1 : -1));
      t.innerHTML = "<tr>" + cols.map((c) => `<th data-k="${c.k}">${esc(c.h)}${c.k === sortKey ? (asc ? " ▲" : " ▼") : ""}</th>`).join("") + "</tr>" +
        data.map((r) => `<tr class="${r.Model === bestName ? "best" : r.Model === baseName ? "base" : ""}">` + cols.map((c) => `<td>${c.k === "Model" ? esc(r.Model) : c.fmt ? c.fmt(r[c.k]) : f3(r[c.k])}</td>`).join("") + "</tr>").join("");
      t.querySelectorAll("th").forEach((th) => th.addEventListener("click", () => { const k = th.dataset.k; asc = k === sortKey ? !asc : k === "Model"; sortKey = k; render(); }));
    };
    render();
  }

  function drawModels() {
    const R = report.regression, K = report.classification;
    $("xgb-note").innerHTML = report.meta.xgboost_available ? "" : `<div class="banner info">XGBoost is not installed here, so it is missing from the comparison. Run <code>pip install xgboost</code> and re-run <code>python train.py</code> to include it.</div>`;
    const reg = R.results.slice().sort((a, b) => a.RMSE - b.RMSE);
    C.hbar($("c-reg-bars"), reg.map((d) => ({ label: d.Model, value: d.RMSE, bold: d.Model === R.best_model, dim: d.Model === "Dummy (mean)", color: d.Model === R.best_model ? C.css("--c2") : C.css("--c1"), tip: `${d.Model}: RMSE ${d.RMSE.toFixed(4)} mm, R² ${d.R2.toFixed(3)}` })), { labelW: 150 });
    $("c-reg-bars").insertAdjacentHTML("beforeend", `<p class="note">Leave-one-case-out RMSE in mm — lower is better. Orange = selected model; faded = mean-predictor baseline.</p>`);
    table("reg-table", R.results, [{ k: "Model", h: "Model" }, { k: "R2", h: "R²" }, { k: "RMSE", h: "RMSE" }, { k: "MAE", h: "MAE" }, { k: "MAPE_%", h: "MAPE %", fmt: (v) => (+v).toFixed(1) }, { k: "Seconds", h: "Sec", fmt: (v) => (+v).toFixed(1) }], R.best_model, "Dummy (mean)", { key: "RMSE", asc: true });

    const clf = K.results.slice().sort((a, b) => b.F1_macro - a.F1_macro);
    C.hbar($("c-clf-bars"), clf.map((d) => ({ label: d.Model, value: d.F1_macro, bold: d.Model === K.best_model, dim: d.Model === "Dummy (most frequent)", color: d.Model === K.best_model ? C.css("--c2") : C.css("--c1"), tip: `${d.Model}: macro F1 ${d.F1_macro.toFixed(3)}, accuracy ${d.Accuracy.toFixed(3)}` })), { labelW: 150, max: 1 });
    $("c-clf-bars").insertAdjacentHTML("beforeend", `<p class="note">Leave-one-case-out macro F1 — higher is better.</p>`);
    table("clf-table", K.results, [{ k: "Model", h: "Model" }, { k: "F1_macro", h: "F1" }, { k: "Accuracy", h: "Acc" }, { k: "MCC", h: "MCC" }, { k: "ROC_AUC", h: "AUC" }, { k: "Severe_error_rate", h: "Severe err", fmt: (v) => (v * 100).toFixed(1) + "%" }], K.best_model, "Dummy (most frequent)", { key: "F1_macro", asc: false });

    const rt = K.regression_plus_thresholds, dc = K.metrics;
    $("cmp-table").innerHTML = `<tr><th>Approach</th><th>Macro F1</th><th>Accuracy</th><th>MCC</th><th>Severe err</th></tr>` +
      [[`Direct classifier (${K.best_model})`, dc], [`Regression (${R.best_model}) + thresholds`, rt]].map(([n, m]) => `<tr><td>${esc(n)}</td><td>${f3(m.F1_macro)}</td><td>${f3(m.Accuracy)}</td><td>${f3(m.MCC)}</td><td>${(m.Severe_error_rate * 100).toFixed(1)}%</td></tr>`).join("");
  }

  /* ---------- predict ---------- */
  function fillSamples() {
    const sel = $("sample-select");
    report.samples.forEach((s) => sel.add(new Option(`case ${s.case} · run ${s.run} · actual VB ${s.VB.toFixed(3)} mm`, s.index)));
    sel.selectedIndex = Math.floor(report.samples.length / 2);
  }
  document.querySelectorAll("#ptabs button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("#ptabs button").forEach((x) => x.classList.toggle("active", x === b));
    $("form-upload").hidden = b.dataset.tab !== "upload"; $("form-sample").hidden = b.dataset.tab !== "sample"; $("p-error").hidden = true;
  }));

  const fileIn = $("file"), drop = $("drop");
  fileIn.addEventListener("change", () => { if (fileIn.files[0]) $("drop-text").innerHTML = `<b>${esc(fileIn.files[0].name)}</b><br><small>${(fileIn.files[0].size / 1024).toFixed(0)} KB — click to change</small>`; });
  ["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (ev) => { if (ev.dataTransfer.files.length) { fileIn.files = ev.dataTransfer.files; fileIn.dispatchEvent(new Event("change")); } });

  function fail(msg) { const e = $("p-error"); e.textContent = msg; e.hidden = false; }

  async function submit(url, options, button, label) {
    $("p-error").hidden = true; button.disabled = true; const old = button.textContent; button.textContent = "Predicting…";
    try {
      const res = await fetch(url, options), data = await res.json();
      if (!res.ok) throw new Error(data.error || "Prediction failed");
      showResult(data, label);
    } catch (e) { fail(e.message); } finally { button.disabled = false; button.textContent = old; }
  }
  $("form-upload").addEventListener("submit", (ev) => {
    ev.preventDefault();
    if (!fileIn.files[0]) return fail("Please choose a CSV file first.");
    const fd = new FormData(); fd.append("file", fileIn.files[0]); fd.append("DOC", $("f-doc").value); fd.append("feed", $("f-feed").value); fd.append("material", $("f-mat").value);
    submit("/api/predict/upload", { method: "POST", body: fd }, $("btn-upload"), fileIn.files[0].name);
  });
  $("form-sample").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const s = $("sample-select"); submit("/api/predict/sample", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ index: +s.value }) }, ev.submitter || ev.target.querySelector("button"), s.options[s.selectedIndex].text.split(" · actual")[0]);
  });

  function showResult(r, label) {
    const labels = r.wear_labels;
    let probs = "";
    if (r.stage_probabilities) probs = `<h2 style="margin-top:10px;font-size:13px">Classifier confidence</h2><div class="probs">` +
      labels.map((l, k) => { const p = r.stage_probabilities[l] || 0; return `<div class="prob"><span>${esc(l)}</span><div class="bar"><i style="width:${(p * 100).toFixed(1)}%;background:${C.stageColor(k)}"></i></div><span>${(p * 100).toFixed(0)}%</span></div>`; }).join("") + "</div>";
    const agree = r.stage_from_regression === r.stage_from_classifier;
    $("result-card").innerHTML = `<div class="result">
      <h2>Result</h2><p class="sub">${esc(label)}</p>
      <div class="big"><b>${r.predicted_vb.toFixed(3)}</b><span>mm flank wear (VB)</span></div>
      <div class="gauge" id="gauge"></div>
      <p class="note" style="margin-top:0">Shaded band = typical error ±${r.typical_error_mm.toFixed(3)} mm on unseen cases.</p>
      <div class="stages"><div><small>Stage (classifier · ${esc(r.classifier)})</small>${pill(r.stage_from_classifier)}</div>
      <div><small>Stage (from VB · ${esc(r.regressor)})</small>${pill(r.stage_from_regression)}</div></div>
      ${agree ? "" : `<p class="note">The two stage estimates disagree — the run is probably close to a stage limit. Treat it with care.</p>`}
      ${r.actual_vb != null ? `<p class="note">Measured VB for this stored run: <b>${r.actual_vb.toFixed(3)} mm</b>.</p>` : ""}
      ${probs}</div>`;
    C.gauge($("gauge"), r.predicted_vb, r.wear_bin_edges, r.typical_error_mm);

    if (r.signal_preview) {
      $("signals-card").hidden = false;
      $("signals").innerHTML = Object.keys(r.signal_preview).map((c) => `<div class="sig"><h3>${esc(CHANNEL_NAMES[c] || c)}${r.corrupt_samples[c] ? ` <span style="color:var(--warn)">· ${r.corrupt_samples[c]} repaired</span>` : ""}</h3><div id="sig-${c}" class="chart"></div></div>`).join("");
      Object.entries(r.signal_preview).forEach(([c, v]) => C.lines($("sig-" + c), [{ name: c, color: C.css("--c1"), pts: v.map((y, i) => [i, y]), w: 1 }], { w: 340, h: 130, m: { l: 38, r: 6, t: 6, b: 8 }, yMin: Math.min(...v, 0), noXGrid: true }));
    } else $("signals-card").hidden = true;

    history.unshift({ label, vb: r.predicted_vb, a: r.stage_from_classifier, b: r.stage_from_regression, actual: r.actual_vb, time: new Date().toLocaleTimeString() });
    $("history-card").hidden = false;
    $("history").innerHTML = `<tr><th>Time</th><th>Run</th><th>Predicted VB</th><th>Stage (clf)</th><th>Stage (VB)</th><th>Measured</th></tr>` +
      history.slice(0, 15).map((h) => `<tr><td>${esc(h.time)}</td><td>${esc(h.label)}</td><td>${h.vb.toFixed(3)}</td><td>${pill(h.a)}</td><td>${pill(h.b)}</td><td>${h.actual != null ? h.actual.toFixed(3) : "–"}</td></tr>`).join("");
  }

  window.addEventListener("resize", () => {});
  init();
})();
