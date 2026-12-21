/* SARB-GMM 演示系统前端逻辑（原生 JS，无外部依赖） */
(function () {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));
  const PALETTE = ["#8f9bb3", "#ef6c3b", "#4353ff", "#0ea5a4", "#a855f7", "#eab308"];
  const state = { file: null, protoData: null, results: null };

  /* ---------- Tabs ---------- */
  $$(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$(".tab").forEach((b) => b.classList.remove("active"));
      $$(".page").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $("#page-" + btn.dataset.page).classList.add("active");
      if (btn.dataset.page === "prototypes") ensureProto();
      if (btn.dataset.page === "results") ensureResults();
    });
  });

  /* ---------- Status ---------- */
  fetch("/api/status").then((r) => r.json()).then((s) => {
    const el = $("#modelStatus");
    if (s.model_loaded) {
      el.classList.add("ok");
      const m = s.model_meta || {};
      const acc = m.metrics && m.metrics.mAP ? " · test mAP " + (m.metrics.mAP * 100).toFixed(1) + "%" : "";
      el.innerHTML = '<span class="dot"></span><span>模型已加载（' + (s.device || "cpu") + "）" + acc + "</span>";
    } else {
      el.innerHTML = '<span class="dot"></span><span>未找到模型权重</span>';
    }
  }).catch(() => {});

  /* ---------- Samples ---------- */
  fetch("/static/data/samples/manifest.json").then((r) => r.json()).then((list) => {
    const wrap = $("#sampleList");
    if (!Array.isArray(list) || !list.length) { wrap.parentElement.style.display = "none"; return; }
    list.forEach((item) => {
      const img = document.createElement("img");
      img.className = "sample-thumb";
      img.src = "/samples/" + item.file;
      img.title = item.title || item.file;
      img.addEventListener("click", () => {
        $$(".sample-thumb").forEach((t) => t.classList.remove("active"));
        img.classList.add("active");
        fetch("/samples/" + item.file).then((r) => r.blob()).then((blob) => {
          const f = new File([blob], item.file, { type: blob.type || "image/jpeg" });
          setFile(f, "/samples/" + item.file);
        });
      });
      wrap.appendChild(img);
    });
  }).catch(() => { $("#sampleList").parentElement.style.display = "none"; });

  /* ---------- Upload / predict ---------- */
  const dz = $("#dropzone"), fileInput = $("#fileInput"), preview = $("#preview"), dropHint = $("#dropHint");
  dz.addEventListener("click", () => fileInput.click());
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault(); dz.classList.remove("dragover");
    if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", () => { if (fileInput.files.length) handleFile(fileInput.files[0]); });

  function handleFile(file) {
    if (!file.type.startsWith("image/")) return;
    setFile(file, URL.createObjectURL(file));
  }
  function setFile(file, url) {
    state.file = file;
    preview.src = url;
    preview.hidden = false;
    dropHint.style.display = "none";
    $("#predictBtn").disabled = false;
  }

  const th = $("#threshold");
  th.addEventListener("input", () => { $("#thresholdVal").textContent = Number(th.value).toFixed(2); });

  $("#predictBtn").addEventListener("click", () => {
    if (!state.file) return;
    const btn = $("#predictBtn");
    btn.disabled = true; btn.textContent = "识别中…";
    const fd = new FormData();
    fd.append("image", state.file);
    fd.append("threshold", th.value);
    fetch("/api/predict", { method: "POST", body: fd })
      .then((r) => r.json())
      .then((res) => {
        if (res.error) { alert(res.error); return; }
        renderResult(res);
        // 在图像识别页，阈值变化后也可重新渲染（无需再次请求）
        state.lastResult = res;
      })
      .catch((e) => alert("请求失败：" + e))
      .finally(() => { btn.disabled = false; btn.textContent = "开始识别"; });
  });

  function renderResult(res) {
    $("#resultEmpty").hidden = true;
    $("#resultPanel").hidden = false;
    const chips = $("#detectedChips");
    chips.innerHTML = "";
    $("#detectedCount").textContent = res.detected.length;
    if (!res.detected.length) {
      chips.innerHTML = '<span class="hint">当前阈值下未检出类别，可尝试降低阈值</span>';
    }
    res.detected.forEach((d) => {
      const el = document.createElement("span");
      el.className = "chip";
      el.innerHTML = d.label + '<span class="p">' + (d.prob * 100).toFixed(1) + "%</span>";
      chips.appendChild(el);
    });
    const bars = $("#probBars");
    bars.innerHTML = "";
    const maxP = Math.max.apply(null, res.predictions.map((d) => d.prob));
    res.predictions.forEach((d) => {
      const row = document.createElement("div");
      row.className = "bar-row";
      const det = d.prob >= res.threshold;
      row.innerHTML =
        '<span class="bar-label">' + d.label + '</span>' +
        '<span class="bar-track"><span class="bar-fill' + (det ? " detected" : "") + '" style="width:' +
        Math.max(d.prob / maxP * 100, 1).toFixed(1) + '%"></span></span>' +
        '<span class="bar-value">' + (d.prob * 100).toFixed(1) + "%</span>";
      bars.appendChild(row);
    });
    $("#inferMeta").innerHTML =
      "<span>推理耗时 <b>" + res.inference_ms + " ms</b></span>" +
      "<span>运行设备 <b>" + res.device + "</b></span>" +
      "<span>已知标签比例 <b>" + (res.model_meta.prob != null ? Math.round(res.model_meta.prob * 100) + "%" : "-") + "</b></span>" +
      "<span>原型方法 <b>" + (res.model_meta.proto_method || "-").toUpperCase() + "</b></span>";
  }

  /* ---------- Prototypes visualization ---------- */
  function ensureProto() {
    if (state.protoData) return;
    fetch("/api/prototypes").then((r) => r.json()).then((data) => {
      state.protoData = data;
      const sel = $("#protoClass");
      sel.innerHTML = "";
      (data.classes || []).forEach((c) => {
        const o = document.createElement("option"); o.value = c; o.textContent = c; sel.appendChild(o);
      });
      sel.addEventListener("change", () => drawPrototype(sel.value));
      if (data.classes && data.classes.length) drawPrototype(data.classes[0]);
    }).catch(() => {});
  }

  function drawPrototype(cls) {
    const data = state.protoData;
    const idx = data.classes.indexOf(cls);
    if (idx < 0) return;
    const viz = data.viz[idx], stat = data.stats[idx];
    $("#statN").textContent = stat.n_samples;
    $("#statK").textContent = stat.eff_components + " / " + stat.num_protos;
    $("#statReg").textContent = Number(stat.reg_covar || 0).toExponential(2);

    const canvas = $("#protoCanvas"), ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height, pad = 46;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#fbfcff"; ctx.fillRect(0, 0, W, H);

    // 收集所有点（含椭圆半径）确定坐标范围
    const pts = viz.points || [];
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    pts.forEach((p) => { minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]); minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]); });
    const ellipses = [];
    (viz.gmm_means || []).forEach((m, i) => {
      const cov = viz.gmm_covs[i];
      if (!cov) return;
      const a = cov[0][0], b = cov[0][1], c = cov[1][1];
      const tr = a + c, det = a * c - b * b;
      const l1 = tr / 2 + Math.sqrt(Math.max(tr * tr / 4 - det, 0));
      const l2 = tr / 2 - Math.sqrt(Math.max(tr * tr / 4 - det, 0));
      const theta = 0.5 * Math.atan2(2 * b, a - c);
      const r1 = Math.sqrt(Math.max(l1, 0)) * 1.5, r2 = Math.sqrt(Math.max(l2, 0)) * 1.5;
      ellipses.push({ m, r1, r2, theta });
      minX = Math.min(minX, m[0] - r1); maxX = Math.max(maxX, m[0] + r1);
      minY = Math.min(minY, m[1] - r1); maxY = Math.max(maxY, m[1] + r1);
      minX = Math.min(minX, m[0] - r2); maxX = Math.max(maxX, m[0] + r2);
      minY = Math.min(minY, m[1] - r2); maxY = Math.max(maxY, m[1] + r2);
    });
    (viz.kmeans_means || []).forEach((m) => {
      if (!m) return;
      minX = Math.min(minX, m[0]); maxX = Math.max(maxX, m[0]);
      minY = Math.min(minY, m[1]); maxY = Math.max(maxY, m[1]);
    });
    const spanX = Math.max(maxX - minX, 1e-6), spanY = Math.max(maxY - minY, 1e-6);
    minX -= spanX * 0.08; maxX += spanX * 0.08; minY -= spanY * 0.08; maxY += spanY * 0.08;
    const sx = (W - 2 * pad) / (maxX - minX), sy = (H - 2 * pad) / (maxY - minY);
    const s = Math.min(sx, sy);
    const cx = (W - s * (maxX - minX)) / 2, cy = (H - s * (maxY - minY)) / 2;
    const tx = (x) => cx + (x - minX) * s;
    const ty = (y) => H - cy - (y - minY) * s;

    // 网格
    ctx.strokeStyle = "#e9edf6"; ctx.lineWidth = 1;
    for (let i = 0; i <= 5; i++) {
      const gx = pad + i * (W - 2 * pad) / 5, gy = pad + i * (H - 2 * pad) / 5;
      ctx.beginPath(); ctx.moveTo(gx, pad); ctx.lineTo(gx, H - pad); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(pad, gy); ctx.lineTo(W - pad, gy); ctx.stroke();
    }
    ctx.fillStyle = "#8a97ae"; ctx.font = "12px Consolas";
    ctx.fillText("PC1", W - pad - 28, H - 14);
    ctx.fillText("PC2", 10, pad + 2);

    // 样本点
    pts.forEach((p) => {
      ctx.beginPath();
      ctx.arc(tx(p[0]), ty(p[1]), 2.6, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(104, 118, 148, 0.45)";
      ctx.fill();
    });

    // GMM 协方差椭圆 + 均值
    ellipses.forEach((e, i) => {
      const color = PALETTE[i % PALETTE.length];
      ctx.save();
      ctx.translate(tx(e.m[0]), ty(e.m[1]));
      ctx.rotate(-e.theta);
      ctx.beginPath();
      ctx.ellipse(0, 0, Math.max(e.r1 * s, 2), Math.max(e.r2 * s, 2), 0, 0, Math.PI * 2);
      ctx.strokeStyle = color; ctx.lineWidth = 2;
      ctx.globalAlpha = 0.9; ctx.stroke();
      ctx.fillStyle = color; ctx.globalAlpha = 0.08; ctx.fill();
      ctx.restore();
      // 菱形均值
      ctx.save();
      ctx.translate(tx(e.m[0]), ty(e.m[1])); ctx.rotate(Math.PI / 4);
      ctx.fillStyle = color; ctx.fillRect(-5, -5, 10, 10);
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.strokeRect(-5, -5, 10, 10);
      ctx.restore();
    });

    // KMeans 质心
    (viz.kmeans_means || []).forEach((m) => {
      if (!m) return;
      const x = tx(m[0]), y = ty(m[1]);
      ctx.strokeStyle = "#4353ff"; ctx.lineWidth = 2.4;
      ctx.beginPath(); ctx.moveTo(x - 7, y); ctx.lineTo(x + 7, y); ctx.moveTo(x, y - 7); ctx.lineTo(x, y + 7); ctx.stroke();
    });
  }

  /* ---------- Results ---------- */
  function ensureResults() {
    if (state.results) return;
    fetch("/api/results").then((r) => r.json()).then((data) => {
      state.results = data;
      renderResults(data);
    }).catch(() => {});
  }

  function renderResults(data) {
    const methods = data.methods || [], ratios = data.ratios || [10, 30, 50];
    let html = "<table><thead><tr><th>方法</th>";
    ratios.forEach((r) => { html += "<th>" + r + "% mAP</th>"; });
    html += "<th>50% OF1</th><th>50% CF1</th></tr></thead><tbody>";
    methods.forEach((m) => {
      html += "<tr class='" + (m.is_ours ? "best" : "") + "'><td>" + m.label + (m.is_ours ? '<span class="tag-ours">本文</span>' : "") + "</td>";
      ratios.forEach((r) => {
        const v = m.values && m.values[String(r)];
        html += "<td>" + (v ? (v.mAP * 100).toFixed(1) : "-") + "</td>";
      });
      const v50 = m.values && m.values["50"];
      html += "<td>" + (v50 ? (v50.OF1 * 100).toFixed(1) : "-") + "</td>";
      html += "<td>" + (v50 ? (v50.CF1 * 100).toFixed(1) : "-") + "</td></tr>";
    });
    if (data.full_label) {
      const f = data.full_label;
      html += '<tr><td>' + f.label + '</td><td colspan="' + ratios.length + '">全监督参考（100% 已知标签）</td>' +
        '<td>' + (f.OF1 * 100).toFixed(1) + '</td><td>' + (f.CF1 * 100).toFixed(1) + '</td></tr>';
    }
    html += "</tbody></table>";
    $("#resultTable").innerHTML = html;
    $("#resultFootnote").textContent = data.footnote || "";

    drawRatioChart(data);
    drawCurveChart(data);
  }

  function drawRatioChart(data) {
    const canvas = $("#ratioChart"), ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height, padL = 52, padB = 34, padT = 16, padR = 12;
    ctx.clearRect(0, 0, W, H);
    const methods = data.methods || [], ratios = data.ratios || [10, 30, 50];
    let vmin = 1, vmax = 0;
    methods.forEach((m) => ratios.forEach((r) => {
      const v = m.values && m.values[String(r)]; if (!v) return;
      vmin = Math.min(vmin, v.mAP); vmax = Math.max(vmax, v.mAP);
    }));
    const yMin = Math.max(0, Math.floor((vmin - 0.04) * 20) / 20), yMax = Math.min(1, Math.ceil((vmax + 0.02) * 20) / 20);
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const yv = (v) => padT + plotH * (1 - (v - yMin) / Math.max(yMax - yMin, 1e-9));
    ctx.strokeStyle = "#e3e8f2"; ctx.lineWidth = 1; ctx.fillStyle = "#8a97ae"; ctx.font = "11px Consolas";
    for (let i = 0; i <= 5; i++) {
      const val = yMin + (yMax - yMin) * i / 5, y = yv(val);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
      ctx.fillText((val * 100).toFixed(0), 14, y + 4);
    }
    const groupW = plotW / ratios.length, barW = Math.min(18, groupW * 0.8 / Math.max(methods.length, 1));
    ratios.forEach((r, ri) => {
      const gx = padL + ri * groupW;
      methods.forEach((m, mi) => {
        const v = m.values && m.values[String(r)]; if (!v) return;
        const x = gx + groupW / 2 - (methods.length * barW) / 2 + mi * barW;
        const y = yv(v.mAP), h = padT + plotH - y;
        ctx.fillStyle = PALETTE[mi % PALETTE.length];
        ctx.fillRect(x, y, barW - 2, h);
        ctx.fillStyle = "#33405a"; ctx.font = "10px Consolas";
        ctx.fillText((v.mAP * 100).toFixed(1), x - 2, y - 4);
      });
      ctx.fillStyle = "#5a6780"; ctx.font = "12px sans-serif";
      ctx.fillText(r + "%", gx + groupW / 2 - 12, H - 12);
    });
    const legend = $("#ratioLegend");
    legend.innerHTML = methods.map((m, i) => '<span><i style="background:' + PALETTE[i % PALETTE.length] + '"></i>' + m.label + "</span>").join("");
  }

  function drawCurveChart(data) {
    const canvas = $("#curveChart"), ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height, padL = 52, padB = 34, padT = 16, padR = 12;
    ctx.clearRect(0, 0, W, H);
    const curves = data.curves || {};
    const names = Object.keys(curves);
    if (!names.length) return;
    let maxEp = 1, vmin = 1, vmax = 0;
    names.forEach((n) => {
      const arr = curves[n];
      maxEp = Math.max(maxEp, arr.length);
      arr.forEach((v) => { if (v != null) { vmin = Math.min(vmin, v); vmax = Math.max(vmax, v); } });
    });
    const yMin = Math.max(0, Math.floor((vmin - 0.05) * 10) / 10), yMax = Math.min(1, Math.ceil((vmax + 0.03) * 10) / 10);
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const xv = (i) => padL + (maxEp > 1 ? plotW * i / (maxEp - 1) : plotW / 2);
    const yv = (v) => padT + plotH * (1 - (v - yMin) / Math.max(yMax - yMin, 1e-9));
    ctx.strokeStyle = "#e3e8f2"; ctx.lineWidth = 1; ctx.fillStyle = "#8a97ae"; ctx.font = "11px Consolas";
    for (let i = 0; i <= 5; i++) {
      const val = yMin + (yMax - yMin) * i / 5, y = yv(val);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
      ctx.fillText((val * 100).toFixed(0), 14, y + 4);
    }
    for (let e = 0; e < maxEp; e += Math.max(1, Math.round(maxEp / 10))) {
      ctx.fillStyle = "#5a6780"; ctx.font = "12px sans-serif";
      ctx.fillText(e + 1, xv(e) - 6, H - 12);
    }
    names.forEach((n, ni) => {
      const arr = curves[n];
      ctx.strokeStyle = PALETTE[(ni + 1) % PALETTE.length]; ctx.lineWidth = 2.2;
      ctx.beginPath();
      arr.forEach((v, i) => { if (v == null) return; const x = xv(i), y = yv(v); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
      ctx.stroke();
    });
    const legend = $("#curveLegend");
    legend.innerHTML = names.map((n, i) => '<span><i style="background:' + PALETTE[(i + 1) % PALETTE.length] + '"></i>' + n + "</span>").join("");
  }
})();
