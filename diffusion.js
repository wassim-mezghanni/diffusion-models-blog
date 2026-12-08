/* ============================================================
   Forward-diffusion interactive demo.
   Pure canvas, no ML backend. Shows:
     x_t = sqrt(abar_t) * x0 + sqrt(1 - abar_t) * eps
   for a linear or cosine noise schedule.
   ------------------------------------------------------------
   This is a WORKING scaffold. Tune T, the base image, and the
   schedule math as the post evolves.
   ============================================================ */

(function () {
  "use strict";

  const T = 1000;               // number of diffusion steps
  const GRID = 48;              // base image resolution (GRID x GRID)
  const canvas = document.getElementById("diffusion-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  // ---- Precompute the base image x0 (a simple synthetic pattern) ----
  // Replace this block with pixels from a real image if you prefer.
  function makeBaseImage() {
    const img = new Float32Array(GRID * GRID); // grayscale in [0,1]
    const c = (GRID - 1) / 2;
    for (let y = 0; y < GRID; y++) {
      for (let x = 0; x < GRID; x++) {
        const dx = (x - c) / c, dy = (y - c) / c;
        const r = Math.sqrt(dx * dx + dy * dy);
        // concentric rings — structure that noise visibly destroys
        const v = 0.5 + 0.5 * Math.cos(r * Math.PI * 3);
        img[y * GRID + x] = v;
      }
    }
    return img;
  }
  const x0 = makeBaseImage();

  // ---- Noise schedules: return cumulative alpha-bar at step t ----
  // Linear beta schedule (DDPM), precomputed abar.
  function linearAbar() {
    const b0 = 1e-4, b1 = 0.02;
    const abar = new Float64Array(T + 1);
    let prod = 1;
    abar[0] = 1;
    for (let t = 1; t <= T; t++) {
      const beta = b0 + (b1 - b0) * (t - 1) / (T - 1);
      prod *= (1 - beta);
      abar[t] = prod;
    }
    return abar;
  }
  // Cosine schedule (Nichol & Dhariwal 2021).
  function cosineAbar() {
    const s = 0.008;
    const f = (t) => Math.pow(Math.cos(((t / T + s) / (1 + s)) * Math.PI / 2), 2);
    const f0 = f(0);
    const abar = new Float64Array(T + 1);
    for (let t = 0; t <= T; t++) abar[t] = f(t) / f0;
    return abar;
  }

  const schedules = { linear: linearAbar(), cosine: cosineAbar() };
  let currentSchedule = "linear";

  // ---- Fixed Gaussian noise field (resampled on demand) ----
  function gaussian() {
    // Box–Muller
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  function makeNoise() {
    const n = new Float32Array(GRID * GRID);
    for (let i = 0; i < n.length; i++) n[i] = gaussian();
    return n;
  }
  let eps = makeNoise();

  // ---- Render x_t for a given timestep ----
  const off = document.createElement("canvas");
  off.width = GRID; off.height = GRID;
  const offCtx = off.getContext("2d");
  const imageData = offCtx.createImageData(GRID, GRID);

  function render(t) {
    const abar = schedules[currentSchedule][t];
    const sA = Math.sqrt(abar);
    const sB = Math.sqrt(1 - abar);

    for (let i = 0; i < x0.length; i++) {
      let val = sA * x0[i] + sB * eps[i];   // x_t
      // map roughly [-1,1]-ish range to [0,255] for display
      let px = Math.round((val * 0.5 + 0.5) * 255);
      px = Math.max(0, Math.min(255, px));
      const j = i * 4;
      imageData.data[j] = px;
      imageData.data[j + 1] = px;
      imageData.data[j + 2] = px;
      imageData.data[j + 3] = 255;
    }
    offCtx.putImageData(imageData, 0, 0);

    // scale up to the visible canvas, nearest-neighbour
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(off, 0, 0, GRID, GRID, 0, 0, canvas.width, canvas.height);

    // update readouts
    setText("t-label", "t = " + t);
    setText("sqrt-abar", sA.toFixed(3));
    setText("sqrt-1mabar", sB.toFixed(3));

    // keep the canvas text alternative in sync for assistive tech
    const pct = Math.round((1 - abar) * 100);
    canvas.setAttribute(
      "aria-label",
      "Ringed pattern at diffusion timestep " + t + " of " + T +
        " on the " + currentSchedule + " schedule; about " + pct +
        " percent of the image is now Gaussian noise."
    );
  }

  function setText(id, s) {
    const el = document.getElementById(id);
    if (el) el.textContent = s;
  }

  // ---- Wire up controls ----
  const slider = document.getElementById("t-slider");
  const select = document.getElementById("schedule-select");
  const resetBtn = document.getElementById("reset-btn");

  // Sync CSS custom properties the slider styling depends on:
  //   --control-value drives the WebKit fill (no native progress pseudo-el);
  //   --attr-min/--attr-max cover browsers without typed attr().
  function syncSliderStyle() {
    if (!slider) return;
    slider.style.setProperty("--control-value", slider.value);
    slider.style.setProperty("--attr-min", slider.min || 0);
    slider.style.setProperty("--attr-max", slider.max || T);
  }

  if (slider) {
    slider.max = String(T);
    syncSliderStyle();
    slider.addEventListener("input", () => {
      syncSliderStyle();
      render(+slider.value);
    });
  }
  if (select) {
    select.addEventListener("change", () => {
      currentSchedule = select.value;
      render(+slider.value);
    });
  }
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      eps = makeNoise();
      render(+slider.value);
    });
  }

  // initial draw
  render(0);
})();

/* ============================================================
   Live word counter for the draft (dev aid — strip before submit
   if you like). Counts words in <section> text, excludes references.
   ============================================================ */
(function () {
  "use strict";
  const live = document.getElementById("wc-live");
  if (!live) return;
  function count() {
    let words = 0;
    document.querySelectorAll("main.post section").forEach((sec) => {
      if (sec.id === "references") return;
      // Count prose only. MathJax renders each formula as an <mjx-container>
      // and also injects a hidden assistive-MML copy; both would otherwise be
      // pulled into innerText and inflate the count, so strip them from a clone.
      const clone = sec.cloneNode(true);
      clone
        .querySelectorAll("mjx-container, mjx-assistive-mml, .MathJax")
        .forEach((n) => n.remove());
      // innerText needs layout, so attach the clone off-screen while measuring.
      clone.style.position = "absolute";
      clone.style.left = "-99999px";
      document.body.appendChild(clone);
      const txt = clone.innerText || clone.textContent || "";
      document.body.removeChild(clone);
      words += txt.trim().split(/\s+/).filter(Boolean).length;
    });
    live.textContent = "Current (incl. placeholders): ~" + words + " words.";
    live.style.color = words > 1200 ? "#b91c1c" : "";
  }
  // MathJax injects its math nodes (and a hidden assistive-MML copy) asynchronously
  // after load, which would otherwise inflate innerText. A MutationObserver recounts
  // whenever the typeset DOM changes, so the figure settles on the real prose count
  // regardless of how long the CDN script takes. count() is idempotent.
  const main = document.querySelector("main.post");
  if (main && "MutationObserver" in window) {
    let pending = null;
    const obs = new MutationObserver(() => {
      clearTimeout(pending);
      pending = setTimeout(count, 150);   // debounce bursts of math nodes
    });
    obs.observe(main, { childList: true, subtree: true });
  }
  window.addEventListener("load", count);
})();
