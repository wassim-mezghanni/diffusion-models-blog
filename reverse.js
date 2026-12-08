/* ============================================================
   Reverse-process (denoising / generative) interactive demo.
   Pure canvas, no ML backend. 2D toy data (two moons).

   Starts from pure Gaussian noise x_T and runs DDPM ancestral
   sampling backwards to x_0 so the point cloud collapses onto
   the toy-data manifold.

   The "denoiser" is an ANALYTIC STAND-IN, not a trained network:
   we use the exact score of the two-moons dataset smeared by the
   forward kernel. For a finite dataset {x_i}, the noised marginal
   is a Gaussian mixture
       q(x_t) = (1/N) sum_i N(x_t; sqrt(abar_t) x_i, (1-abar_t) I),
   whose score has a closed form. A perfectly trained network would
   approximate this; here we compute it directly.
   ============================================================ */

(function () {
  "use strict";

  const canvas = document.getElementById("reverse-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  const W = canvas.width;
  const H = canvas.height;

  const N_POINTS = 300;          // generated samples travelling back
  const N_DATA = 400;            // ground-truth target points (drawn faintly)

  // ---- Gaussian (Box–Muller) ----
  function gaussian() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // ---- Two-moons dataset in data space (roughly [-2,3] x [-1,2]) ----
  function makeMoons(n) {
    const pts = new Float64Array(n * 2);
    for (let i = 0; i < n; i++) {
      const upper = i < n / 2;
      const t = Math.random() * Math.PI;
      let x, y;
      if (upper) {
        x = Math.cos(t);
        y = Math.sin(t);
      } else {
        x = 1 - Math.cos(t);
        y = 0.5 - Math.sin(t);
      }
      // small Gaussian jitter so the manifold has thickness
      pts[i * 2] = x + 0.06 * gaussian();
      pts[i * 2 + 1] = y + 0.06 * gaussian();
    }
    return pts;
  }
  const data = makeMoons(N_DATA);

  // ---- Data <-> canvas mapping ----
  const DX_MIN = -1.8, DX_MAX = 2.8;     // data x range shown
  const DY_MIN = -1.6, DY_MAX = 1.8;     // data y range shown (y up)
  function toCanvasX(dx) { return ((dx - DX_MIN) / (DX_MAX - DX_MIN)) * W; }
  function toCanvasY(dy) { return H - ((dy - DY_MIN) / (DY_MAX - DY_MIN)) * H; }

  // ---- Cosine schedule over T steps (recomputed on T change) ----
  let T = 40;
  let abar;                      // clipped cumulative alpha, length T+1
  let alphas;                    // per-step alpha, indexed 1...T
  let betas;                     // per-step beta, indexed 1...T
  function buildSchedule(steps) {
    T = steps;
    const s = 0.008;
    const f = (t) => Math.pow(Math.cos(((t / T + s) / (1 + s)) * Math.PI / 2), 2);
    const f0 = f(0);
    const cosineAbar = new Float64Array(T + 1);
    abar = new Float64Array(T + 1);
    alphas = new Float64Array(T + 1);
    betas = new Float64Array(T + 1);
    cosineAbar[0] = 1;
    abar[0] = 1;
    for (let t = 1; t <= T; t++) {
      cosineAbar[t] = f(t) / f0;
      betas[t] = Math.min(1 - cosineAbar[t] / cosineAbar[t - 1], 0.999);
      alphas[t] = 1 - betas[t];
      abar[t] = abar[t - 1] * alphas[t];
    }
  }

  // ---- Analytic denoiser: score of the noised empirical distribution ----
  // Returns predicted noise eps_hat for one point (px,py) at step t.
  function predictNoise(px, py, t) {
    const a = abar[t];
    const sA = Math.sqrt(a);
    const varT = Math.max(1 - a, 1e-6);
    // weights proportional to N(x_t; sqrt(abar) x_i, varT I)
    // work with log-weights for stability, use max-subtraction
    let maxLog = -Infinity;
    const logw = reusableLogw;
    for (let i = 0; i < N_DATA; i++) {
      const mx = sA * data[i * 2];
      const my = sA * data[i * 2 + 1];
      const dx = px - mx, dy = py - my;
      const l = -(dx * dx + dy * dy) / (2 * varT);
      logw[i] = l;
      if (l > maxLog) maxLog = l;
    }
    let sum = 0;
    for (let i = 0; i < N_DATA; i++) {
      const w = Math.exp(logw[i] - maxLog);
      logw[i] = w;
      sum += w;
    }
    // score = sum_i w_i * (mean_i - x_t) / varT ; eps_hat = -sqrt(varT) * score
    let sx = 0, sy = 0;
    for (let i = 0; i < N_DATA; i++) {
      const w = logw[i] / sum;
      const mx = sA * data[i * 2];
      const my = sA * data[i * 2 + 1];
      sx += w * (mx - px);
      sy += w * (my - py);
    }
    const scoreX = sx / varT;
    const scoreY = sy / varT;
    const sVar = Math.sqrt(varT);
    return [-sVar * scoreX, -sVar * scoreY];
  }
  const reusableLogw = new Float64Array(N_DATA);

  // ---- Trajectory: precompute x_t for every point at every step ----
  // traj[t] holds a Float64Array of length N_POINTS*2 (point positions at step t).
  let traj;                      // traj[0] = x_0 (data), traj[T] = pure noise
  let noiseSeed;                 // the pure-noise start (x_T), kept for reset

  function sampleNoise() {
    noiseSeed = new Float64Array(N_POINTS * 2);
    for (let i = 0; i < N_POINTS * 2; i++) noiseSeed[i] = gaussian();
  }

  function computeTrajectory() {
    traj = new Array(T + 1);
    let x = Float64Array.from(noiseSeed);   // x_T ~ N(0,I)
    traj[T] = Float64Array.from(x);
    // DDPM ancestral step from t -> t-1
    for (let t = T; t >= 1; t--) {
      const at = abar[t];
      const atm1 = abar[t - 1];
      const alpha = alphas[t];
      const beta = betas[t];
      const sqrtAlpha = Math.sqrt(alpha);
      const sqrt1mAt = Math.sqrt(Math.max(1 - at, 1e-12));
      const sigma = Math.sqrt(beta * (1 - atm1) / Math.max(1 - at, 1e-12));
      const next = new Float64Array(N_POINTS * 2);
      for (let i = 0; i < N_POINTS; i++) {
        const px = x[i * 2], py = x[i * 2 + 1];
        const [ex, ey] = predictNoise(px, py, t);
        // mean of q(x_{t-1} | x_t, eps_hat)
        const mx = (px - (beta / sqrt1mAt) * ex) / sqrtAlpha;
        const my = (py - (beta / sqrt1mAt) * ey) / sqrtAlpha;
        if (t > 1) {
          next[i * 2] = mx + sigma * gaussian();
          next[i * 2 + 1] = my + sigma * gaussian();
        } else {
          next[i * 2] = mx;        // last step: no added noise
          next[i * 2 + 1] = my;
        }
      }
      x = next;
      traj[t - 1] = Float64Array.from(x);
    }
  }

  // ---- Rendering ----
  function cssColor(varName) {
    return getComputedStyle(document.documentElement).getPropertyValue(varName).trim();
  }

  function normalizedState(progress) {
    const clampedProgress = Math.min(T, Math.max(0, Number.isFinite(progress) ? progress : 0));
    const step = T - clampedProgress;
    const lowerStep = Math.floor(step);
    const upperStep = Math.ceil(step);
    return {
      progress: clampedProgress,
      step,
      lowerStep,
      upperStep,
      blend: step - lowerStep,
      displayStep: Math.round(step),
      complete: clampedProgress >= T
    };
  }

  // Playback and trail tuning.
  const PLAY_DURATION_MS = 5000;  // same length whether 10, 40 or 100 steps
  const HOLD_START_MS = 500;      // linger on pure noise before moving
  const TRAIL_FRACTION = 0.03;    // trail length as a fraction of the full run
  const TRAIL_SEGMENTS = 3;
  const TRAIL_ALPHA = 0.22;

  // Interpolated point positions at a (possibly fractional) progress value.
  const scratch = [];
  let scratchIndex = 0;
  function pointsAt(progress) {
    const s = normalizedState(progress);
    const lower = traj[s.lowerStep];
    const upper = traj[s.upperStep];
    if (!scratch[scratchIndex]) scratch[scratchIndex] = new Float32Array(N_POINTS * 2);
    const out = scratch[scratchIndex];
    scratchIndex = (scratchIndex + 1) % (TRAIL_SEGMENTS + 2);
    for (let i = 0; i < N_POINTS * 2; i++) {
      out[i] = lower[i] + (upper[i] - lower[i]) * s.blend;
    }
    return out;
  }

  function render(progress) {
    const state = normalizedState(progress);
    ctx.clearRect(0, 0, W, H);

    // faint ground-truth target points
    ctx.fillStyle = cssColor("--muted") || "#9ca3af";
    ctx.globalAlpha = 0.28;
    for (let i = 0; i < N_DATA; i++) {
      const cx = toCanvasX(data[i * 2]);
      const cy = toCanvasY(data[i * 2 + 1]);
      ctx.beginPath();
      ctx.arc(cx, cy, 1.6, 0, Math.PI * 2);
      ctx.fill();
    }

    const accent = cssColor("--accent") || "#4f46e5";

    // Motion trails: fading "ghost" copies at slightly earlier progress values
    // show which way each point is travelling. They collapse onto the point
    // itself when the reader is sitting at pure noise.
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1.2;
    ctx.lineCap = "round";
    const trailSpan = TRAIL_FRACTION * T;
    for (let g = TRAIL_SEGMENTS; g >= 1; g--) {
      const from = pointsAt(state.progress - (trailSpan * g) / TRAIL_SEGMENTS);
      const to = pointsAt(state.progress - (trailSpan * (g - 1)) / TRAIL_SEGMENTS);
      ctx.globalAlpha = TRAIL_ALPHA * (1 - (g - 1) / TRAIL_SEGMENTS);
      ctx.beginPath();
      for (let i = 0; i < N_POINTS; i++) {
        const index = i * 2;
        ctx.moveTo(toCanvasX(from[index]), toCanvasY(from[index + 1]));
        ctx.lineTo(toCanvasX(to[index]), toCanvasY(to[index + 1]));
      }
      ctx.stroke();
    }

    // Current positions, interpolated between adjacent integer trajectory states.
    const current = pointsAt(state.progress);
    ctx.globalAlpha = 0.9;
    ctx.fillStyle = accent;
    for (let i = 0; i < N_POINTS; i++) {
      const index = i * 2;
      ctx.beginPath();
      ctx.arc(toCanvasX(current[index]), toCanvasY(current[index + 1]), 2.4, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    updateReadout(state);
    return state;
  }

  // ---- Readouts + accessibility ----
  function setText(id, s) {
    const el = document.getElementById(id);
    if (el) el.textContent = s;
  }

  let lastAnnouncementKey = "";
  let lastAnnouncementTime = -Infinity;
  function updateReadout(state) {
    const lowerAbar = abar[state.lowerStep];
    const upperAbar = abar[state.upperStep];
    const a = lowerAbar + (upperAbar - lowerAbar) * state.blend;
    const step = state.displayStep;
    setText("rev-step-label", "step " + step + " / " + T);
    setText("rev-abar", a.toFixed(3));

    const valueText = "reverse step " + step + " of " + T;
    if (slider && slider.getAttribute("aria-valuetext") !== valueText) {
      slider.setAttribute("aria-valuetext", valueText);
    }

    const pct = Math.round((1 - a) * 100);
    const phase = step === 0
      ? "fully denoised onto the two-moons shape"
      : step >= T
        ? "pure Gaussian noise"
        : "about " + pct + " percent noise";
    const description =
      "A cloud of 2D points at reverse step " + step + " of " + T +
      ", " + phase + "; the faint grey points are the two-moons target distribution.";
    if (canvas.getAttribute("aria-label") !== description) {
      canvas.setAttribute("aria-label", description);
    }

    // Keep visual updates smooth, but announce at most once per second during playback.
    const now = performance.now();
    const announcementKey = step + "/" + T;
    const endpoint = step === 0 || step === T;
    if (announcementKey !== lastAnnouncementKey &&
        (endpoint || now - lastAnnouncementTime >= 1000)) {
      setText("rev-status", valueText + ", " + phase + ".");
      lastAnnouncementKey = announcementKey;
      lastAnnouncementTime = now;
    }
  }

  // ---- Controls ----
  const slider = document.getElementById("rev-slider");
  const playBtn = document.getElementById("rev-play-btn");
  const resetBtn = document.getElementById("rev-reset-btn");
  const stepsSelect = document.getElementById("rev-steps-select");

  const reducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function syncSliderStyle() {
    if (!slider) return;
    slider.style.setProperty("--control-value", slider.value);
    slider.style.setProperty("--attr-min", slider.min || 0);
    slider.style.setProperty("--attr-max", slider.max || T);
  }

  function setSliderToStep(step) {
    if (!slider) return;
    // slider counts "progress from noise to data" = T - step, so dragging
    // right moves forward in the generation (noise -> data).
    slider.value = String(T - step);
    syncSliderStyle();
  }

  function currentProgressFromSlider() {
    return +slider.value;
  }

  // ---- Play / pause animation (slider goes T-step: noise -> data) ----
  let playing = false;
  let rafId = null;

  function setPlayLabel() {
    if (playBtn) playBtn.textContent = playing ? "Pause" : "Play";
  }

  function stopPlaying() {
    playing = false;
    if (rafId !== null) { cancelAnimationFrame(rafId); rafId = null; }
    setPlayLabel();
  }

  function startPlaying() {
    // if at the end (fully denoised), restart from noise
    if (normalizedState(currentProgressFromSlider()).complete) {
      setSliderToStep(T);
      render(0);
    }
    playing = true;
    setPlayLabel();
    // Hold on the noise only when starting from the very beginning.
    let holdUntil = currentProgressFromSlider() <= 0 ? performance.now() + HOLD_START_MS : 0;
    let last = performance.now();
    const stepsPerSecond = T / (PLAY_DURATION_MS / 1000);
    // Track progress here, not via slider.value: the slider rounds to its
    // step (0.1), which would swallow the small per-frame increments of a
    // 10-step run and freeze playback.
    let progress = currentProgressFromSlider();
    function frame(now) {
      if (!playing) return;
      if (now < holdUntil) {
        last = now;
        rafId = requestAnimationFrame(frame);
        return;
      }
      const dt = Math.min((now - last) / 1000, 0.1); // avoid jumps after a stalled tab
      last = now;
      progress += stepsPerSecond * dt;
      if (progress >= T) progress = T;
      slider.value = String(progress);
      syncSliderStyle();
      const state = render(progress);
      if (state.complete) {
        stopPlaying();
        return;
      }
      rafId = requestAnimationFrame(frame);
    }
    rafId = requestAnimationFrame(frame);
  }

  function rebuild(resetNoise) {
    const steps = stepsSelect ? +stepsSelect.value : 40;
    buildSchedule(steps);
    if (resetNoise || !noiseSeed) sampleNoise();
    computeTrajectory();
    if (slider) {
      slider.max = String(T);
      setSliderToStep(T);          // start on pure noise
    }
    render(0);
  }

  if (slider) {
    slider.addEventListener("input", () => {
      stopPlaying();
      syncSliderStyle();
      render(currentProgressFromSlider());
    });
  }
  if (playBtn) {
    // reduced motion: no auto-animation; jump straight to the result instead.
    if (reducedMotion) {
      playBtn.textContent = "Show result";
      playBtn.addEventListener("click", () => {
        setSliderToStep(0);
        render(T);
      });
    } else {
      playBtn.addEventListener("click", () => {
        if (playing) stopPlaying();
        else startPlaying();
      });
    }
  }
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      stopPlaying();
      rebuild(true);
    });
  }
  if (stepsSelect) {
    stepsSelect.addEventListener("change", () => {
      stopPlaying();
      rebuild(false);              // keep same noise seed, recompute path
    });
  }

  // initial build + draw
  rebuild(true);
})();
