// The storm player at the top of the page, the section marker in the top bar, and the bars that grow into view.
// The HTML already shows Ian's peak frame and its numbers, so if anything here fails the page still reads correctly.
"use strict";

const COLS = 8, ROWS = 5, SIZE = 224; // as in scripts/build_ian_atlas.py
const PER_SHEET = COLS * ROWS;
const FRAMES_PER_SECOND = 16;
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const $ = (id) => document.getElementById(id);

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const two = (n) => String(n).padStart(2, "0");
const day = (d) => d.getUTCDate() + " " + MONTHS[d.getUTCMonth()];
const signed = (v) => (Math.round(v) ? (v < 0 ? "\u2212" : "+") : "") + Math.abs(v).toFixed(0);

function storm(frames) {
  const view = $("view"), chart = $("chart"), range = $("scrub"), play = $("play");
  const NOTE = $("note").textContent;
  const canvas = view.querySelector("canvas"), ctx = canvas.getContext("2d");
  const last = frames.length - 1;
  frames.forEach((f) => { f.date = new Date(f.time); f.ms = +f.date; });
  const peak = frames.reduce((best, f, i) => (f.truth > frames[best].truth ? i : best), 0);

  // at: where the playhead rests, in frames. shown: what is on screen (differs only while the mouse previews).
  let at = peak, shown = peak, playing = false, target = last, tick = 0, before = 0;

  // --- frames: sheets load in order, so the start of the storm is ready first -------------------------------------
  const sheets = [], failed = new Set();
  const sheetOf = (i) => Math.floor(i / PER_SHEET);
  const ready = (i) => Boolean(sheets[sheetOf(i)]);
  let loading = false;
  async function load(again) { // again: a click or Play, which may retry sheets that failed
    if (loading) return;
    if (again) failed.clear();
    loading = true;
    for (let s = 0; s * PER_SHEET <= last; s++) {
      if (sheets[s] || failed.has(s)) continue;
      const img = new Image();
      img.src = "frames/ian-" + s + ".webp";
      try {
        await img.decode();
        sheets[s] = img;
      } catch {
        failed.add(s);
      }
      draw();
    }
    loading = false;
  }

  function paint(i, alpha) {
    const n = i % PER_SHEET;
    ctx.globalAlpha = alpha;
    ctx.drawImage(sheets[Math.floor(i / PER_SHEET)], (n % COLS) * SIZE, Math.floor(n / COLS) * SIZE, SIZE, SIZE,
      0, 0, canvas.width, canvas.height);
  }

  // --- chart ---------------------------------------------------------------------------------------------------------
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs, parent, text) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    parent.append(e);
    return e;
  };
  const svg = el("svg", { "aria-hidden": "true" }, chart);
  const LEFT = 34, RIGHT = 10, TOP = 20, BOTTOM = 26, MAX = 160;
  let W = 0, H = 0, moving = {};
  const t0 = frames[0].ms, span = frames[last].ms - t0;
  const xAt = (ms) => LEFT + ((ms - t0) / span) * (W - LEFT - RIGHT);
  const y = (v) => TOP + (1 - v / MAX) * (H - TOP - BOTTOM);
  const between = (p, get) => {
    const i = Math.floor(p), j = Math.min(i + 1, last);
    return get(frames[i]) + (get(frames[j]) - get(frames[i])) * (p - i);
  };

  function build() {
    W = chart.clientWidth;
    H = chart.clientHeight;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.textContent = "";
    for (let v = 0; v <= MAX; v += 40) {
      el("line", { class: "grid", x1: LEFT, x2: W - RIGHT, y1: y(v), y2: y(v) }, svg);
      el("text", { x: LEFT - 8, y: y(v) + 4, "text-anchor": "end" }, svg, v);
    }
    el("text", { x: LEFT - 8, y: y(MAX) - 10, "text-anchor": "end" }, svg, "kt");
    el("line", { class: "mark", x1: LEFT, x2: W - RIGHT, y1: y(137), y2: y(137) }, svg);
    el("text", { x: LEFT + 6, y: y(137) - 5 }, svg, "category 5 starts at 137 kt");
    const step = W < 480 ? 2 : 1;
    for (let d = Math.ceil(t0 / 864e5) * 864e5, k = 0; d <= frames[last].ms; d += 864e5, k++) {
      if (k % step === 0) {
        el("line", { class: "grid", x1: xAt(d), x2: xAt(d), y1: y(0), y2: y(0) + 5 }, svg);
        el("text", { x: xAt(d), y: H - 5, "text-anchor": "middle" }, svg, day(new Date(d)));
      }
    }
    const line = (get) => "M" + frames.map((f) => xAt(f.ms).toFixed(1) + " " + y(get(f)).toFixed(1)).join("L");
    const clip = el("clipPath", { id: "past" }, svg);
    moving.past = el("rect", { x: 0, y: 0, width: 0, height: H }, clip);
    for (const [name, get] of [["pred", (f) => f.pred], ["truth", (f) => f.truth]]) {
      el("path", { class: name + " ahead", d: line(get) }, svg);
      el("path", { class: name, d: line(get), "clip-path": "url(#past)" }, svg);
    }
    frames.forEach((f) => {
      if (!f.is_interpolated) el("circle", { class: "fix", cx: xAt(f.ms), cy: y(f.truth), r: 2.4 }, svg);
    });
    moving.now = el("line", { class: "now", y1: y(MAX), y2: y(0) }, svg);
    moving.gap = el("line", { class: "gap" }, svg);
    moving.pred = el("circle", { class: "dot pred", r: 6 }, svg);
    moving.truth = el("circle", { class: "dot truth", r: 6 }, svg);
    draw();
  }

  const set = (e, attrs) => { for (const k in attrs) e.setAttribute(k, attrs[k]); };

  // Everything on screen for position `shown`. Between two hours the picture blends and the markers glide; the
  // numbers are always those of the nearest real frame.
  function draw() {
    const i = Math.floor(shown), near = Math.round(shown), f = frames[near];
    const loaded = ready(i) && ready(Math.min(i + 1, last));
    // The numbers never sit beside another hour's picture: away from the peak, the still in the HTML is hidden.
    view.classList.toggle("away", near !== peak);
    const missing = !loaded && (failed.has(sheetOf(i)) || failed.has(sheetOf(Math.min(i + 1, last))));
    view.querySelector("p").textContent = missing ? "This hour didn\u2019t load" : "Loading this hour";
    const note = missing ? "Some satellite images didn\u2019t load. Press play or the chart to try again." : NOTE;
    if ($("note").textContent !== note) $("note").textContent = note;
    if (!loaded) view.classList.remove("live"); // at the peak, that uncovers the still in the HTML
    else {
      if (calm.matches) paint(near, 1);
      else {
        paint(i, 1);
        if (shown > i) paint(i + 1, shown - i);
      }
      view.classList.add("live");
    }
    if (moving.now) {
      const x = xAt(between(shown, (g) => g.ms)), a = y(between(shown, (g) => g.truth)), b = y(between(shown, (g) => g.pred));
      set(moving.past, { width: x });
      set(moving.now, { x1: x, x2: x });
      set(moving.gap, { x1: x, x2: x, y1: a, y2: b });
      set(moving.truth, { cx: x, cy: a });
      set(moving.pred, { cx: x, cy: b });
    }
    $("truth").textContent = f.truth.toFixed(0);
    $("pred").textContent = f.pred.toFixed(0);
    $("diff").textContent = signed(Math.round(f.pred) - Math.round(f.truth));
    $("kind").textContent = f.is_interpolated ? "filled in" : "recorded";
    $("when").textContent = `${day(f.date)}, ${two(f.date.getUTCHours())}:${two(f.date.getUTCMinutes())} UTC`;
    view.setAttribute("aria-label", `Satellite image of Hurricane Ian, ${day(f.date)} 2022, NOAA record ${f.truth.toFixed(0)} knots.`);
  }

  function go(p) {
    at = shown = Math.max(0, Math.min(last, p));
    const i = Math.round(at), f = frames[i];
    range.value = i;
    draw();
    range.setAttribute("aria-valuetext", `${day(f.date)}, ${two(f.date.getUTCHours())}:${two(f.date.getUTCMinutes())} UTC. NOAA record ${f.truth.toFixed(0)} knots${f.is_interpolated ? ", filled in" : ""}, model ${f.pred.toFixed(0)} knots.`);
  }

  // --- playing ----------------------------------------------------------------------------------------------------------
  function label() {
    play.setAttribute("aria-label", playing ? "Pause" : "Play Hurricane Ian");
    play.querySelector("span").textContent = playing ? "Pause" : "Play";
    play.querySelector("path").setAttribute("d", playing ? "M1 0H4V12H1ZM8 0H11V12H8Z" : "M1 0L11 6L11 6L1 12ZM1 0L1 0L1 0L1 0Z");
  }
  function frame(now) {
    const dt = Math.min(0.1, (now - before) / 1000);
    before = now;
    const next = Math.min(at + dt * FRAMES_PER_SECOND, target);
    const ahead = Math.min(Math.ceil(next), last);
    if (ready(ahead) || failed.has(sheetOf(ahead))) go(next); // a sheet on its way holds the playhead; a lost one doesn't
    if (at >= target) { go(target); stop(); return; }
    tick = requestAnimationFrame(frame);
  }
  function start(to) {
    load(touched);
    if (at >= last - 0.5) go(0);
    target = to;
    playing = true;
    label();
    before = performance.now();
    tick = requestAnimationFrame(frame);
  }
  function stop() {
    cancelAnimationFrame(tick);
    if (!playing) return;
    playing = false;
    go(Math.round(at)); // rest on a real frame, never on a blend
    label();
  }
  // --- controls -------------------------------------------------------------------------------------------------------------
  let touched = false;
  const byHand = () => { touched = true; stop(); load(true); };
  play.addEventListener("click", () => { touched = true; if (playing) stop(); else start(last); });

  range.max = last;
  range.addEventListener("input", () => {
    const to = Number(range.value); // read first: stopping rests the slider on the current frame
    byHand();
    go(to);
  });

  function under(e) { // the frame nearest the pointer in time
    const box = chart.getBoundingClientRect();
    const ms = t0 + ((e.clientX - box.left - LEFT) / (W - LEFT - RIGHT)) * span;
    let i = 0;
    while (i < last && Math.abs(frames[i + 1].ms - ms) <= Math.abs(frames[i].ms - ms)) i++;
    return i;
  }
  // A finger that lands on the chart may only be scrolling the page, so touch waits for a sideways move or a tap.
  // On a vertical move the browser takes over (touch-action: pan-y) and sends pointercancel.
  let dragging = false, touch = null;
  const grab = (e) => {
    byHand();
    dragging = true;
    chart.setPointerCapture(e.pointerId);
    go(under(e));
  };
  chart.addEventListener("pointerdown", (e) => {
    if (e.button) return;
    if (e.pointerType === "touch") touch = { x: e.clientX, y: e.clientY };
    else grab(e);
  });
  chart.addEventListener("pointermove", (e) => {
    if (dragging) go(under(e));
    else if (touch) { if (Math.abs(e.clientX - touch.x) > Math.max(6, Math.abs(e.clientY - touch.y))) grab(e); }
    else if (e.pointerType === "mouse" && !playing) { load(); shown = under(e); draw(); } // preview; leaving restores
  });
  const release = () => { dragging = false; touch = null; };
  chart.addEventListener("pointerup", (e) => { if (touch && !dragging) grab(e); release(); });
  chart.addEventListener("pointercancel", release);
  chart.addEventListener("pointerleave", () => { if (!dragging && !playing) { shown = at; draw(); } });

  // --- begin -----------------------------------------------------------------------------------------------------------------
  chart.hidden = play.hidden = false;
  new ResizeObserver(build).observe(chart);
  build();
  go(peak);
  label();

  // Once, when the player is in view: run from the first frame to the peak and rest there, where the miss is largest.
  const thrifty = navigator.connection && navigator.connection.saveData;
  if (!calm.matches && !thrifty) {
    const seen = new IntersectionObserver((entries) => {
      if (!entries[0].isIntersecting) return;
      seen.disconnect();
      load();
      const begin = () => {
        if (touched) return;
        if (!sheets[0]) { setTimeout(begin, 100); return; }
        go(0);
        start(peak);
      };
      setTimeout(begin, 900);
    }, { threshold: 0.4 });
    seen.observe(view);
  }
}

fetch("frames/ian.json")
  .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
  .then((data) => storm(data.frames.slice().sort((a, b) => a.index - b.index)))
  .catch(() => {
    if ($("chart").hidden) $("note").textContent = "The hour-by-hour data didn\u2019t load, so this is only the peak. Reload to try again.";
  });

// --- the section being read, in the top bar ---------------------------------------------------------------------------------
{
  const nav = document.querySelector(".bar nav");
  const links = [...nav.querySelectorAll('a[href^="#"]:not([href="#top"])')];
  // phones show only the two parts, so a hidden section counts toward its part
  const shown = (i) => { while (i > 0 && !links[i].offsetWidth) i--; return i; };
  const sections = links.map((a) => document.querySelector(a.getAttribute("href")));
  let current = null;
  const mark = () => {
    let i = -1;
    sections.forEach((s, k) => { if (s.getBoundingClientRect().top < innerHeight * 0.35) i = k; });
    if (scrollY + innerHeight >= document.documentElement.scrollHeight - 4) i = sections.length - 1;
    i = shown(i);
    if (links[i] === current) return;
    current?.removeAttribute("aria-current");
    current = links[i];
    if (!current) return;
    current.setAttribute("aria-current", "true");
    if (nav.scrollWidth > nav.clientWidth) {
      nav.scrollTo({ left: current.offsetLeft - nav.clientWidth / 2 + current.offsetWidth / 2, behavior: calm.matches ? "auto" : "smooth" });
    }
  };
  const ends = () => nav.classList.toggle("end", nav.scrollLeft + nav.clientWidth >= nav.scrollWidth - 4);
  addEventListener("scroll", mark, { passive: true });
  nav.addEventListener("scroll", ends, { passive: true });
  mark();
  ends();
}

// --- table bars grow once, when their table is first seen ---------------------------------------------------------------------
if (!calm.matches && "IntersectionObserver" in window) {
  const io = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (e.isIntersecting) { e.target.classList.remove("await"); io.unobserve(e.target); }
  }), { threshold: 0.35 });
  document.querySelectorAll(".grow").forEach((t) => {
    if (t.getBoundingClientRect().top > innerHeight) { t.classList.add("await"); io.observe(t); }
  });
}
