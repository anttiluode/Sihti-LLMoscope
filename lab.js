"use strict";
const $ = (id) => document.getElementById(id),
  v = (id) => $(id).value,
  num = (id) => +v(id),
  put = (id, t) => ($(id).textContent = t);
const live = location.host === "127.0.0.1:8765",
  mint = "#68f1ce",
  gold = "#ffb871",
  ink = "#9fb4cc";
const labels = [
  "Clean",
  "Withheld",
  "Frozen",
  "Size matched",
  "Random direction",
  "Inverted",
  "Other prompt",
  "Attention Δ",
  "MLP Δ",
  "Frozen + attention",
  "Frozen + MLP",
  "Final token Δ",
  "Full difference",
];
const tips = [
  "Intact computation.",
  "Nothing returned.",
  "Reinsert the stored vector unchanged.",
  "Keep its direction and match the current clean gap length per token.",
  "Seeded random direction at the same target length on supported positions.",
  "Subtract the stored residue again.",
  "Use the opposite prompt’s residue.",
  "Return the sum of missed attention writes.",
  "Return the sum of missed MLP writes.",
  "Saved residue plus missed attention writes.",
  "Saved residue plus missed MLP writes.",
  "Restore only the final position from the intact run.",
  "Restore every position using the intact run. This is a reconstruction check.",
];
let d, j, timer, box;
const fmt = (x) => x.toFixed(2),
  options = (id, names) =>
    $(id).replaceChildren(...names.map((s, i) => new Option(s, i)));
put("status", live ? "● LOCAL GPU" : "◉ RECORDED RUNS");
put(
  "help",
  live
    ? "Edit the next run below. The field keeps the last completed run."
    : "Replay any capture above. For custom EQ settings run py -3.13 serve.py and open http://127.0.0.1:8765.",
);
for (const key of Object.keys(captures))
  $("preset").add(
    new Option(isNaN(+key) ? "Single · " + key : "Pair · return B" + key, key),
  );
for (const [id, title, max, step] of [
  ["start", "Extract after block", 27, 1],
  ["end", "Return after block", 27, 1],
  ["fast", "Fast", 2, 0.05],
  ["middle", "Middle", 2, 0.05],
  ["slow", "Slow", 2, 0.05],
  ["gain", "Return gain", 64, 0.25],
  ["head", "Inspect head", 15, 1],
]) {
  $("sliders").insertAdjacentHTML(
    "beforeend",
    "<label>" +
      title +
      '<output id="' +
      id +
      'V"></output><input type="range" min="0" max="' +
      max +
      '" step="' +
      step +
      '" id="' +
      id +
      '"></label>',
  );
  $(id).oninput = () => put(id + "V", v(id));
}
$("region").onchange = () =>
  ($("range").style.display = v("region") === "range" ? "grid" : "none");
function load(r) {
  d = r;
  const c = d.config;
  j = d.tokens[0].length - 1;
  options(
    "mode",
    d.modes.map((k, i) => labels[i] || k),
  );
  $("mode").value = 3;
  options("side", c.prompt.includes("{}") ? c.cues : ["Single prompt"]);
  for (const [id, val] of Object.entries({
    prompt: c.prompt,
    start: c.start,
    end: c.end,
    head: c.head,
    source: c.source,
    region: Array.isArray(c.region) ? "range" : c.region,
    lo: Array.isArray(c.region) ? c.region[0] : 0,
    hi: Array.isArray(c.region) ? c.region[1] : j,
    gain: c.gain,
    fast: c.bands[0],
    middle: c.bands[1],
    slow: c.bands[2],
    c0: c.cues[0],
    c1: c.cues[1],
    a0: c.answers[0],
    a1: c.answers[1],
  })) {
    $(id).value = val;
    $(id).oninput?.();
  }
  $("region").onchange();
  $("time").value = Math.min(55, 2 * c.end + 2);
  for (const el of $("eq").elements) el.disabled = !live;
  draw();
}
function canvas(id, w, h) {
  const el = $(id);
  el.style.minWidth = w + "px";
  w = Math.max(w, el.clientWidth);
  el.width = w * 2;
  el.height = h * 2;
  el.style.height = h + "px";
  const g = el.getContext("2d");
  g.scale(2, 2);
  g.font = "12px Consolas, monospace";
  g.textAlign = "center";
  g.textBaseline = "middle";
  return [g, w];
}
function draw() {
  const m = num("mode"),
    s = num("side"),
    t = num("time"),
    l = t >> 1,
    k = num("metric"),
    c = d.config,
    T = d.tokens[s],
    n = T.length;
  const q = (i, a, b, z) => d.trace[i][a][s][1 + b + z * n],
    val = (a, b) => q(m, a, b, k);
  $("phrase").replaceChildren(
    ...T.map((tok, i) => {
      const e = document.createElement("span");
      e.textContent = tok;
      e.onclick = () => {
        j = i;
        draw();
      };
      if (i === j) e.className = "gold";
      else if (tok !== d.tokens[1 - s][i]) e.className = "mint";
      return e;
    }),
  );
  const [g, w] = canvas("field", Math.max(650, 65 * n), 410),
    dx = (w - 85) / 28,
    dy = 338 / n,
    X = (a) => 76 + dx * (a + 0.5),
    Y = (i) => 44 + (i + 0.5) * dy;
  box = { dx, dy, n };
  let limit = 0;
  for (let a = 0; a < 56; a++)
    for (let i = 0; i < n; i++) limit = Math.max(limit, val(a, i));
  for (let a = 0; a < 28; a++) {
    const x = X(a);
    g.fillStyle = a === l ? "#31455a" : a % 2 ? "#131e2d" : "#0d1622";
    g.fillRect(x - dx / 2, 36, dx - 1, 350);
    g.fillStyle = a === l ? "white" : ink;
    g.fillText(a, x, 27);
    if (a === c.start || a === c.end) {
      g.fillStyle = gold;
      g.fillText(
        c.start === c.end ? "E+R" : a === c.start ? "OUT" : "IN",
        x,
        11,
      );
      g.fillRect(x + dx / 2 - 2, 36, 1, 351);
    }
  }
  for (let i = 0; i < n; i++) {
    g.globalAlpha = 1;
    g.fillStyle = i === j ? gold : ink;
    g.fillText(T[i], 36, Y(i), 70);
    g.fillStyle = i === j ? "#ffbb7325" : "#a8cfea15";
    g.fillRect(76, Y(i), w - 85, 1);
    for (let a = 0; a < 56; a++) {
      const h = Math.log1p(val(a, i)) / Math.log1p(limit || 1);
      g.fillStyle = a % 2 ? gold : mint;
      g.globalAlpha = h ? 0.28 + 0.72 * h : 0.08;
      const height = 1 + (dy * 0.88 - 1) * h;
      g.fillRect(
        X(a >> 1) + (a % 2 ? 1 : -dx * 0.4),
        Y(i) - height / 2,
        dx * 0.36,
        height,
      );
    }
  }
  g.globalAlpha = 1;
  g.strokeStyle = "white";
  g.strokeRect(X(l) + (t % 2 ? 0 : -dx * 0.46), Y(j) - dy / 2, dx * 0.46, dy);
  put("op", "B" + l + " · " + (t % 2 ? "MLP" : "Attention"));
  put(
    "legend",
    "Click a token or cell to inspect. Columns are blocks 0–27. OUT extracts, IN returns. Heights use log(1 + L2 norm), rescaled per view. Peak " +
      fmt(limit) +
      ".",
  );
  const [p, W] = canvas("inspect", Math.max(540, n * 72), 175),
    u = (i) => ((i + 0.5) * W) / n;
  put("focus", "B" + l + " / " + j + " · " + T[j]);
  if (!(t % 2)) {
    for (let i = 0; i <= j; i++) {
      const a = d.routes[m][l][s][j][i],
        b = d.routes[0][l][s][j][i];
      for (const [v, col, off] of [
        [b, "#677d98", -3],
        [a, mint, 3],
      ]) {
        p.beginPath();
        p.moveTo(u(i) + off, 118);
        p.bezierCurveTo(u(i) + off, 50, u(j) + off, 86, u(j) + off, 28);
        p.lineWidth = 0.4 + 9 * v;
        p.strokeStyle = col;
        p.stroke();
      }
      p.fillStyle = mint;
      p.fillText((100 * a).toFixed(1) + "%", u(i), 132);
      p.fillStyle = ink;
      p.fillText((100 * b).toFixed(1) + "%", u(i), 164);
    }
    p.fillStyle = gold;
    p.fillText(T[j], u(j), 14);
    put(
      "desc",
      "Head " +
        c.head +
        " · attention received by " +
        T[j] +
        ". Mint shows this branch, grey shows clean routing. Weights indicate allocation, not the size or effect of the written vectors.",
    );
  } else {
    let max = Math.max(
      ...T.map((_, i) => Math.max(q(m, t, i, 2), q(0, t, i, 2))),
      0.001,
    );
    T.forEach((_, i) => {
      for (const [a, col, off] of [
        [0, "#677d98", -10],
        [m, gold, 1],
      ]) {
        let h = (92 * q(a, t, i, 2)) / max;
        p.fillStyle = col;
        p.fillRect(u(i) + off, 108 - h, 9, h);
      }
      p.fillStyle = gold;
      p.fillText("#" + d.neurons[m][l][s][i], u(i), 126);
      p.fillStyle = ink;
      p.fillText("#" + d.neurons[0][l][s][i], u(i), 164);
    });
    put(
      "desc",
      "MLP write norms, clean in grey and selected branch in amber. IDs mark the largest absolute gated activation entering the down projection, not causal importance.",
    );
  }
  T.forEach((tok, i) => {
    p.fillStyle = i === j ? gold : ink;
    p.fillText(tok, u(i), 148, W / n - 3);
  });
  $("stats").innerHTML = ["State gap", "Write gap", "Write norm"]
    .map(
      (a, i) =>
        "<div><small>" +
        a +
        '</small><div class="stat">' +
        fmt(q(m, t, j, i)) +
        "</div></div>",
    )
    .join("");
  const margin = d.margin[m][s];
  put("answer", c.answers.join(" − ") + " · final logit margin");
  for (const [name, value] of [
    ["Clean", d.margin[0][s]],
    ["Branch", margin],
    ["At cursor", d.trace[m][t][s][0]],
  ]) {
    $("answer").insertAdjacentHTML(
      "beforeend",
      '<div class="line"><small>' +
        name +
        '</small><span class="stat">' +
        fmt(value) +
        "</span></div>",
    );
  }
  const e = document.createElement("p");
  e.textContent =
    "Top next tokens · " +
    d.top[m][s].join(" / ") +
    " · Cursor uses final norm and readout.";
  $("answer").append(e);
  put(
    "explain",
    tips[m] +
      "  Positive favours " +
      c.answers[0] +
      ", negative favours " +
      c.answers[1] +
      ".",
  );
  const peak = Math.max(...d.margin.flat().map(Math.abs), 0.001);
  $("compare").replaceChildren(
    ...d.modes.map((a, i) => {
      let el = document.createElement("div"),
        v = d.margin[i][s];
      el.innerHTML =
        '<div class="line ' +
        (i === m ? "mint" : "") +
        '"><button>' +
        labels[i] +
        "</button>" +
        fmt(v) +
        '</div><div class="track ' +
        (v < 0 ? "neg" : "") +
        '"><div style="width:' +
        (100 * Math.abs(v)) / peak +
        '%"></div></div>';
      el.onclick = () => {
        $("mode").value = i;
        draw();
      };
      return el;
    }),
  );
  put(
    "check",
    "Relative error of saved residue + attention Δ + MLP Δ against the current gap · " +
      d.check[0].toExponential(2),
  );
}
$("field").onclick = (e) => {
  const { dx, dy, n } = box;
  j = Math.max(0, Math.min(n - 1, Math.floor((e.offsetY - 44) / dy)));
  $("time").value = Math.floor(((e.offsetX - 76) * 2) / dx);
  draw();
};
for (const id of ["side", "mode", "metric", "time"]) $(id).oninput = draw;
$("preset").onchange = () => load(captures[v("preset")]);
function step(k) {
  $("time").value = (num("time") + k + 56) % 56;
  draw();
}
$("back").onclick = () => step(-1);
$("next").onclick = () => step(1);
$("play").onclick = () => {
  if (timer) {
    clearInterval(timer);
    timer = null;
    put("play", "▶ Play");
  } else {
    timer = setInterval(() => step(1), 450);
    put("play", "Ⅱ Pause");
  }
};
$("save").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(d)], { type: "application/json" }),
  );
  a.download = "sihti-run.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
};
$("eq").onsubmit = async (e) => {
  e.preventDefault();
  put("error", "Computing…");
  $("run").disabled = true;
  try {
    const cfg = {
      prompt: v("prompt"),
      cues: [v("c0"), v("c1")],
      answers: [v("a0"), v("a1")],
      source: v("source"),
      region: v("region") === "range" ? [num("lo"), num("hi")] : v("region"),
      start: num("start"),
      end: num("end"),
      head: num("head"),
      gain: num("gain"),
      bands: ["fast", "middle", "slow"].map(num),
    };
    const r = await (
      await fetch("/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(cfg),
      })
    ).json();
    if (r.error) throw Error(r.error);
    captures.live = r;
    if (!$("preset").querySelector('[value="live"]'))
      $("preset").add(new Option("Live · latest", "live"));
    $("preset").value = "live";
    load(r);
    put("error", "");
  } catch (err) {
    put("error", err.message);
  } finally {
    $("run").disabled = false;
  }
};
window.onresize = draw;
$("preset").value = "19";
load(captures["19"]);
for (const k of Object.keys(scores)) $("group").add(new Option(k, k));
$("group").onchange = () => {
  $("table").innerHTML =
    '<div class="line"><b>Return</b><span>Choice / Top 1</span></div>' +
    Object.entries(scores[v("group")])
      .map(
        ([k, [a, b]]) =>
          '<div class="line" style="padding:6px 0;border-bottom:1px solid #263549"><span>' +
          k +
          "</span><span><b>" +
          a +
          "</b> / " +
          b +
          "</span></div>",
      )
      .join("");
};
$("group").value = "light · B19";
$("group").onchange();
