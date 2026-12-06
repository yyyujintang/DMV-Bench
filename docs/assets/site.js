// DMV-Bench project page. The tracker reads data/papers.json: edit that file to add a paper.

// ---------- cue gallery ----------
const CUES = [
  ["00", "armchair", "red gloves"],
  ["01", "floor cushion", "red glasses"],
  ["02", "sofa", "blue headphones"],
  ["03", "table lamp", "red pencil case"],
  ["04", "plant pot", "yellow mushroom"],
  ["05", "wall art", "red bow"],
];
const cueBox = document.getElementById("cues");
CUES.forEach(([id, product, cue]) => {
  const el = document.createElement("div");
  el.className = "cue";
  el.innerHTML = `
    <div class="imgs">
      <img class="base" src="assets/cues/${id}.jpg" alt="${product}, original photo" loading="lazy">
      <img class="withcue" src="assets/cues/${id}_cue.jpg" alt="${product} with a ${cue}" loading="lazy">
    </div>
    <p>${product}: <b>${cue}</b></p>`;
  el.addEventListener("click", () => el.classList.toggle("flip"));
  cueBox.appendChild(el);
});

// ---------- results table (paper, Table 2) ----------
const SYSTEMS = ["NoMemory", "TextOnly", "Caption", "WorldMM-lite", "MMA-lite", "M2A-lite", "DualMem (ours)"];
const RESULTS = {
  qwen: {
    n: ["442", "2,205", "10,307", "2,407"],
    rows: [[0,0,0,0],[0,0,0,0],[67.9,64.5,62.3,58.1],[37.3,34.1,29.7,27.5],[47.7,41.0,39.4,35.2],[69.0,66.7,62.6,59.8],[81.2,77.8,74.6,68.3]],
  },
  gemini: {
    n: ["2,762", "5,003", "25,196", "2,449"],
    rows: [[0,0,0,0],[0,0,0,0],[58.9,55.6,50.5,47.7],[43.5,41.1,38.2,37.0],[46.1,44.8,35.8,36.9],[65.7,65.2,61.9,64.7],[82.7,75.3,71.3,65.1]],
  },
};
const COLS = ["J = 5", "J = 10", "J = 15", "MC (J = 50)"];
function renderResults(k) {
  const d = RESULTS[k];
  const ranks = COLS.map((_, c) => [...new Set(d.rows.map(r => r[c]))].sort((a, b) => b - a));
  let h = `<thead><tr><th>Memory</th>${COLS.map((c, i) => `<th class="num">${c}<br><span style="font-weight:400">n<sub>r</sub> = ${d.n[i]}</span></th>`).join("")}</tr></thead><tbody>`;
  d.rows.forEach((r, i) => {
    const us = i === d.rows.length - 1;
    h += `<tr class="${us ? "us" : ""}"><td>${SYSTEMS[i]}</td>`;
    r.forEach((v, c) => {
      const cls = v > 0 && v === ranks[c][0] ? "best" : v > 0 && v === ranks[c][1] ? "second" : "";
      h += `<td class="num ${cls}">${v.toFixed(1)}<span class="bar" style="width:${Math.round(v * 0.6)}px"></span></td>`;
    });
    h += "</tr>";
  });
  document.getElementById("res-table").innerHTML = h + "</tbody>";
}
function segmented(id, onPick) {
  const seg = document.getElementById(id);
  seg.addEventListener("click", e => {
    const b = e.target.closest("button");
    if (!b) return;
    seg.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
    onPick(b.dataset.k);
  });
}
segmented("backend-seg", renderResults);
renderResults("gemini");

// ---------- research tracker ----------
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
let PAPERS = [], rel = "all", tag = null;
const paperId = p => "p-" + (p.url.match(/(\d{4}\.\d{4,5})/) || [, p.title.slice(0, 20)])[1].replace(/\W/g, "-");
const MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
const fmtDate = d => { const [y, m, day] = d.split("-"); return (day ? `${MONTHS[+m - 1]} ${+day}, ` : `${MONTHS[+m - 1]} `) + y; };

function renderNews(d) {
  const items = [
    ...d.papers.map(p => ({ date: p.date, kind: p.relation, href: "#" + paperId(p),
      html: `<b>${esc(p.short || p.title)}</b> ${p.relation === "uses" ? "uses DMV-Bench" : "cites DMV-Bench"}${p.headline ? `<span class="nh">: ${esc(p.headline)}</span>` : ""}` })),
    ...(d.news || []).map(n => ({ date: n.date, kind: "event", href: n.url, html: esc(n.text) })),
  ].sort((a, b) => b.date.localeCompare(a.date));
  document.getElementById("news").innerHTML = items.map(it => `
    <li class="${it.kind}"><a href="${esc(it.href)}">
      <span class="nd">${fmtDate(it.date)}${it.kind !== "event" ? `<span class="badge">${it.kind === "uses" ? "Uses" : "Cites"}</span>` : ""}</span>
      ${it.html}</a></li>`).join("");
  const u = d.papers.filter(p => p.relation === "uses").length;
  document.getElementById("news-count").textContent = `${u} use · ${d.papers.length - u} cite`;
}

function renderPapers() {
  const list = PAPERS
    .filter(p => rel === "all" || p.relation === rel)
    .filter(p => !tag || (p.tags || []).includes(tag))
    .sort((a, b) => b.date.localeCompare(a.date));
  const box = document.getElementById("papers");
  if (!list.length) { box.innerHTML = `<p class="empty">No papers match this filter yet.</p>`; return; }
  box.innerHTML = list.map(p => `
    <article class="paper" id="${paperId(p)}">
      <div>
        <div class="when">${fmtDate(p.date)}</div>
        <div class="rel ${p.relation}">${p.relation === "uses" ? "Uses" : "Cites"}</div>
      </div>
      <div>
        <h4><a href="${esc(p.url)}">${esc(p.title)}</a></h4>
        <div class="meta">${esc(p.authors)} &middot; ${esc(p.venue)}${p.code ? ` &middot; <a href="${esc(p.code)}">code</a>` : ""}</div>
        <p class="what">${esc(p.what)}</p>
        <p class="bench"><b>On DMV-Bench:</b> ${esc(p.bench)}</p>
        <p class="persp"><b>New perspective:</b> ${esc(p.perspective)}</p>
        <div class="ptags">${(p.tags || []).map(t => `<span>${esc(t)}</span>`).join("")}</div>
      </div>
    </article>`).join("");
}
function renderTags() {
  const all = [...new Set(PAPERS.flatMap(p => p.tags || []))].sort();
  const box = document.getElementById("tag-filter");
  box.innerHTML = all.map(t => `<button class="tag ${t === tag ? "on" : ""}" data-t="${esc(t)}">${esc(t)}</button>`).join("");
  box.onclick = e => {
    const b = e.target.closest("button");
    if (!b) return;
    tag = tag === b.dataset.t ? null : b.dataset.t;
    renderTags(); renderPapers();
  };
}
segmented("rel-seg", k => { rel = k; renderPapers(); });

fetch("data/papers.json")
  .then(r => r.json())
  .then(d => {
    PAPERS = d.papers;
    renderNews(d);
    const u = PAPERS.filter(p => p.relation === "uses").length;
    document.querySelector('#rel-seg [data-k="all"]').textContent = `All (${PAPERS.length})`;
    document.querySelector('#rel-seg [data-k="uses"]').textContent = `Uses DMV-Bench (${u})`;
    document.querySelector('#rel-seg [data-k="cites"]').textContent = `Cites DMV-Bench (${PAPERS.length - u})`;
    document.getElementById("updated").textContent = `Last updated ${d.updated}.`;
    renderTags(); renderPapers();
  })
  .catch(() => {
    document.getElementById("papers").innerHTML =
      `<p class="empty">Could not load the paper list. Open this page through a web server (for example <code>python3 -m http.server</code> in <code>docs/</code>), not as a file.</p>`;
  });

// ---------- BibTeX copy ----------
document.getElementById("copy-bib").addEventListener("click", e => {
  navigator.clipboard.writeText(document.getElementById("bibtex").textContent).then(() => {
    e.target.textContent = "Copied";
    setTimeout(() => (e.target.textContent = "Copy"), 1500);
  });
});
