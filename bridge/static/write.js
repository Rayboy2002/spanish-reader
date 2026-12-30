"use strict";
/* The Write page (bridge/templates/write.html, a LUTE page): sends the sentence to the bridge's /api/compose and shows
   each "review" event. All the checking (word diff, which explanations to keep) is done by bridge/compose.py. */
(() => {
  const { $, esc, sse, showMeta, setupModelMenu, url } = window.Bridge;
  const form = $("#write"), draft = $("#draft"), meaning = $("#meaning"), address = $("#address");
  const go = $("#go"), out = $("#review");
  const SAVED = "bridge:write";
  const WAITING = '<img src="/static/icn/waiting2.gif" title="Checking ..." alt="Checking" />';
  let running = null;               // AbortController of the request in flight

  const save = (ran) => {
    try {
      sessionStorage.setItem(SAVED, JSON.stringify(
        { draft: draft.value, meaning: meaning.value, address: address.value, ran }));
    } catch (e) { /* private window */ }
  };

  // ---- the answer, as rows of a table like LUTE's forms
  const row = (label, html) => `<tr><td>${esc(label)}</td><td>${html}</td></tr>`;
  const table = (rows) => { out.innerHTML = `<table class="writetable"><tbody>${rows.join("")}</tbody></table>`; };
  const notice = (text) => `<div class="flash-notice">${esc(text)}</div>`;
  const copyBtn = (text) => `<button type="button" class="btn copy" data-text="${esc(text)}">Copy</button>`;
  const del = (t) => `<del><span class="status1">${esc(t)}</span></del>`;       // LUTE's word highlights
  const ins = (t) => `<ins><span class="status5">${esc(t)}</span></ins>`;

  const say = (o, cls) => `<p lang="es" class="${cls}">${esc(o.es)}</p>` +
    `${o.en ? `<p class="formfieldcomment">${esc(o.en)}</p>` : ""}${copyBtn(o.es)}`;

  function fixRow(f) {
    const what = f.from && f.to ? `${del(f.from)} → ${ins(f.to)}` : f.to ? `add ${ins(f.to)}` : `leave out ${del(f.from)}`;
    return `<li><span lang="es">${what}</span>${f.why ? `: ${esc(f.why)}` : ""}</li>`;
  }

  function render(r, done) {
    if (r.raw) {
      out.innerHTML = `${notice("The model did not answer in the expected form. It said:")}<p>${esc(r.raw)}</p>`;
      return;
    }
    const rows = [];
    if (r.fixed) {
      const parts = r.diff.map((p) => (p.k === "del" ? del(p.t) : p.k === "add" ? ins(p.t) : esc(p.t))).join(" ");
      const clean = r.clean ? '<p><img class="tick" src="/static/icn/tick.png" alt="" />No mistakes found.</p>' : "";
      rows.push(row("Your sentence, corrected", `<p lang="es">${parts}</p>${clean}${copyBtn(r.fixed)}`));
      if (r.fixes.length) rows.push(row("What changed", `<ul>${r.fixes.map(fixRow).join("")}</ul>`));
    }
    if (r.natural) rows.push(row(r.same ? "Already how a Mexican would say it" : "How a Mexican would say it", say(r.natural, "main")));
    if (r.other) rows.push(row(r.other.tone ? `Another way (${r.other.tone})` : "Another way", say(r.other, "")));
    if (r.why) rows.push(row("Why", esc(r.why)));
    if (!done) rows.push(row("", WAITING));
    table(rows);
  }

  async function check() {
    if (!draft.value.trim()) { draft.focus(); return; }
    if (running) running.abort();
    const ctl = running = new AbortController();
    let last = null;
    save(true);
    go.textContent = "Checking…";
    $("#meta").textContent = "";
    out.hidden = false;
    table([row("", WAITING)]);
    try {
      await sse("/api/compose", {
        method: "POST", signal: ctl.signal, headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ draft: draft.value, meaning: meaning.value, address: address.value }),
      }, (ev, data) => {
        if (ev === "review") render(last = data, false);
        else if (ev === "done") { render(last, true); showMeta(data); }
      });
    } catch (e) {
      if (ctl.signal.aborted) return;       // replaced by a newer request
      if (last) render(last, true); else out.innerHTML = "";
      out.insertAdjacentHTML("beforeend", notice(`${e.message || e}. Is the bridge running? (./start.sh)`));
    } finally {
      if (running === ctl) { running = null; go.textContent = "Check"; }
    }
  }

  form.addEventListener("submit", (e) => { e.preventDefault(); check(); });
  form.addEventListener("input", (e) => {   // not the model menu: its reload must check the text again
    if (e.target.id !== "engine-sel") save(false);
  });
  for (const box of [draft, meaning]) {     // Enter checks, Shift+Enter = new line (not while composing an accent)
    box.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); check(); }
    });
  }
  out.addEventListener("click", async (e) => {
    const b = e.target.closest(".copy");
    if (!b) return;
    try {
      await navigator.clipboard.writeText(b.dataset.text);
      b.textContent = "Copied";
    } catch (err) { b.textContent = "Could not copy"; }
    setTimeout(() => { b.textContent = "Copy"; }, 1500);
  });

  // ---- model menu: the bridge knows which models can be used (and reads its instructions ahead for local Gemma)
  async function loadModels() {
    const sel = $("#engine-sel"), note = $("#engine-note");
    try {
      const res = await fetch(url("/api/compose"), { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const m = await res.json();
      sel.innerHTML = m.groups.map((g) => `<optgroup label="${esc(g.label)}">${g.options.map((o) =>
        `<option value="${esc(o.value)}"${o.value === m.selected ? " selected" : ""}>${esc(o.text)}</option>`).join("")}</optgroup>`).join("");
      sel.title = m.title;
      sel.disabled = m.forced;
      if (m.state === "down") note.textContent = m.title;
      setupModelMenu();
    } catch (e) {
      note.textContent = "The bridge is not running. Start it with ./start.sh";
    }
  }
  loadModels();

  // Switching the model reloads the page (card.js): bring the text back and check it with the new model.
  try {
    const s = JSON.parse(sessionStorage.getItem(SAVED) || "null");
    if (s) {
      draft.value = s.draft || "";
      meaning.value = s.meaning || "";
      address.value = s.address || "";
      if (s.ran) check();
    }
  } catch (e) { /* nothing saved */ }
})();
