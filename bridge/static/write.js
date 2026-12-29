"use strict";
/* Writing help (/write): sends the sentence to /api/compose and shows each "review" event.
   All the checking (word diff, which explanations to keep) is done by bridge/compose.py. */
(() => {
  const { $, esc, sse, showMeta } = window.Bridge;
  const form = $("#write"), draft = $("#draft"), meaning = $("#meaning"), go = $("#go"), out = $("#review");
  const SAVED = "bridge:write";
  let running = null;               // AbortController of the request in flight

  const address = () => (form.querySelector("input[name=address]:checked") || {}).value || "";
  const save = (ran) => {
    try {
      sessionStorage.setItem(SAVED, JSON.stringify(
        { draft: draft.value, meaning: meaning.value, address: address(), ran }));
    } catch (e) { /* private window */ }
  };

  const es = (text, cls) => `<div class="${cls}" lang="es">${esc(text)}</div>`;
  const copyBtn = (text) => `<button type="button" class="copy" data-text="${esc(text)}">Copy</button>`;

  function option(label, o, cls) {
    return `<div class="label">${esc(label)}</div><div class="say ${cls}">${es(o.es, "meaning")}` +
      `${o.en ? `<div class="note">${esc(o.en)}</div>` : ""}${copyBtn(o.es)}</div>`;
  }

  function fixRow(f) {
    const what = f.from && f.to ? `<del>${esc(f.from)}</del> → <b>${esc(f.to)}</b>`
      : f.to ? `add <b>${esc(f.to)}</b>` : `leave out <del>${esc(f.from)}</del>`;
    return `<li><span lang="es">${what}</span>${f.why ? ` <span class="why">· ${esc(f.why)}</span>` : ""}</li>`;
  }

  function render(r, done) {
    if (r.raw) {
      out.innerHTML = `<div class="err">The model did not answer in the expected form. It said:</div><p>${esc(r.raw)}</p>`;
      return;
    }
    const html = [];
    if (r.fixed) {
      const parts = r.diff.map((p) => {
        const tag = { del: "del", add: "ins" }[p.k];
        return tag ? `<${tag}>${esc(p.t)}</${tag}>` : esc(p.t);
      }).join(" ");
      html.push(`<div class="label">Your sentence, corrected</div><div class="fixed"><div lang="es">${parts}</div>`);
      if (r.clean) html.push('<div class="ok">✓ No mistakes found.</div>');
      if (r.fixes.length) html.push(`<ul class="fixes">${r.fixes.map(fixRow).join("")}</ul>`);
      html.push(`${copyBtn(r.fixed)}</div>`);
    }
    if (r.natural) html.push(option(r.same ? "Already how a Mexican would say it" : "How a Mexican would say it", r.natural, "main"));
    if (r.other) html.push(option(r.other.tone ? `Another way · ${r.other.tone}` : "Another way", r.other, ""));
    if (r.why) html.push(`<p class="whyline">${esc(r.why)}</p>`);
    if (!done) html.push('<div class="skeleton"></div>');
    out.innerHTML = html.join("");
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
    out.innerHTML = '<div class="skeleton"></div>';
    try {
      await sse("/api/compose", {
        method: "POST", signal: ctl.signal, headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ draft: draft.value, meaning: meaning.value, address: address() }),
      }, (ev, data) => {
        if (ev === "review") render(last = data, false);
        else if (ev === "done") { render(last, true); showMeta(data); }
      });
    } catch (e) {
      if (ctl.signal.aborted) return;       // replaced by a newer request
      if (last) render(last, true); else out.innerHTML = "";
      out.insertAdjacentHTML("beforeend",
        `<div class="err">⚠ ${esc(e.message || e)}. Is the bridge running? (./start.sh)</div>`);
    } finally {
      if (running === ctl) { running = null; go.textContent = "Check it"; }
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
      b.textContent = "✓ Copied";
    } catch (err) { b.textContent = "Could not copy"; }
    setTimeout(() => { b.textContent = "Copy"; }, 1500);
  });

  // Switching the model reloads the page (card.js): bring the text back and check it with the new model.
  try {
    const s = JSON.parse(sessionStorage.getItem(SAVED) || "null");
    if (s) {
      draft.value = s.draft || "";
      meaning.value = s.meaning || "";
      const radio = form.querySelector(`input[name=address][value="${CSS.escape(s.address || "")}"]`);
      if (radio) radio.checked = true;
      if (s.ran) check();
    }
  } catch (e) { /* nothing saved */ }
})();
