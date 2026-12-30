"use strict";
/* Lookup card + translation pane: streams SSE from the bridge and renders it.
   Also loaded by LUTE's Write page (write.js), which uses window.Bridge and the model menu. */
(() => {
  const BASE = (window.__SPANISH_BRIDGE__ || "").replace(/\/$/, "");   // set on LUTE pages; "" on the bridge's own
  const url = (path) => BASE + path;
  const $ = (s) => document.querySelector(s);
  const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ESC[c]);

  function renderGloss(el, text) {
    const lines = text.replace(/\*\*/g, "").split("\n").map((l) => l.trim()).filter(Boolean);
    if (!lines.length) return;
    el.innerHTML = `<div class="meaning">${esc(lines[0])}</div>` +
      lines.slice(1).map((l) => `<div class="note">${esc(l.replace(/^[·•\-*]\s*/, ""))}</div>`).join("");
  }

  // Where the dictionaries stand on the gloss; the same wording as support_html() in pages.py.
  function supportChip(s) {
    if (!s || s.status === "name") return "";
    const [text, cls, tip] = {
      ok: [`✓ ${s.label}`, "ok", `The meaning above agrees with ${s.label}.`],
      note: [`from ${s.label}`, "ok", `Based on ${s.label}.`],
      conflict: ["≠ dictionary: compare below", "warn", "Gemma's reading of the sentence differs from the dictionary entry below."],
      none: ["AI guess: not in the dictionaries", "warn", "No dictionary has this; Gemma worked it out from the sentence."],
      words: [`corrected: ${s.label}`, "ok", "The first translation missed this meaning, so it was made again with it."],
    }[s.status] || ["", "", ""];
    return text ? `<span class="support ${cls}" title="${esc(tip)}">${esc(text)}</span>` : "";
  }

  function renderMarkdown(el, text) {
    el.innerHTML = esc(text).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")
      .split("\n").filter((l) => l.trim()).map((l) => `<p>${l.replace(/^[-*]\s+/, "")}</p>`).join("");
  }

  function renderPlain(el, text) {
    el.innerHTML = esc(text.trim()).split(/\n{2,}/).map((p) => `<p>${p.replace(/\n/g, "<br>")}</p>`).join("");
  }

  function showMeta(meta) {
    const m = $("#meta");
    if (!m || !meta) return;
    const bits = [];
    if (meta.fallback) bits.push(`${meta.engine}: ${meta.fallback}`);
    if (meta.cached) bits.push("⚡ cached");
    if (meta.ttft_ms != null) bits.push(`${meta.ttft_ms} ms to first word`);
    if (meta.total_ms != null) bits.push(`${(meta.total_ms / 1000).toFixed(1)} s`);
    m.textContent = bits.join(" · ");
    m.classList.toggle("warn", !!meta.fallback);
    const u = meta.usage || {};
    const kv = u.prompt_tokens_details ? u.prompt_tokens_details.cached_tokens : undefined;
    const reasoning = u.completion_tokens_details ? u.completion_tokens_details.reasoning_tokens : 0;
    const tip = [meta.engine];
    if (u.prompt_tokens) tip.push(`prompt ${u.prompt_tokens} tok (cached ${kv ?? "?"}), output ${u.completion_tokens} tok`);
    if (reasoning) tip.push(`thinking ${reasoning} tok`);
    if (meta.cost_usd) tip.push(`$${meta.cost_usd.toFixed(5)}`);
    m.title = tip.filter(Boolean).join(" · ");
    const chip = $("#engine");          // online selected, but this answer came from the local model
    if (chip && meta.fallback && chip.classList.contains("on")) {
      chip.classList.replace("on", "down");
      chip.title = `${meta.fallback}: local Gemma answered.`;
      if (!chip.querySelector(".via")) chip.insertAdjacentHTML("beforeend", '<span class="via">→ Gemma</span>');
    }
  }

  // Reads a server-sent event stream and calls onEvent(name, data); an "error" event throws.
  async function sse(path, opts, onEvent) {
    const res = await fetch(url(path), { cache: "no-store", ...opts });
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, i);
        buf = buf.slice(i + 2);
        const ev = (/^event: (.*)$/m.exec(block) || [])[1] || "message";
        const data = JSON.parse((/^data: (.*)$/m.exec(block) || [])[1] || "{}");
        if (ev === "error") throw new Error(data.message || "generation failed");
        onEvent(ev, data);
      }
    }
  }

  // Mark the dictionary sense the gloss is based on.
  function markSense(id) {
    document.querySelectorAll(".ox .chosen").forEach((e) => e.classList.remove("chosen"));
    if (!id) return;
    const hits = Array.from(document.querySelectorAll(".oxford [id]")).filter((e) => e.id === id);
    hits.forEach((e) => { e.classList.add("chosen"); const d = e.closest("details"); if (d) d.open = true; });
  }

  async function stream(url, el, render) {
    let text = "", raf = 0;
    const paint = () => { raf = 0; render(el, text); };
    const finish = (support) => {
      if (raf) { cancelAnimationFrame(raf); raf = 0; }
      render(el, text);
      if (support) el.insertAdjacentHTML("beforeend", support);
      el.classList.remove("pending");
      el.classList.add("done");
    };
    el.classList.add("pending");
    try {
      await sse(url, {}, (ev, data) => {
        if (ev === "token") {
          text += data.t;
          if (!raf) raf = requestAnimationFrame(paint);
        } else if (ev === "reset") {          // it contradicted the dictionary, or a web dictionary knows more
          if (raf) { cancelAnimationFrame(raf); raf = 0; }
          text = "";
          el.classList.replace("done", "pending");
          if (data.why === "web" || data.why === "words") {      // the first answer stays readable until the new one starts
            el.querySelectorAll(".checking").forEach((e) => e.remove());
            if (data.why === "web") el.insertAdjacentHTML("beforeend", '<div class="note checking">found online, answering again…</div>');
          } else {
            el.innerHTML = '<div class="skeleton"></div><div class="note checking">checking the dictionary…</div>';
          }
        } else if (ev === "status") {         // the answer stands; a web dictionary may still improve it
          const old = el.querySelector(".checking");
          if (old) old.remove();
          if (data.text) el.insertAdjacentHTML("beforeend", `<div class="note checking">${esc(data.text)}</div>`);
        } else if (ev === "choice") {
          markSense(data.sense);
        } else if (ev === "evidence") {       // a web dictionary answered after the card was drawn
          const box = $("#evidence");
          if (box) box.innerHTML = data.html;
        } else if (ev === "done") {
          showMeta(data);
          finish(supportChip(data.support));
        }
      });
      if (!el.classList.contains("done")) finish("");
    } catch (e) {
      el.classList.remove("pending");
      el.classList.add("error");
      el.insertAdjacentHTML("beforeend",
        `<div class="err">⚠ ${esc(e.message || e)}. Is the bridge running? (./start.sh)</div>`);
    }
    return text;
  }

  // ---- lookup card
  const ox = $(".oxford");
  if (ox && ox.dataset.sense) markSense(ox.dataset.sense);
  const gloss = $("#gloss");
  if (gloss && gloss.dataset.stream) stream(gloss.dataset.stream, gloss, renderGloss);

  const deepBtn = $("#deep-btn");
  if (deepBtn) {
    deepBtn.addEventListener("click", () => {
      const box = $("#deep");
      box.hidden = false;
      deepBtn.disabled = true;
      stream(deepBtn.dataset.stream, box, renderMarkdown);
    });
  }

  const useBtn = $("#use-btn");
  if (useBtn) {
    useBtn.addEventListener("click", async () => {
      const meaning = gloss && gloss.querySelector(".meaning");
      const text = meaning ? meaning.textContent.trim() : "";
      if (!text) return;
      if (window.parent !== window) {
        window.parent.postMessage({ type: "bridge:use-translation", text }, "*");
      } else if (navigator.clipboard) {
        await navigator.clipboard.writeText(text);
      }
      useBtn.textContent = "✓ Added";
      setTimeout(() => { useBtn.textContent = "+ Use as translation"; }, 1500);
    });
  }

  // ---- model menu (local Gemma or an online model); the card reloads with the new model
  function setupModelMenu() {
    const engineSel = $("#engine-sel");
    engineSel.addEventListener("change", async () => {
      const v = engineSel.value;
      engineSel.disabled = true;
      try {
        const res = await fetch(url("/api/settings"), {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(v === "local" ? { engine: "local" } : { engine: "online", model: v }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        location.reload();
      } catch (e) {
        engineSel.disabled = false;
        ($("#engine") || engineSel).title = `Could not switch: ${e.message || e}`;
      }
    });
  }
  if ($("#engine")) setupModelMenu();

  // ---- translation pane
  const tr = $("#translation");
  if (tr && tr.dataset.stream) stream(tr.dataset.stream, tr, renderPlain);

  window.Bridge = { $, esc, sse, showMeta, setupModelMenu, url };
})();
