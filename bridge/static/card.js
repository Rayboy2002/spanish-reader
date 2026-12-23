"use strict";
/* Lookup card + translation pane: streams SSE from the bridge and renders it. */
(() => {
  const $ = (s) => document.querySelector(s);
  const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ESC[c]);

  function renderGloss(el, text) {
    const lines = text.replace(/\*\*/g, "").split("\n").map((l) => l.trim()).filter(Boolean);
    if (!lines.length) return;
    el.innerHTML = `<div class="meaning">${esc(lines[0])}</div>` +
      lines.slice(1).map((l) => `<div class="note">${esc(l.replace(/^[·•\-*]\s*/, ""))}</div>`).join("");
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

  async function stream(url, el, render) {
    let text = "", raf = 0;
    const paint = () => { raf = 0; render(el, text); };
    el.classList.add("pending");
    try {
      const res = await fetch(url, { cache: "no-store" });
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
          if (ev === "token") {
            text += data.t;
            if (!raf) raf = requestAnimationFrame(paint);
          } else if (ev === "done") {
            showMeta(data);
          } else if (ev === "error") {
            throw new Error(data.message || "generation failed");
          }
        }
      }
      if (raf) cancelAnimationFrame(raf);
      render(el, text);
      el.classList.remove("pending");
      el.classList.add("done");
    } catch (e) {
      el.classList.remove("pending");
      el.classList.add("error");
      el.insertAdjacentHTML("beforeend",
        `<div class="err">⚠ ${esc(e.message || e)}. Is the bridge running? (./start.sh)</div>`);
    }
    return text;
  }

  // ---- lookup card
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
  const engineSel = $("#engine-sel");
  if (engineSel) {
    engineSel.addEventListener("change", async () => {
      const v = engineSel.value;
      engineSel.disabled = true;
      try {
        const res = await fetch("/api/settings", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(v === "local" ? { engine: "local" } : { engine: "online", model: v }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        location.reload();
      } catch (e) {
        engineSel.disabled = false;
        $("#engine").title = `Could not switch: ${e.message || e}`;
      }
    });
  }

  // ---- translation pane
  const tr = $("#translation");
  if (tr && tr.dataset.stream) stream(tr.dataset.stream, tr, renderPlain);
})();
