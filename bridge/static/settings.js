"use strict";
/* Bridge settings page: saves the model / thinking / billing choices and shows each online provider's status. */
(() => {
  const $ = (s) => document.querySelector(s);
  const form = $("#settings");
  if (!form) return;
  const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ESC[c]);

  async function api(path, body) {
    const opts = body === undefined ? { cache: "no-store" }
      : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
    const res = await fetch(path, opts);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  const ago = (s) => (s < 90 ? `${s} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${Math.round(s / 3600)} h`);
  let last = null;

  function providerHtml(o, models) {
    const h = o.health || {};
    const lines = [`<b>Key:</b> ${o.key ? esc(o.key) : "not found (see the commands below)"}`];
    let conn = "not checked yet";
    if (!o.key) conn = "no key";
    else if (h.last_ok_s_ago != null && (h.last_fail_s_ago == null || h.last_ok_s_ago <= h.last_fail_s_ago)) {
      conn = `✓ reachable (checked ${ago(h.last_ok_s_ago)} ago)`;
    } else if (h.last_fail_s_ago != null) {
      conn = `✗ ${esc(h.reason || "unavailable")} (${ago(h.last_fail_s_ago)} ago)` +
        (h.retry_in_s ? `; local Gemma answers, retried in ${h.retry_in_s} s` : "");
    }
    lines.push(`<b>Connection:</b> ${conn}`);
    for (const l of o.lines || []) lines.push(esc(l));
    for (const [id, mh] of Object.entries(o.models || {})) {
      const label = models[id] ? models[id].label : id;
      lines.push(`<b>${esc(label)}:</b> ✗ ${esc(mh.reason || "unavailable")}` +
        (mh.retry_in_s ? ` (local Gemma answers, retried in ${mh.retry_in_s} s)` : ""));
    }
    if (o.id === "deepseek" && o.key) {
      lines.push(`<b>Price now:</b> ${o.peak_now ? "peak hours (full price)" : "off-peak (half price)"}`);
    }
    return `<div class="prov" data-provider="${esc(o.id)}"><div class="prov-head"><b>${esc(o.label)}</b>` +
      (o.key ? ` <button type="button" class="check-btn" data-provider="${esc(o.id)}">Check</button>` : "") +
      `</div>${lines.map((l) => `<div>${l}</div>`).join("")}</div>`;
  }

  function render(p) {
    last = p;
    const models = p.models || {};
    $("#providers").innerHTML = Object.values(p.providers || {}).map((o) => providerHtml(o, models)).join("");
    const sp = p.spend || {}, t = sp.today || {}, a = sp.all_time || {};
    const byModel = (sp.all_time_by_model || []).filter((r) => r.requests)
      .map((r) => `${esc(models[r.model] ? models[r.model].label : r.model)} $${(r.usd || 0).toFixed(4)} (${r.requests})`);
    $("#spend").innerHTML = `<b>Online spend:</b> today $${(t.usd || 0).toFixed(4)} (${t.requests || 0} requests) · ` +
      `all time $${(a.usd || 0).toFixed(4)} (${a.requests || 0} requests)` +
      (byModel.length ? `<br>${byModel.join(" · ")}` : "");
    const w = p.web || {}, seen = w.cached || {}, src = Object.values(w.sources || {});
    const waiting = src.reduce((n, x) => n + (x.queued || 0), 0);
    const trouble = src.filter((x) => x.state !== "ok").map((x) => `${esc(x.label)}: ${esc(x.state)}`);
    $("#web-info").innerHTML = `Kept on this Mac: ${seen.asale || 0} words, ${seen.wikipedia || 0} names` +
      (waiting ? ` · ${waiting} waiting to be looked up` : "") + (trouble.length ? `<br>⚠ ${trouble.join(" · ")}` : "");
    const s = p.settings || {};
    const sel = s.engine === "online" ? s.model : "local";
    const m = models[sel];
    $("#model-info").innerHTML = m
      ? `${esc(m.version)}. ${esc(m.why)}.<br>Price: ${esc(m.price)}`
      : "Gemma 4 E4B on this Mac: free, offline, about half a second to the first word.";
  }

  function collect() {
    const out = { effort: {} };
    for (const [k, v] of new FormData(form).entries()) {
      if (k.startsWith("effort.")) out.effort[k.slice(7)] = v;
      else if (k === "choice") {
        if (v === "local") out.engine = "local";
        else { out.engine = "online"; out.model = v; }
      } else if (k === "web") out.web = v === "on";
      else out[k] = v;
    }
    return out;
  }

  form.addEventListener("change", async () => {
    const saved = $("#saved");
    try {
      render(await api("/api/settings", collect()));
      saved.textContent = "✓ saved";
    } catch (e) {
      saved.textContent = `⚠ not saved (${e.message || e})`;
    }
    setTimeout(() => { saved.textContent = ""; }, 2500);
  });

  $("#providers").addEventListener("click", async (ev) => {
    const btn = ev.target.closest(".check-btn");
    if (!btn) return;
    const prov = btn.dataset.provider;
    btn.disabled = true;
    btn.textContent = "Checking…";
    try {
      const r = await api(`/api/online/check?provider=${encodeURIComponent(prov)}`, {});
      render(r);
      const b = document.querySelector(`.check-btn[data-provider="${prov}"]`);
      if (b) b.textContent = r.ok ? `✓ OK (${r.ms} ms)` : `✗ ${r.reason}`;
    } catch (e) {
      btn.textContent = `⚠ ${e.message || e}`;
    }
    setTimeout(() => { if (last) render(last); }, 4000);
  });

  api("/api/settings").then(render).catch(() => {});
})();
