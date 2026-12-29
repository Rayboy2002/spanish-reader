"use strict";
/*
 * Injected into LUTE's reading page by lute_launcher.py (LUTE's files are untouched).
 *
 * LUTE builds dictionary iframe URLs in this (top) window via
 * DictButton.prototype._get_lookup_url(url, term), which only substitutes [LUTE].
 * For URLs that point at the Spanish bridge we append the reading context taken from
 * the selected spans: sentence, previous/next sentence, book title and page.
 * Works for clicks, drag-selected phrases and arrow-key navigation, because all of
 * them mark spans (.kwordmarked / .newmultiterm) before the term form opens.
 * If LUTE renames these internals, lookups still work, just without context.
 */
(() => {
  const BRIDGE = (window.__SPANISH_BRIDGE__ || "http://127.0.0.1:8765").replace(/\/$/, "");
  const BRIDGE_RE = /^https?:\/\/(127\.0\.0\.1|localhost):8765(\/|$)/;
  const isBridge = (u) => typeof u === "string" && (u.startsWith(BRIDGE) || BRIDGE_RE.test(u));
  const TEXT = "#thetext span.textitem";

  // 1) No outbound favicon fetch: LUTE asks google.com for each dictionary tab icon.
  try {
    const d = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, "src");
    Object.defineProperty(HTMLImageElement.prototype, "src", {
      configurable: true,
      get() { return d.get.call(this); },
      set(v) {
        if (typeof v === "string" && v.includes("google.com/s2/favicons")) {
          v = /domain=(127\.0\.0\.1|localhost)\b/.test(v)
            ? `${BRIDGE}/static/icon.svg`
            : "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
        }
        d.set.call(this, v);
      },
    });
  } catch (e) { console.warn("[bridge] favicon guard skipped", e); }

  // 2) Hide the Bing image-search tab (it makes LUTE's server fetch bing.com).
  const style = document.createElement("style");
  style.textContent = "#dict-image-btn{display:none!important}";
  document.head.appendChild(style);

  // ---- reading-context helpers
  const spanText = (el) => (el.textContent || "").replace(/\u200B/g, "");

  function sentenceText(sid) {
    if (sid == null || sid === "" || Number.isNaN(Number(sid))) return "";
    const spans = Array.from(document.querySelectorAll(`${TEXT}[data-sentence-id="${sid}"]`));
    if (!spans.length) return "";
    let t = spans.map(spanText).join("");
    // LUTE ends a sentence on the non-word token that contains "." "?" etc., so the
    // opening ¿ ¡ « “ or dialogue dash of the next sentence sits at the end of this one:
    // move it back.
    const prev = document.querySelector(`${TEXT}[data-order="${Number(spans[0].dataset.order) - 1}"]`);
    const lead = prev ? (spanText(prev).match(/[¿¡«“—][\s¿¡«“—]*$/) || [""])[0].replace(/\s+/g, "") : "";
    t = (lead + t).replace(/\s*[¿¡«“—][\s¿¡«“—]*$/, "");
    return t.replace(/\s+/g, " ").trim();
  }

  function selectedSpans() {
    for (const sel of ["span.newmultiterm", "span.kwordmarked", "span.wordhover"]) {
      const els = document.querySelectorAll(`#thetext ${sel}`);
      if (els.length) return Array.from(els);
    }
    return [];
  }

  const bookTitle = () => (document.querySelector("#thetexttitle") || {}).textContent?.trim() || "";
  const pageNum = () => (document.querySelector("#page_num") || {}).value || "";

  // The card matches LUTE's own theme (light/dark) rather than the OS setting.
  function luteTheme() {
    const m = (getComputedStyle(document.body).backgroundColor || "").match(/[\d.]+/g);
    if (!m || m.length < 3 || (m.length > 3 && Number(m[3]) === 0)) return "";
    const [r, g, b] = m.map(Number);
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255 < 0.5 ? "dark" : "light";
  }

  // Paragraph breaks ("¶") occupy their own sentence id, so skip empty neighbours.
  function neighbour(sid, dir) {
    for (let k = 1; k <= 3; k++) {
      const t = sentenceText(String(sid + dir * k)).replace(/¶/g, "").trim();
      if (t) return t;
    }
    return "";
  }

  function readingContext() {
    const els = selectedSpans();
    if (!els.length) return null;
    const sids = [...new Set(els.map((e) => e.dataset.sentenceId))].filter((s) => s != null);
    if (!sids.length) return null;
    const first = Number(sids[0]), last = Number(sids[sids.length - 1]);
    return {
      sentence: sids.map(sentenceText).join(" ").replace(/¶/g, "").trim().slice(0, 600),
      prev: neighbour(first, -1).slice(0, 300),
      next: neighbour(last, 1).slice(0, 300),
      book: bookTitle().slice(0, 120),
      page: pageNum(),
      theme: luteTheme(),
    };
  }

  function withContext(url, ctx) {
    if (!ctx) return url;
    const extra = new URLSearchParams();
    for (const [k, v] of Object.entries(ctx)) if (v) extra.set(k, v);
    const qs = extra.toString();
    return qs ? url + (url.includes("?") ? "&" : "?") + qs : url;
  }

  // 3) Term dictionaries: add context to bridge URLs.
  try {
    if (typeof DictButton !== "undefined" && DictButton.prototype._get_lookup_url) {
      const orig = DictButton.prototype._get_lookup_url;
      DictButton.prototype._get_lookup_url = function (dicturl, term) {
        const url = orig.call(this, dicturl, term);
        return isBridge(url) ? withContext(url, readingContext()) : url;
      };
    }
  } catch (e) { console.warn("[bridge] term-dictionary patch skipped", e); }

  // 4) Sentence/paragraph translation ("t" / "shift+t"): add book + previous sentence.
  try {
    if (typeof show_translation_for_text === "function") {
      const origShow = show_translation_for_text;
      // eslint-disable-next-line no-global-assign
      show_translation_for_text = function (text) {
        const dicts = window.LUTE_SENTENCE_LOOKUP_DICTS || [];
        const saved = dicts.map((d) => d.url);
        const ctx = readingContext() || {};
        const extra = { book: bookTitle().slice(0, 120), prev: text.length < 400 ? (ctx.prev || "") : "",
                        theme: luteTheme() };
        dicts.forEach((d) => { if (isBridge(d.url)) d.url = withContext(d.url, extra); });
        try { return origShow(text); } finally { dicts.forEach((d, i) => { d.url = saved[i]; }); }
      };
    }
  } catch (e) { console.warn("[bridge] translation patch skipped", e); }

  // 5) Friendly tab label + local icon for the bridge dictionary.
  try {
    if (typeof createLookupButtons === "function") {
      const origCreate = createLookupButtons;
      window.createLookupButtons = function (...args) {
        const r = origCreate.apply(this, args);
        (LookupButton.all || []).forEach((b) => {
          const d = LookupButton.TERM_DICTS && LookupButton.TERM_DICTS[b.dictID];
          if (d && isBridge(d.url)) {
            b.btn.innerHTML = `<img class="dict-btn-fav-img" src="${BRIDGE}/static/icon.svg" alt=""
              style="height:1.15em;width:1.15em;vertical-align:-0.2em;margin-right:4px">Oxford + AI`;
            b.btn.title = "Oxford Spanish–English + AI (local Gemma, or DeepSeek when online mode is on)";
          }
        });
        return r;
      };
    }
  } catch (e) { console.warn("[bridge] tab label patch skipped", e); }

  // 6) "Use as translation" from the card fills LUTE's term form.
  window.addEventListener("message", (ev) => {
    if (!BRIDGE_RE.test(ev.origin + "/") && ev.origin !== BRIDGE) return;
    const data = ev.data || {};
    if (data.type !== "bridge:use-translation" || typeof data.text !== "string") return;
    const frame = document.getElementById("wordframeid");
    const doc = frame && frame.contentDocument;
    const field = doc && doc.querySelector("#translation");
    if (!field) return;
    const cur = field.value.trim();
    field.value = cur ? (cur.includes(data.text) ? cur : `${cur}; ${data.text}`) : data.text;
    field.dispatchEvent(new Event("change", { bubbles: true }));
  });

  // 7) Keep the model warm while a reading page is open: after hours idle macOS pages it
  //    out and the first click took ~7 s. The bridge throttles these (one per 90 s).
  const warm = () => { try { navigator.sendBeacon(`${BRIDGE}/api/keepwarm`); } catch (e) { /* offline */ } };
  warm();
  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") warm(); });
  setInterval(() => { if (document.visibilityState === "visible") warm(); }, 4 * 60 * 1000);

  // 8) Tell the bridge which page is open (it stays on this Mac), so its dictionary entries are read ahead and rare
  //    words can be looked up before they are clicked. LUTE swaps #thetext when the page is turned.
  let sent = "", timer = 0;
  function preparePage() {
    const text = Array.from(document.querySelectorAll(TEXT)).map(spanText).join("").replace(/¶/g, "\n").trim();
    if (!text || text === sent || document.visibilityState !== "visible") return;
    sent = text;
    try {
      navigator.sendBeacon(`${BRIDGE}/api/prepare`, JSON.stringify({ text: text.slice(0, 20000), book: bookTitle().slice(0, 120) }));
    } catch (e) { /* the bridge is down: clicks still work */ }
  }
  const later = () => { clearTimeout(timer); timer = setTimeout(preparePage, 700); };
  later();
  document.addEventListener("visibilitychange", later);
  new MutationObserver((ms) => { if (ms.some((m) => m.addedNodes.length && (m.target.id === "thetext" || m.target.closest?.("#thetext")
    || document.querySelector("#thetext")))) later(); }).observe(document.body, { childList: true, subtree: true });

  window.__spanishBridge = { readingContext, sentenceText, preparePage, version: 3 };
})();
