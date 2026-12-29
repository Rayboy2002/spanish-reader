"""Small Spanish text helpers: cleaning, accent folding, clitic stripping."""
from __future__ import annotations

import re
import unicodedata

_ZW = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)
_EDGE_PUNCT = " \t\r\n¿¡!?.,;:\"'«»“”‘’()[]{}…—–-*_/\\|<>"
_FOLD = str.maketrans("áéíóúüÁÉÍÓÚÜ", "aeiouuAEIOUU")  # keeps ñ (año ≠ ano)
_ACUTE = {"a": "á", "e": "é", "i": "í", "o": "ó", "u": "ú"}
_WORD_RE = re.compile(r"[a-zñ0-9]+")

CLITICS = ("nos", "los", "las", "les", "me", "te", "se", "lo", "la", "le")
STOPWORDS = frozenset("""
el la los las un una unos unas de del a al en y e o u que qué ni se me te le les lo nos
no sí si por para con sin es son ya muy tan pues su sus mi mis tu tus este esta eso esa
""".split())
PLACEHOLDERS = frozenset({"algo", "alguien", "algn", "alg", "uno", "etc"})


def clean_term(s: str) -> str:
    """Strip zero-width chars, edge punctuation and extra whitespace."""
    s = unicodedata.normalize("NFC", (s or "").translate(_ZW))
    s = s.strip(_EDGE_PUNCT)
    return re.sub(r"\s+", " ", s)


def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFC", (s or "").translate(_ZW))
    return re.sub(r"[ \t]+", " ", s).strip()


def fold(s: str) -> str:
    """Lowercase and drop acute accents/diaeresis for matching (keeps ñ)."""
    return unicodedata.normalize("NFC", s or "").lower().translate(_FOLD)


def fold_tokens(s: str) -> list[str]:
    return _WORD_RE.findall(fold(s))


def norm_key(s: str) -> str:
    """Canonical key for caching: folded tokens joined by single spaces."""
    return " ".join(fold_tokens(s))


def strip_accents(w: str) -> str:
    return w.translate(_FOLD)


def content_words(phrase: str) -> list[str]:
    words = [w for w in re.findall(r"[^\W\d_]+", phrase.lower())]
    keep = [w for w in words if fold(w) not in STOPWORDS]
    return keep or words


def clitic_candidates(word: str) -> list[str]:
    """Verb stems after removing up to two enclitic pronouns.

    dárselo -> darse, dar ; vámonos -> vamo, vamos ; platícame -> platica
    """
    stem, out = word.lower(), []
    for _ in range(2):
        for c in CLITICS:
            if stem.endswith(c) and len(stem) - len(c) >= 2:
                stem = stem[: -len(c)]
                base = strip_accents(stem)
                out.append(base)
                if c == "nos" and base[-1:] in "aeiou":
                    out.append(base + "s")  # vámonos = vamos + nos
                break
        else:
            break
    seen, uniq = set(), []
    for x in out:
        if x not in seen and len(x) >= 2:
            seen.add(x)
            uniq.append(x)
    return uniq


_DIM = re.compile(r"^(?P<base>.{2,}?)(?P<suf>ecit|cit|it|ecill|cill|ill)(?P<g>[oa])(?P<pl>s?)$")


def diminutive_candidates(word: str) -> list[str]:
    """muchachita -> muchacha, padrecito -> padre, panecito -> pan, poquito -> poco,
    lueguito -> luego, detrasito -> detras (accent restored later), puntitos -> puntos."""
    m = _DIM.match(word.lower())
    if not m:
        return []
    base, suf, g, pl = m.group("base"), m.group("suf"), m.group("g"), m.group("pl")
    out = []
    if suf in ("ecit", "ecill"):                 # hombre+cito before hombr+ecito (≠ hombro)
        if base.endswith("c"):                   # z -> c: lucecita -> luz, vocecita -> voz
            out += [base[:-1] + "z" + pl]
        out += [base + "e" + pl, base + pl, base + g + pl, base + "ez" + g + pl]   # last: cabecita -> cabeza
    elif suf in ("cit", "cill"):
        if base[-1:] in "aiou":                  # z -> c: pedacito -> pedazo (not pedo), placita -> plaza
            out += [base + "z" + g + pl, base + "z" + pl]
        out += [base + pl, base + g + pl, base + "e" + pl]
        if base.endswith("e"):                   # pobrecita -> pobre before pobreza
            out += [base + "z" + g + pl]
    else:
        if base.endswith("qu"):
            out += [base[:-2] + "c" + g + pl]
        elif base.endswith("gu"):
            out += [base[:-2] + "g" + g + pl, base[:-2] + "go" + pl]
        out += [base + g + pl, base + ("a" if g == "o" else "o") + pl, base + "e" + pl, base + pl]
    seen, uniq = set(), []
    for c in out:
        if c not in seen and len(c) >= 2:
            seen.add(c)
            uniq.append(c)
    return uniq


def derivation_candidates(word: str) -> list[tuple[str, str]]:
    """(candidate, kind): diminutives, -mente adverbs, Mexican re-/rete-/requete- intensifiers."""
    w = word.lower()
    out = [(c, "diminutive") for c in diminutive_candidates(w)]
    if w.endswith("mente") and len(w) > 8:
        out.append((w[:-5], "adverb"))
    for pre in ("requete", "rete", "re"):
        if w.startswith(pre) and len(w) - len(pre) >= 4:
            out.append((w[len(pre):], "intensifier"))
            break
    return out


def inflection_candidates(word: str) -> list[str]:
    """Singular / masculine forms of a plural or feminine word: hijas -> hija, hijo; panes -> pan.
    Oxford's own lemmatizer covers most forms but has gaps (hijas finds nothing)."""
    w = word.lower()
    out = []
    if w.endswith("ces") and len(w) > 4:
        out.append(w[:-3] + "z")
    if w.endswith("as") and len(w) > 4:
        out += [w[:-1], w[:-2] + "o"]
    elif w.endswith("os") and len(w) > 4:
        out.append(w[:-1])
    elif w.endswith("es") and len(w) > 4:
        out += [w[:-2], w[:-1]]
    elif w.endswith("s") and len(w) > 4:
        out.append(w[:-1])
    elif w.endswith("a") and len(w) > 3:
        out.append(w[:-1] + "o")
    return out


def accent_variants(word: str) -> list[str]:
    """platicame -> [platicamé, platicáme, platícame, plátícame…] (right to left)."""
    w = word.lower()
    if any(ch in "áéíóú" for ch in w):
        return [strip_accents(w)]
    idx = [i for i, ch in enumerate(w) if ch in _ACUTE]
    return [w[:i] + _ACUTE[w[i]] + w[i + 1:] for i in reversed(idx)]


def contains_phrase(haystack_tokens: list[str], needle_tokens: list[str]) -> bool:
    if not needle_tokens or len(needle_tokens) > len(haystack_tokens):
        return False
    n = len(needle_tokens)
    return any(haystack_tokens[i:i + n] == needle_tokens for i in range(len(haystack_tokens) - n + 1))
