"""Pure-stdlib Italian Inverse Text Normalization (ITN) for numbers, prices, times, and percentages.

Zero external dependencies so it can also be copied straight to the Raspberry Pi kiosk runtime.
Converts spelled-out Italian numbers (including common ASR spacing/elision variants) into
clean display digits matching FLEURS and kiosk conventions:
  "quasi settemila isole"                     -> "quasi 7.000 isole"
  "mille quattrocento persone del duemiladieci" -> "1.400 persone del 2010"
  "aumentate dell'otto per cento"             -> "aumentate dell'8%"
  "Fanno dodici euro e cinquanta"             -> "Fanno 12,50 euro"
  "Il treno parte alle quattordici e trenta." -> "Il treno parte alle 14:30."
"""
import re

_UNITS = {
    "zero": 0, "uno": 1, "un": 1, "una": 1, "due": 2, "tre": 3, "tré": 3,
    "quattro": 4, "cinque": 5, "sei": 6, "sette": 7, "otto": 8, "nove": 9,
}
_TEENS = {
    "dieci": 10, "undici": 11, "dodici": 12, "tredici": 13, "quattordici": 14,
    "quindici": 15, "sedici": 16, "diciassette": 17, "diciotto": 18, "diciannove": 19,
}
_TENS = {
    "venti": 20, "trenta": 30, "quaranta": 40, "cinquanta": 50,
    "sessanta": 60, "settanta": 70, "ottanta": 80, "novanta": 90,
}
_TENS_ELIDED = {k[:-1]: v for k, v in _TENS.items()}  # vent, trent, quarant, ...

_SUB100 = {**_UNITS, **_TEENS, **_TENS}
for _t_word, _t_val in _TENS.items():
    for _u_word, _u_val in _UNITS.items():
        if _u_val == 0 or _u_word in ("un", "una"):
            continue
        if _u_val in (1, 8):
            _SUB100[_t_word[:-1] + _u_word] = _t_val + _u_val
        else:
            _SUB100[_t_word + _u_word] = _t_val + _u_val

_HUNDREDS_PREFIX = {
    "": 100, "due": 200, "tre": 300, "quattro": 400, "cinque": 500,
    "sei": 600, "sette": 700, "otto": 800, "nove": 900,
}


def _parse_sub1000_word(w):
    """Parse a single fused Italian number word < 1000 (e.g. 'quattrocento', 'ventuno', 'novecentonovantanove')."""
    if w in _SUB100:
        return _SUB100[w]
    if "cento" in w:
        idx = w.find("cento")
        pref, rest = w[:idx], w[idx + 5:]
        if pref in _HUNDREDS_PREFIX:
            base = _HUNDREDS_PREFIX[pref]
            if not rest:
                return base
            if rest in _SUB100:
                return base + _SUB100[rest]
    return None


def _parse_compound_word(w):
    """Parse a single fused Italian number word (e.g. 'settemila', 'duemiladieci', 'millequattrocento')."""
    w = w.lower()
    v = _parse_sub1000_word(w)
    if v is not None:
        return v
    if w == "mille":
        return 1000
    if w.startswith("mille"):
        rest = w[5:]
        rv = _parse_sub1000_word(rest)
        if rv is not None and rv < 1000:
            return 1000 + rv
    if "mila" in w:
        idx = w.find("mila")
        pref, rest = w[:idx], w[idx + 4:]
        if not pref:
            return None
        pv = _parse_sub1000_word(pref)
        if pv is not None and pv >= 2:
            if not rest:
                return pv * 1000
            rv = _parse_sub1000_word(rest)
            if rv is not None and rv < 1000:
                return pv * 1000 + rv
    return None


def parse_it_number(phrase):
    """Parse an Italian cardinal number phrase (1 or more tokens) into int, or None."""
    tokens = [t for t in re.split(r"\s+", phrase.strip().lower()) if t]
    if not tokens:
        return None
    # Strip optional 'e' connectors between large components (e.g. "mille e quattrocento", "due mila e dieci")
    clean = []
    for i, t in enumerate(tokens):
        if t == "e":
            if i == 0 or i == len(tokens) - 1:
                return None
            continue
        clean.append(t)
    if not clean:
        return None

    total = 0
    current = 0
    for tok in clean:
        if tok in ("milione", "milioni"):
            mult = current if current > 0 else 1
            total += mult * 1_000_000
            current = 0
        elif tok in ("miliardo", "miliardi"):
            mult = current if current > 0 else 1
            total += mult * 1_000_000_000
            current = 0
        elif tok == "mila":
            if current == 0:
                return None
            total += current * 1000
            current = 0
        elif tok == "mille":
            if current != 0:
                return None
            total += 1000
        elif tok == "cento":
            mult = current if current > 0 else 1
            if mult >= 10:
                return None
            current = mult * 100
        else:
            v = _parse_compound_word(tok)
            if v is None:
                return None
            if v >= 1000:
                if current != 0:
                    return None
                total += v
            elif v >= 100:
                if current >= 100:
                    return None
                current += v
            else:
                if current % 100 != 0 and current != 0:
                    # e.g. "venti tre" -> 23 if current is tens and v < 10
                    if (current % 100) in (20, 30, 40, 50, 60, 70, 80, 90) and 1 <= v <= 9:
                        current += v
                    else:
                        return None
                else:
                    current += v
    return total + current


# Build a regex matching candidate Italian number tokens (fused or multi-word)
_NUM_STEMS = (
    r"(?:zero|uno|un|una|due|tr[eé]|quattro|cinque|sei|sette|otto|nove|"
    r"dieci|undici|dodici|tredici|quattordici|quindici|sedici|diciassette|diciotto|diciannove|"
    r"(?:vent|trent|quarant|cinquant|sessant|settant|ottant|novant)[iaeo]?(?:uno|un|due|tr[eé]|quattro|cinque|sei|sette|otto|nove)?|"
    r"(?:(?:due|tre|quattro|cinque|sei|sette|otto|nove)?cento)(?:[a-zàé]+)?|"
    r"(?:mille|milioni?|miliard[oi]|mila)(?:[a-zàé]+)?|"
    r"(?:due|tre|quattro|cinque|sei|sette|otto|nove|[a-zàé]+)?mila(?:[a-zàé]+)?)"
)

# Match a sequence of valid number tokens (possibly joined by ' e ' between components)
_NUM_PHRASE_RE = re.compile(
    rf"(?<![A-Za-zÀ-ÿ0-9'])({_NUM_STEMS}(?:\s+(?:e\s+)?{_NUM_STEMS})*)(?![A-Za-zÀ-ÿ0-9'])",
    re.IGNORECASE,
)

# Regex for pre-parsed digit or word number in structured contexts
_WORD_OR_DIGIT_RE = rf"(?:(\d+)|({_NUM_STEMS}(?:\s+(?:e\s+)?{_NUM_STEMS})*))"

_PCT_RE = re.compile(
    rf"(?<![A-Za-zÀ-ÿ0-9])({_WORD_OR_DIGIT_RE})\s*(?:virgola\s+({_WORD_OR_DIGIT_RE})\s*)?per\s+cento\b",
    re.IGNORECASE,
)
_EURO_CENTS_RE = re.compile(
    rf"(?<![A-Za-zÀ-ÿ0-9])({_WORD_OR_DIGIT_RE})\s+euro\s+e\s+({_WORD_OR_DIGIT_RE})\b",
    re.IGNORECASE,
)
_EURO_ONLY_RE = re.compile(
    rf"(?<![A-Za-zÀ-ÿ0-9])({_WORD_OR_DIGIT_RE})\s+euro\b",
    re.IGNORECASE,
)
_TIME_HOUR_RE = rf"(?:\d{{1,2}}|{_NUM_STEMS})"
_TIME_PREFIX_RE = re.compile(
    rf"\b(alle|dalle|ore|verso le|fino alle|entro le)\s+({_TIME_HOUR_RE})"
    rf"(?:\s+e\s+(mezza|un quarto|tre quarti|{_WORD_OR_DIGIT_RE}))(?![A-Za-zÀ-ÿ0-9])",
    re.IGNORECASE,
)
_DECIMAL_RE = re.compile(
    rf"(?<![A-Za-zÀ-ÿ0-9])({_WORD_OR_DIGIT_RE})\s+virgola\s+({_WORD_OR_DIGIT_RE})\b",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    rf"(?<![A-Za-zÀ-ÿ0-9])({_NUM_STEMS})\s+(metri|chilometri|km|chili|kg|grammi|litri|millilitri|centimetri|millimetri|gradi|minuti|euro)\b",
    re.IGNORECASE,
)

_IDIOM_AFTER_MILLE = {"grazie", "volte", "laghi", "modi", "cose", "motivi", "colori", "pezzi", "miglia", "luci"}
_IDIOM_AFTER_CENTO = {"volte", "cose", "modi", "passi"}
_WIND_BEFORE_VENTI = {"i", "dai", "nei", "dei", "ai", "sui", "coi", "forti", "caldi", "freddi", "alti", "fortissimi"}
_YEAR_BEFORE = {"del", "nel", "dal", "al", "anno", "anni", "fino al", "sin dal"}


def _val_of(s):
    if s is None:
        return None
    s = s.strip()
    if s.isdigit():
        return int(s)
    return parse_it_number(s)


def _format_int(n, before_text=""):
    if n < 1000:
        return str(n)
    b = before_text.rstrip().lower()
    is_year = (1900 <= n <= 2099) or any(b.endswith(" " + y) or b == y for y in _YEAR_BEFORE)
    if is_year and 1000 <= n <= 2099:
        return str(n)
    return f"{n:,}".replace(",", ".")


def normalize_numbers_it(text: str) -> str:
    """Convert spelled-out Italian numbers, prices, times, decimals, and percentages to digits."""
    if not text:
        return text

    # 1. Percentages: "dell'otto per cento" -> "dell'8%", "il 65 per cento" -> "il 65%"
    def _rep_pct(m):
        whole = _val_of(m.group(1))
        if whole is None:
            return m.group(0)
        dec_raw = m.group(4)
        if dec_raw:
            dec = _val_of(dec_raw)
            if dec is None:
                return m.group(0)
            return f"{whole},{dec}%"
        return f"{whole}%"

    text = _PCT_RE.sub(_rep_pct, text)

    # 2. Euro with cents: "dodici euro e cinquanta" -> "12,50 euro"
    def _rep_euro_cents(m):
        eur = _val_of(m.group(1))
        cts = _val_of(m.group(4))
        if eur is None or cts is None or cts > 99:
            return m.group(0)
        return f"{eur},{cts:02d} euro"

    text = _EURO_CENTS_RE.sub(_rep_euro_cents, text)

    # 3. Euro integer (>= 2): "venti euro" -> "20 euro" (keep "un euro")
    def _rep_euro(m):
        eur = _val_of(m.group(1))
        if eur is None or eur < 2:
            return m.group(0)
        return f"{_format_int(eur)} euro"

    text = _EURO_ONLY_RE.sub(_rep_euro, text)

    # 4. Times: "alle quattordici e trenta" -> "alle 14:30", "alle nove e mezza" -> "alle 9:30"
    def _rep_time(m):
        prep, h_raw, m_raw = m.group(1), m.group(2), m.group(3)
        h = _val_of(h_raw)
        if h is None or h > 23:
            return m.group(0)
        ml = m_raw.strip().lower()
        if ml == "mezza" and 1 <= h <= 12:
            return f"{prep} {h}:30"
        if ml == "un quarto" and 1 <= h <= 12:
            return f"{prep} {h}:15"
        if ml == "tre quarti" and 1 <= h <= 12:
            return f"{prep} {h}:45"
        mi = _val_of(m_raw)
        if mi is None or mi < 1 or mi > 59:
            return m.group(0)
        return f"{prep} {h}:{mi:02d}"

    text = _TIME_PREFIX_RE.sub(_rep_time, text)

    # 5. Decimals: "tre virgola cinque" -> "3,5"
    def _rep_dec(m):
        a, b = _val_of(m.group(1)), _val_of(m.group(4))
        if a is None or b is None:
            return m.group(0)
        return f"{a},{b}"

    text = _DECIMAL_RE.sub(_rep_dec, text)

    # 6. Small numbers (2..9) before explicit units: "quattro metri" -> "4 metri"
    def _rep_unit(m):
        v = _val_of(m.group(1))
        if v is None or v < 2 or v > 9:
            return m.group(0)
        return f"{v} {m.group(2)}"

    text = _UNIT_RE.sub(_rep_unit, text)

    # 7. Remaining standalone cardinal phrases >= 10 (with idiom guards)
    def _rep_standalone(m):
        raw = m.group(0)
        v = parse_it_number(raw)
        if v is None or v < 10:
            return raw
        low = raw.strip().lower()
        after = text[m.end():].lstrip().lower()
        next_word = re.match(r"([a-zàèéìòù]+)", after)
        nw = next_word.group(1) if next_word else ""
        before = text[:m.start()].rstrip().lower()
        prev_word = re.search(r"([a-zàèéìòù]+)$", before)
        pw = prev_word.group(1) if prev_word else ""

        if low == "mille" and nw in _IDIOM_AFTER_MILLE:
            return raw
        if low == "cento" and nw in _IDIOM_AFTER_CENTO:
            return raw
        if low == "venti" and pw in _WIND_BEFORE_VENTI:
            return raw
        return _format_int(v, before_text=before)

    text = _NUM_PHRASE_RE.sub(_rep_standalone, text)
    return text
