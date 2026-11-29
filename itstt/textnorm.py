"""Italian text normalization.

Three different jobs, kept separate on purpose:

  normalize_label(s)  -> the training target. Cased, punctuated, NFC, typographic
                         apostrophes/quotes unified, "perche'" -> "perché".
                         Numbers stay as digits by default (FLEURS references use
                         digits; the kiosk shows text to the user).
  verbalize(s)        -> what the TTS engine is asked to say: digits, times, prices,
                         percentages, phone numbers and common abbreviations spelled out,
                         so the audio matches what a person would say for that label.
  normalize_for_wer(s)-> for scoring only: lowercase, no punctuation.

Number convention is a project decision (open question in the handoff). Default:
digits in labels, words in TTS input. To train on words instead, pass
--numbers words to text/22_prepare_text.py, which runs verbalize() on labels too.
"""
import re
import unicodedata

try:
    from num2words import num2words
except ImportError:  # only needed for verbalize()
    num2words = None

# ---------------------------------------------------------------- labels

_APOS = dict.fromkeys(map(ord, "’‘ʼ´`′"), "'")
_QUOTES = dict.fromkeys(map(ord, "“”„«»″"), '"')
_DASHES = dict.fromkeys(map(ord, "–—−"), "-")

# Word-final apostrophe used as an accent (common in web/CV text): "perche'" -> "perché".
# Real truncations that must keep the apostrophe:
_TRUNC_OK = {"po", "mo", "be", "di", "fa", "va", "sta", "da", "to", "de", "pie", "co", "ca"}
_ACCENT = {"a": "à", "e": "è", "i": "ì", "o": "ò", "u": "ù",
           "A": "À", "E": "È", "I": "Ì", "O": "Ò", "U": "Ù"}
_FAKE_ACCENT_RE = re.compile(r"\b([A-Za-zÀ-ÿ]*?)([aeiouAEIOU])'(?=[\s.,;:!?\")]|$)")

# Characters we accept in labels; lines with anything else are dropped (emoji, other scripts).
_ALLOWED_RE = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿĀ-žḀ-ỿ0-9\s.,;:!?'\"()\-/%€$£&+°ºª*@#=]+$")


_ELISION_GAP_RE = re.compile(
    r"\b((?:[lLcCdDmMtTsSvVnN]|[Uu]n|[DdAaNnSsCcPp]ell|[Dd]all|[Aa]ll|[Nn]ell|[Ss]ull|[Cc]oll|"
    r"[Qq]uest|[Qq]uell|[Bb]ell|[Ss]ant|[Tt]utt|[Mm]ezz|[Nn]essun|[Bb]uon|[Gg]l))'\s+(?=[A-Za-zÀ-ÿ])")


def _fix_fake_accent(m):
    stem, v = m.group(1), m.group(2)
    if (stem + v).lower() in _TRUNC_OK:
        return m.group(0)
    if not stem:          # bare "e'" -> "è" ; bare "E'" -> "È"
        return _ACCENT[v]
    if v in "eE" and stem.lower().endswith("ch"):
        return stem + ("é" if v == "e" else "É")   # perché, benché, poiché, affinché
    if v in "eE" and stem.lower() in {"n", "s", "sé", "tr", "f"}:
        return stem + ("é" if v == "e" else "É")   # né, sé, tré? (rare) — conservative
    return stem + _ACCENT[v]


def normalize_label(s):
    s = unicodedata.normalize("NFC", s)
    s = s.translate(_APOS).translate(_QUOTES).translate(_DASHES)
    s = s.replace("…", "...").replace(" ", " ").replace(" ", " ")
    s = "".join(ch for ch in s if unicodedata.category(ch)[0] != "C" or ch in "\t\n")
    s = _FAKE_ACCENT_RE.sub(_fix_fake_accent, s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)          # "ciao ," -> "ciao,"
    s = _ELISION_GAP_RE.sub(r"\1'", s)              # "l' acqua" -> "l'acqua" (not "po' di")
    return s.strip()


def is_clean(s, max_words=25, min_words=1):
    if not s or not _ALLOWED_RE.match(s):
        return False
    n = word_count(s)
    if n < min_words or n > max_words:
        return False
    if re.search(r"(https?://|www\.|\.com\b|@\w)", s):
        return False
    if re.search(r"(.)\1{4,}", s):  # "aaaaa", "!!!!!"
        return False
    return True


def word_count(s):
    return len(re.findall(r"[A-Za-zÀ-ÿ0-9]+(?:'[A-Za-zÀ-ÿ]+)?", s))


def dedupe_key(s):
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def capitalize_first(s):
    for i, ch in enumerate(s):
        if ch.isalpha():
            return s[:i] + ch.upper() + s[i + 1:]
    return s


# ---------------------------------------------------------------- scoring

def normalize_for_wer(s):
    s = unicodedata.normalize("NFC", s).lower().translate(_APOS)
    s = s.replace("'", " ")
    s = re.sub(r"[^\w\s%€]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------- verbalization

def _n(x, **kw):
    if num2words is None:
        raise RuntimeError("pip install num2words")
    return num2words(x, lang="it", **kw)


def _card(x):
    """Cardinal, with spoken-style fixes: 'uno' -> 'un' is handled by context elsewhere."""
    return _n(int(x))


_ABBR = [
    (r"\bSig\.ra\b", "signora"), (r"\bSig\.na\b", "signorina"), (r"\bSigg\.", "signori"),
    (r"\bSig\.", "signor"), (r"\bDott\.ssa\b", "dottoressa"), (r"\bDott\.", "dottor"),
    (r"\bProf\.ssa\b", "professoressa"), (r"\bProf\.", "professor"), (r"\bAvv\.", "avvocato"),
    (r"\bIng\.", "ingegner"), (r"\bP\.zza\b", "piazza"), (r"\bP\.za\b", "piazza"),
    (r"\bC\.so\b", "corso"), (r"\bV\.le\b", "viale"), (r"\bL\.go\b", "largo"),
    (r"\becc\.", "eccetera"), (r"\bn\.\s?(?=\d)", "numero "), (r"\bnr\.\s?(?=\d)", "numero "),
    (r"\bS\.\s?(?=[A-Z])", "San "), (r"\bS\.p\.A\.", "società per azioni"),
]

_UNITS = {
    "km": "chilometri", "kg": "chili", "g": "grammi", "ml": "millilitri", "cl": "centilitri",
    "l": "litri", "m": "metri", "cm": "centimetri", "mm": "millimetri", "min": "minuti",
    "h": "ore", "mg": "milligrammi", "°C": "gradi", "°": "gradi", "km/h": "chilometri orari",
}


def _time(m):
    h, mi = int(m.group(1)), int(m.group(2))
    if h > 24 or mi > 59:
        return m.group(0)
    hs = "mezzanotte" if h in (0, 24) and mi == 0 else ("l'una" if h == 1 else _card(h))
    if h == 1 and m.string[max(0, m.start() - 4):m.start()].lower().endswith("all'"):
        hs = "una"
    if mi == 0:
        return hs
    if mi == 30 and h <= 12:
        return f"{hs} e mezza"
    if mi == 15 and h <= 12:
        return f"{hs} e un quarto"
    return f"{hs} e {_card(mi)}"


def _money(intpart, dec):
    intpart = intpart.replace(".", "")
    n = int(intpart)
    words = "un euro" if n == 1 else f"{_card(n)} euro"
    if dec and int(dec) > 0:
        cents = int(dec.ljust(2, "0")[:2])
        words += f" e {_card(cents)}"
    return words


def _digits_one_by_one(s):
    names = ["zero", "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove"]
    groups = re.findall(r"\d+", s)
    return ", ".join(" ".join(names[int(d)] for d in g) for g in groups)


def _uno_agree(m):
    """'1 biglietto' -> 'un biglietto', '1 stanza' -> 'una stanza', '1 zaino' -> 'uno zaino'."""
    w = m.group(1)
    wl = w.lower()
    feminine = (wl.endswith("a") and wl not in _MASC_A) or wl in _FEM_OTHER
    if feminine:
        return f"un'{w}" if wl[0] in "aeiouàèéìòù" else f"una {w}"
    if re.match(r"(s[bcdfghlmnpqrtvz]|z|gn|ps|x|y|pn|i[aeiou])", wl):
        return f"uno {w}"
    return f"un {w}"


_MASC_A = {"problema", "sistema", "programma", "tema", "cinema", "clima", "pigiama", "papa",
           "pilota", "turista", "giorno", "dramma", "panorama", "pianeta", "collega"}
_FEM_OTHER = {"notte", "chiave", "stazione", "camera", "volta", "ora", "lezione", "prenotazione",
              "notte", "fermata", "persona", "carta", "moto", "foto", "auto", "radio", "mano"}


def verbalize(s):
    """Spell out numbers & symbols the way an Italian speaker would say them."""
    s = normalize_label(s)
    for pat, rep in _ABBR:
        s = re.sub(pat, rep, s)
    # phone numbers: +39 333 123 4567, 06 1234 5678, 3331234567
    s = re.sub(r"(?<![\d,.])(\+\d{2}[\s\d]{6,}\d|0\d{1,3}[\s/\-]?\d{3,4}[\s\-]?\d{3,5}|3\d{2}[\s\-]?\d{3}[\s\-]?\d{3,4})(?!\d|[,.]\d)",
               lambda m: ("più " if m.group(0).startswith("+") else "") + _digits_one_by_one(m.group(0)), s)
    # money: € 12,50 | 12,50 € | 12,50 euro | 1.200 euro | EUR 5
    s = re.sub(r"(?:€|EUR)\s?(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d{1,2}))?", lambda m: _money(m.group(1), m.group(2)), s)
    s = re.sub(r"(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d{1,2}))?\s?(?:€|euro\b|EUR\b)", lambda m: _money(m.group(1), m.group(2)), s)
    # times: 14:30, 9.15, ore 8
    s = re.sub(r"(?<![\d,.])(\d{1,2})[:.](\d{2})(?!\d|[,.]\d)", _time, s)
    # percent
    s = re.sub(r"(\d+)(?:,(\d+))?\s?%", lambda m: (_card(m.group(1)) + (f" virgola {_card(m.group(2))}" if m.group(2) else "")) + " per cento", s)
    # ordinals: 1°, 2ª, 3º, 1a/2o only after 'il/la' is too ambiguous -> skip
    s = re.sub(r"\b(\d+)[°º](?!C)", lambda m: _n(int(m.group(1)), to="ordinal"), s)
    s = re.sub(r"\b(\d+)ª", lambda m: re.sub(r"o$", "a", _n(int(m.group(1)), to="ordinal")), s)
    # units after numbers
    s = re.sub(r"(\d+(?:,\d+)?)\s?(km/h|°C|km|kg|mg|ml|cl|cm|mm|min|h|g|l|m)\b",
               lambda m: f"{m.group(1)} {_UNITS[m.group(2)]}", s)
    # thousands separator 1.200 -> 1200
    s = re.sub(r"\b(\d{1,3}(?:\.\d{3})+)\b", lambda m: m.group(1).replace(".", ""), s)
    # decimals 3,5 -> tre virgola cinque
    s = re.sub(r"\b(\d+),(\d+)\b", lambda m: f"{_card(m.group(1))} virgola {_card(m.group(2))}", s)
    # 1 + noun agreement
    s = re.sub(r"(?<![\d,.])\b1\s+([A-Za-zÀ-ÿ]+)", _uno_agree, s)
    # remaining integers
    s = re.sub(r"\b\d+\b", lambda m: _card(m.group(0)), s)
    s = re.sub(r"\b([Aa])lle l'una\b", r"\1ll'una", s)
    s = re.sub(r"\b([Dd])alle l'una\b", r"\1all'una", s)
    s = s.replace("&", " e ").replace("+", " più ").replace("/", " ")
    return re.sub(r"\s+", " ", s).strip()
