#!/usr/bin/env python3
"""Generate in-domain Italian sentences (travel kiosk conversations) with an LLM.

Works with any OpenAI-compatible chat endpoint:
  local:   llama.cpp `llama-server`, Ollama (http://localhost:11434/v1), vLLM, LM Studio
  hosted:  any provider with an OpenAI-compatible API
A strong multilingual model gives far better Italian; small local models drift into
stiff textbook Italian, so spot-check the output.

  export LLM_BASE_URL=http://localhost:11434/v1  LLM_MODEL=qwen3:32b  LLM_API_KEY=none
  python text/20_generate_sentences.py --per-scenario 3000

Resumable: counts what's already in $DATA_ROOT/text/llm_sentences.jsonl per scenario.
"""
import argparse
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from itstt import DIRS, ensure_dirs, log  # noqa: E402
from itstt.textnorm import normalize_label, dedupe_key, is_clean  # noqa: E402

SCENARIOS = {
    "directions": "chiedere e dare indicazioni stradali a piedi, in città, distanze, punti di riferimento, incroci, piazze, vie",
    "restaurant": "ristorante, bar, trattoria, pizzeria: prenotare, ordinare, allergie, conto, mancia, consigli sul menù",
    "hotel": "hotel, B&B, ostello: check-in, check-out, prenotazioni, problemi in camera, colazione, Wi-Fi, bagagli",
    "pharmacy_medical": "farmacia, medico, pronto soccorso: sintomi, farmaci, dosi, allergie, ricette, dolore, febbre",
    "shopping": "negozi, mercato, souvenir: prezzi, taglie, colori, sconti, pagamento con carta, resi, scontrini",
    "transport": "treni, autobus, metro, taxi, traghetti, aerei, noleggio auto: biglietti, orari, binari, ritardi, scioperi, coincidenze",
    "emergency": "emergenze: furto, smarrimento documenti, polizia, incidente, chiedere aiuto, chiamare un'ambulanza, ambasciata",
    "small_talk": "chiacchiere: presentarsi, da dove vieni, tempo atmosferico, famiglia, lavoro, vacanze, ringraziare, salutare",
    "sightseeing": "musei, monumenti, chiese, visite guidate, orari di apertura, biglietti ridotti, code, fotografie",
    "money_services": "banca, bancomat, cambio valuta, posta, SIM telefonica, ricarica, internet, lavanderia",
    "numbers_times": "frasi ricche di numeri: prezzi in euro con centesimi, orari, date, numeri di telefono, indirizzi con numero civico, piani, binari, numeri di stanza, quantità",
    "kiosk_meta": "parlare tramite un traduttore automatico: 'può ripetere?', 'parli più lentamente', 'non ho capito', frasi brevi e frammenti",
}
REGISTERS = [
    "registro formale (dare del Lei)",
    "registro informale (dare del tu)",
    "registro neutro e cortese",
]
FORMS = [
    "domande dirette",
    "risposte brevi e naturali, anche frammenti ('Sì, certo.', 'A destra, poi dritto.')",
    "richieste cortesi ('Vorrei...', 'Potrebbe...', 'Mi scusi...')",
    "spiegazioni di due o tre frasi brevi, come in una conversazione reale",
    "frasi parlate con intercalari naturali (allora, dunque, cioè, senta, guardi, ecco, praticamente)",
]
ROLES = [
    "un turista straniero che parla italiano", "un negoziante", "un cameriere", "un receptionist d'albergo",
    "un farmacista", "un passante", "un tassista", "un controllore del treno", "un poliziotto",
    "una guida turistica", "un turista italiano all'estero", "un anziano del posto", "uno studente",
]
PLACES = ["Roma", "Milano", "Napoli", "Torino", "Palermo", "Genova", "Bologna", "Firenze", "Bari", "Catania",
          "Venezia", "Verona", "Messina", "Padova", "Trieste", "Brescia", "Parma", "Taranto", "Modena",
          "Reggio Calabria", "Perugia", "Cagliari", "Livorno", "Ravenna", "Rimini", "Salerno", "Ferrara",
          "Sassari", "Siena", "Pisa", "Lecce", "Bergamo", "Trento", "Bolzano", "Como", "Matera", "Assisi",
          "Sorrento", "Amalfi", "Positano", "Capri", "Taormina", "Cinque Terre", "Lucca", "Orvieto", "Aosta"]
NAMES = ["Giulia", "Marco", "Francesca", "Luca", "Chiara", "Alessandro", "Sofia", "Matteo", "Martina",
         "Giuseppe", "Anna", "Lorenzo", "Elena", "Davide", "Sara", "Andrea", "Paolo", "Federica",
         "John", "Emily", "Hiroshi", "Yuki", "Wei", "Mei", "Ahmed", "Fatima", "Carlos", "María",
         "Ji-woo", "Min-jun", "Olga", "Pierre", "Hans", "Priya", "Kofi", "Sean", "Aisha", "Diego"]

PROMPT = """Scrivi {n} frasi in italiano parlato, autentico e naturale, come le direbbe {role} in questa situazione: {scenario}.
Stile: {register}; forma: {form}.
Ambientazione suggerita: {place}. Puoi usare nomi come {names}.

Regole:
- Ogni frase deve essere diversa dalle altre per struttura e lessico; varia lunghezza (da 2 a 20 parole).
- Italiano corretto e idiomatico, con accenti giusti (è, perché, più, città) e apostrofi (l'acqua, un'ora).
- Includi spesso dettagli concreti: numeri, prezzi in euro, orari, date, vie e piazze, nomi propri.
- Scrivi numeri, orari e prezzi come li scriverebbe una persona (es. "alle 18:30", "12,50 euro", "via Garibaldi 14").
- Niente emoji, niente virgolette di apertura/chiusura, niente traduzioni, niente commenti.
- Restituisci SOLO le frasi, una per riga, senza numerazione."""


def client():
    from openai import OpenAI
    return OpenAI(base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
                  api_key=os.environ.get("LLM_API_KEY", "none"))


def parse(txt):
    out = []
    for line in txt.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"').strip()
        if not line or line.lower().startswith(("ecco", "certo, ecco", "here")):
            continue
        out.append(line)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-scenario", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=30, help="sentences requested per call")
    ap.add_argument("--concurrency", type=int, default=16, help="parallel LLM requests")
    ap.add_argument("--thinking", action="store_true", help="keep reasoning/thinking mode on (much slower)")
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", "qwen3:32b"))
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.85)
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    args = ap.parse_args()
    ensure_dirs()
    out_path = os.path.join(DIRS["text"], "llm_sentences.jsonl")

    seen, counts = set(), Counter()
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # tolerate truncated last line from Ctrl-C
            seen.add(dedupe_key(r["text"]))
            counts[r["scenario"]] += 1
    log("existing:", dict(counts))
    cl = client()
    lock = threading.Lock()
    stale = Counter()
    inflight = Counter()
    scenarios = list(args.scenarios)
    target_total = len(scenarios) * args.per_scenario
    done_init = sum(min(counts[sc], args.per_scenario) for sc in scenarios)

    from tqdm import tqdm
    pbar = tqdm(total=target_total, initial=done_init, desc="llm_sentences", unit="sent")

    def pick_job(rng):
        with lock:
            cands = [sc for sc in scenarios
                     if counts[sc] + inflight[sc] * (args.batch // 2) < args.per_scenario and stale[sc] < 20]
            if not cands:
                cands = [sc for sc in scenarios if counts[sc] < args.per_scenario and stale[sc] < 20]
            if not cands:
                return None, None
            sc = min(cands, key=lambda s: (counts[s] + inflight[s] * args.batch, rng.random()))
            inflight[sc] += 1
            meta = dict(scenario=SCENARIOS[sc], register=rng.choice(REGISTERS), form=rng.choice(FORMS),
                        role=rng.choice(ROLES), place=rng.choice(PLACES),
                        names=", ".join(rng.sample(NAMES, 3)), n=args.batch)
            return sc, meta

    with open(out_path, "a", encoding="utf-8") as f:
        def worker(wid):
            rng = random.Random(wid * 10007 + int(time.time() * 1000) % 100000)
            while True:
                sc, meta = pick_job(rng)
                if sc is None:
                    return
                try:
                    extra = {} if args.thinking else {
                        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20}
                    }
                    resp = cl.chat.completions.create(
                        model=args.model, temperature=args.temperature, top_p=args.top_p,
                        messages=[{"role": "user", "content": PROMPT.format(**meta)}], **extra)
                    txt = resp.choices[0].message.content or ""
                    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S)  # reasoning models
                except Exception as e:
                    with lock:
                        inflight[sc] -= 1
                    log("LLM error:", e)
                    time.sleep(5)
                    continue
                parsed = parse(txt)
                with lock:
                    inflight[sc] -= 1
                    new = 0
                    before = min(counts[sc], args.per_scenario)
                    for s in parsed:
                        s = normalize_label(s)
                        k = dedupe_key(s)
                        if not is_clean(s) or k in seen:
                            continue
                        seen.add(k)
                        f.write(json.dumps({"text": s, "scenario": sc, "register": meta["register"],
                                            "form": meta["form"], "role": meta["role"]}, ensure_ascii=False) + "\n")
                        new += 1
                    f.flush()
                    counts[sc] += new
                    after = min(counts[sc], args.per_scenario)
                    if after > before:
                        pbar.update(after - before)
                    stale[sc] = stale[sc] + 1 if new < 3 else 0

        nw = max(1, args.concurrency)
        with ThreadPoolExecutor(max_workers=nw) as ex:
            list(ex.map(worker, range(nw)))
    pbar.close()
    log("done:", dict(counts))


if __name__ == "__main__":
    main()
