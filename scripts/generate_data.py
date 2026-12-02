#!/usr/bin/env python3
"""Generate the synthetic query log used by every other script.

The real log (about 52k searches written by analysts at a B2B threat-intelligence
style search platform) cannot be published. This script builds a stand-in from
generic templates. It is calibrated to a handful of *aggregate* numbers measured
on the real log, stored in results/real_aggregates.json (no names, no queries):

  * how many organisations and analysts, and how concentrated the traffic is
  * the query-length distribution (quantiles, mean, max)
  * the share of searches that use site: / actor: / tags: / credentials:
  * the share of searches that return (almost) nothing
  * the response-size distribution

Everything else (the text of every query, every organisation and analyst) is
invented. Brands, handles and people are random syllable strings; analysts are
`analyst-NNN`, organisations are `org-NNN` plus a generic description.

    python scripts/generate_data.py            # writes data/queries_synthetic.csv
"""

from __future__ import annotations

import json
import string
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REAL = json.loads((ROOT / "results" / "real_aggregates.json").read_text(encoding="utf-8"))
SEED = 2022
# Strength of habit. Smaller = more peaked mixes. Set by hand so that how consistently an analyst or an
# organisation searches lands near the original log (see the "tuned by hand" rows in results/calibration_check.csv).
ORG_ALPHA, ANALYST_ALPHA = 14, 4
N_QUERIES = REAL["n_queries"]
N_ORGS = REAL["n_orgs"]
N_USERS = REAL["n_users"]

# ------------------------------------------------------------------ families
# name -> (target share of all queries, readable title)
FAMILIES = {
    "wildcard":      (0.050, "Wildcard browsing (“*”, “word*”)"),
    "credentials":   (0.080, "Credential lookups (credentials:domain)"),
    "site_keyword":  (0.050, "Source-filtered keyword (site: AND term)"),
    "actor":         (0.042, "Actor tracking (actor:handle)"),
    "tags":          (0.010, "Tag browsing (tags:topic)"),
    "domain":        (0.080, "Bare domain / URL lookups"),
    "brand":         (0.185, "Single brand or term lookups"),
    "person":        (0.075, "Person lookups (First AND Last)"),
    "email_handle":  (0.040, "Email and handle lookups"),
    "not_filter":    (0.030, "Quoted phrase with exclusions"),
    "topical":       (0.090, "Multi-word topical searches"),
    "number":        (0.030, "Number and ID lookups"),
    "hash_list":     (0.010, "Hash lists joined by OR"),
    "ip_list":       (0.010, "IP address lists"),
    "entity_list":   (0.014, "Pasted entity lists (very long)"),
    "date_range":    (0.020, "Date range plus entity"),
    "boolean_mix":   (0.030, "Hand-built boolean expressions (AND / OR groups)"),
    "market_or":     (0.028, "Marketplace filter with OR keyword groups"),
    "non_latin":     (0.060, "Non-English and non-Latin script"),
}
FAM = list(FAMILIES)
BASE_W = np.array([FAMILIES[f][0] for f in FAM])
BASE_W = BASE_W / BASE_W.sum()

# P(search returns almost nothing) per family; a global scale is solved below.
EMPTY_P = {
    "wildcard": 0.02, "credentials": 0.55, "site_keyword": 0.35, "actor": 0.40, "tags": 0.20,
    "domain": 0.45, "brand": 0.32, "person": 0.42, "email_handle": 0.50, "not_filter": 0.22,
    "topical": 0.26, "number": 0.46, "hash_list": 0.52, "ip_list": 0.36, "entity_list": 0.15,
    "date_range": 0.22, "boolean_mix": 0.25, "market_or": 0.30, "non_latin": 0.26,
}

# Generic organisation types and what they lean towards (multipliers on BASE_W).
ORG_TYPES = {
    "global consumer-brand protection team": dict(domain=2.2, credentials=1.8, brand=1.4, email_handle=1.2),
    "mid-size fintech fraud unit": dict(credentials=2.4, number=3.0, market_or=2.5, email_handle=1.6, person=1.3),
    "managed security provider serving many clients": dict(hash_list=4.0, ip_list=4.0, actor=1.8, domain=1.4, wildcard=1.2),
    "enterprise third-party-risk team": dict(entity_list=5.0, site_keyword=1.6, brand=0.8, not_filter=1.4),
    "public-sector incident response team": dict(non_latin=2.8, actor=2.4, site_keyword=1.8, tags=3.0, topical=1.2),
    "bank security operations centre": dict(credentials=1.7, ip_list=2.4, hash_list=2.0, number=1.8, domain=1.5),
    "news and geopolitical monitoring desk": dict(topical=2.6, non_latin=2.2, date_range=3.5, person=1.4, wildcard=1.5),
    "critical-infrastructure operator": dict(domain=1.8, ip_list=2.2, credentials=1.5, wildcard=2.2, brand=0.8),
}
TYPE_NAMES = list(ORG_TYPES)
TYPE_W = np.array([0.15, 0.13, 0.16, 0.10, 0.12, 0.14, 0.10, 0.10])

SYL_A = ["ko", "ra", "vel", "mor", "tin", "sa", "du", "lex", "ner", "pho", "zan", "bri", "tal", "quo", "fen", "ar", "vi", "no", "ul", "mi", "gar", "des", "ol", "yu"]
SYL_B = ["vex", "dar", "lia", "nor", "tek", "mar", "sol", "bit", "ron", "zul", "pex", "len", "cor", "ven", "dyn", "ria"]
TLDS = [".com", ".com", ".com", ".net", ".org", ".io", ".de", ".co.uk", ".com.br", ".fr", ".in", ".ru", ".nl", ".es"]
MAIL = ["freemail.example", "webmail.example", "inbox.example", "postbox.example", "mailhub.example", "letterbox.example"]  # reserved .example names: no real mailbox can match
SOURCES = ["forum_", "market_", "chat_", "leaks_", "paste", "telegram", "blog_"]
SUFFIX = ["alpha", "beta", "gamma", "delta", "sigma", "omega", "kappa", "theta", "zeta", "iota"]
GENERIC_TERMS = ["ransomware", "phishing", "botnet", "database dump", "access broker", "stealer logs", "exploit", "zero day", "carding", "insider",
                 "supply chain", "data leak", "fraud kit", "malware loader", "vpn credentials", "remote access", "payment fraud", "account takeover"]
TOPICS = ["election", "protest", "energy prices", "port strike", "bank outage", "data breach", "cyber attack", "sanctions", "cloud outage",
          "telecom outage", "pipeline", "customs fraud", "ticket scam", "gift card fraud", "mobile banking", "crypto exchange"]
COUNTRIES = ["Argentina", "Australia", "Austria", "Belgium", "Brazil", "Canada", "Chile", "Colombia", "Denmark", "Egypt", "Finland", "France",
             "Germany", "Greece", "India", "Indonesia", "Ireland", "Israel", "Italy", "Japan", "Kenya", "Mexico", "Morocco", "Netherlands",
             "Nigeria", "Norway", "Pakistan", "Peru", "Poland", "Portugal", "Romania", "South Korea", "Spain", "Sweden", "Switzerland",
             "Thailand", "Turkey", "Ukraine", "United Kingdom", "United States", "Vietnam"]
NON_LATIN_WORDS = {
    "ar": ["حسابات", "بنك", "كلمة المرور", "أخبار", "شركة", "برمجيات", "سوق", "هجوم", "تسريب"],
    "ru": ["доставка", "пароль", "биржа", "новости", "утечка", "банк", "карты", "доступ"],
    "zh": ["银行", "软件", "数据泄露", "账号", "市场", "新闻"],
    "es": ["cuenta bancaria", "contraseña filtrada", "tarjeta clonada", "estafa", "banco", "venta de accesos"],
    "pt": ["conta bancária", "senha vazada", "cartão clonado", "golpe", "acesso remoto"],
    "de": ["Zugangsdaten", "Datenleck", "Bankkonto", "Betrug", "Lieferkette"],
}


class Gen:
    """Per-analyst generator: a small pool of entities that the analyst keeps coming back to."""

    def __init__(self, rng: np.random.Generator, volume: int):
        self.r = rng
        n = int(4 + volume ** 0.5)
        self.brands = [self.word(2, 3, cap=True) for _ in range(n)]
        self.domains = [self.domain(b) for b in self.brands]
        self.handles = [self.handle() for _ in range(max(3, n // 2))]
        self.people = [(self.word(2, 2, cap=True), self.word(2, 3, cap=True)) for _ in range(max(3, n // 2))]
        self.lang = rng.choice(list(NON_LATIN_WORDS), p=[0.28, 0.28, 0.12, 0.14, 0.10, 0.08])
        self.reuse = float(rng.uniform(0.35, 0.8))

    # -- atoms
    def pick(self, seq):
        return seq[int(self.r.integers(len(seq)))]

    def word(self, lo, hi, cap=False):
        w = "".join(self.pick(SYL_A) for _ in range(int(self.r.integers(lo, hi + 1)) + int(self.r.random() < 0.35)))
        if self.r.random() < 0.3:
            w += self.pick(SYL_B)
        return w.capitalize() if cap else w

    def domain(self, brand=None):
        return (brand or self.word(2, 3)).lower() + self.pick(TLDS)

    def handle(self):
        h = self.word(2, 3) + ("_" + self.word(1, 2) if self.r.random() < 0.3 else "") + (str(int(self.r.integers(1, 99))) if self.r.random() < 0.4 else "")
        return h

    def reused(self, pool, fresh):
        return self.pick(pool) if self.r.random() < self.reuse else fresh()

    def brand(self):
        return self.reused(self.brands, lambda: self.word(2, 3, cap=self.r.random() < 0.5))

    def dom(self):
        return self.reused(self.domains, self.domain)

    def source(self):
        s = self.pick(SOURCES)
        return s + self.pick(SUFFIX) if s.endswith("_") else s

    def hexs(self, n):
        return "".join(self.pick("0123456789abcdef") for _ in range(n))

    def ip(self):
        """Only addresses reserved for documentation or private use, so nothing points at a real host."""
        net = self.pick(["192.0.2", "198.51.100", "203.0.113", "10.%d.%d" % (self.r.integers(0, 255), self.r.integers(0, 255)), "172.%d.%d" % (self.r.integers(16, 32), self.r.integers(0, 255))])
        return f"{net}.{int(self.r.integers(1, 255))}" if net.count(".") == 2 else f"{net}.{int(self.r.integers(1, 255))}"

    def email(self):
        return f"{self.word(2, 2)}.{self.word(2, 2)}{int(self.r.integers(1, 99))}@{self.pick(MAIL)}"

    # -- one query per family
    def make(self, fam: str) -> str:
        r = self.r
        if fam == "wildcard":
            u = r.random()
            return "*" if u < 0.82 else f"{self.brand().lower()[:int(r.integers(2, 5))]}*" if u < 0.94 else f"site:{self.source()} AND *"
        if fam == "credentials":
            return f"credentials:{self.dom()}" if r.random() < 0.85 else f"credentials: {self.dom()}"
        if fam == "site_keyword":
            return f"site:{self.source()} AND {self.brand()}" if r.random() < 0.65 else f"{self.pick(GENERIC_TERMS)} AND site:{self.source()}"
        if fam == "actor":
            h = self.reused(self.handles, self.handle)
            u = r.random()
            return f'actor:"{h}"' if u < 0.5 else f'site:telegram AND actor:"{h}"' if u < 0.8 else f"actor:{h} AND {self.pick(GENERIC_TERMS)}"
        if fam == "tags":
            return f"tags:{self.pick(GENERIC_TERMS).replace(' ', '_')}"
        if fam == "domain":
            d = self.dom()
            u = r.random()
            return d if u < 0.7 else f"url:{d}/{self.word(1, 2)}" if u < 0.85 else f"www.{d}"
        if fam == "brand":
            b = self.brand()
            return b if r.random() < 0.75 else f'"{b}"' if r.random() < 0.6 else b.lower()
        if fam == "person":
            f, l = self.reused(self.people, lambda: (self.word(2, 2, True), self.word(2, 3, True)))
            u = r.random()
            return f"{f} AND {l}" if u < 0.5 else f'"{f} {l}"' if u < 0.8 else f'"{f} {l}" AND {self.pick(COUNTRIES)}'
        if fam == "email_handle":
            u = r.random()
            return f'"{self.email()}"' if u < 0.55 else self.email() if u < 0.7 else f"@{self.reused(self.handles, self.handle)}"
        if fam == "not_filter":
            ex = " ".join(f"site:{self.pick(['paste', 'forum_' + self.pick(SUFFIX), 'blog_' + self.pick(SUFFIX)])}" for _ in range(int(r.integers(1, 4))))
            return f'"{self.brand()} {self.pick(["agency", "department", "group", "bank", "ministry"])}" NOT ({ex})'
        if fam == "topical":
            u = r.random()
            t = self.pick(TOPICS)
            return f"{t} {self.pick(COUNTRIES)}" if u < 0.45 else f'"{t}" {self.pick(COUNTRIES)} {int(r.integers(2019, 2025))}' if u < 0.7 else f"{self.brand()} {t} {self.pick(GENERIC_TERMS)}"
        if fam == "number":
            u = r.random()
            digits = lambda n: "".join(str(int(r.integers(10))) for _ in range(n))
            return digits(int(r.integers(6, 13))) if u < 0.5 else f"{self.pick(['IL', 'US', 'GB', 'DE', 'BR'])}{digits(int(r.integers(6, 10)))}" if u < 0.75 else f"{digits(6)}"
        if fam == "hash_list":
            n = int(r.integers(3, 14))
            ln = int(self.pick([32, 40, 64]))
            return " OR ".join(f'"{self.hexs(ln)}"' for _ in range(n))
        if fam == "ip_list":
            return " ".join(self.ip() for _ in range(int(r.integers(2, 14))))
        if fam == "entity_list":
            n = int(r.integers(45, 240))
            body = " ".join(f'"{self.word(2, 3).lower() if r.random() < 0.7 else self.brand()}{" " + self.pick(["group", "systems", "tech", "ag", "labs"]) if r.random() < 0.3 else ""}"' for _ in range(n))
            q = f"({body})" + (f" AND site:{self.source()[:-1] if self.source().endswith('_') else 'forum_'}*" if r.random() < 0.4 else "")
            return q[:2002]
        if fam == "boolean_mix":
            groups = []
            for _ in range(int(r.integers(2, 5))):
                terms = [self.pick([self.brand(), self.pick(GENERIC_TERMS), self.pick(TOPICS), self.pick(COUNTRIES)]) for _ in range(int(r.integers(2, 7)))]
                groups.append("(" + " OR ".join(f'"{t}"' if " " in t else t for t in terms) + ")")
            return " AND ".join(groups)
        if fam == "date_range":
            y, m = 2024, int(r.integers(1, 9))
            return f'date:[{y}-{m:02d}-{int(r.integers(1, 15)):02d} TO {y}-{m + 2:02d}-{int(r.integers(1, 28)):02d}] AND "{self.brand()}"'
        if fam == "market_or":
            kws = " OR ".join(self.brand().lower() if r.random() < 0.6 else self.domain() for _ in range(int(r.integers(3, 12))))
            return f"site:market_{self.pick(SUFFIX)} AND ({kws})"
        if fam == "non_latin":
            ws = NON_LATIN_WORDS[self.lang]
            u = r.random()
            w1, w2 = self.pick(ws), self.pick(ws)
            if u < 0.5:
                return w1
            if u < 0.75:
                return f"{w1} {w2}"
            if u < 0.9:
                return f'"{w1} {w2}"'
            return f'site:telegram AND actor:"{self.handle()}_{w1.split()[0]}"'
        raise KeyError(fam)


def org_volumes(rng) -> np.ndarray:
    """Organisation volumes: the 15 largest follow the real rank-size profile (sizes only, no names);
    the tail follows (rank + a)^-b with (a, b) fitted to the real median and the remaining total."""
    from scipy.optimize import minimize

    top = np.array(REAL["org_top15_queries"], dtype=float)
    n_tail = N_ORGS - len(top)
    r = np.arange(len(top) + 1, N_ORGS + 1, dtype=float)
    rest = N_QUERIES - top.sum()

    def tail(a, b):
        v = (r + a) ** -b
        return v / v.sum() * rest

    def loss(x):
        a, b = np.exp(x)
        v = tail(a, b)
        return np.log(np.median(np.concatenate([top, v])) / REAL["org_median_queries"]) ** 2 + (np.log(v[0] / top[-1]) / 3) ** 2

    best = min((minimize(loss, np.log([a0, b0]), method="Nelder-Mead") for a0 in (5, 40, 200) for b0 in (0.8, 1.5, 2.5)), key=lambda m: m.fun)
    v = np.concatenate([top, tail(*np.exp(best.x))])
    v = v * rng.lognormal(0, 0.05, N_ORGS)
    v = v / v.sum() * N_QUERIES
    out = np.maximum(np.floor(v).astype(int), 3)
    diff = N_QUERIES - out.sum()
    out[np.argsort(-v)[: abs(diff)]] += int(np.sign(diff))
    return out


def rebalance(fam_idx: np.ndarray, rng) -> np.ndarray:
    """A few huge organisations dominate the log, so family shares drift from the calibration targets.
    Move a random subset of queries from over- to under-represented families (same analyst, same volume)."""
    target = np.round(BASE_W * len(fam_idx)).astype(int)
    have = np.bincount(fam_idx, minlength=len(FAM))
    surplus, deficit = np.maximum(have - target, 0), np.maximum(target - have, 0)
    move = min(surplus.sum(), deficit.sum())
    if move == 0:
        return fam_idx
    out = fam_idx.copy()
    donors = np.concatenate([rng.permutation(np.flatnonzero(fam_idx == f))[: int(surplus[f] * 0.9)] for f in range(len(FAM)) if surplus[f] > 0])
    receivers = np.repeat(np.arange(len(FAM)), (deficit * len(donors) / max(deficit.sum(), 1)).astype(int))
    receivers = np.concatenate([receivers, rng.choice(len(FAM), len(donors) - len(receivers), p=deficit / deficit.sum())])
    out[donors] = rng.permutation(receivers)
    return out


def build(rng):
    vols = org_volumes(rng)
    order = np.argsort(-vols)
    vols = vols[order]
    types = rng.choice(len(TYPE_NAMES), size=N_ORGS, p=TYPE_W / TYPE_W.sum())
    # analysts per org: everyone gets one, extras follow volume
    extra = rng.multinomial(N_USERS - N_ORGS, vols ** 0.45 / (vols ** 0.45).sum())
    n_users = 1 + extra
    base_by_type = []
    for t in TYPE_NAMES:
        m = np.array([ORG_TYPES[t].get(f, 1.0) for f in FAM])
        w = BASE_W * m
        base_by_type.append(w / w.sum())
    # Iterative scaling so the volume-weighted average over org types stays at BASE_W:
    # type tilts then move queries between org types without inflating any family overall.
    tw = TYPE_W / TYPE_W.sum()
    scale = np.ones(len(FAM))
    for _ in range(60):
        mix = np.array([b * scale / (b * scale).sum() for b in base_by_type])
        scale *= (BASE_W / (tw @ mix)) ** 0.7
    base_by_type = [b * scale / (b * scale).sum() for b in base_by_type]
    # cap analysts at an org's volume and hand the leftovers to the busiest orgs
    over = np.maximum(n_users - vols, 0)
    n_users = np.minimum(n_users, vols)
    leftover = int(over.sum())
    for i in range(leftover):
        n_users[i % 40] += 1

    plan, fam_all = [], []
    analyst = 0
    for o in range(N_ORGS):
        p_org = rng.dirichlet(base_by_type[types[o]] * ORG_ALPHA + 0.02)
        k = int(n_users[o])
        shares = rng.dirichlet(np.full(k, 0.4))
        counts = 1 + rng.multinomial(int(vols[o]) - k, shares)  # every analyst has at least one query
        for u in range(k):
            analyst += 1
            n = int(counts[u])
            p_user = rng.dirichlet(p_org * ANALYST_ALPHA + 0.02)
            plan.append((o, analyst, n))
            fam_all.append(rng.choice(len(FAM), size=n, p=p_user))
    flat = rebalance(np.concatenate(fam_all), rng)

    rows, pos = [], 0
    start = datetime(2024, 3, 4)
    for (o, a_id, n) in plan:
        fams = flat[pos: pos + n]
        pos += n
        g = Gen(rng, n)
        days = rng.integers(0, 60, size=max(1, min(n, int(2 + n ** 0.5))))  # a few working days, queries in bursts
        for f in fams:
            d = int(rng.choice(days))
            t = start + timedelta(days=d, seconds=int(rng.integers(7 * 3600, 19 * 3600)))
            rows.append((f"org-{o + 1:03d}", TYPE_NAMES[types[o]], f"analyst-{a_id:03d}", t, FAM[f], g.make(FAM[f])))
    return pd.DataFrame(rows, columns=["org_id", "org_type", "analyst_id", "written_at", "generator_family", "search_query"])


def add_responses(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Response size in bytes: a spike of near-empty pages plus a heavy-tailed bulk, quantiles from the real log."""
    q = REAL["response_nonempty_log_quantiles"]  # list of [non-empty quantile, bytes]
    qs = np.array([a for a, _ in q])
    lv = np.log(np.array([b for _, b in q]))
    base = np.array([EMPTY_P[f] for f in df.generator_family])
    # solve one global multiplier so the overall empty share hits the target
    lo, hi = 0.2, 3.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if np.clip(base * mid, 0, 0.97).mean() > REAL["empty_share"]:
            hi = mid
        else:
            lo = mid
    p = np.clip(base * lo, 0, 0.97)
    empty = rng.random(len(df)) < p
    u = rng.random(len(df))
    size = np.exp(np.interp(u, qs, lv)).astype(int)
    size[empty] = rng.integers(28, 50, empty.sum())
    # short, plain queries tend to match more; keep the effect small so length and size stay nearly uncorrelated
    df["response_size_b"] = size
    return df


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = build(rng)
    df = add_responses(df, rng)
    df = df.sort_values(["written_at", "analyst_id"]).reset_index(drop=True)
    df.insert(0, "query_id", [f"q-{i + 1:06d}" for i in range(len(df))])
    df["written_at"] = df.written_at.dt.strftime("%Y-%m-%d %H:%M:%S")
    out = ROOT / "data" / "queries_synthetic.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}: {len(df):,} rows, {df.org_id.nunique()} orgs, {df.analyst_id.nunique()} analysts")


if __name__ == "__main__":
    main()
