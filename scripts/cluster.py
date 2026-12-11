#!/usr/bin/env python3
"""Cluster the synthetic query log and write everything the site needs to results/.

Pipeline (mirrors the original research notebook, minus the notebook-only parts):

  1. EDA: query length, operators, response size, empty results, concentration
  2. Entity replacement: countries, numbers, e-mail addresses, domains -> placeholders
  3. TF-IDF  (two recipes: "char" = what the original notebook really did, "word" = operator-aware words)
  4. K-Means: K=10/20/50 on raw text, K=20 on replaced text, elbow for K=2..59
  5. Interpretation: top terms, theme labels, org-type x cluster, analyst archetypes, 2-D map
  6. Hierarchical comparison: average linkage, cosine distance, same TF-IDF recipes,
     cut at the same K. Fit on a stratified sample (a full distance matrix does not fit).
     The headline tree also writes a family-level reading (what the bulk swallows, what peels off,
     and which families merge first).

    python scripts/cluster.py
"""

from __future__ import annotations

import gc
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEED = 1  # the original notebook used random_state=1
REAL = json.loads((RES / "real_aggregates.json").read_text(encoding="utf-8"))
sys_path = str(ROOT / "scripts")
import sys

sys.path.insert(0, sys_path)
from generate_data import FAMILIES, COUNTRIES, GENERIC_TERMS, TOPICS  # noqa: E402

# words that may appear in a cluster name: the generic vocabulary, never a made-up brand or handle
PLAIN_WORDS = {w for phrase in GENERIC_TERMS + TOPICS + ["telegram", "paste", "agency", "department", "ministry", "group", "bank"] for w in re.split(r"[ _]", phrase.lower())}
SHORT = {"wildcard": "wildcards", "credentials": "credential lookups", "site_keyword": "source-filtered keywords", "actor": "actor tracking", "tags": "tag browsing",
         "domain": "domain lookups", "brand": "brand lookups", "person": "person lookups", "email_handle": "e-mail and handle lookups", "not_filter": "quoted phrases with exclusions",
         "topical": "topical searches", "number": "number lookups", "hash_list": "hash lists", "ip_list": "IP lists", "entity_list": "pasted entity lists",
         "date_range": "date-range searches", "boolean_mix": "boolean expressions", "market_or": "marketplace OR groups", "non_latin": "non-English searches"}

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------ entity replacement
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
DOMAIN = re.compile(r"(?:https?://|www\.)\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:com\.br|co\.uk|com|net|org|io|de|fr|in|ru|nl|es|example)\b(?:/[\w./-]*)?")
COUNTRY = re.compile(r"\b(?:" + "|".join(re.escape(c) for c in sorted(COUNTRIES, key=len, reverse=True)) + r")\b", re.I)
IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
NUMBER = re.compile(r"(?<![\w.])\d+(?![\w.])")


def cover(text: str, counts: dict) -> str:
    """The original notebook's replacements (country, number, e-mail, domain) plus IP addresses, which are new here."""
    text, n = COUNTRY.subn("COUNTRY_NAME", text); counts["COUNTRY_NAME"] += n
    text, n = IPV4.subn("IP_ADDRESS", text); counts["IP_ADDRESS"] += n  # not in the original notebook
    text, n = NUMBER.subn("SOME_NUMBER", text); counts["SOME_NUMBER"] += n
    text, n = EMAIL.subn("EMAIL_NAME", text); counts["EMAIL_NAME"] += n
    text, n = DOMAIN.subn("DOMAIN_NAME", text); counts["DOMAIN_NAME"] += n
    return text


TOKEN = re.compile(r"[a-z]+:|\*|[^\W_]+(?:_[^\W_]+)*", re.U)


def word_tokens(text: str) -> list[str]:
    """Operator-aware words: `site:` stays one token, `*` is a token, short fragments are dropped."""
    return [t for t in TOKEN.findall(text.lower()) if t == "*" or len(t) > 1]


RARE_MIN_ANALYSTS = 5  # a token must be used by this many different analysts to count as shared vocabulary


def shape(tok: str) -> str:
    """A token used by fewer than RARE_MIN_ANALYSTS analysts is a private entity (a brand, a handle, a hash).
    Keep what kind of thing it was, not which one."""
    if re.fullmatch(r"[0-9a-f]{16,}", tok):
        return "rare_hash"
    if tok.isdigit():
        return "rare_number"
    if any(ord(ch) > 0x24F for ch in tok):
        return "rare_nonlatin"
    if any(ch.isdigit() for ch in tok):
        return "rare_alnum"
    return "rare_word"


def ntok_bin(n: int) -> str:
    return "ntok_" + next(b for b, hi in (("1", 1), ("2", 2), ("3", 3), ("4", 4), ("5-6", 6), ("7-9", 9), ("10-19", 19), ("20+", 10 ** 9)) if n <= hi)


class WordRecipe:
    """Operator-aware words, rare entities collapsed to their shape, plus a query-length-in-tokens feature."""

    def fit(self, texts, analysts):
        users: dict[str, set] = {}
        for t, a in zip(texts, analysts):
            for tok in set(word_tokens(t)):
                users.setdefault(tok, set()).add(a)
        self.vocab_size = len(users)
        self.common = {t for t, u in users.items() if len(u) >= RARE_MIN_ANALYSTS}
        self.tfidf = TfidfVectorizer(tokenizer=self.tokens, lowercase=False, token_pattern=None, max_features=24000).fit(texts)
        return self

    def tokens(self, text: str) -> list[str]:
        toks = word_tokens(text)
        out = [t if (t in self.common or t == "*" or t.endswith(":")) else shape(t) for t in toks]
        return out + [ntok_bin(len(toks))]

    def transform(self, texts):
        return self.tfidf.transform(texts)

    def get_feature_names_out(self):
        return self.tfidf.get_feature_names_out()


def vec_word() -> WordRecipe:
    return WordRecipe()


def vec_char() -> TfidfVectorizer:
    # The original notebook passed raw strings to TfidfVectorizer(tokenizer=lambda x: x), which iterates characters.
    return TfidfVectorizer(analyzer="char", lowercase=False, max_features=24000)


PRETTY = {"rare_word": "a one-off name", "rare_hash": "a hash", "rare_number": "a long number", "rare_alnum": "a one-off code", "rare_nonlatin": "a one-off non-Latin word",
          "country_name": "COUNTRY_NAME", "ip_address": "IP_ADDRESS", "some_number": "SOME_NUMBER", "email_name": "EMAIL_NAME", "domain_name": "DOMAIN_NAME",
          "*": "* (wildcard)", "and": "AND", "or": "OR", "not": "NOT"}


def pretty(term: str) -> str:
    if term.startswith("ntok_"):
        n = term[5:]
        return ("1 word" if n == "1" else f"{n.replace('-', '–')} words")
    return PRETTY.get(term, term)


def km(X, k: int, n_init: int = 3, max_iter: int = 300) -> KMeans:
    return KMeans(n_clusters=k, n_init=n_init, max_iter=max_iter, random_state=SEED).fit(X)


def gini(v) -> float:
    x = np.sort(np.asarray(v, float))
    n = len(x)
    return float(2 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum()) - (n + 1) / n)


def lorenz(v, pts: int = 21):
    s = np.sort(np.asarray(v, float))
    c = np.concatenate([[0], np.cumsum(s) / s.sum()])
    x = np.linspace(0, 1, len(c))
    return [[round(float(a), 3), round(float(np.interp(a, x, c)), 4)] for a in np.linspace(0, 1, pts)]


def purity(labels, groups) -> tuple[float, float]:
    """Weighted and median share of a group's queries that fall into its single biggest cluster."""
    ct = pd.crosstab(groups, labels)
    top = ct.max(axis=1)
    return float(top.sum() / ct.values.sum()), float((top / ct.sum(axis=1)).median())


# Agglomerative comparison. Average linkage + cosine uses the same L2-normalised TF-IDF as K-means.
# Ward on a Euclidean reduction would pull cluster sizes toward equality; the hidden families do not
# have equal size (brand lookups are about a fifth of the log, hash lists about one percent).
# A pairwise matrix on all 51,901 rows is about 10 GB, so the tree is fit on a stratified sample.
HIER_SAMPLE_N = 10000
HIER_SIL_N = 6000
HIER_DENDRO_P = 30  # last p merges drawn; the K=20 cut sits inside that picture
HIER_RUNS = (
    # run name, matrix key, K, recipe, text
    ("word_raw_k20", "word_raw", 20, "word", "raw"),
    ("word_rep_k20", "word_rep", 20, "word", "entities replaced"),
    ("char_raw_k50", "char_raw", 50, "char", "raw"),
    ("char_rep_k20", "char_rep", 20, "char", "entities replaced"),
    ("word_raw_k50", "word_raw", 50, "word", "raw"),
)


def stratified_indices(labels: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Largest-remainder sample that keeps each label's share. Seeded, then shuffled."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    counts = counts.astype(int)
    if n > int(counts.sum()):
        raise ValueError(f"sample {n} is larger than the log ({int(counts.sum())})")
    raw = counts / counts.sum() * n
    take = np.floor(raw).astype(int)
    remainder = int(n - take.sum())
    # stable: tied fractional parts go to the earlier class, in sorted-label order
    order = np.argsort(-(raw - take), kind="stable")
    for j in order:
        if remainder <= 0:
            break
        if take[j] >= counts[j]:
            continue
        take[j] += 1
        remainder -= 1
    if remainder != 0 or int(take.sum()) != n:
        raise RuntimeError(f"stratified sample summed to {int(take.sum())}, wanted {n}")
    parts = []
    for c, k in zip(classes, take):
        pool = np.flatnonzero(labels == c)
        parts.append(rng.choice(pool, size=int(k), replace=False))
    out = np.concatenate(parts)
    rng.shuffle(out)
    return out


def family_purity(y_true, y_pred) -> float:
    """Share of rows whose cluster's majority hidden family is their own family."""
    ct = pd.crosstab(np.asarray(y_pred), np.asarray(y_true))
    return float(ct.max(axis=1).sum() / ct.values.sum())


def _size_stats(labels: np.ndarray) -> dict:
    sizes = np.bincount(np.asarray(labels, dtype=int))
    sizes = sizes[sizes > 0]
    return {
        "size_min": int(sizes.min()),
        "size_median": round(float(np.median(sizes)), 1),
        "size_max": int(sizes.max()),
        "largest_share": round(float(sizes.max() / sizes.sum()), 4),
        "n_clusters": int(sizes.size),
    }


def _cosine_condensed(X) -> np.ndarray:
    """Condensed cosine distances. ``pdist`` never builds the square matrix.

    A row the vectoriser left at zero (no tokens) has an undefined cosine. Those rows
    get a private axis so they match each other and sit at distance 1 from the rest.
    """
    dense = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=np.float64)
    dense = np.ascontiguousarray(dense, dtype=np.float64)
    zero = np.linalg.norm(dense, axis=1) == 0
    if zero.any():
        extra = np.zeros((dense.shape[0], 1), dtype=np.float64)
        extra[zero, 0] = 1.0
        dense = np.hstack([dense, extra])
    return np.clip(pdist(dense, metric="cosine"), 0.0, 2.0)


def _cosine_average_linkage(X) -> np.ndarray:
    """Average-linkage tree on cosine distance."""
    condensed = _cosine_condensed(X)
    Z = linkage(condensed, method="average")
    del condensed
    if not np.isfinite(Z).all():
        raise RuntimeError("linkage produced a non-finite distance")
    return Z


def _leaf_count(raw: str) -> int:
    if raw.startswith("(") and raw.endswith(")"):
        return int(raw[1:-1])
    return 1  # a singleton observation, labelled with its row index


def _dendrogram_payload(Z: np.ndarray, n: int, k: int) -> dict:
    """Truncated dendrogram geometry (no matplotlib). The cut height is the merge that drops below K clusters."""
    if not (1 < k < n):
        raise ValueError(f"K={k} is outside 2..{n - 1}")
    cut = float(Z[n - k, 2])
    rec = dendrogram(Z, truncate_mode="lastp", p=HIER_DENDRO_P, no_plot=True, color_threshold=cut)
    leaves = []
    total = 0
    for i, raw in enumerate(rec["ivl"]):
        count = _leaf_count(str(raw))
        total += count
        leaves.append({"x": float(5 + 10 * i), "text": f"{count:,}", "count": count})
    if total != n:
        raise RuntimeError(f"dendrogram leaf counts sum to {total}, sample is {n}")
    flat_x = {round(float(x), 5) for seg in rec["icoord"] for x in seg}
    if any(round(leaf["x"], 5) not in flat_x for leaf in leaves):
        raise RuntimeError("dendrogram leaf positions do not match the segment coordinates")
    segments = []
    for xs, ys in zip(rec["icoord"], rec["dcoord"]):
        height = float(max(ys))
        segments.append({
            "x": [round(float(v), 4) for v in xs],
            "y": [round(float(v), 6) for v in ys],
            "band": "above" if height >= cut - 1e-9 else "below",
        })
    return {
        "run": "word_rep_k20",
        "recipe": "word",
        "text": "entities replaced",
        "linkage": "average",
        "distance": "cosine",
        "truncate_mode": "lastp",
        "p": HIER_DENDRO_P,
        "n_sample": n,
        "seed": SEED,
        "cut_k": k,
        "cut_distance": round(cut, 6),
        "n_leaves": len(leaves),
        "segments": segments,
        "leaves": leaves,
    }


# Headline-tree reading. Thresholds are recorded in the JSON so the site can repeat them.
INSIGHT_SWALLOWED = 0.90       # share of a family inside the largest cluster
INSIGHT_PEELED = 0.15          # share still inside that cluster, below this counts as peeled
INSIGHT_CLEAN_PURITY = 0.90    # cluster purity required to call a peel clean
INSIGHT_CLEAN_SHARE = 0.80     # share of the family that must sit in that clean cluster
INSIGHT_PURE = 0.80            # a linkage node this pure counts as a family's own branch
INSIGHT_MERGE_SIZE = 20        # both sides of a reported cross-family merge
INSIGHT_MERGE_PURITY = 0.70
INSIGHT_SPLINTER = 20          # clusters smaller than this are splinters, matching the write-up
INSIGHT_KM_SHARE = 0.80
INSIGHT_KM_PURITY = 0.80
CHART_LABEL = {
    "wildcard": "wildcard *", "credentials": "credentials:", "site_keyword": "site: keyword",
    "actor": "actor:", "tags": "tags:", "domain": "bare domain", "brand": "brand lookup",
    "person": "person name", "email_handle": "email / handle", "not_filter": "quoted NOT",
    "topical": "topical words", "number": "number / ID", "hash_list": "hash list",
    "ip_list": "IP list", "entity_list": "pasted list", "date_range": "date range",
    "boolean_mix": "boolean mix", "market_or": "marketplace OR", "non_latin": "non-English",
}


def _query_script(text: str) -> str:
    """Script of a non-English query: the first of Arabic, Cyrillic, CJK present, else Latin."""
    for ch in str(text):
        o = ord(ch)
        if 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF:
            return "arabic"
        if 0x0400 <= o <= 0x04FF or 0x0500 <= o <= 0x052F:
            return "cyrillic"
        if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
            return "cjk"
    return "latin"


def _side(counts: np.ndarray, size: int, fams: list[str]) -> dict:
    maj = int(counts.argmax())
    n_maj = int(counts[maj])
    return {
        "family": fams[maj],
        "n": n_maj,
        "side_size": int(size),
        "side_purity": round(n_maj / size, 4) if size else 0.0,
    }


def _domain_insights(Z: np.ndarray, families: np.ndarray, ag_labels: np.ndarray, km_labels: np.ndarray,
                     queries: np.ndarray, k: int) -> dict:
    """Family composition of the headline average-linkage cut, and which families merge first.

    The largest agglomerative cluster is the bulk. A family is swallowed when at least 90% of its
    rows sit there, peeled when at most 15% do, and split in between. A peel is clean when the
    cluster that holds the family is at least 90% that family and holds at least 80% of it.
    """
    families = np.asarray(families)
    ag_labels = np.asarray(ag_labels, dtype=int)
    km_labels = np.asarray(km_labels, dtype=int)
    queries = np.asarray(queries)
    n = int(families.shape[0])
    if not (len(ag_labels) == len(km_labels) == len(queries) == n):
        raise RuntimeError("insight inputs are not the same length")
    if not (1 < k < n):
        raise ValueError(f"K={k} is outside 2..{n - 1}")
    fams = sorted(set(families.tolist()))
    if any(f not in SHORT or f not in CHART_LABEL for f in fams):
        missing = [f for f in fams if f not in SHORT or f not in CHART_LABEL]
        raise RuntimeError(f"no display name for {missing}")
    fi = {f: i for i, f in enumerate(fams)}
    n_fam = len(fams)
    counts = np.zeros((2 * n - 1, n_fam), dtype=np.int32)
    for i, f in enumerate(families):
        counts[i, fi[f]] = 1
    size = np.ones(2 * n - 1, dtype=np.int32)
    parent = np.full(2 * n - 1, -1, dtype=np.int32)
    height = np.zeros(2 * n - 1, dtype=np.float64)
    cut = float(Z[n - k, 2])
    for i in range(n - 1):
        a, b = int(Z[i, 0]), int(Z[i, 1])
        node = n + i
        counts[node] = counts[a] + counts[b]
        size[node] = size[a] + size[b]
        height[node] = float(Z[i, 2])
        parent[a] = parent[b] = node

    # --- clusters at the cut
    ag_ids, ag_sizes = np.unique(ag_labels, return_counts=True)
    order = np.argsort(-ag_sizes, kind="stable")
    ag_ids, ag_sizes = ag_ids[order], ag_sizes[order]
    if int(ag_sizes.sum()) != n or len(ag_ids) != k:
        raise RuntimeError(f"agglomerative cut has {len(ag_ids)} clusters, {int(ag_sizes.sum())} rows")
    bulk_id = int(ag_ids[0])
    clusters = []
    for rank, (cid, sz) in enumerate(zip(ag_ids, ag_sizes), start=1):
        m = ag_labels == cid
        vc = pd.Series(families[m]).value_counts()
        comp = []
        for fam, cnt in vc.items():
            comp.append({
                "family": str(fam),
                "count": int(cnt),
                "share_of_cluster": round(int(cnt) / int(sz), 4),
                "share_of_family": round(int(cnt) / int((families == fam).sum()), 4),
            })
        maj = comp[0]["family"]
        clusters.append({
            "rank": rank,
            "size": int(sz),
            "share": round(int(sz) / n, 4),
            "purity": comp[0]["share_of_cluster"],
            "majority_family": maj,
            "is_bulk": bool(cid == bulk_id),
            "is_splinter": bool(int(sz) < INSIGHT_SPLINTER),
            "composition": comp,
        })
    bulk = clusters[0]
    splinters = [c for c in clusters if c["is_splinter"]]
    splinter_families: dict[str, int] = {}
    for c in splinters:
        for part in c["composition"]:
            splinter_families[part["family"]] = splinter_families.get(part["family"], 0) + part["count"]
    splinter_top = sorted(splinter_families.items(), key=lambda kv: (-kv[1], kv[0]))

    # script of non-English rows, crossed with the cut
    pure_non_latin_ranks = {
        c["rank"] for c in clusters
        if c["majority_family"] == "non_latin" and c["purity"] >= INSIGHT_CLEAN_PURITY
    }
    rank_of = {int(cid): c["rank"] for cid, c in zip(ag_ids, clusters)}
    script_names = ("latin", "cyrillic", "arabic", "cjk")
    script_rows = {s: {"script": s, "n": 0, "in_bulk": 0, "in_pure_branch": 0, "elsewhere": 0} for s in script_names}
    nl = families == "non_latin"
    for text, cid in zip(queries[nl], ag_labels[nl]):
        slot = script_rows[_query_script(text)]
        slot["n"] += 1
        if int(cid) == bulk_id:
            slot["in_bulk"] += 1
        elif rank_of[int(cid)] in pure_non_latin_ranks:
            slot["in_pure_branch"] += 1
        else:
            slot["elsewhere"] += 1
    for c in clusters:
        if c["rank"] not in pure_non_latin_ranks:
            continue
        sc_counts = {s: 0 for s in script_names}
        mask = (ag_labels == ag_ids[c["rank"] - 1]) & nl
        for text in queries[mask]:
            sc_counts[_query_script(text)] += 1
        top_s, top_n = max(sc_counts.items(), key=lambda kv: kv[1])
        if top_n >= 0.9 * c["size"]:
            c["script"] = top_s
            c["script_n"] = int(top_n)

    # --- K-means clusters, for the contrast on the same rows
    km_ids, km_sizes_arr = np.unique(km_labels, return_counts=True)
    km_order = np.argsort(-km_sizes_arr, kind="stable")
    km_ids = km_ids[km_order]
    km_home = {}
    for cid in km_ids:
        m = km_labels == cid
        vc = pd.Series(families[m]).value_counts()
        km_home[int(cid)] = {
            "size": int(m.sum()),
            "majority": str(vc.index[0]),
            "purity": round(int(vc.iloc[0]) / int(m.sum()), 4),
            "top": [
                {"family": str(fam), "count": int(cnt), "share_of_cluster": round(int(cnt) / int(m.sum()), 4)}
                for fam, cnt in vc.head(3).items()
            ],
        }

    # --- one row per family
    family_rows = []
    for fam in fams:
        members = families == fam
        n_f = int(members.sum())
        in_bulk = int(((ag_labels == bulk_id) & members).sum())
        share_bulk = in_bulk / n_f
        dest = []
        for cid, c in zip(ag_ids, clusters):
            cnt = int(((ag_labels == cid) & members).sum())
            if cnt == 0:
                continue
            dest.append({
                "rank": c["rank"],
                "size": c["size"],
                "count": cnt,
                "share_of_family": round(cnt / n_f, 4),
                "cluster_purity": c["purity"],
                "cluster_majority": c["majority_family"],
                "is_bulk": c["is_bulk"],
            })
        dest.sort(key=lambda d: (-d["count"], d["rank"]))
        dest = [d for d in dest if d["count"] >= 8 or d["is_bulk"]]
        outside = [d for d in dest if not d["is_bulk"]]
        home = outside[0] if outside else None
        if share_bulk >= INSIGHT_SWALLOWED:
            fate = "swallowed"
        elif share_bulk <= INSIGHT_PEELED:
            clean = (
                home is not None
                and home["cluster_majority"] == fam
                and home["cluster_purity"] >= INSIGHT_CLEAN_PURITY
                and home["share_of_family"] >= INSIGHT_CLEAN_SHARE
            )
            fate = "peeled_clean" if clean else "peeled_with_neighbors"
        else:
            fate = "split"
        # fullest pure branch, the earliest height at which half the family is already that pure,
        # and the merge that finally drops the branch below 80%
        best = None
        formed_at = None
        for node in range(2 * n - 1):
            held = int(counts[node, fi[fam]])
            if held < 8 or size[node] == 0:
                continue
            pur = held / int(size[node])
            if pur < INSIGHT_PURE:
                continue
            h = float(height[node]) if node >= n else 0.0
            if held >= 0.5 * n_f and (formed_at is None or h < formed_at):
                formed_at = h
            if best is None or held > best[0] or (held == best[0] and h >= best[1]):
                best = (held, h, node, pur)
        pure = None
        if best is not None:
            held, h, node, pur = best
            join = None
            cur = node
            while parent[cur] != -1:
                p = int(parent[cur])
                after = int(counts[p, fi[fam]]) / int(size[p])
                if after < INSIGHT_PURE:
                    mi = p - n
                    a, b = int(Z[mi, 0]), int(Z[mi, 1])
                    sib = b if a == cur else a
                    partner = _side(counts[sib], int(size[sib]), fams)
                    join = {
                        "joins_at": round(float(height[p]), 6),
                        "joins_above_cut": bool(float(height[p]) >= cut - 1e-9),
                        "purity_after_join": round(after, 4),
                        "partner_family": partner["family"],
                        "partner_n": partner["n"],
                        "partner_side_size": partner["side_size"],
                        "partner_side_purity": partner["side_purity"],
                    }
                    break
                cur = p
            pure = {
                "n": int(held),
                "share_of_family": round(held / n_f, 4),
                "purity": round(float(pur), 4),
                "height": round(float(h), 6),
                "formed_at": None if formed_at is None else round(float(formed_at), 6),
                **(join or {
                    "joins_at": None, "joins_above_cut": None, "purity_after_join": None,
                    "partner_family": None, "partner_n": None, "partner_side_size": None, "partner_side_purity": None,
                }),
            }
        # K-means: where this family's rows go
        km_vc = pd.Series(km_labels[members]).value_counts()
        home_id = int(km_vc.index[0])
        home_km = km_home[home_id]
        pure_n = 0
        for cid, cnt in km_vc.items():
            info = km_home[int(cid)]
            if info["majority"] == fam and info["purity"] >= INSIGHT_KM_PURITY:
                pure_n += int(cnt)
        pure_share = pure_n / n_f
        recovered = bool(pure_share >= INSIGHT_KM_SHARE)
        family_rows.append({
            "family": fam,
            "short": SHORT[fam],
            "chart_label": CHART_LABEL[fam],
            "n": n_f,
            "in_bulk": in_bulk,
            "in_bulk_share": round(share_bulk, 4),
            "fate": fate,
            "destinations": dest[:4],
            "primary_outside": home,
            "pure_branch": pure,
            "kmeans": {
                "n_clusters": int(len(km_vc)),
                "largest_count": int(km_vc.iloc[0]),
                "largest_share": round(int(km_vc.iloc[0]) / n_f, 4),
                "largest_cluster_size": home_km["size"],
                "largest_cluster_purity": home_km["purity"],
                "largest_cluster_majority": home_km["majority"],
                "largest_cluster_top": home_km["top"],
                "pure_share": round(pure_share, 4),
                "recovered": recovered,
            },
        })

    merges = []
    for i in range(n - 1):
        a, b = int(Z[i, 0]), int(Z[i, 1])
        if int(size[a]) < INSIGHT_MERGE_SIZE or int(size[b]) < INSIGHT_MERGE_SIZE:
            continue
        left, right = _side(counts[a], int(size[a]), fams), _side(counts[b], int(size[b]), fams)
        if left["family"] == right["family"]:
            continue
        if left["side_purity"] < INSIGHT_MERGE_PURITY or right["side_purity"] < INSIGHT_MERGE_PURITY:
            continue
        dist = float(Z[i, 2])
        pair = sorted((left, right), key=lambda s: (-s["side_size"], s["family"]))
        merges.append({
            "distance": round(dist, 6),
            "above_cut": bool(dist >= cut - 1e-9),
            "left": pair[0],
            "right": pair[1],
        })
    merges.sort(key=lambda m: (m["distance"], m["left"]["family"], m["right"]["family"]))

    fate_order = {"peeled_clean": 0, "peeled_with_neighbors": 1, "split": 2, "swallowed": 3}
    family_rows.sort(key=lambda r: (fate_order[r["fate"]], r["in_bulk_share"], -r["n"], r["family"]))
    fates = {name: [r["family"] for r in family_rows if r["fate"] == name] for name in fate_order}
    if sum(r["in_bulk"] for r in family_rows) != bulk["size"]:
        raise RuntimeError("family bulk counts do not add up to the bulk cluster")
    if sum(c["size"] for c in clusters) != n:
        raise RuntimeError("cluster sizes do not add up to the sample")

    wild_out = (families == "wildcard") & (ag_labels != bulk_id)
    nl_else = np.zeros(n, dtype=bool)
    for cid, c in zip(ag_ids, clusters):
        if c["is_bulk"] or c["rank"] in pure_non_latin_ranks:
            continue
        nl_else |= (families == "non_latin") & (ag_labels == cid)
    qser = pd.Series(queries)
    checks = {
        "wildcard_outside_bulk": int(wild_out.sum()),
        "wildcard_outside_bulk_with_site": int(qser[wild_out].str.contains("site:", regex=False).sum()),
        "non_latin_elsewhere": int(nl_else.sum()),
        "non_latin_elsewhere_with_actor": int(qser[nl_else].str.contains("actor:", regex=False).sum()),
    }

    return {
        "run": "word_rep_k20",
        "recipe": "word",
        "text": "entities replaced",
        "linkage": "average",
        "distance": "cosine",
        "k": k,
        "n": n,
        "seed": SEED,
        "cut_distance": round(cut, 6),
        "n_families": n_fam,
        "thresholds": {
            "swallowed_min_bulk_share": INSIGHT_SWALLOWED,
            "peeled_max_bulk_share": INSIGHT_PEELED,
            "clean_min_cluster_purity": INSIGHT_CLEAN_PURITY,
            "clean_min_family_share": INSIGHT_CLEAN_SHARE,
            "pure_branch_min_purity": INSIGHT_PURE,
            "pure_branch_min_count": 8,
            "merge_min_side_size": INSIGHT_MERGE_SIZE,
            "merge_min_side_purity": INSIGHT_MERGE_PURITY,
            "splinter_max_size": INSIGHT_SPLINTER,
            "kmeans_recovered_min_pure_share": INSIGHT_KM_SHARE,
            "kmeans_recovered_min_purity": INSIGHT_KM_PURITY,
        },
        "definitions": {
            "bulk": "The agglomerative cluster with the most sample rows at the K cut.",
            "purity": "Share of a cluster belonging to its most common hidden family.",
            "fate": "Swallowed: at least 90% of the family is in the bulk. Peeled: at most 15% is. Split: in between. A peel is clean when the cluster holding the family is at least 90% that family and holds at least 80% of the family.",
            "pure_branch": "The largest linkage node that is at least 80% this family and holds at least 8 of its rows. formed_at is the earliest height at which a node that pure already holds half the family (null if that never happens). joins_at is the next merge, the one that drops the fullest pure node below 80%.",
            "merge": "A merge whose two sides each hold at least 20 rows and are each at least 70% one family, and those families differ.",
            "kmeans_recovered": "At least 80% of the family sits in K-means clusters that are at least 80% that family. K-means here is the published model, restricted to this sample.",
            "script": "For non-English queries only. Arabic, Cyrillic, then CJK, by Unicode block; Latin if none of those characters occur. Latin here is the generator's Spanish, Portuguese and German lists.",
        },
        "bulk": bulk,
        "clusters": clusters,
        "splinters": {
            "max_size": INSIGHT_SPLINTER,
            "n_clusters": len(splinters),
            "n_searches": int(sum(c["size"] for c in splinters)),
            "top_families": [{"family": f, "count": int(c)} for f, c in splinter_top[:4]],
        },
        "fates": fates,
        "families": family_rows,
        "merges": merges,
        "non_latin_by_script": [script_rows[s] for s in script_names if script_rows[s]["n"]],
        "checks": checks,
    }


def run_hierarchical(df: pd.DataFrame, matrices: dict, lab: dict, full_metrics: pd.DataFrame) -> dict:
    """Fit agglomerative clustering on one stratified sample and write results/hierarchical_*."""
    fam = df.generator_family.to_numpy()
    idx = stratified_indices(fam, HIER_SAMPLE_N, SEED)
    fam_s = fam[idx]
    sil_pos = np.random.default_rng(SEED).choice(HIER_SAMPLE_N, size=HIER_SIL_N, replace=False)
    published_nmi = dict(zip(full_metrics["run"], full_metrics["nmi_vs_generator_family"]))
    sample_counts = {str(k): int(v) for k, v in zip(*np.unique(fam_s, return_counts=True))}
    log(f"hierarchical sample {HIER_SAMPLE_N:,} of {len(df):,} (seed {SEED}), stratified over {len(sample_counts)} families")

    by_matrix: dict[str, list] = {}
    for spec in HIER_RUNS:
        by_matrix.setdefault(spec[1], []).append(spec)

    scored: dict[str, dict] = {}
    size_rows: list[dict] = []
    label_frame = {
        "query_id": df.iloc[idx]["query_id"].to_numpy(),
        "generator_family": fam_s,
    }
    inversions: dict[str, int] = {}
    dendro = None
    insights = None

    for key, specs in by_matrix.items():
        t1 = time.time()
        Xs = matrices[key][idx]
        Z = _cosine_average_linkage(Xs)
        inv = int(np.sum(np.diff(Z[:, 2]) < -1e-8))
        inversions[key] = inv
        log(f"linkage {key}: {time.time() - t1:.1f}s, shape {Xs.shape[1]:,} features, inversions {inv}")
        # One cosine matrix for every silhouette on this recipe (both methods, every K).
        sil_D = squareform(_cosine_condensed(Xs[sil_pos]), checks=False)
        for run, _key, k, recipe, text in specs:
            ag = fcluster(Z, t=k, criterion="maxclust").astype(int)
            found = int(len(np.unique(ag)))
            if found != k:
                raise RuntimeError(f"{run}: average linkage returned {found} clusters, requested {k}")
            km = np.asarray(lab[run])[idx]
            sil_km = float(silhouette_score(sil_D, km[sil_pos], metric="precomputed"))
            sil_ag = float(silhouette_score(sil_D, ag[sil_pos], metric="precomputed"))
            ari_m = float(adjusted_rand_score(km, ag))
            nmi_m = float(normalized_mutual_info_score(km, ag))
            rows_m = {}
            for method, labels, sil in (("kmeans", km, sil_km), ("agglomerative", ag, sil_ag)):
                st = _size_stats(labels)
                rows_m[method] = {
                    "run": run, "recipe": recipe, "text": text, "k": k, "method": method,
                    "n_sample": HIER_SAMPLE_N, "sample_seed": SEED, "features": int(Xs.shape[1]),
                    "nmi_vs_generator_family": round(float(normalized_mutual_info_score(fam_s, labels)), 4),
                    "ari_vs_generator_family": round(float(adjusted_rand_score(fam_s, labels)), 4),
                    "purity_vs_generator_family": round(family_purity(fam_s, labels), 4),
                    "silhouette_cosine": round(sil, 4),
                    "silhouette_n": HIER_SIL_N, "silhouette_seed": SEED,
                    "ari_vs_kmeans": None if method == "kmeans" else round(ari_m, 4),
                    "nmi_vs_kmeans": None if method == "kmeans" else round(nmi_m, 4),
                    **st,
                    "published_kmeans_full_log_nmi": round(float(published_nmi[run]), 4),
                }
                sizes = np.bincount(np.asarray(labels, dtype=int))
                sizes = np.sort(sizes[sizes > 0])[::-1]
                for rank, sz in enumerate(sizes, start=1):
                    size_rows.append({
                        "run": run, "method": method, "rank": rank,
                        "size": int(sz), "share": round(float(sz / HIER_SAMPLE_N), 4),
                    })
            scored[run] = rows_m
            label_frame[f"{run}_kmeans"] = km.astype(int)
            label_frame[f"{run}_agglomerative"] = ag.astype(int)
            log(f"  {run}: kmeans NMI {rows_m['kmeans']['nmi_vs_generator_family']:.4f}  "
                f"agglomerative NMI {rows_m['agglomerative']['nmi_vs_generator_family']:.4f}  "
                f"ARI between them {ari_m:.4f}")
        if key == "word_rep":
            dendro = _dendrogram_payload(Z, HIER_SAMPLE_N, 20)
            insights = _domain_insights(
                Z,
                fam_s,
                label_frame["word_rep_k20_agglomerative"],
                label_frame["word_rep_k20_kmeans"],
                df.iloc[idx]["search_query"].to_numpy(),
                20,
            )
        del Xs, Z, sil_D
        gc.collect()

    if dendro is None or insights is None:
        raise RuntimeError("missing the word-recipe dendrogram or the family reading")

    order_rows = []
    for run, _key, _k, _recipe, _text in HIER_RUNS:
        order_rows.append(scored[run]["kmeans"])
        order_rows.append(scored[run]["agglomerative"])
    comp_df = pd.DataFrame(order_rows)
    comp_df.to_csv(RES / "hierarchical_comparison.csv", index=False)
    pd.DataFrame(size_rows).to_csv(RES / "hierarchical_sizes.csv", index=False)
    pd.DataFrame(label_frame).to_csv(RES / "hierarchical_sample_labels.csv", index=False)
    (RES / "hierarchical_dendrogram.json").write_text(json.dumps(dendro, indent=1), encoding="utf-8")
    (RES / "hierarchical_insights.json").write_text(json.dumps(insights, indent=1, ensure_ascii=False), encoding="utf-8")

    meta = {
        "method": "agglomerative",
        "linkage": "average",
        "distance": "cosine",
        "features": "The same TF-IDF matrix as the matching K-means run (word or character recipe, raw text or entities replaced). TfidfVectorizer L2-normalises rows, so cosine distance matches the geometry K-means sees.",
        "why_not_the_full_log": "Average linkage needs a pairwise distance matrix. On 51,901 rows that matrix is about 10.8 GB, so the tree is fit on a stratified sample. K-means was fit on every row; its scores here are restricted to the same sample.",
        "why_average_linkage": "Ward linkage pulls clusters toward equal size. The generator's families are far from equal, so average linkage is the comparison that does not impose that shape.",
        "purity_definition": "Share of sample rows whose cluster's most common hidden family is that row's family.",
        "silhouette_definition": "Mean silhouette with cosine distance. Computed on a subset of the clustering sample because the full pairwise silhouette is large; both methods use the same subset.",
        "sample": {
            "n": HIER_SAMPLE_N,
            "population": int(len(df)),
            "seed": SEED,
            "stratified_by": "generator_family",
            "family_counts": sample_counts,
        },
        "silhouette": {"metric": "cosine", "n": HIER_SIL_N, "seed": SEED, "drawn_from": "the clustering sample"},
        "dendrogram": {
            "run": "word_rep_k20",
            "truncate_mode": "lastp",
            "p": HIER_DENDRO_P,
            "cut_k": 20,
            "cut_distance": dendro["cut_distance"],
            "n_leaves": dendro["n_leaves"],
        },
        "domain_insights_file": "hierarchical_insights.json",
        "linkage_inversions": inversions,
        "runs": order_rows,
    }
    (RES / "hierarchical_comparison.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log("hierarchical comparison written")
    return {
        "sample_n": HIER_SAMPLE_N,
        "sample_seed": SEED,
        "linkage": "average",
        "distance": "cosine",
        "headline_run": "word_rep_k20",
        "headline_kmeans_nmi": scored["word_rep_k20"]["kmeans"]["nmi_vs_generator_family"],
        "headline_agglomerative_nmi": scored["word_rep_k20"]["agglomerative"]["nmi_vs_generator_family"],
        "headline_ari_between": scored["word_rep_k20"]["agglomerative"]["ari_vs_kmeans"],
    }


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "queries_synthetic.csv", keep_default_na=False)
    N = len(df)
    q = df.search_query
    log(f"{N:,} queries, {df.org_id.nunique()} orgs, {df.analyst_id.nunique()} analysts")

    # ---------------------------------------------------------- 1. EDA
    df["q_length"] = q.str.len()
    ops = {"site:": q.str.contains("site:", regex=False), "credentials:": q.str.contains("credentials:", regex=False),
           "actor:": q.str.contains("actor:", regex=False), "tags:": q.str.contains("tags:", regex=False)}
    free = ~(ops["site:"] | ops["credentials:"] | ops["actor:"] | ops["tags:"])
    df["no_result"] = (df.response_size_b < 50).astype(int)
    df["is_wildcard"] = (q.str.strip() == "*").astype(int)
    bools = {"AND": q.str.contains(" AND "), "OR": q.str.contains(" OR "), "NOT": q.str.contains(" NOT "),
             "quoted phrase": q.str.contains('"'), "wildcard *": q.str.contains("*", regex=False)}
    operator_rows = [{"feature": k, "share_pct": round(100 * v.mean(), 2)} for k, v in ops.items()]
    operator_rows.append({"feature": "free text (none of the four)", "share_pct": round(100 * free.mean(), 2)})
    operator_rows += [{"feature": f"uses {k}", "share_pct": round(100 * v.mean(), 2)} for k, v in bools.items()]
    pd.DataFrame(operator_rows).to_csv(RES / "eda_operators.csv", index=False)

    edges = np.arange(1, 103, 2)  # 2-character bins up to 100, then a coarse tail
    h, _ = np.histogram(df.q_length, bins=edges)
    pd.DataFrame({"from_chars": edges[:-1], "to_chars": edges[1:] - 1, "queries": h}).to_csv(RES / "eda_length_hist.csv", index=False)
    tail_edges = [101, 251, 501, 1001, 2003]
    th, _ = np.histogram(df.q_length, bins=tail_edges)
    pd.DataFrame({"from_chars": tail_edges[:-1], "to_chars": [e - 1 for e in tail_edges[1:]], "queries": th, "share_pct": (100 * th / N).round(2)}).to_csv(RES / "eda_length_tail.csv", index=False)
    redges = np.array(REAL["response_nonempty_hist"]["edges_bytes"], float)
    rh, _ = np.histogram(df.response_size_b[df.response_size_b >= 50], bins=redges)
    pd.DataFrame({"from_bytes": redges[:-1], "to_bytes": redges[1:], "synthetic": rh, "original_log": REAL["response_nonempty_hist"]["counts"]}).to_csv(RES / "eda_response_hist.csv", index=False)

    org_vol = df.groupby("org_id").size()
    user_vol = df.groupby("analyst_id").size()
    stats = {
        "n_queries": N, "n_orgs": int(org_vol.size), "n_users": int(user_vol.size),
        "length": {"p25": float(df.q_length.quantile(.25)), "median": float(df.q_length.median()), "p75": float(df.q_length.quantile(.75)),
                   "mean": round(float(df.q_length.mean()), 2), "std": round(float(df.q_length.std()), 1), "max": int(df.q_length.max())},
        "operator_share_pct": {"tags": round(100 * ops["tags:"].mean(), 1), "actor": round(100 * ops["actor:"].mean(), 1),
                               "site": round(100 * ops["site:"].mean(), 1), "credentials": round(100 * ops["credentials:"].mean(), 1),
                               "free_text": round(100 * free.mean(), 1)},
        "empty_share": round(float(df.no_result.mean()), 4),
        "corr_length_vs_response_size": round(float(np.corrcoef(df.q_length, df.response_size_b)[0, 1]), 3),
        "org_top1_share": round(float(org_vol.max() / N), 4), "org_top10_share": round(float(org_vol.nlargest(10).sum() / N), 4),
        "org_orgs_for_half": int(np.searchsorted(org_vol.sort_values(ascending=False).cumsum().values / N, .5)) + 1,
        "org_gini": round(gini(org_vol), 3), "org_median_queries": float(org_vol.median()),
        "user_top1_share": round(float(user_vol.max() / N), 4), "user_top10_share": round(float(user_vol.nlargest(10).sum() / N), 4),
        "user_gini": round(gini(user_vol), 3), "users_with_5_or_fewer": int((user_vol <= 5).sum()),
        "org_lorenz": lorenz(org_vol), "user_lorenz": lorenz(user_vol),
    }

    # ---------------------------------------------------------- 2. entity replacement
    counts = {"COUNTRY_NAME": 0, "IP_ADDRESS": 0, "SOME_NUMBER": 0, "EMAIL_NAME": 0, "DOMAIN_NAME": 0}
    df["covered"] = [cover(t, counts) for t in q]
    has = {k: df.covered.str.contains(k, regex=False) for k in counts}
    entity_rows = [{"placeholder": k, "replacements": v, "queries_touched": int(has[k].sum()), "share_of_queries_pct": round(100 * has[k].mean(), 2)} for k, v in counts.items()]
    any_ent = np.logical_or.reduce(list(has.values()))
    entity_rows.append({"placeholder": "any of the five", "replacements": sum(counts.values()), "queries_touched": int(any_ent.sum()), "share_of_queries_pct": round(100 * any_ent.mean(), 2)})
    pd.DataFrame(entity_rows).to_csv(RES / "entity_replacement.csv", index=False)
    log("entity replacement done")

    # ---------------------------------------------------------- 3. features
    vw_raw, vw_rep = vec_word().fit(q, df.analyst_id), vec_word().fit(df.covered, df.analyst_id)
    Xw_raw = vw_raw.transform(q); Xw_rep = vw_rep.transform(df.covered)
    vc_raw, vc_rep = vec_char().fit(q), vec_char().fit(df.covered)
    Xc_raw, Xc_rep = vc_raw.transform(q), vc_rep.transform(df.covered)
    log(f"features: word raw {Xw_raw.shape[1]:,}, word replaced {Xw_rep.shape[1]:,}, char raw {Xc_raw.shape[1]:,}, char replaced {Xc_rep.shape[1]:,}")
    fam = df.generator_family.values

    # ---------------------------------------------------------- 4. K-Means
    fits = {}
    for name, X, k in [("word_raw_k10", Xw_raw, 10), ("word_raw_k20", Xw_raw, 20), ("word_raw_k50", Xw_raw, 50), ("word_rep_k20", Xw_rep, 20),
                       ("char_raw_k10", Xc_raw, 10), ("char_raw_k50", Xc_raw, 50), ("char_rep_k20", Xc_rep, 20)]:
        fits[name] = km(X, k)
        log(f"kmeans {name}: inertia {fits[name].inertia_:,.0f}")
    lab = {k: v.labels_ for k, v in fits.items()}
    rng = np.random.default_rng(SEED)
    sil_idx = rng.choice(N, 6000, replace=False)

    def sil(X, labels):
        return float(silhouette_score(X[sil_idx], labels[sil_idx], metric="cosine"))

    comp = []
    for name, X, k in [("word_raw_k20", Xw_raw, 20), ("word_rep_k20", Xw_rep, 20), ("char_raw_k50", Xc_raw, 50), ("char_rep_k20", Xc_rep, 20), ("word_raw_k50", Xw_raw, 50)]:
        L = lab[name]
        wp_o, mp_o = purity(L, df.org_id.values)
        wp_u, mp_u = purity(L, df.analyst_id.values)
        comp.append({"run": name, "recipe": name.split("_")[0], "text": {"raw": "raw", "rep": "entities replaced"}[name.split("_")[1]], "k": k,
                     "features": X.shape[1], "nmi_vs_generator_family": round(normalized_mutual_info_score(fam, L), 4),
                     "ari_vs_generator_family": round(adjusted_rand_score(fam, L), 4), "silhouette_cosine": round(sil(X, L), 4),
                     "org_purity_weighted": round(wp_o, 3), "org_purity_median": round(mp_o, 3),
                     "analyst_purity_weighted": round(wp_u, 3), "analyst_purity_median": round(mp_u, 3),
                     "inertia": round(float(fits[name].inertia_), 1)})
    comp = pd.DataFrame(comp)
    comp.to_csv(RES / "recipe_comparison.csv", index=False)
    pair = {"ari_word_raw_vs_word_rep_k20": round(adjusted_rand_score(lab["word_raw_k20"], lab["word_rep_k20"]), 3),
            "ari_char_rep_vs_word_rep_k20": round(adjusted_rand_score(lab["char_rep_k20"], lab["word_rep_k20"]), 3)}
    log("comparison done " + json.dumps(pair))

    # elbow K=2..59 (single init, as in the notebook's commented-out loop)
    elbow = []
    for k in range(2, 60):
        elbow.append({"k": k, "word_replaced": round(float(KMeans(k, n_init=1, max_iter=100, random_state=SEED).fit(Xw_rep).inertia_), 2),
                      "char_raw": round(float(KMeans(k, n_init=1, max_iter=100, random_state=SEED).fit(Xc_raw).inertia_), 2)})
    pd.DataFrame(elbow).to_csv(RES / "elbow.csv", index=False)
    log("elbow done")

    # ---------------------------------------------------------- 5. main model = word recipe, entities replaced, K=20
    L = lab["word_rep_k20"]
    df["cluster"] = L
    terms = np.array(vw_rep.get_feature_names_out())
    glob = np.asarray(Xw_rep.mean(axis=0)).ravel()
    rows, top_rows = [], []
    for c in range(20):
        m = L == c
        cen = np.asarray(Xw_rep[m].mean(axis=0)).ravel()
        lift = cen - glob
        order = np.argsort(-lift)[:10]
        order = order[lift[order] >= max(0.002, 0.08 * lift[order[0]])]  # only terms that really characterise the cluster
        for rank, j in enumerate(order, 1):
            top_rows.append({"cluster": c, "rank": rank, "term": terms[j], "display": pretty(terms[j]), "centroid_weight": round(float(cen[j]), 4), "lift_vs_all": round(float(lift[j]), 4)})
        fam_share = pd.Series(fam[m]).value_counts(normalize=True)
        sub = df[m]
        sample = sub.drop_duplicates("search_query").sample(min(3, sub.search_query.nunique()), random_state=SEED).search_query.str.slice(0, 110).tolist()
        rows.append({"cluster": c, "size": int(m.sum()), "share_pct": round(100 * m.mean(), 2), "dominant_family": fam_share.index[0],
                     "dominant_family_share_pct": round(100 * fam_share.iloc[0], 1), "second_family": fam_share.index[1] if len(fam_share) > 1 else "",
                     "second_family_share_pct": round(100 * fam_share.iloc[1], 1) if len(fam_share) > 1 else 0.0,
                     "third_family": fam_share.index[2] if len(fam_share) > 2 else "", "third_family_share_pct": round(100 * fam_share.iloc[2], 1) if len(fam_share) > 2 else 0.0,
                     "orgs": int(sub.org_id.nunique()), "analysts": int(sub.analyst_id.nunique()),
                     "top_org_share_pct": round(100 * sub.org_id.value_counts(normalize=True).iloc[0], 1),
                     "empty_pct": round(100 * sub.no_result.mean(), 1), "median_length": float(sub.q_length.median()),
                     "top_terms": " · ".join(pretty(t) for t in terms[order[:8]]), "samples": " ¦ ".join(sample)})
    cs = pd.DataFrame(rows)
    # readable theme names: the family that dominates; repeated families get (a), (b), ...
    base = cs.dominant_family.map(lambda f: FAMILIES[f][1])
    seen: dict[str, int] = {}
    names = []
    for b_, f_ in zip(base, cs.dominant_family):
        dup = (cs.dominant_family == f_).sum()
        i = seen.get(f_, 0); seen[f_] = i + 1
        names.append(b_ if dup == 1 else f"{b_} ({chr(97 + i)})")
    cs["theme"] = names
    # a cluster no single family reaches half of is a grab-bag: say so and name its two biggest ingredients
    for c_i, row in cs.iterrows():
        if row.dominant_family_share_pct < 50:
            parts = [SHORT[row.dominant_family], SHORT[row.second_family]] + ([SHORT[row.third_family]] if row.third_family_share_pct >= 10 else [])
            cs.at[c_i, "theme"] = "Mixed: " + " + ".join(parts)
    names = list(cs.theme)
    # repeated families get their two most characteristic plain words instead of (a), (b), ...
    tt = pd.DataFrame(top_rows)
    plain = lambda t: t in PLAIN_WORDS
    lift_of = {(r.cluster, r.term): r.lift_vs_all for r in tt.itertuples()}
    for c_i, row in cs.iterrows():
        if row.dominant_family_share_pct >= 50 and (cs[cs.dominant_family_share_pct >= 50].dominant_family == row.dominant_family).sum() > 1:
            words = [t for t in tt[tt.cluster == row.cluster].sort_values("rank").term if plain(t) and lift_of[(row.cluster, t)] >= 0.02][:2]
            cs.at[c_i, "theme"] = f"{FAMILIES[row.dominant_family][1]} · {', '.join(words)}" if words else f"{FAMILIES[row.dominant_family][1]} · median {row.median_length:.0f} chars"
    cs = cs.sort_values("size", ascending=False).reset_index(drop=True)
    dup_seen: dict[str, int] = {}
    for c_i, t_ in cs.theme.items():  # keep names unique
        k_ = dup_seen.get(t_, 0); dup_seen[t_] = k_ + 1
        if k_:
            cs.at[c_i, "theme"] = f"{t_} ({chr(97 + k_)})"
    cs["rank"] = np.arange(1, 21)
    cs.to_csv(RES / "cluster_summary.csv", index=False)
    pd.DataFrame(top_rows).to_csv(RES / "top_terms.csv", index=False)
    theme_of = dict(zip(cs.cluster, cs.theme))
    df["theme"] = df.cluster.map(theme_of)
    log("cluster summary done")

    # family x cluster confusion (how well did the unsupervised clusters recover the generator?)
    pd.crosstab(df.generator_family, df.cluster).to_csv(RES / "family_by_cluster.csv")

    # org type x cluster
    ot = pd.crosstab(df.org_type, df.cluster, normalize="index").mul(100).round(2)
    ot = ot[cs.cluster.tolist()]
    ot.columns = [theme_of[c] for c in ot.columns]
    ot.to_csv(RES / "orgtype_by_cluster.csv")
    otn = df.groupby("org_type").agg(orgs=("org_id", "nunique"), analysts=("analyst_id", "nunique"), queries=("query_id", "count")).reset_index()
    otn.to_csv(RES / "org_types.csv", index=False)

    # ---------------------------------------------------------- analyst profiles + archetypes
    prof = pd.crosstab(df.analyst_id, df.cluster, normalize="index")[cs.cluster.tolist()]
    n_by = df.groupby("analyst_id").size()
    keep = n_by[n_by >= 20].index
    P = prof.loc[keep]
    H = np.sqrt(P.values)  # Hellinger: distances between share vectors
    ak = KMeans(8, n_init=10, random_state=SEED).fit(H)
    short = {"wildcard": "Wildcard browser", "credentials": "Credential hunter", "site_keyword": "Source diver", "actor": "Actor tracker", "tags": "Tag browser",
             "domain": "Domain sweeper", "brand": "Brand checker", "person": "People finder", "email_handle": "Handle chaser", "not_filter": "Careful excluder",
             "topical": "Topic watcher", "number": "ID checker", "hash_list": "Indicator matcher", "ip_list": "Indicator matcher", "entity_list": "List pasting auditor",
             "date_range": "Timeline builder", "boolean_mix": "Boolean tinkerer", "market_or": "Marketplace scout", "non_latin": "Multilingual scout"}
    fam_of_theme = dict(zip(cs.theme, cs.dominant_family))
    arche, used = {}, set()
    cen = pd.DataFrame(ak.cluster_centers_ ** 2, columns=[theme_of[c] for c in prof.columns])
    overall = P.mean().values
    overall.setflags(write=False)
    clean = [not t.startswith("Mixed") for t in cen.columns]
    for a in range(8):
        lift = (cen.loc[a].values / np.maximum(overall, 1e-9)) * clean * (cen.loc[a].values >= 0.06)
        for j in np.argsort(-lift):
            nm = short[fam_of_theme[cen.columns[j]]]
            if nm not in used:
                used.add(nm); arche[a] = nm; break
    pr = P.copy(); pr.columns = [theme_of[c] for c in pr.columns]
    xy = PCA(2, random_state=SEED).fit_transform(H)
    org_of = df.drop_duplicates("analyst_id").set_index("analyst_id")
    out = pd.DataFrame({"analyst_id": keep, "org_id": org_of.loc[keep, "org_id"].values, "org_type": org_of.loc[keep, "org_type"].values,
                        "queries": n_by.loc[keep].values, "archetype": [arche[a] for a in ak.labels_], "x": xy[:, 0].round(4), "y": xy[:, 1].round(4)})
    out["top_theme"] = pr.idxmax(axis=1).values
    out["top_theme_share_pct"] = (100 * pr.max(axis=1)).round(1).values
    out["second_theme"] = [row.sort_values(ascending=False).index[1] for _, row in pr.iterrows()]
    out["second_theme_share_pct"] = [round(100 * row.sort_values(ascending=False).iloc[1], 1) for _, row in pr.iterrows()]
    out["entropy_bits"] = (-(P.values * np.log2(np.where(P.values > 0, P.values, 1))).sum(axis=1)).round(3)
    out.to_csv(RES / "analyst_profiles.csv", index=False)
    arc = pd.DataFrame(cen); arc.insert(0, "archetype", [arche[a] for a in range(8)]); arc.insert(1, "analysts", np.bincount(ak.labels_, minlength=8))
    arc.iloc[:, 2:] = (arc.iloc[:, 2:] * 100).round(2)
    arc.to_csv(RES / "archetypes.csv", index=False)
    stats["analyst_median_top_theme_share_pct"] = float(out.top_theme_share_pct.median())
    stats["analysts_profiled"] = int(len(keep))

    # org-level wildcard habit
    ow = df.groupby("org_id").agg(queries=("query_id", "count"), wildcard_pct=("is_wildcard", lambda s: round(100 * s.mean(), 2)), empty_pct=("no_result", lambda s: round(100 * s.mean(), 2)),
                                  org_type=("org_type", "first")).reset_index()
    ow.to_csv(RES / "org_wildcard.csv", index=False)

    # empty-result rate by theme is in cluster_summary; by generator family for the README
    df.groupby("generator_family").agg(queries=("query_id", "count"), empty_pct=("no_result", lambda s: round(100 * s.mean(), 1)),
                                       median_length=("q_length", "median")).reset_index().to_csv(RES / "family_stats.csv", index=False)

    # ---------------------------------------------------------- 2-D map: SVD(50) -> t-SNE on distinct queries
    uniq = df.drop_duplicates("search_query")
    per = max(1, 7000 // 20)
    samp = uniq.groupby("cluster", group_keys=False).apply(lambda g: g.sample(min(len(g), per), random_state=SEED))
    svd = TruncatedSVD(50, random_state=SEED)
    Z = svd.fit_transform(Xw_rep)
    Z2 = TruncatedSVD(2, random_state=SEED).fit_transform(Xw_rep)
    idx = samp.index.values
    ts = TSNE(2, perplexity=40, init="pca", learning_rate="auto", random_state=SEED).fit_transform(Z[idx] / np.linalg.norm(Z[idx], axis=1, keepdims=True).clip(1e-9))
    mp = pd.DataFrame({"query_id": df.loc[idx, "query_id"].values, "x": ts[:, 0].round(3), "y": ts[:, 1].round(3), "svd1": Z2[idx, 0].round(4), "svd2": Z2[idx, 1].round(4),
                       "cluster": df.loc[idx, "cluster"].values, "theme": df.loc[idx, "theme"].values, "query": df.loc[idx, "search_query"].str.slice(0, 90).values})
    mp.to_csv(RES / "map_sample.csv", index=False)
    stats["svd50_explained_variance"] = round(float(svd.explained_variance_ratio_.sum()), 3)
    log("map done")

    # ---------------------------------------------------------- calibration check: original vs synthetic
    sizes_char20 = np.sort(np.bincount(lab["char_rep_k20"], minlength=20))[::-1]
    stats["char_rep_k20_cluster_sizes_sorted"] = [int(x) for x in sizes_char20]
    stats["char_rep_k20_orgs_per_cluster_sorted_by_size"] = [int(df[lab["char_rep_k20"] == c].org_id.nunique()) for c in np.argsort(-np.bincount(lab["char_rep_k20"], minlength=20))]
    stats["recipe_nmi"] = {r.run: r.nmi_vs_generator_family for r in comp.itertuples()}
    stats["pairwise"] = pair
    stats["features"] = {"word_raw": int(Xw_raw.shape[1]), "word_replaced": int(Xw_rep.shape[1]), "char_raw": int(Xc_raw.shape[1]), "char_replaced": int(Xc_rep.shape[1]),
                         "distinct_tokens_raw": vw_raw.vocab_size, "distinct_tokens_replaced": vw_rep.vocab_size}
    r20 = comp.set_index("run")
    cal = [
        ("queries", REAL["n_queries"], N, ""),
        ("organisations", REAL["n_orgs"], stats["n_orgs"], ""),
        ("analysts", REAL["n_users"], stats["n_users"], ""),
        ("query length, 25th percentile (chars)", REAL["query_length_chars"]["p25"], stats["length"]["p25"], ""),
        ("query length, median (chars)", REAL["query_length_chars"]["median"], stats["length"]["median"], ""),
        ("query length, 75th percentile (chars)", REAL["query_length_chars"]["p75"], stats["length"]["p75"], ""),
        ("query length, mean (chars)", REAL["query_length_chars"]["mean"], stats["length"]["mean"], "approximate: a heavy tail is hard to match"),
        ("query length, std (chars)", REAL["query_length_chars"]["std"], stats["length"]["std"], ""),
        ("query length, max (chars)", REAL["query_length_chars"]["max"], stats["length"]["max"], ""),
        ("uses site: (%)", REAL["operator_share_pct"]["site"], stats["operator_share_pct"]["site"], ""),
        ("uses credentials: (%)", REAL["operator_share_pct"]["credentials"], stats["operator_share_pct"]["credentials"], ""),
        ("uses actor: (%)", REAL["operator_share_pct"]["actor"], stats["operator_share_pct"]["actor"], ""),
        ("uses tags: (%)", REAL["operator_share_pct"]["tags"], stats["operator_share_pct"]["tags"], ""),
        ("free text (%)", REAL["operator_share_pct"]["free_text"], stats["operator_share_pct"]["free_text"], ""),
        ("empty-result share (response < 50 bytes)", round(100 * REAL["empty_share"], 1), round(100 * stats["empty_share"], 1), ""),
        ("correlation, length vs response size", REAL["corr_length_vs_response_size"], stats["corr_length_vs_response_size"], ""),
        ("busiest organisation, share of queries (%)", round(100 * REAL["org_top1_share"], 1), round(100 * stats["org_top1_share"], 1), ""),
        ("top-10 organisations, share of queries (%)", round(100 * REAL["org_top10_share"], 1), round(100 * stats["org_top10_share"], 1), ""),
        ("organisations that write half the queries", REAL["org_orgs_for_half"], stats["org_orgs_for_half"], ""),
        ("organisation Gini", REAL["org_gini"], stats["org_gini"], ""),
        ("analyst Gini", REAL["user_gini"], stats["user_gini"], ""),
        ("top-10 analysts, share of queries (%)", round(100 * REAL["user_top10_share"], 1), round(100 * stats["user_top10_share"], 1), ""),
        ("analysts with 5 or fewer queries", REAL["users_with_5_or_fewer"], stats["users_with_5_or_fewer"], ""),
        ("char recipe, K=20, entities replaced: biggest cluster (%)", round(100 * REAL["kmeans20_cluster_sizes"][6] / REAL["n_queries"], 1), round(100 * sizes_char20[0] / N, 1), "check, not a target"),
        ("char recipe, K=20: org purity (weighted)", REAL["org_cluster20_purity_weighted"], r20.loc["char_rep_k20", "org_purity_weighted"], "tuned by hand"),
        ("char recipe, K=50: analyst purity (weighted)", REAL["user_cluster50_purity_weighted"], r20.loc["char_raw_k50", "analyst_purity_weighted"], "tuned by hand"),
        ("char recipe, K=50: analyst purity (median)", REAL["user_cluster50_purity_median"], r20.loc["char_raw_k50", "analyst_purity_median"], "tuned by hand"),
    ]
    pd.DataFrame(cal, columns=["statistic", "original_log", "synthetic", "note"]).to_csv(RES / "calibration_check.csv", index=False)
    hier = run_hierarchical(
        df,
        {"word_raw": Xw_raw, "word_rep": Xw_rep, "char_raw": Xc_raw, "char_rep": Xc_rep},
        lab,
        comp,
    )
    stats["hierarchical_sample_n"] = hier["sample_n"]
    stats["hierarchical_sample_seed"] = hier["sample_seed"]
    stats["hierarchical_linkage"] = hier["linkage"]
    stats["hierarchical_distance"] = hier["distance"]
    stats["hierarchical_headline_kmeans_nmi"] = hier["headline_kmeans_nmi"]
    stats["hierarchical_headline_agglomerative_nmi"] = hier["headline_agglomerative_nmi"]
    stats["hierarchical_headline_ari_between"] = hier["headline_ari_between"]
    (RES / "run_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")

    # per-query assignments (no raw text duplicated)
    df[["query_id", "cluster", "theme"]].assign(cluster_word_raw_k20=lab["word_raw_k20"], cluster_char_rep_k20=lab["char_rep_k20"],
                                                cluster_word_raw_k50=lab["word_raw_k50"]).to_csv(RES / "assignments.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
