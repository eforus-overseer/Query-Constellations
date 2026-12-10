<p align="center"><img src="assets/hero.png" alt="" width="100%"></p>

# Query Constellations

**What do analysts actually type into a threat-intelligence search box? K-means on 51,901 searches, rebuilt so it can be shared.**

A search box with no guide rails. 581 analysts at 260 organisations typed about fifty thousand searches into a B2B threat-intelligence platform: a bare `*`, pasted lists of a hundred company names, strings of file hashes, credential look-ups one domain at a time, queries in four scripts. Nobody had read them all. This project groups them with K-means and asks what the groups say about the people typing, and about where the search box fails them: more than one search in four came back empty.

**Interactive version, every chart in Plotly: https://eforus-overseer.github.io/Query-Constellations/**

> **This repository contains no real data.** The original query log is private, so everything here runs on a **synthetic log**: invented queries, invented organisations (`org-001`) and invented analysts (`analyst-001`), produced by [`scripts/generate_data.py`](scripts/generate_data.py) from generic templates and calibrated to *aggregate* statistics measured on the original (counts, quantiles, shares; no names, no query text). The numbers measured on the real log are in [`results/real_aggregates.json`](results/real_aggregates.json) and are labelled “original” wherever they appear. Any resemblance of a synthetic string to a real brand, handle or person is accidental.

## What the original study found

Measured on the real log (51,901 searches over about two months):

- **Traffic is concentrated.** 12 of 260 organisations wrote half of all searches; the busiest wrote 6.8%. 134 of 581 analysts wrote five searches or fewer. Gini 0.78 across organisations, 0.75 across analysts.
- **27.6% of searches returned almost nothing** (a response under 50 bytes). Response size is nearly uncorrelated with query length (0.04).
- **73% of searches use no operator.** `site:` appears in 14%, `credentials:` in 8%, `actor:` in 5%, `tags:` in 1%.
- **Lengths are heavy-tailed.** Median 20 characters, mean 64, longest 2,002: a few pasted lists dominate the mean. Length tracks the number of keywords closely (0.88).
- **K-means found about twenty readable families of query** (K=20 after replacing countries, numbers, e-mails and domains by placeholders). Reading the query nearest each cluster centre showed: credential look-ups for one domain (four of the twenty clusters, 19.6% of searches together), a bare `*` wildcard (5.6%), pasted lists of company names with a source filter, lists of hashes joined by OR, lists of IP addresses, marketplace filters with OR keyword groups, handle look-ups, date-range plus entity, quoted phrases with source exclusions, and multilingual keyword lists with country names.
- **People are consistent, organisations less so.** In the K=50 run, an analyst's single biggest cluster held a median of 38% of their searches (26% weighted by volume). No cluster belonged to one organisation: the biggest organisation inside a cluster supplied 8% to 32% of it.
- **There is no elbow.** Inertia falls smoothly from K=2 to K=59, so the choice of 20 was made for readability.
- **A quirk in the recipe.** The notebook passed raw strings to `TfidfVectorizer(tokenizer=lambda x: x)`, which makes every *character* a feature (it printed 1,016 features, the number of distinct characters). It still found sensible groups, because characters carry syntax: `*`, digits, Arabic script. This repository runs both that recipe and an operator-aware word recipe.
- **The hypothesis in the original deck:** heavy `*` use suggests analysts struggle to narrow a search, so autocomplete or query suggestions in the search bar would help; and because analysts sometimes paste personal data, query logs should be anonymised before anyone studies them.

## What this repository adds

On the synthetic log the same pipeline is rebuilt end to end, and extended:

- an operator-aware **word recipe** (keeps `site:` and `*` as tokens, collapses private entities such as a brand or hash to “a one-off name” / “a hash”, adds a query-length feature),
- an **IP_ADDRESS** placeholder next to the original four,
- **theme labels** for every cluster, **organisation-type × cluster** and **analyst “search personality”** views, a 2-D **map** with the query on hover,
- a **before / after** comparison of entity replacement, scored against the hidden query families that only a synthetic log has,
- a **hierarchical clustering** comparison (average linkage, cosine distance) against K-means at the same K, with a truncated dendrogram,
- a **calibration table** that sets synthetic against the original on every statistic.

[![Original vs synthetic concentration](assets/charts/lorenz.png)](https://eforus-overseer.github.io/Query-Constellations/#lorenz)

[![Map of query clusters](assets/charts/map.png)](https://eforus-overseer.github.io/Query-Constellations/#map)

[![Cluster sizes](assets/charts/sizes.png)](https://eforus-overseer.github.io/Query-Constellations/#sizes)

Highlights of the synthetic run (a demonstration of the method, not a finding about real users):

| Recipe | Text | K | Agreement with hidden families (NMI) | Silhouette (cosine) |
| --- | --- | ---: | ---: | ---: |
| words | raw | 20 | 0.69 | 0.33 |
| **words** | **entities replaced** | **20** | **0.77** | **0.49** |
| characters (original recipe) | raw | 50 | 0.70 | 0.24 |
| characters (original recipe) | entities replaced | 20 | 0.70 | 0.40 |

Full table: [`results/recipe_comparison.csv`](results/recipe_comparison.csv). One random seed; read the gaps as a direction.

## Hierarchical clustering, compared with K-means

Agglomerative clustering, average linkage, cosine distance, on the same TF-IDF recipes, cut at the same K. A pairwise matrix on all 51,901 rows is about 10 GB, so the tree is fit on a stratified sample of 10,000 searches (every hidden family kept in proportion, seed 1). K-means was fit on the full log; both methods are scored on those 10,000 rows. Silhouette is cosine on 6,000 of them, same seed. Purity is the share of the sample whose cluster's majority family is the right one.

| Recipe | Text | K | Method | NMI | ARI | Purity | Silhouette | ARI vs K-means | Largest cluster |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| words | raw | 20 | K-means | 0.691 | 0.446 | 0.640 | 0.313 |  | 22.1% |
| words | raw | 20 | agglomerative | 0.365 | 0.107 | 0.356 | 0.068 | 0.045 | 68.5% |
| words | entities replaced | 20 | K-means | 0.767 | 0.544 | 0.740 | 0.475 |  | 18.7% |
| words | entities replaced | 20 | agglomerative | 0.406 | 0.127 | 0.367 | 0.106 | 0.087 | 66.8% |
| characters | raw | 50 | K-means | 0.698 | 0.359 | 0.842 | 0.231 |  | 6.0% |
| characters | raw | 50 | agglomerative | 0.420 | 0.028 | 0.418 | 0.155 | 0.081 | 56.9% |
| characters | entities replaced | 20 | K-means | 0.701 | 0.456 | 0.698 | 0.397 |  | 12.5% |
| characters | entities replaced | 20 | agglomerative | 0.481 | 0.172 | 0.399 | 0.285 | 0.202 | 43.2% |
| words | raw | 50 | K-means | 0.719 | 0.467 | 0.761 | 0.397 |  | 16.0% |
| words | raw | 50 | agglomerative | 0.489 | 0.171 | 0.448 | 0.115 | 0.118 | 58.7% |

**K-means recovers the hidden families better on every run.** On the headline recipe (words, entities replaced, K=20) it reaches NMI 0.767, ARI 0.544, purity 0.740 and silhouette 0.475. Agglomerative clustering reaches NMI 0.406, ARI 0.127, purity 0.367 and silhouette 0.106. The two partitions agree at ARI 0.087. The same K-means model scores NMI 0.768 on the full log, within 0.001 of its score on the sample.

The gap is the shape of the cut. At K=20 the largest agglomerative cluster holds 66.8% of the sample and the median cluster holds 6 searches; 12 of the 20 hold fewer than 20. Average linkage peels small branches off one bulk, and the families inside that bulk stay mixed. The largest K-means cluster on the same rows holds 18.7%. Cutting at K=50 peels off more small branches and lifts agglomerative NMI (0.489 on raw words, 0.420 on raw characters). It stays behind K-means, and the largest cluster is still more than half the sample. The closest the tree comes is the character recipe with entities replaced at K=20 (NMI 0.481 against 0.701, agreement with K-means ARI 0.202). None of the four trees had a linkage inversion. The merges that define the headline cut all sit between cosine distance 0.94 and 1.00.

K-means is what the map and the theme names use, and it runs on every row. The tree shows the merge order. A distance matrix for the whole log does not fit in memory. Ward linkage on a reduced dense vector would push cuts through the bulk and even the sizes; it would also impose a more equal partition than the families have. Both scores would be lower on real queries.

[![K-means against agglomerative clustering](assets/charts/hierarchical.png)](https://eforus-overseer.github.io/Query-Constellations/#hierarchical)

[![Truncated dendrogram](assets/charts/dendrogram.png)](https://eforus-overseer.github.io/Query-Constellations/#dendrogram)

Full numbers: [`results/hierarchical_comparison.csv`](results/hierarchical_comparison.csv) and [`results/hierarchical_comparison.json`](results/hierarchical_comparison.json). Cluster sizes: [`results/hierarchical_sizes.csv`](results/hierarchical_sizes.csv).

## How the synthetic log is made

[`scripts/generate_data.py`](scripts/generate_data.py) builds 51,901 queries for 260 organisations and 581 analysts:

1. **Organisation volumes** follow the real rank-size profile: the 15 busiest use the real sizes (numbers only), the tail is a fitted power law with the real median.
2. **Organisation types** are generic descriptions (“global consumer-brand protection team”, “mid-size fintech fraud unit”, …). Each leans towards some query families, and each analyst inherits their organisation's habits with their own variation.
3. **Query families** (19 in all) are templates in the style of the original operators: `credentials:domain`, `site:forum_x AND term`, `actor:"handle"`, hash lists joined by OR, pasted entity lists, non-Latin script, and so on. Brands, handles and people are random syllable strings; IP addresses come from documentation and private ranges; e-mail domains end in `.example`.
4. **Response sizes** are sampled from the real quantile curve, with a near-empty spike that matches the real 27.6%.
5. Family shares are rebalanced to calibration targets so the operator shares, length quantiles and empty rate land on the original's.

[`results/calibration_check.csv`](results/calibration_check.csv) puts every statistic next to the original. The least faithful rows are the length mean (56.8 vs 63.6), the 75th length percentile (31 vs 35), and the median analyst's concentration in one cluster (0.27 vs 0.39).

## Method

1. **Entity replacement** (`cluster.py`): countries, IP addresses, numbers, e-mail addresses and domains become `COUNTRY_NAME`, `IP_ADDRESS`, `SOME_NUMBER`, `EMAIL_NAME`, `DOMAIN_NAME`. 39.9% of synthetic searches contain at least one.
2. **Features**: TF-IDF (24,000 features at most) with either the **word recipe** or the original **character recipe**.
3. **K-means** (`random_state=1`): K=10, 20, 50 on raw text, K=20 on replaced text, elbow for K=2..59.
4. **Interpretation**: top terms per cluster (cluster mean minus overall mean), a theme name from the dominant hidden family, organisation-type × cluster shares, and a second K-means on each analyst's cluster profile (Hellinger distance) to find “search personalities”.
5. **Map**: TruncatedSVD(50), then t-SNE on a stratified sample of distinct queries.
6. **Hierarchical comparison**: agglomerative clustering with average linkage and cosine distance, on the same TF-IDF matrices, cut at the same K (20, and 50 where K-means has a run). The pairwise matrix for all 51,901 rows is about 10 GB, so the tree is fit on a stratified sample of 10,000 searches (seed 1). K-means stays fit on the full log; both methods are scored on that sample.

## Limits, said plainly

- Synthetic text is simpler than real text. Real queries have typos, mixed languages in one query and sessions of refinements. Cluster purity and NMI would be lower on real data.
- Cluster names are partly circular: the generator has 19 hidden families, and a cluster is named after the family that dominates it. Clusters below 50% purity are called “Mixed”.
- Which organisation type prefers which family is a *setting of the generator*, not a measurement. Only statistics labelled “original” were measured on real searches.
- The session analysis from the original notebook (re-runs, small edits, filters) is not reproduced. On the original log a re-run with a changed filter returned 49.8% more and 50.2% fewer results.
- The two original-recipe rows in the calibration table (analyst purity) were tuned by hand and are not independent checks.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python scripts/generate_data.py   # data/queries_synthetic.csv       (about 3 s)
python scripts/cluster.py         # results/*.csv, run_stats.json     (about 1 min, plus about 2 min for the hierarchical sample)
python scripts/build_site.py      # docs/index.html + assets/charts   (about 15 s)
python scripts/make_hero.py       # optional: re-pixelize the header image
```

`docs/` is the whole site (Plotly.js is bundled, no CDN). Open `docs/index.html` in a browser. The workflow in `.github/workflows/pages.yml` deploys it to GitHub Pages on every push to `main`.

## Layout

```
scripts/generate_data.py   synthetic log, calibrated to results/real_aggregates.json
scripts/cluster.py         EDA, entity replacement, TF-IDF, K-means, hierarchical comparison, labels, personalities, map
scripts/build_site.py      Plotly charts, docs/index.html, README PNGs
scripts/make_hero.py       pixelized header image
data/queries_synthetic.csv the synthetic log (51,901 rows, hidden family kept for validation only)
results/                   every number and chart input, as CSV/JSON
docs/                      the site
```

## Credits

Header image: “Wooden Card Catalog Furniture” by Mark Buckawicki, [CC0](https://creativecommons.org/publicdomain/zero/1.0/), via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Wooden_Card_Catalog_Furniture.jpg), pixelized. Plotly.js is MIT-licensed and bundled in `docs/`. Chart forms follow [visual-vocabulary-skill](https://github.com/eforus-overseer/visual-vocabulary-skill).
