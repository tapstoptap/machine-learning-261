# T2-01 Survey Note — AG News Dataset & MiniLM Encoder Feasibility

- **Branch / Base Commit:** `quang_T2` at `cd4d766eb417303e618ab1728308df2d07d2eb70` (local only; no branch created, no push)
- **Survey Date:** 2026-11-28 (GMT+7)
- **Scope:** Dataset download & schema verification, training text quality & cleaning rules, MiniLM feasibility (Colab cells provided; not executed locally), and seed-42 sampling stability & input contract.

---

## 1. Download, Schema, Split Counts & Per-Class Counts

### Actual Command Run Locally
Downloaded both public AG News Parquet files using `modules/common/download.py::download()` on the local Windows machine (`Python 3.11.9`, `pandas 2.2.2`, `pyarrow 26.0.1`, `numpy 2.0.0`):

```powershell
$env:PYTHONPATH="."; python C:\Users\Acer\.gemini\antigravity\brain\a0ffcf3e-6c93-4a49-9f89-887279e21fdf\scratch\run_survey.py
```

### Observed Local Results

| Split | URL | File Size | Local Download Time | Shape | Schema |
|---|---|---|---|---|---|
| `train` | `https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/train-00000-of-00001.parquet` | 18,585,438 bytes (17.72 MiB) | 1.306s | `(120000, 2)` | `text: string`, `label: int64` |
| `test` | `https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/test-00000-of-00001.parquet` | 1,234,829 bytes (1.18 MiB) | 0.838s | `(7600, 2)` | `text: string`, `label: int64` |

Per-class counts (perfectly balanced across 4 classes):
- **Train (`120,000`):** `0` (World): `30,000` · `1` (Sports): `30,000` · `2` (Business): `30,000` · `3` (Sci/Tech): `30,000`
- **Test (`7,600`):** `0` (World): `1,900` · `1` (Sports): `1,900` · `2` (Business): `1,900` · `3` (Sci/Tech): `1,900`

### Colab Cell for Fresh-Runtime Verification (Scope 1)
Run this in a fresh Google Colab runtime to record Colab-side download times:

```python
import time
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
import urllib.request, shutil

urls = {
    "train": ("https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/train-00000-of-00001.parquet", "ag_news_train.parquet"),
    "test": ("https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/test-00000-of-00001.parquet", "ag_news_test.parquet"),
}
dest_dir = Path("data/ag_news")
dest_dir.mkdir(parents=True, exist_ok=True)

for split, (url, fname) in urls.items():
    dest = dest_dir / fname
    t0 = time.perf_counter()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        shutil.copyfileobj(resp, f)
    dt = time.perf_counter() - t0
    df = pd.read_parquet(dest)
    print(f"{split}: {dt:.2f}s | {dest.stat().st_size:,} B | shape={df.shape} | schema={pq.read_table(dest).schema.names}")
    print(df["label"].value_counts().sort_index().to_dict())
```

---

## 2. Training Set Text Quality, Artifacts & Proposed Cleaning Rules

### Missing, Blank & Duplicate Rows (`train`, `N = 120,000`)
- Missing (`NaN`): `0`
- Blank (empty or whitespace-only): `0`
- Exact `text` duplicates: `0`
- Exact `(text, label)` duplicates: `0`

### Length & Word Count Distributions (`train`, `N = 120,000`)

| Metric | Min | 5% | 25% | Median (50%) | Mean | 75% | 95% | Max |
|---|---|---|---|---|---|---|---|---|
| **Character length** | 100 | 144 | 196 | 232 | 236.48 | 266 | 343 | 1,012 |
| **Word count** | 8 | 23 | 32 | 37 | 37.85 | 43 | 53 | 177 |

### Top Words (`alpha >= 2`, basic English stopwords removed)
- **Overall top 15:** `reuters` (19,340), `ap` (16,277), `gt` (13,239), `lt` (13,183), `quot` (9,596), `world` (8,634), `company` (7,656), `monday` (7,616), `oil` (7,564), `wednesday` (7,531), `tuesday` (7,455), `thursday` (7,346), `against` (6,900), `friday` (6,870), `inc` (6,853)
  - Note: `gt`, `lt`, and `quot` are in the top 5 overall solely due to unescaped HTML entities (`&gt;`, `&lt;`, `&quot;`)!
- **Class 0 (World):** `iraq` (5,837), `ap` (5,787), `reuters` (5,423), `president` (4,306), `afp` (3,388), `minister` (3,351), `killed` (3,179), `people` (2,873), `government` (2,670), `bush` (2,624)
- **Class 1 (Sports):** `ap` (6,262), `game` (4,281), `season` (3,647), `team` (3,492), `win` (3,491), `no` (3,102), `night` (3,087), `world` (3,014), `last` (2,866), `cup` (2,762)
- **Class 2 (Business):** `reuters` (8,717), `oil` (6,386), `gt` (5,263), `lt` (5,234), `stocks` (4,518), `inc` (4,425), `company` (4,320), `prices` (4,226), `fullquote` (3,626), `percent` (3,453)
- **Class 3 (Sci/Tech):** `microsoft` (5,145), `gt` (4,462), `lt` (4,442), `ap` (3,717), `software` (3,676), `reuters` (3,519), `internet` (3,394), `company` (2,924), `space` (2,646), `quot` (2,635)

### Artifacts by Class (`train`, `N = 120,000`)

| Artifact | Total Rows | World (0) | Sports (1) | Business (2) | Sci/Tech (3) |
|---|---|---|---|---|---|
| Malformed `#39;` | 29,696 | 5,943 | 9,663 | 8,109 | 5,981 |
| HTML entities (`&amp;`, `&quot;`, `&lt;`, `&gt;`, etc.) | 5,243 | 957 | 632 | 2,238 | 1,416 |
| Backslash (`\`) | 13,146 | 1,711 | 925 | 6,642 | 3,868 |
| `(Reuters)` tag | 12,801 | 3,900 | 1,424 | 5,555 | 1,922 |
| `(AP)` tag | 8,290 | 2,931 | 3,099 | 238 | 2,022 |

Additional artifact counts observed across `train`:
- Malformed numeric entities `(?<!&)#\d+;` (occurrences, not rows): `#39;` (44,316), `#36;` (`$`, 1,307), `#151;` (`—`, 750), `#146;` (122), `#147;` (66), `#148;` (66), `#8217;` (28), `#38;` (27).
- Rows containing HTML tags (`<[a-zA-Z/][^>]*>`) **after** `html.unescape()`: `5,241` rows (e.g. `&lt;strong&gt;Opinion&lt;/strong&gt;` -> `<strong>Opinion</strong>`).
- Inline wire prefixes: `AP -` (`7,715` rows), `Reuters -` (`4,225` rows), `AFP -` (`1,956` rows).
- Notice the strong class skew in wire tags: `(Reuters)` is `5,555` in Business vs `1,424` in Sports, whereas `(AP)` is `3,099` in Sports vs `238` in Business.

### Before / After Examples

1. **Malformed `#39;` + backslash (train row 1496, Business)**
   - **Before:** `Mills to pay GM unit \$1 bln for stakes in 9 malls NEW YORK, Aug 17 (Reuters) - Mills Corp. (MLS.N: Quote, Profile, Research) , a real estate investment trust, on Tuesday said it agreed to buy a 50 percent managing stake in nine regional malls from General Motors Corp. #39;s (GM.N: Quote, Profile, Research) ...`
   - **After (with proposed rules):** `Mills to pay GM unit $1 bln for stakes in 9 malls NEW YORK, Aug 17 - Mills Corp. (MLS.N: Quote, Profile, Research) , a real estate investment trust, on Tuesday said it agreed to buy a 50 percent managing stake in nine regional malls from General Motors Corp. 's (GM.N: Quote, Profile, Research) ...`
2. **Escaped HTML tags (train row 186, Sci/Tech)**
   - **Before:** `HP: The Adaptive Enterprise that can't adapt &lt;strong&gt;Opinion&lt;/strong&gt; SAP hardly to blame`
   - **After (unescape + strip HTML tags):** `HP: The Adaptive Enterprise that can't adapt Opinion SAP hardly to blame`
3. **`(Reuters)` + `Reuters -` + backslash word-join (train row 0, Business)**
   - **Before:** `Wall St. Bears Claw Back Into the Black (Reuters) Reuters - Short-sellers, Wall Street's dwindling\band of ultra-cynics, are seeing green again.`
   - **After (with source-tag stripping):** `Wall St. Bears Claw Back Into the Black Short-sellers, Wall Street's dwindling band of ultra-cynics, are seeing green again.`
4. **`(AP)` + `AP -` + `#36;` (train row 6, Business)**
   - **Before:** `Money Funds Fell in Latest Week (AP) AP - Assets of the nation's retail money market mutual funds fell by  #36;1.17 billion in the latest week to  #36;849.98 trillion, the Investment Company Institute said Thursday.`
   - **After (fixing `#\d+;` + source-tag stripping):** `Money Funds Fell in Latest Week Assets of the nation's retail money market mutual funds fell by $1.17 billion in the latest week to $849.98 trillion, the Investment Company Institute said Thursday.`

### Proposed Cleaning Rules
1. **Fix malformed numeric HTML entities first:** `re.sub(r"(?<!&)#(\d+);", r"&#\1;", text)` so `#39;`, `#36;`, `#151;`, etc. become valid entities.
2. **Unescape HTML entities:** `html.unescape(text)`.
3. **Strip unescaped HTML tags:** `re.sub(r"<[^>]+>", " ", text)` (removes `<strong>`, `<a>`, `<img>` exposed by step 2).
4. **Normalize backslashes:** replace `\` with `" "` (fixes `\$1` -> `$1` after whitespace collapse, and `dwindling\band` -> `dwindling band`).
5. **Configurable source-tag removal (`strip_source_tags: true/false`):** remove `\(\s*(?:Reuters|AP|AFP)\s*\)` and `\b(?:Reuters|AP|AFP)\s*-\s*` when enabled so models can be tested with and without wire-service leakage.
6. **Collapse whitespace:** `re.sub(r"\s+", " ", text).strip()`.

---

## 3. MiniLM (`all-MiniLM-L6-v2`) Feasibility — Colab Cell (Not Run Locally)

`torch`, `transformers`, and `sentence-transformers` are not installed in this local Windows environment, and no Google Colab runtime was available here. Run the following self-contained Colab cell on a fresh Colab runtime (CPU or T4 GPU) to measure token lengths, truncation rate (`max_seq_length=256` default in `all-MiniLM-L6-v2`), device, batch size, model load time, and encode time on `1,024` stratified training rows:

```python
# !pip install -q sentence-transformers
import time
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

df = pd.read_parquet("data/ag_news/ag_news_train.parquet")
rng = np.random.default_rng(42)
idx = np.sort(np.concatenate([
    rng.choice(df.index[df["label"] == c].to_numpy(), size=256, replace=False)
    for c in sorted(df["label"].unique())
]))
texts = df.iloc[idx]["text"].tolist()

device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = 64 if device == "cuda" else 32

t0 = time.perf_counter()
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
load_time = time.perf_counter() - t0

tok = model.tokenizer
lengths = [len(ids) for ids in tok(texts, truncation=False, add_special_tokens=True)["input_ids"]]
max_len = model.max_seq_length
trunc_rate = sum(l > max_len for l in lengths) / len(lengths)

t1 = time.perf_counter()
emb = model.encode(texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)
encode_time = time.perf_counter() - t1

print(f"Device: {device} | Batch size: {batch_size} | Model max_seq_length: {max_len}")
print(f"Model load time: {load_time:.2f}s | Encode time (1,024 rows): {encode_time:.2f}s")
print(f"Token lengths: min={min(lengths)}, p50={np.median(lengths):.0f}, p95={np.percentile(lengths, 95):.0f}, max={max(lengths)}")
print(f"Truncation rate (> {max_len} tokens): {trunc_rate:.2%}")
print(f"Extrapolated encode time for 20,000 train + 7,600 test (27,600 rows): {encode_time * (27600 / 1024):.1f}s (linear estimate; verify on target runtime)")
```

---

## 4. Seed-42 Sampling Stability & Proposed Input Contract

### Observed Sampling Stability (`train`, `20,000` stratified rows, `seed = 42`)
Using `np.random.default_rng(42)` sampling `5,000` rows per class without replacement and sorting by original Parquet row index:
- **Run 1 vs Run 2 count:** `20,000` vs `20,000`
- **Exact array equality (`np.array_equal` on IDs & order):** `True`
- **First 10 `sample_id`s:** `[9, 11, 24, 30, 33, 55, 65, 67, 74, 76]`
- **Last 10 `sample_id`s:** `[119948, 119957, 119958, 119966, 119967, 119969, 119974, 119975, 119976, 119995]`
- **Subset class counts:** `0`: `5,000` · `1`: `5,000` · `2`: `5,000` · `3`: `5,000`

### Proposed Input Contract for Both Pipelines (TF-IDF & MiniLM)
1. **Canonical Sample IDs:** Use the original 0-based Parquet row index (`0..119999` for train, `0..7599` for test) as `sample_id`.
2. **Row Order:** Always sort selected `sample_id`s ascending (`np.sort`) so both TF-IDF and MiniLM receive rows in the exact same deterministic order.
3. **Label Mapping:** `0: "World"`, `1: "Sports"`, `2: "Business"`, `3: "Sci/Tech"` (`int64`).
4. **Split Metadata (saved alongside `features/text/*.npy`):** Record `dataset="ag_news"`, `train_sample_size=20000`, `test_sample_size=7600`, `seed=42`, `train_sample_ids` (or SHA-256 hash of `train_sample_ids`), `encoder="sentence-transformers/all-MiniLM-L6-v2"`, `max_seq_length`, and `cleaning_config` (including `strip_source_tags`).
5. **Cross-Validation Alignment:** Both TF-IDF and MiniLM classifiers must use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the identical `(X_train, y_train)` ordering.

---

## 5. Checks Not Performed & Blockers
- **Not performed:**
  1. Fresh Google Colab runtime download timing (Scope 1 Colab check).
  2. MiniLM (`all-MiniLM-L6-v2`) token length distribution, truncation rate, model load time, and encode time on 512–1,024 stratified rows (Scope 3).
- **Blockers:**
  - Local environment lacks `torch`, `transformers`, `sentence-transformers`, and `scikit-learn`, and no live Google Colab runtime is accessible from this session.
