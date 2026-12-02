# Thesis Topic–Faculty Matcher

A local Python desktop application that recommends faculty advisers for a thesis topic. Enter a thesis title (and optionally a short description), and it returns a ranked list of faculty whose published research is most similar, with the shared terms and supporting papers that explain each match.

The pipeline is implemented by us: custom text preprocessing, TF-IDF, cosine similarity, and distance-weighted k-nearest neighbors (k-NN). No scikit-learn, NLP library, external AI service, or network connection is used. NumPy is used only for array arithmetic.

CMSC 170 final project. Deniel (euxia) collected and cleaned the dataset and built the data pipeline and TF-IDF; Maakkkuu built the cosine similarity, k-NN ranking, desktop interface, and evaluation.

## Setup and launch

Requires Python 3.10 or later with Tcl/Tk support. Developed and checked on Windows with Python 3.11, Tk 8.6, and NumPy 2.4.4.

From the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.app
```

If your current Python already has NumPy, you can launch directly with `python -m src.app`. On Windows you can also double-click `launch.pyw`, but it uses whichever Python `.pyw` files are associated with, which may not be the virtual environment. Use the command above if double-clicking does not open a window.

Tkinter comes with Python; it is not installed with pip. To check it, run `python -m tkinter`, which should open a small test window. If Tk is missing, modify or repair your Python installation to include Tcl/Tk.

## Using the application

1. Wait for the status to show **Ready**. The dataset is validated and the model is fitted once on startup.
2. Enter a thesis title. Optionally add 1–3 sentences describing the methods or application.
3. Click **Find Faculty** or press Enter in the title field.
4. Select a faculty result to see the matching terms, supporting papers, source metadata, and provenance.
5. Change the topic and search again, or click **Clear**. Neither retrains the model.

Example topics to try:

- Papaya fruit maturity classification using image processing
- Gamified introductory programming platform
- Community infrastructure location optimization

A blank or punctuation-only title gives a readable error. A topic that shares no words with the training papers gives an "insufficient evidence" message instead of a guess. Fewer than three faculty are shown when fewer have supporting papers.

Scores are each faculty member's share of the neighbors' votes. They are not probabilities and do not describe adviser availability or suitability, so contact faculty to confirm interest.

## How it works

1. **Preprocessing** (`preprocessing.py`): normalize Unicode and case, tokenize (keeping tokens such as `C++`, `C#`, and `COVID19`), remove stopwords, and apply a small rule-based suffix stemmer, so "learning" and "learned" both become "learn". This is not a full Porter stemmer or a semantic model.
2. **TF-IDF** (`tfidf.py`): fit the vocabulary on training papers only. `tf = 1 + ln(count)`, `idf = ln((1 + N)/(1 + df)) + 1`, then L2-normalize. Rare, specific words count more than common ones.
3. **Cosine similarity and k-NN** (`knn.py`): compare the query with every training paper and keep the `k = 3` most similar papers that share at least one word. Each neighbor votes for its author with weight `1 / max(1 − similarity, 1e-8)`, so a very close paper outweighs loosely related ones. Exact matches vote only among themselves. Ties are broken by record ID and faculty ID, so results are deterministic.
4. **Explanations** (`explanations.py`): for each recommended faculty member, show the terms that contributed most to the vote and the supporting papers.

`k = 3` and the unigram features are untuned defaults; the validation set was not used to choose them.

## Dataset and split

The original files in `dataset/` are read but never modified:

- `dataset.json`: faculty profiles and complete source records.
- `faculty_corpus.csv`: full document text and provenance.
- `model_documents_deduped.csv`: the deduplicated rows used for modeling.

There are six faculty and 52 documents: 46 real publications and six synthetic examples. Seven works co-authored by several faculty (16 rows) are excluded, because they have no single correct label. The remaining documents are split by work, so no paper appears in more than one set:

| Partition | Real | Synthetic | Total |
| --- | ---: | ---: | ---: |
| Training | 15 | 6 | 21 |
| Validation | 5 | 0 | 5 |
| Test | 10 | 0 | 10 |

The synthetic examples were written from F002's and F005's stated interests because few or no publications were found for them. They are used for training only, never for evaluation, and are labelled as synthetic in the interface. F005 has only synthetic papers, so it cannot be evaluated.

The split is stored in `data/processed/split_manifest.json` (seed 42), with SHA-256 hashes of the dataset files. On every launch the app checks the manifest against the data and refuses to run if the data has changed, so results cannot silently shift. If you change the dataset on purpose, review the allocation in `src/splits.py` and move the old manifest aside before regenerating it.

Missing source links, incomplete abstracts, and conflicting publication details are recorded as warnings rather than silently fixed. Authorship is used as a proxy for research relevance, not as evidence of thesis supervision.

## Reproduce the evaluation

From the project folder:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate
```

This fits the model on the 21 training papers, then uses each of the 15 held-out papers (10 test, 5 validation) as a query, once with its title and abstract and once with its title only. The correct answer is the paper's author. It compares k-NN with a keyword baseline, prints a summary table, and writes `reports/evaluation_results.json` with every metric, the confusion matrices, each individual case, and a set of edge-case queries. Use `--output PATH` to write the JSON somewhere else.

**Keyword baseline:** ranks each faculty member by the number of distinct query words that appear anywhere in their training papers (lower-cased, stopwords removed, no stemming, no weighting, no similarity measure, ties broken by faculty ID).

**Metrics:** top-1 accuracy (was the first recommendation correct?), top-3 hit rate (was the correct person among the top three?), mean reciprocal rank (MRR: 1 for first place, ½ for second, ⅓ for third, 0 if missing), and the number of queries with no answer. A query with no answer counts as wrong.

Nothing is random once the split is fixed, so re-running the command gives exactly these numbers, which match `reports/evaluation_results.json`:

| Query set (n) | System | Top-1 | Top-3 | MRR | No answer |
| --- | --- | ---: | ---: | ---: | ---: |
| Test, title + abstract (10) | k-NN | 0.60 | 0.80 | 0.68 | 0 |
| | Keyword baseline | 0.50 | 0.80 | 0.68 | 0 |
| Test, title only (10) | k-NN | 0.50 | 0.70 | 0.58 | 1 |
| | Keyword baseline | 0.40 | 0.70 | 0.57 | 1 |
| Validation, title + abstract (5) | k-NN | 0.40 | 0.60 | 0.50 | 1 |
| | Keyword baseline | 0.60 | 0.60 | 0.65 | 1 |
| Validation, title only (5) | k-NN | 0.40 | 0.40 | 0.40 | 2 |
| | Keyword baseline | 0.40 | 0.40 | 0.45 | 2 |

**Reading the results:** with six faculty, a random first guess is right about 17% of the time, so both systems are well above chance. k-NN ranks the correct author first in one more test paper than the baseline, but the baseline is ahead on validation and the top-3 rates are tied. With 10 test and 5 validation papers, one paper changes a score by 10–20 points, so these differences are not statistically meaningful. k-NN is at least as accurate as keyword lookup, and it adds ranked scores, abstention, and evidence for every match.

**Note on abstracts:** only 4 of the 15 held-out papers have abstract text in the dataset (R-F001-002 and R-F001-005 in test; R-F001-007 and R-F001-013 in validation), and these are excerpts of about 40–50 words. The other 11 are queried by title alone in both conditions, so the "title + abstract" and "title only" rows differ only on those four papers.

## Tests

The tests use Python's built-in `unittest`, so nothing else needs installing:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```

They cover hand-calculated TF-IDF values and weighted votes, exact matches, zero vectors, ties, unseen words, malformed data, split isolation, manifest tampering, recommendations on the real data, the evaluation metrics and baseline, and the GUI's state and lifecycle. GUI tests are skipped when Tcl/Tk or a display is unavailable, so run them on a desktop machine before a demonstration.

## Project structure

| Path | Purpose |
| --- | --- |
| `src/data_loader.py`, `src/splits.py` | Load and validate the dataset; create and check the train/validation/test split |
| `src/preprocessing.py`, `src/stopwords.txt` | Tokenizer, stopword list, and stemmer |
| `src/tfidf.py` | TF-IDF vectorizer |
| `src/knn.py` | Cosine similarity and distance-weighted k-NN ranking |
| `src/explanations.py` | Matching terms and supporting papers for each result |
| `src/model.py` | The reusable matcher that ties the pipeline together |
| `src/gui.py`, `src/app.py`, `launch.pyw` | Desktop interface and launchers |
| `src/evaluate.py` | Reproducible evaluation and keyword baseline |
| `tests/` | Unit and integration tests |
| `dataset/` | Original dataset files (never modified) |
| `data/processed/` | Split manifest and data summary |
| `reports/` | Evaluation results, smoke check and screenshot |

## Limitations and future work

- **Words, not meaning.** The system matches word stems, so synonyms ("photographs" vs "imaging"), acronyms, and other languages such as Filipino do not match. An out-of-scope topic that happens to share words can still get recommendations.
- **Small dataset.** Some faculty have only two training papers, and F005 has only synthetic ones, so faculty with few collected publications are recommended less often.
- **Future work:** replace synthetic examples with real publications and add more papers per faculty member, tune `k` and add bigrams using the validation set, and add word or sentence embeddings so synonyms and paraphrases can match.
