# Thesis Topic–Faculty Matcher

A local Python desktop application that recommends faculty for a thesis topic and explains each match with shared terms and supporting research documents. The MVP uses custom text preprocessing, TF-IDF, cosine similarity, and distance-weighted k-nearest neighbors. No external AI service or network connection is used during matching.

## Setup and launch

Requires Python 3.10 or later with Tcl/Tk support. Developed and checked on Windows with Python 3.11, Tk 8.6, and NumPy 2.4.4.

From the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.app
```

If your current Python already has NumPy, you can launch directly:

```powershell
python -m src.app
```

You can also double-click `launch.pyw` on Windows if `.pyw` is associated with a Python installation containing NumPy and Tcl/Tk. It uses that associated interpreter, which may differ from a virtual environment. Use the documented command if double-clicking does not open a window.

Tkinter is part of the Python distribution, not a pip dependency. To check the selected interpreter's Tk installation, run `python -m tkinter`; it should open a small test window. If Tk is missing, modify/repair your Python installation to include Tcl/Tk. Run the app on a desktop session, not a display-less environment.

## Use the application

1. Wait for the status to show **Ready**. The dataset is validated and the model is fitted once on startup.
2. Enter a thesis title. Optionally add 1–3 sentences describing the methods or application.
3. Click **Find Faculty** or press Enter in the title field.
4. Select a faculty result to see matching terms, supporting document titles, source metadata, and provenance.
5. Change the topic and search again, or click **Clear** to reset the form. Neither operation retrains the model.

Try these demonstration topics (not accuracy benchmarks):

- Papaya fruit maturity classification using image processing
- Gamified introductory programming platform
- Community infrastructure location optimization

Blank/punctuation-only titles produce a readable error. Topics with no shared training vocabulary produce an insufficient-evidence message. The application can return fewer than three faculty when fewer have supporting neighbors.

Scores are relative shares of selected-neighbor votes; they are not calibrated confidence or suitability probabilities. Contact faculty to confirm interest and availability.

## Dataset and training policy

The original files in `dataset/` are read directly and never rewritten:

- `dataset.json`: faculty profiles and complete source records.
- `faculty_corpus.csv`: full document text and provenance.
- `model_documents_deduped.csv`: preferred modeling rows.

There are six profiles and 52 deduplicated modeling rows: 46 real and six synthetic. As specified in the plans, seven works associated with multiple faculty labels are excluded from the primary single-label experiment (16 rows). The remaining 30 real and six synthetic documents are partitioned as follows:

| Partition | Real | Synthetic | Total |
| --- | ---: | ---: | ---: |
| Training | 15 | 6 | 21 |
| Validation, reserved | 5 | 0 | 5 |
| Test, reserved | 10 | 0 | 10 |

Real and synthetic training documents use identical feature and voting calculations. Synthetic provenance remains visible in the evidence; those records are not claimed to be actual publications. All six faculty can be recommended. F005 has only synthetic document support and no real held-out test coverage.

First launch writes `data/processed/split_manifest.json` and `data_summary.json`, including source-file SHA-256 hashes, seed, exact record membership, exclusions, counts and warnings. The split uses sorted input IDs and a seeded shuffle (`42`). Future launches check the manifest rather than silently accepting changed data. After intentionally changing the dataset, review the split allocation in `src/splits.py` and move the old manifest aside before regenerating; do not regenerate it merely to obtain preferred results.

Missing source links, incomplete abstracts and conflicting publication details remain recorded as data limitations. Supplied authorship labels are proxies for research relevance, not evidence of thesis supervision. A zero-overlap topic is detectable; an out-of-scope topic with overlapping words can still produce recommendations.

## Custom algorithm

- Normalize Unicode/case, tokenize words (including tokens such as `C++`, `C#`, and `COVID19`), remove versioned stop words, and apply a small documented English suffix-rule stemmer. This is not a full Porter stemmer or a semantic model.
- Fit a sorted unigram vocabulary on training documents only. Compute `tf = 1 + ln(count)` and `idf = ln((1 + N)/(1 + df)) + 1`, then L2-normalize.
- Compute cosine similarity and retain up to `k=3` positively overlapping document neighbors, with record-ID tie-breaking.
- Aggregate inverse-distance votes `1 / max(1 - similarity, 1e-8)` by faculty. If selected neighbors include exact matches within tolerance `1e-12`, vote only among them with equal weights.
- Sort faculty by normalized votes, best supporting similarity, and faculty ID. Explain results using weighted shared TF-IDF contributions from the actual voting neighbors.

The parameters are untuned MVP defaults. No scikit-learn or NLP library implements the main pipeline. Core modules do not depend on Tkinter; the UI uses a single background job at a time and updates widgets only on the main thread.

## Tests

The suite uses Python's standard-library `unittest`, so no additional test package is required:

```powershell
python -m unittest discover -v
```

Tests cover hand-calculated TF-IDF and weighted votes, exact matches, zero vectors, tie behavior, unseen words, malformed data, split isolation, manifest reuse/tampering, actual-data recommendations, provenance, repeated queries without refitting, and Tkinter state/lifecycle behavior. GUI tests use withdrawn windows. They explicitly skip if Tcl/Tk or a display is unavailable; a skipped GUI test is not proof that the desktop works. Run those checks on a desktop-capable interpreter before a demonstration.

## Structure and remaining work

`src/data_loader.py` and `splits.py` prepare data; `preprocessing.py`, `tfidf.py`, and `knn.py` implement the algorithms; `explanations.py` assembles evidence; `model.py` exposes the reusable matcher; `gui.py` and `app.py` provide the desktop interface.

This completes the functional MVP, not the full course-project evaluation. The following remain mandatory after the MVP: keyword and scikit-learn baselines, bigram/`k` tuning, reviewed evaluation topics, top-1/top-3/MRR and confusion-matrix reports, failure analysis, versioned model save/load, and final report/demo documentation. Each application launch currently fits a fresh in-memory model; searches within the window do not refit.

See `PROJECT_SPECIFICATION.md`, `IMPLEMENTATION_PLAN.md`, and `MVP_IMPLEMENTATION_PLAN.md` for the requirements and roadmap.
