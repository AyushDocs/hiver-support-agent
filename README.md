# Hiver AI Support Agent — `@AmazonHelp`

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-ff4b4b?logo=streamlit)](https://hiver-support-agent.streamlit.app/)
[![GitHub](https://img.shields.io/badge/GitHub-AyushDocs%2Fhiver--support--agent-181717?logo=github)](https://github.com/AyushDocs/hiver-support-agent)
[![HF Models](https://img.shields.io/badge/HF%20Models-hiver--support--agent-FFD21E?logo=huggingface)](https://huggingface.co/24f2004275/hiver-support-agent)
[![HF Dataset](https://img.shields.io/badge/HF%20Dataset-hiver--support--golden-FFD21E?logo=huggingface)](https://huggingface.co/datasets/24f2004275/hiver-support-golden)

An end-to-end customer-support agent for AmazonHelp tweets. Given a customer message, it:

1. **Classifies the intent** (order status, refund, app issue, email/contact, appreciation).
2. **Drafts a reply grounded in history** — retrieves similar past AmazonHelp threads and composes a send-ready, intent-aware response (reusing a real support link from evidence; no invented links, no leaked `@handles`).
3. **Decides whether to auto-handle or escalate** to a human, with a stated reason.

No LLM is required for inference. The runtime is retrieval + a trained classifier + a transparent routing rule. (An optional LLM judge is used only for offline evaluation.)

**Live demo:** https://hiver-support-agent.streamlit.app/

## Example

Input:
```bash
python agent.py "my order never arrived" --author-id 172791877
```

Output (abridged):
```json
{
  "intent": "order_status",
  "confidence": 0.9988,
  "route": "auto",
  "route_reason": "routine_intent_history",
  "draft": "Sorry about the trouble with your order. Please share your order details via our official support channel so we can look into this for you: https://t.co/JzP7hlA23B.",
  "draft_grounded_source": "Okay, let's get this looked at for you. Please contact us here instead: https://t.co/JzP7hlA23B ^RM"
}
```

The agent returns the **intent**, a **confidence**, a **route** (`auto`/`assist`) with a **reason**, a composed **draft**, and the **grounded source** + retrieval evidence it was based on.

## Quick start (local)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# run the agent
python agent.py "my order never arrived" --author-id 172791877

# interactive UI
streamlit run demo.py            # http://localhost:8501

# smoke tests (no network, no raw corpus needed)
pip install pytest -q && pytest -q tests/test_agent.py

# human-label evaluation (independent ground truth, 95% bootstrap CI)
python scripts/eval_human.py --engine tfidf
```

Optional (evaluation only): copy `.env.example` to `.env` and set `OPENAI_API_KEY` to enable the LLM judge in `notebooks/05_evaluate.ipynb` (defaults to `gpt-4o-mini`). The agent itself needs no API key. If no endpoint is reachable, the judge falls back to a deterministic heuristic and records `llm_judge.mode`.

## How it works

```
tweet -> clean -> classify intent (TF-IDF + LR, default)
                      |
                      +-> retrieve similar historical threads (word2vec index)
                      |         |
                      |         +-> compose a grounded, send-ready draft
                      |
                      +-> route: auto-handle OR escalate to a human (with reason)
```

- **Classify.** TF-IDF char n-gram + logistic regression by default (`--engine tfidf`). A word2vec + LR baseline is available via `--engine w2v`.
- **Retrieve.** Nearest historical `@AmazonHelp` threads from a word2vec embedding index, keeping only threads with a real brand reply (so drafts are grounded in actual resolutions).
- **Compose.** A short intent-aware template, grounded by reusing a real support link from the retrieved evidence (no invented links). The template is chosen to match the situation (e.g. not-delivered vs delivered, refund/cancel vs status), and the nearest safe historical reply is exposed as `draft_grounded_source` for transparency. Handles/broken fragments are stripped so drafts are send-ready.
- **Route.** A transparent rule (below). `auto` is allowed only for safe/routine cases **and** when a send-ready draft exists; otherwise the case is escalated (`assist`) with a reason. Delivery issues auto-route only when confidence is solid.

### Routing rule

| Condition | Route | Reason |
|---|---|---|
| intent `appreciation` | auto | `acknowledge_and_close` |
| `pred_confidence < 0.30` | assist | `low_prediction_confidence` |
| `low_confidence` / unclear | assist | `unclear_intent` |
| intent prevalence `< 2%` | assist | `novel_intent_no_precedent` |
| author history not sufficient* | assist | `insufficient_history` |
| intent in {`order_status`, `email_contact`, `delivery_issue`} (delivery only if conf >= 0.75) | auto | `routine_intent_history` |
| `history_replied >= 2` and rate `>= 0.7` | auto | `consistent_resolution_history` |
| otherwise | assist | `needs_judgment` |
| *(safety gate)* `auto` but no send-ready draft | assist | `draft_not_send_ready` |

\*sufficient = `history_volume >= 3` and `history_reply_rate >= 0.3`.

On the 31,862-tweet corpus this yields **~54.7% auto / ~45.3% assist** (recomputed with the current rule). Main assist reasons: `insufficient_history`, `unclear_intent`, `needs_judgment`, `low_prediction_confidence` (most escalations are "ambiguous or new author", not "hard problem").

## Results (honest)

TF-IDF is the default engine (`--engine w2v` reproduces the word2vec baseline).

| Metric | TF-IDF (default) | w2v baseline | Naive baseline |
|---|---:|---:|---:|
| Intent accuracy (auto-gold, N=200) | **0.935** | 0.775* | 0.400 (majority) |
| Routing accuracy (auto-gold, N=200) | **0.980** | 0.915 | 0.425 (always assist) |
| Intent accuracy vs human labels (N=50) | **0.58** (95% CI 0.44–0.70) | 0.583 | 0.28 majority / 0.52 silver-vs-human |
| Routing accuracy vs human labels (N=50) | 0.46 (95% CI 0.32–0.60) | 0.540 | 0.88 (always-assist baseline) |

\*w2v training is non-deterministic (`workers=4`) and drifts ~1.5 pts/run; TF-IDF is deterministic.

**Read the numbers in context (important):**
- The N=200 "golden" labels are *auto-derived from the pipeline*, so accuracy against them is an **upper bound** (partly circular). They are useful for regression, not as proof of real-world accuracy.
- The only independent ground truth is the **N=50 human-labeled** subset (`golden_hand.csv`). On it the agent scores **0.58 intent accuracy (95% bootstrap CI 0.44–0.70, n=50) vs 0.28 majority-intent baseline**, and **0.46 routing accuracy (CI 0.32–0.60)** vs a 0.88 always-assist baseline. Silver-vs-human intent agreement is only 0.52, which shows the auto-labels are noisy — which is exactly why the human set is reported separately.
- Routing is intentionally conservative (safety over auto-rate); the "always assist" baseline wins on routing accuracy because humans marked 88% assist, while the agent auto-handles only the safe/routine cases.
- Retrieval is grounded in real brand replies, but mean cosine similarity is inflated (~0.995) by the mean-pooled space, so similarity should not be read as "relevance certified".
- Drafts are composed from intent-aware templates grounded in retrieved evidence (real support link reused, no invented links/handles). This fixes the earlier "contradictory/broken historical reply" failure mode; draft *quality* can still improve with a richer per-intent composer.

## Project structure

```text
.
├── agent.py                     # end-to-end agent (classify -> retrieve -> compose -> route)
├── demo.py                      # Streamlit UI
├── requirements.txt             # pinned runtime deps (agent + demo)
├── .env.example                 # optional OPENAI_API_KEY for the LLM judge
├── tests/test_agent.py          # smoke tests (no network / no raw corpus)
├── notebooks/
│   ├── 01_preprocessing.ipynb   # clean raw tweets
│   ├── 02_intent_discovery.ipynb# NMF topic discovery -> intents
│   ├── 03_intent_classifier.ipynb # train TF-IDF + w2v classifiers
│   ├── 04_auto_route.ipynb      # routing rule + golden sets
│   └── 05_evaluate.ipynb        # metrics + LLM judge
└── data/
    ├── raw/                     # twcs.csv (NOT shipped; Kaggle download)
    ├── processed/               # derived CSVs/npz used by the agent + eval
    └── models/                  # trained classifiers/vectorizers/embeddings
```

## Data & reproduction

Source: the public [Customer Support on Twitter (twcs)](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter) corpus (3,002,523 tweets). This project uses the 31,972 inbound `@AmazonHelp` mentions (31,862 after cleaning), across 18,777 authors.

The raw `twcs.csv` (~516 MB) is **not** committed. All derived artifacts the agent needs are committed under `data/processed/` and `data/models/`, so you can run the agent and the demo immediately after `pip install`.

To reproduce the pipeline end-to-end (runs in minutes except step 1):

```bash
# 1) (slow, hours) preprocessing — requires data/raw/twcs.csv from Kaggle
#    open and run notebooks/01_preprocessing.ipynb

# 2) intent discovery            -> notebooks/02_intent_discovery.ipynb
# 3) train classifiers            -> notebooks/03_intent_classifier.ipynb
# 4) routing + golden sets        -> notebooks/04_auto_route.ipynb
# 5) evaluation (+ optional judge)-> notebooks/05_evaluate.ipynb
```

> Full retraining of notebooks 01–03 also needs `gensim` (only for training). It is intentionally **not** in `requirements.txt` so the runtime agent/demo install stays light and deployable.

## Deploy

- **Streamlit:** `demo.py` is the entrypoint and `requirements.txt` contains the runtime deps. The app loads committed models/data from `data/` (no raw corpus, no secrets). This is what powers the live demo.
- **Hugging Face:** model artifacts and the golden dataset are mirrored to the Hub (see badges above). The Space/demo is served via Streamlit.

## Limitations & next steps

- **Label quality.** Auto-gold is circular; the independent human set is N=50. Next step: grow the human-labeled set (150–200) and report confidence intervals.
- **Draft quality.** Drafts are grounded and safe (template + evidence link), but still template-based. Next step: a richer per-intent composer or a guarded LLM rewriter constrained to retrieved evidence.
- **Routing.** Hand-tuned deterministic rules, not calibrated to a cost target. Next step: calibrate thresholds / learn a lightweight policy on a larger human-labeled set.
- **Retrieval.** Mean-pooled word2vec gives compressed similarities; a stronger encoder would make retrieval scores more meaningful.
- **Labels.** Independent human ground truth is N=50 (small, wide CI). Next step: grow to 150–200 and report per-intent CIs.
- **Reproducibility.** w2v training is non-deterministic (`workers=4`); the shipped TF-IDF engine is deterministic. Models were pickled on sklearn 1.6.1 (loaded under 1.9.1 with a warning).

## License / note

Built as a portfolio project from the public Twitter Customer Support dataset. The raw dataset and any brand names belong to their respective owners; this repo ships only derived artifacts needed to run the agent.
