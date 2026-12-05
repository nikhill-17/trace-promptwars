# Trace — AI Binary Search Learning Companion

**Teach, Don't Tell.** Trace is an AI-powered Socratic learning companion built around the **Binary Search Concept Card** (`[3, 8, 12, 17, 23, 31, 38, 42, 56]`, target `31`). Instead of revealing answers immediately, it evaluates learner reasoning, diagnoses specific misconceptions, asks at most one neutral clarifying question on Turn 1 when needed, and delivers up to two progressive hints across a strict three-turn run.

---

## Technology Stack

- **Backend:** Python 3 standard library (`http.server.ThreadingHTTPServer`, `urllib.request`, `hmac`, `json`, `threading`) — zero external runtime dependencies.
- **Frontend:** Semantic, WCAG-aligned vanilla HTML, CSS, and JavaScript ([static/index.html](static/index.html)).
- **Generative AI Providers (server-side proxy only):**
  - **Google Gemini API (free tier)** via `GEMINI_API_KEY` (`gemini-3.5-flash-lite` by default) with structured `responseSchema` JSON output.
  - **Local Ollama** via `OLLAMA_URL` (`qwen2.5:3b` by default) with JSON schema `format`.
- **Deployment:** Ready for no-cost hosting on **Render** ([render.yaml](render.yaml)) or **Vercel** ([vercel.json](vercel.json), [api/index.py](api/index.py)).

---

## Quick Start (Local)

### Option A — Google Gemini API (Free Tier)

```bash
export GEMINI_API_KEY="your-gemini-api-key"
python3 server.py
```

Open `http://127.0.0.1:8000`.

### Option B — Local Ollama

```bash
ollama serve
ollama pull qwen2.5:3b
python3 server.py
```

Open `http://127.0.0.1:8000`.

### Environment Variables

See [.env.example](.env.example):

| Variable | Default | Purpose |
| --- | --- | --- |
| `AI_PROVIDER` | `auto` | `auto` (uses Gemini when `GEMINI_API_KEY` is set, otherwise Ollama), `gemini`, or `ollama` |
| `GEMINI_API_KEY` | — | Server-side Gemini API key (never sent to browser) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model ID |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Local Ollama endpoint |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Ollama model tag |
| `SESSION_SECRET` | random per process | Set in multi-instance serverless deployments (Vercel) to verify signed run tokens |
| `PORT` / `HOST` | `8000` / `127.0.0.1` (`0.0.0.0` when `PORT` is set) | HTTP bind settings |

---

## Deploying a Public Demo (No-Cost Tier)

### Render (Blueprint)

1. Push this repository to GitHub.
2. In Render, choose **New + -> Blueprint** and select the repo (`render.yaml` is preconfigured).
3. Add your `GEMINI_API_KEY` in the Render environment prompt (`SESSION_SECRET` is auto-generated).
4. Render starts `python3 server.py` and monitors `/api/health`.

### Vercel (Serverless)

1. Import the GitHub repository into Vercel (`vercel.json` routes traffic to [api/index.py](api/index.py) and bundles [static/index.html](static/index.html)).
2. Add environment variables `GEMINI_API_KEY`, `AI_PROVIDER=gemini`, and a random `SESSION_SECRET`.
3. Deploy — no build step required.

---

## AI Integration & Prompt Structure

All AI requests execute strictly on the server via [tutor/providers.py](tutor/providers.py); API keys are passed in the `x-goog-api-key` HTTP header (never in URLs, client bundles, or responses).

1. **Concept Grounding ([tutor/concept.py](tutor/concept.py)):**
   The system prompt embeds the exact Binary Search Concept Card and the deterministically computed reference trace (`mid` sequence `[4, 6, 5]`, index `5`, `3` inspected) marked private.
2. **Structured JSON Output ([tutor/prompts.py](tutor/prompts.py)):**
   Every model call enforces a strict JSON schema:
   - `kind`: `correct | partial | incorrect | clarify | redirect | solution`
   - `misconception`: `none | linear_search_confusion | midpoint_calculation_error | boundary_update_error | incomplete_trace | unsorted_or_indexing_error | other_concept_gap | not_applicable`
   - `score`: integer `0..10` rating how well the learner's attempt is heading in the right direction (`10` for complete accurate trace, `0` for off-topic/injection)
   - `message`: Socratic response (progressive Hint 1 / Hint 2, neutral clarification, redirect, or concise completion note)
   - `evidence`: Factual summary grounded strictly in learner-written turns (arbitrary percentages stripped)
   - `next_step`: Single actionable recommendation or Concept Card extension
3. **Prompt-Injection Defense:**
   - Learner inputs are wrapped in `<learner_submission>...</learner_submission>` tags with closing tags escaped (`<\\/learner_submission>`).
   - Deterministic regex pre-checks ([tutor/engine.py](tutor/engine.py)) catch obvious instruction-override / prompt-extraction attempts and enforce `kind="redirect"` even if a model attempts to comply.
   - Injection attempts never count as valid `Show Solution` requests and never consume hints.

---

## Interaction Flow & Application-Enforced Invariants

Flow limits are enforced deterministically in [tutor/engine.py](tutor/engine.py), independent of LLM behavior:

1. **Maximum 3 learner turns per run:** Every submitted message (including empty, off-topic, injection, and solution requests) consumes 1 turn. Provider errors raise `503` without mutating turns or clearing the learner's draft.
2. **Turn 1:**
   - Complete correct trace -> immediate Understanding Summary (`Demonstrated Understanding`).
   - Ambiguous essential details -> at most **1 neutral clarifying question** (`clarified=True`, `hints=0`, no clues, no label penalty).
   - Incorrect or partially correct -> **Hint 1** targeting the specific misconception (`hints=1`).
3. **Turn 2:**
   - Clarifications are disabled (any `clarify` returned by the model is coerced to a hint).
   - Complete correct trace -> summary (`Demonstrated Understanding` if `hints=0`, else `Developing`).
   - Incorrect or partially correct -> next progressive hint (**Hint 1** if `clarified=True` or Turn 1 was a redirect; **Hint 2** if `hints=1`). If Turn 1 used a clarification, at most **1 hint** may be given during the run.
4. **Turn 3 (Final Turn):**
   - Complete correct trace -> summary (`Demonstrated Understanding` if `hints=0`, else `Developing`).
   - Otherwise -> reveals the deterministic worked reference solution and assigns `Getting Started`.
5. **Show Solution & Start New Run:**
   - Clicking **Show Solution** or submitting a plain non-adversarial request such as `"Show me the answer"` ends the run immediately with the worked solution and `Getting Started`.
   - **Start New Run** resets turn count, hint count, clarification flag, history, and summary state.

---

## Project Architecture

```text
AI-tutor/
├── api/index.py          # Vercel serverless entrypoint
├── static/index.html     # Accessible Concept Card UI
├── tutor/
│   ├── concept.py        # Concept Card & deterministic Binary Search trace/solution
│   ├── prompts.py        # Turn-aware system prompt, XML boundaries, JSON schema validation
│   ├── providers.py      # Gemini API & Ollama clients with secret-safe error handling
│   ├── engine.py         # Application-enforced 3-turn tutoring state machine
│   ├── sessions.py       # Thread-safe TTL store + HMAC-signed stateless token support
│   └── http_app.py       # Shared BaseHTTPRequestHandler with security headers
├── tests/                # Unit, prompt-safety, provider, and HTTP integration tests
├── server.py             # Local / Render HTTP server entrypoint
├── render.yaml           # Free-tier Render deployment config
└── vercel.json           # Vercel deployment config
```

---

## Automated Tests

Run the full suite (zero network or external dependencies required):

```bash
python3 -m unittest -v
```

Coverage across `tests/`:
- **Concept & Tracer (`test_concept.py`):** Official practice problem (`4, 6, 5`, index `5`, `3` inspected), absent targets, empty/singleton arrays, worked solution formatting.
- **Prompts & Validation (`test_prompts.py`):** Concept Card grounding, turn-specific prompt rules, XML closing-tag spoof neutralization, percentage stripping, schema rejection.
- **Tutoring Flow & Injection (`test_engine.py`):** 1st-attempt mastery, hint progression (`Hint 1 -> Hint 2 -> Solution`), Turn-1 clarification no-penalty + 1-hint cap, Turn-2 clarification coercion, Show Solution button & plain-text trigger, prompt-injection & off-topic redirects, provider-failure state preservation.
- **Providers & HTTP (`test_providers.py`, `test_http.py`):** Gemini header auth (`x-goog-api-key`), secret-free errors, CSP & security headers, cross-site `403` protection, `503` draft preservation, HMAC token recovery across stateless instances.

---

## Known Limitations

- **Probabilistic LLM grading:** While turn counters, hint caps, clarification limits, solution reveals, and injection guards are enforced deterministically in Python, semantic evaluation of free-form learner explanations relies on the configured generative model.
- **No persistent storage:** Runs live only in memory / signed run tokens for 1 hour (by design for learner privacy).
- **Rate limits on free tiers:** Heavy concurrent judging traffic on a single free-tier Gemini key may trigger upstream `429` responses; the server retries transient errors once and preserves learner turns on `503`.

---

## Project Description (<= 150 words)

Trace is an AI-powered Binary Search learning companion designed around the principle *Teach, Don't Tell*. Powered by Google Gemini (with local Ollama support) behind a secure Python standard-library backend, Trace evaluates learner explanations strictly against the official Binary Search Concept Card using structured JSON output and misconception tagging. Application code deterministically enforces all interaction rules: a maximum of three turns, at most one Turn-1 neutral clarifying question, up to two progressive hints targeting observed gaps, immediate worked-solution reveal on plain request or after Turn 3, and evidence-based understanding summaries (`Demonstrated Understanding`, `Developing`, or `Getting Started`) with one personalized next step. Untrusted inputs are XML-delimited and pre-screened against prompt injection, API keys stay strictly server-side, and an accessible single-page interface keeps the practice array visible throughout every run.
