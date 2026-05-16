# Demo Video Script (5–6 minutes)

Goal: explain the **agent’s behavior as a state machine**, show how it uses **RAG + LLM ranking**, and demonstrate **observable “reasoning”** via intermediate outputs (requirements JSON, search shortlist, rankings JSON, report, and feedback handling).

Tip: keep the demo focused on **decisions + state transitions** rather than reading long outputs.

---

## 0:00–0:20 — Intro (what the project does)

Say:
- “This is an AI profile-matching agent that matches resumes to a job description using a LangGraph state machine.”
- “It runs locally with Ollama for LLM inference and ChromaDB for vector search.”

Show:
- `README.md` (top section).

---

## 0:20–1:10 — Architecture as a state machine

Say:
- “The core design is a finite state machine implemented with LangGraph.”
- “There are two entry paths: workflow mode for an end-to-end match, and chat mode for interactive recruiter questions.”

Show:
- The Mermaid diagram in `README.md`.
- Open `docs/state_machine.md` and point to the node list.

Key points to say:
- “Each node is deterministic code that can call tools like RAG search or the LLM.”
- “State is carried forward in an `AgentState` dictionary: job_description, requirements, candidates, rankings, report, and messages.”

---

## 1:10–2:30 — Walkthrough of `matching_agent.py` (the “agent reasoning”)

Say:
- “I’ll show where the agent’s decisions are made.”
- “Reasoning is captured as *structured intermediate artifacts* the agent produces: extracted requirements JSON, similarity shortlist, ranked evaluations, and a final report.”

Show (in `matching_agent.py`):
1. `AgentState` definition
   - “This is the single source of truth for what the agent knows at each step.”
2. `build_agent_graph()`
   - “These are the states and transitions: parse -> extract -> search -> rank -> report, with an optional feedback branch.”
3. `extract_requirements_node`
   - “The LLM is constrained to output a strict JSON schema so downstream steps are reliable.”
4. `search_resumes_node`
   - “This is the RAG step: resumes are embedded and stored in ChromaDB; then we query for the top K candidates.”
5. `rank_candidates_node`
   - “Instead of ranking based only on similarity, we run a deeper LLM evaluation.”
   - “It returns a JSON array with score, strengths, gaps, and recommendation.”
6. `generate_report_node`
   - “The final step formats everything into a professional markdown report.”

Optional note (professional robustness):
- “If the LLM returns invalid JSON, there is a fallback path that ranks by semantic similarity so the workflow still completes.”

---

## 2:30–3:20 — RAG engine (ChromaDB) in `rag_engine.py`

Say:
- “ChromaDB stores chunks of resumes so semantic search is fast and local.”
- “The agent uses semantic similarity to shortlist candidates before spending LLM tokens on deep ranking.”

Show:
- `index_resumes()` (chunking + upsert)
- `search_resumes()` (query + dedupe by resume_id)

---

## 3:20–4:10 — Run an automated scenario (fast proof)

Say:
- “Now I’ll run one of the automated test scenarios that exercises the full workflow.”
- “Watch for the sequence: requirements extracted -> shortlist -> rankings -> report.”

Show:
- Run `python test_scenarios.py`
- Scroll only to the highlights: extracted requirements, top candidates, ranking table, report heading.

---

## 4:10–5:20 — Streamlit UI demo (optional but recommended)

Say:
- “The UI makes the state-machine pipeline easy to follow during a recruiter-style conversation.”
- “After running the workflow once, chat mode supports queries like comparing candidates or generating interview questions.”

Show:
- Run `streamlit run app.py`
- Paste a JD from `data/job_descriptions/`
- After results: ask one query like:
  - “Compare the top 2 candidates side by side”
  - “Generate interview questions for the top candidate”

---

## 5:20–5:50 — Close (what makes it strong)

Say:
- “This is not a single prompt; it’s a structured, testable state machine.”
- “RAG narrows the candidate set, then the LLM performs deep evaluation and produces a report.”
- “The design supports human feedback and interactive chat without losing context.”

---

## Recording checklist (Windows screen recorder)

- Start recording after opening the repo folder and increasing editor font size.
- Keep terminal output readable (zoom in).
- Don’t read long LLM text verbatim; summarize and point to structure (JSON fields, scores, recommendations).
- If Ollama is slow, pre-warm by running one scenario before starting the recording.

