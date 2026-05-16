# AI Profile Matching Agent

An intelligent resume-to-job-description matching system built with **LangGraph**, **ChromaDB**, and **Ollama** (local LLM inference).

## Architecture

### State machine (LangGraph)

```mermaid
stateDiagram-v2
  [*] --> route_entry
  route_entry --> parse_jd: mode == "workflow"
  route_entry --> chat: mode == "chat"

  parse_jd --> extract_requirements
  extract_requirements --> search_resumes
  search_resumes --> rank_candidates
  rank_candidates --> generate_report

  generate_report --> human_feedback: human_feedback provided
  generate_report --> [*]: no feedback
  human_feedback --> [*]

  chat --> [*]
```

More detail: see `docs/state_machine.md`.

## Project Structure

```
profile-matching/
|-- config.py              # Centralized configuration
|-- file_tools.py          # Milestone 1: File system tools & resume parsing
|-- rag_engine.py          # Milestone 2: ChromaDB RAG engine
|-- matching_agent.py      # Milestone 3: LangGraph agent (state machine)
|-- app.py                 # Streamlit conversational UI
|-- test_scenarios.py      # 7 automated test conversation flows
|-- requirements.txt       # Python dependencies
|-- .env.example           # Environment variable template
|-- data/
|   |-- resumes/           # 10 sample resumes (.txt)
|   `-- job_descriptions/  # 3 sample JDs (.txt)
`-- chroma_db/             # Vector store (auto-generated, gitignored)
```

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Install & start Ollama with a model
ollama pull qwen2.5:3b

# 3. Configure environment
cp .env.example .env
# Edit .env: set OLLAMA_MODEL and OLLAMA_BASE_URL

# 4. Run the Streamlit app
streamlit run app.py
```

## Features

### Part A: Agent Architecture (matching_agent.py)
- **AgentState** (TypedDict) tracks: messages, job_description, requirements, candidates, rankings, screening_round, report, human_feedback, mode, current_query
- **LangGraph workflow**: 7 nodes with conditional routing via `route_entry()` and `route_after_report()`
- **Tool functions**: `extract_requirements()`, `compare_candidates()`, `generate_interview_questions()`

### Part B: Interactive Chat Interface (app.py)
- Premium Streamlit UI (glassmorphism design, gradients, Inter font)
- Workflow pipeline visualization (Parse JD -> Extract -> Search -> Rank -> Report)
- Interactive candidate cards with scores, recommendations, strengths & gaps
- Natural language queries: *"Find candidates with React and 3+ years"*
- Comparison: *"Compare the top 3 matches side by side"*
- Explainability: *"Why did John rank higher than Jane?"*

### Part C: Advanced Capabilities
- **Multi-round screening**: Initial -> Deep Analysis -> Final Hire/No-Hire (3 rounds)
- **Explainability**: detailed match reports with strengths, gaps, scores
- **Human feedback loop**: adjust requirements mid-conversation and re-rank
- **Cross-domain matching**: works across React, ML, DevOps, and other JDs

### Part D: Test Scenarios (test_scenarios.py)
7 automated conversation flows:
1. Full matching workflow (Senior React Developer)
2. Chat-based candidate comparison & interview questions
3. ML Engineer domain matching
4. Multi-round screening pipeline
5. Human feedback loop with requirement adjustment
6. Explainability & skill-based search
7. Cross-domain DevOps matching

```bash
python test_scenarios.py
```

## Usage (Programmatic)

```python
from matching_agent import ProfileMatchingAgent

agent = ProfileMatchingAgent()

# Full workflow
result = agent.run_full_workflow(jd_text)

# Conversational queries
agent.chat("Compare John and Sarah side by side")
agent.chat("Generate interview questions for the top candidate")

# Multi-round screening
result = agent.multi_round_screen(jd_text)

# Explain a ranking
print(agent.explain_ranking("John Mitchell"))
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent Framework | LangGraph (StateGraph) |
| LLM | Ollama (qwen2.5:3b / llama3.2) |
| Vector Store | ChromaDB (cosine similarity) |
| Embeddings | SentenceTransformers (default) |
| UI | Streamlit |
| Language | Python 3.10+ |

