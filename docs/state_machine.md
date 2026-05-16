# Agent State Machine (LangGraph)

This project implements a **LangGraph state machine** in `matching_agent.py` that can run in:

- **Workflow mode** (end-to-end JD → shortlist → rank → report → optional feedback)
- **Chat mode** (interactive queries over the latest workflow context)

## 1) Core LangGraph Graph

```mermaid
stateDiagram-v2
  [*] --> RouteEntry

  RouteEntry --> ParseJD: mode == "workflow"
  RouteEntry --> Chat: mode == "chat"

  ParseJD --> ExtractRequirements
  ExtractRequirements --> SearchResumes
  SearchResumes --> RankCandidates
  RankCandidates --> GenerateReport

  GenerateReport --> HumanFeedback: human_feedback provided
  GenerateReport --> [*]: no feedback
  HumanFeedback --> [*]

  Chat --> [*]
```

### State meaning (node-by-node)

- `ParseJD`: validates JD is present and announces the workflow start.
- `ExtractRequirements`: LLM extracts structured requirements (title, must-have, nice-to-have, etc.).
- `SearchResumes`: indexes resumes into Chroma (if needed) and runs semantic search to shortlist candidates.
- `RankCandidates`: LLM does a deeper, batched evaluation and returns a JSON array of ranked candidates.
- `GenerateReport`: LLM writes a professional markdown report using requirements + rankings.
- `HumanFeedback` (optional): recruiter feedback is summarized and used to recommend changes (requirements/ranking).
- `Chat`: answers free-form recruiter queries using the current in-memory context (requirements + rankings).

## 2) Multi-Round Screening (wrapper API)

`ProfileMatchingAgent.multi_round_screen()` is an *outer control loop* built on top of the core graph.

```mermaid
stateDiagram-v2
  [*] --> Round1_Workflow
  Round1_Workflow --> Round2_DeepRank: if enough candidates
  Round2_DeepRank --> Round3_FinalDecisions
  Round3_FinalDecisions --> [*]
```

- **Round 1**: runs the full LangGraph workflow.
- **Round 2**: re-ranks top candidates with deeper analysis (re-uses `rank_candidates_node`).
- **Round 3**: produces final HIRE / NO-HIRE decisions + confidence + justification.

## State data tracked across the graph

The LangGraph state is a TypedDict (`AgentState`) that carries:

- `messages`: conversation history (Human/AI/System messages)
- `job_description`: raw JD text
- `requirements`: structured requirements JSON
- `candidates`: shortlist from RAG search
- `rankings`: final list with LLM analyses
- `screening_round`: 1/2/3 (used for filtering and reporting)
- `report`: markdown report text
- `human_feedback`: recruiter feedback (optional)
- `mode`: `"workflow"` or `"chat"`
- `current_query`: user query in chat mode

