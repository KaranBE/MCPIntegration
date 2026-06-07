"""
Milestone 3 — Profile Matching Agent (LangGraph)
==================================================
Agent that parses JDs, searches resumes via RAG, ranks candidates,
and supports interactive conversation with human feedback.
"""

import json
import operator
from typing import Annotated, Any, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from config import (
    FINAL_SCREEN_COUNT,
    INITIAL_SCREEN_COUNT,
    MAX_SCREENING_ROUNDS,
    OLLAMA_MODEL,
    OLLAMA_BASE_URL,
)
from mcp_client import MCPClientManager
from rag_engine import index_resumes, search_resumes, search_by_skills


# ── Helper to fetch resumes via MCP ──────────────────────────────────────


def get_all_resumes_with_content(client: MCPClientManager) -> list[dict]:
    """Load all resumes and content via MCP client tools."""
    resumes_info = client.call_tool("list_resumes")
    if not resumes_info:
        return []

    filepaths = [r["path"] for r in resumes_info]
    contents_map = client.call_tool("batch_process", {"filepaths": filepaths})

    from file_tools import extract_candidate_name, parse_resume_sections

    results = []
    for r in resumes_info:
        try:
            content = contents_map.get(r["path"])
            if not content or content.startswith("Error:"):
                continue
            name = extract_candidate_name(content)
            sections = parse_resume_sections(content)
            results.append(
                {
                    "id": r["id"],
                    "filename": r["filename"],
                    "path": r["path"],
                    "name": name,
                    "content": content,
                    "sections": sections,
                }
            )
        except Exception as e:
            print(f"Error reading {r['filename']} via MCP client: {e}")
    return results


# ── Agent State ──────────────────────────────────────────────────────────


class AgentState(TypedDict):
    """State tracked across the agent workflow."""

    messages: Annotated[list[BaseMessage], operator.add]
    job_description: str
    requirements: dict  # {must_have: [], nice_to_have: [], parsed_title: str}
    candidates: list[dict]  # Shortlisted candidates with scores
    rankings: list[dict]  # Final ranked list
    screening_round: int
    report: str
    human_feedback: str
    mode: str  # "workflow" | "chat"
    current_query: str
    mcp_client: Any  # MCPClientManager instance



# ── LLM Setup ───────────────────────────────────────────────────────────


def _get_llm():
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.3,
    )


# ── Tool Functions (Part A) ─────────────────────────────────────────────


def extract_requirements(jd: str) -> dict:
    """Parse a job description into must-have vs nice-to-have requirements."""
    llm = _get_llm()
    prompt = f"""Analyze this job description and extract structured requirements.
Return ONLY valid JSON with this exact schema:
{{
  "title": "job title",
  "must_have": ["requirement 1", "requirement 2"],
  "nice_to_have": ["requirement 1", "requirement 2"],
  "min_experience_years": 0,
  "key_skills": ["skill1", "skill2"],
  "education": "degree requirement or empty string",
  "summary": "one-line summary of ideal candidate"
}}

Job Description:
{jd}"""
    resp = llm.invoke([HumanMessage(content=prompt)])
    text = resp.content.strip()
    # Strip markdown code fences if present
    if text.startswith("```"):
        text = "\n".join(text.split("\n")[1:])
    if text.endswith("```"):
        text = "\n".join(text.split("\n")[:-1])
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {
            "title": "Unknown",
            "must_have": [],
            "nice_to_have": [],
            "min_experience_years": 0,
            "key_skills": [],
            "education": "",
            "summary": text[:200],
        }


def compare_candidates(candidate_ids: list[str], requirements: dict, resumes_map: dict) -> str:
    """Head-to-head comparison of candidates against requirements."""
    llm = _get_llm()
    profiles = []
    for cid in candidate_ids:
        if cid in resumes_map:
            profiles.append(f"--- {resumes_map[cid]['name']} ({cid}) ---\n{resumes_map[cid]['content'][:1500]}")

    prompt = f"""Compare these candidates head-to-head for the role.

Requirements:
- Must-have: {json.dumps(requirements.get('must_have', []))}
- Nice-to-have: {json.dumps(requirements.get('nice_to_have', []))}
- Min experience: {requirements.get('min_experience_years', 0)} years

Candidates:
{chr(10).join(profiles)}

Provide a structured comparison with:
1. Side-by-side skills match table
2. Strengths of each candidate
3. Gaps of each candidate
4. Overall recommendation with reasoning"""

    resp = llm.invoke([HumanMessage(content=prompt)])
    return resp.content


def generate_interview_questions(candidate_id: str, requirements: dict, resume_content: str) -> str:
    """Generate tailored screening questions for a candidate."""
    llm = _get_llm()
    prompt = f"""Based on this candidate's resume and the job requirements, generate
targeted screening interview questions.

Job Requirements:
- Must-have: {json.dumps(requirements.get('must_have', []))}
- Key skills: {json.dumps(requirements.get('key_skills', []))}

Candidate Resume:
{resume_content[:2000]}

Generate:
1. 3 technical questions to verify claimed skills
2. 2 behavioral questions based on their experience
3. 1 question about potential gaps or concerns
4. 1 question to assess culture fit

Format each question with the reasoning behind why it's being asked."""

    resp = llm.invoke([HumanMessage(content=prompt)])
    return resp.content


# ── Workflow Node Functions ──────────────────────────────────────────────


def parse_jd_node(state: AgentState) -> dict:
    """Node: Parse the job description."""
    jd = state.get("job_description", "")
    if not jd:
        return {"messages": [AIMessage(content="⚠ No job description provided.")]}
    return {
        "messages": [AIMessage(content=f"📄 Job description loaded ({len(jd)} chars). Extracting requirements...")],
    }


def extract_requirements_node(state: AgentState) -> dict:
    """Node: Extract must-have and nice-to-have requirements."""
    jd = state.get("job_description", "")
    if not jd:
        return {"messages": [AIMessage(content="⚠ Cannot extract — no JD provided.")]}

    requirements = extract_requirements(jd)

    summary_parts = [f"📋 **Requirements Extracted for: {requirements.get('title', 'N/A')}**\n"]
    summary_parts.append(f"**Must-Have ({len(requirements.get('must_have', []))}):**")
    for r in requirements.get("must_have", []):
        summary_parts.append(f"  ✅ {r}")
    summary_parts.append(f"\n**Nice-to-Have ({len(requirements.get('nice_to_have', []))}):**")
    for r in requirements.get("nice_to_have", []):
        summary_parts.append(f"  ➕ {r}")
    if requirements.get("min_experience_years"):
        summary_parts.append(f"\n**Min Experience:** {requirements['min_experience_years']} years")

    return {
        "requirements": requirements,
        "messages": [AIMessage(content="\n".join(summary_parts))],
    }


def search_resumes_node(state: AgentState) -> dict:
    """Node: Search resumes using RAG based on extracted requirements."""
    requirements = state.get("requirements", {})
    client = state.get("mcp_client")

    # Ensure resumes are indexed using MCP client
    resumes = get_all_resumes_with_content(client)
    stats = index_resumes(resumes=resumes)

    # Build search query from requirements
    skills = requirements.get("key_skills", [])
    must_have = requirements.get("must_have", [])
    title = requirements.get("title", "")

    query = f"{title}. Skills: {', '.join(skills)}. Requirements: {', '.join(must_have[:5])}"
    results = search_resumes(query, top_k=INITIAL_SCREEN_COUNT)

    msg_parts = [f"🔍 **Search Results** (indexed {stats.get('total_resumes', 0)} resumes)\n"]
    msg_parts.append(f"Found **{len(results)}** matching candidates:\n")
    for i, r in enumerate(results, 1):
        msg_parts.append(f"  {i}. **{r['candidate_name']}** — similarity: {r['similarity_score']:.2%}")

    return {
        "candidates": results,
        "screening_round": 1,
        "messages": [AIMessage(content="\n".join(msg_parts))],
    }


def rank_candidates_node(state: AgentState) -> dict:
    """Node: Deep-rank candidates using LLM analysis (batched — single LLM call)."""
    candidates = state.get("candidates", [])
    requirements = state.get("requirements", {})
    screening_round = state.get("screening_round", 1)
    client = state.get("mcp_client")

    if not candidates:
        return {"messages": [AIMessage(content="⚠ No candidates to rank.")]}

    llm = _get_llm()

    # Load full resume content for each candidate using MCP client
    all_resumes = {r["id"]: r for r in get_all_resumes_with_content(client)}

    # Build a single prompt with ALL candidates (truncated summaries)
    candidate_summaries = []
    valid_candidates = []
    for candidate in candidates:
        rid = candidate["resume_id"]
        resume_data = all_resumes.get(rid)
        if not resume_data:
            continue
        valid_candidates.append(candidate)
        # Use a compact summary per candidate to fit in one prompt
        candidate_summaries.append(
            f"=== {resume_data['name']} (ID: {rid}) ===\n{resume_data['content'][:800]}"
        )

    prompt = f"""You are evaluating candidates for a job. Rate ALL candidates below.
Return ONLY a valid JSON array. Each element must have this schema:
[
  {{
    "id": "resume_id",
    "name": "candidate name",
    "overall_score": 85,
    "strengths": ["strength1", "strength2"],
    "gaps": ["gap1"],
    "recommendation": "strong_hire"
  }}
]

"recommendation" must be one of: "strong_hire", "hire", "maybe", "no_hire"
"overall_score" must be an integer 0-100.

Job Requirements:
- Title: {requirements.get('title', 'N/A')}
- Must-have: {json.dumps(requirements.get('must_have', []))}
- Nice-to-have: {json.dumps(requirements.get('nice_to_have', []))}
- Min experience: {requirements.get('min_experience_years', 0)} years

Candidates:
{chr(10).join(candidate_summaries)}

Return ONLY the JSON array, no other text."""

    resp = llm.invoke([HumanMessage(content=prompt)])
    text = resp.content.strip()

    # Strip markdown code fences if present
    if text.startswith("```"):
        text = "\n".join(text.split("\n")[1:])
    if text.endswith("```"):
        text = "\n".join(text.split("\n")[:-1])

    # Parse the batched response
    ranked = []
    try:
        analyses = json.loads(text)
        if isinstance(analyses, list):
            for item in analyses:
                rid = item.get("id", "")
                matching_candidate = next(
                    (c for c in valid_candidates if c["resume_id"] == rid), None
                )
                resume_data = all_resumes.get(rid)
                ranked.append({
                    "resume_id": rid,
                    "candidate_name": item.get("name", resume_data["name"] if resume_data else rid),
                    "similarity_score": matching_candidate.get("similarity_score", 0) if matching_candidate else 0,
                    "analysis": {
                        "overall_score": item.get("overall_score", 50),
                        "strengths": item.get("strengths", []),
                        "gaps": item.get("gaps", []),
                        "recommendation": item.get("recommendation", "maybe"),
                        "reasoning": f"Score: {item.get('overall_score', 50)}/100",
                    },
                })
    except json.JSONDecodeError:
        # Fallback: use similarity scores as ranking
        for candidate in valid_candidates:
            rid = candidate["resume_id"]
            resume_data = all_resumes.get(rid)
            ranked.append({
                "resume_id": rid,
                "candidate_name": resume_data["name"] if resume_data else rid,
                "similarity_score": candidate.get("similarity_score", 0),
                "analysis": {
                    "overall_score": int(candidate.get("similarity_score", 0) * 100),
                    "strengths": [],
                    "gaps": [],
                    "recommendation": "maybe",
                    "reasoning": "Ranked by semantic similarity (LLM parse failed).",
                },
            })

    # Sort by overall_score
    ranked.sort(key=lambda x: x["analysis"].get("overall_score", 0), reverse=True)

    # Apply screening round filter
    if screening_round == 1 and len(ranked) > INITIAL_SCREEN_COUNT:
        ranked = ranked[:INITIAL_SCREEN_COUNT]
    elif screening_round >= 2 and len(ranked) > FINAL_SCREEN_COUNT:
        ranked = ranked[:FINAL_SCREEN_COUNT]

    msg_parts = [f"📊 **Candidate Rankings (Round {screening_round})**\n"]
    for i, r in enumerate(ranked, 1):
        a = r["analysis"]
        rec_emoji = {"strong_hire": "🟢", "hire": "🔵", "maybe": "🟡", "no_hire": "🔴"}.get(
            a.get("recommendation", "maybe"), "⚪"
        )
        msg_parts.append(
            f"  {i}. {rec_emoji} **{r['candidate_name']}** — "
            f"Score: {a.get('overall_score', 'N/A')}/100 | "
            f"Rec: {a.get('recommendation', 'N/A')}"
        )
        if a.get("strengths"):
            msg_parts.append(f"     💪 {', '.join(a['strengths'][:3])}")
        if a.get("gaps"):
            msg_parts.append(f"     ⚠️  {', '.join(a['gaps'][:2])}")

    return {
        "rankings": ranked,
        "messages": [AIMessage(content="\n".join(msg_parts))],
    }


def generate_report_node(state: AgentState) -> dict:
    """Node: Generate a comprehensive match report."""
    rankings = state.get("rankings", [])
    requirements = state.get("requirements", {})

    if not rankings:
        return {"messages": [AIMessage(content="⚠ No rankings available to generate report.")]}

    llm = _get_llm()
    rankings_summary = json.dumps(
        [{"name": r["candidate_name"], "analysis": r["analysis"]} for r in rankings[:10]],
        indent=2,
    )

    prompt = f"""Generate a professional recruitment match report.

Role: {requirements.get('title', 'N/A')}
Requirements: {json.dumps(requirements, indent=2)}

Candidate Rankings:
{rankings_summary}

Create a report with:
1. Executive Summary (2-3 sentences)
2. Top Candidates (detailed analysis of top 3-5)
3. For each candidate: strengths, gaps, fit score, interview recommendations
4. Comparative Analysis
5. Final Hiring Recommendations
6. Suggested next steps

Use markdown formatting. Be specific and data-driven."""

    resp = llm.invoke([HumanMessage(content=prompt)])
    report = resp.content

    return {
        "report": report,
        "messages": [AIMessage(content=f"📝 **Match Report Generated**\n\n{report}")],
    }


def human_feedback_node(state: AgentState) -> dict:
    """Node: Process human feedback and potentially re-rank."""
    feedback = state.get("human_feedback", "")
    if not feedback:
        return {"messages": [AIMessage(content="✅ Workflow complete. No additional feedback.")]}

    llm = _get_llm()
    rankings = state.get("rankings", [])
    requirements = state.get("requirements", {})

    prompt = f"""The recruiter has provided feedback on the candidate rankings.

Current rankings:
{json.dumps([{"name": r["candidate_name"], "score": r["analysis"].get("overall_score")} for r in rankings], indent=2)}

Current requirements:
{json.dumps(requirements, indent=2)}

Recruiter feedback: "{feedback}"

Based on this feedback:
1. Should the requirements be adjusted? If so, how?
2. Should the rankings change? If so, what's the new order?
3. Explain your reasoning for any changes.

Provide a clear, actionable response."""

    resp = llm.invoke([HumanMessage(content=prompt)])
    return {"messages": [AIMessage(content=f"🔄 **Feedback Processed**\n\n{resp.content}")]}


def chat_node(state: AgentState) -> dict:
    """Node: Handle free-form conversational queries."""
    query = state.get("current_query", "")
    rankings = state.get("rankings", [])
    requirements = state.get("requirements", {})
    client = state.get("mcp_client")

    llm = _get_llm()
    all_resumes = {r["id"]: r for r in get_all_resumes_with_content(client)}

    # Build context
    context_parts = []
    if requirements:
        context_parts.append(f"Current Job: {requirements.get('title', 'N/A')}")
        context_parts.append(f"Requirements: {json.dumps(requirements)}")
    if rankings:
        context_parts.append("Current Rankings:")
        for i, r in enumerate(rankings, 1):
            context_parts.append(
                f"  {i}. {r['candidate_name']} (Score: {r['analysis'].get('overall_score', 'N/A')})"
            )

    # Check if query asks for comparison
    if any(kw in query.lower() for kw in ["compare", "versus", "vs", "side by side"]):
        # Find mentioned candidates
        mentioned = [r for r in rankings if any(
            n.lower() in query.lower() for n in r["candidate_name"].split()
        )]
        if len(mentioned) >= 2:
            cids = [m["resume_id"] for m in mentioned[:3]]
            comparison = compare_candidates(cids, requirements, all_resumes)
            return {"messages": [AIMessage(content=comparison)]}

    # Check if query asks for interview questions
    if any(kw in query.lower() for kw in ["interview", "screening", "questions"]):
        for r in rankings:
            if any(n.lower() in query.lower() for n in r["candidate_name"].split()):
                resume_data = all_resumes.get(r["resume_id"])
                if resume_data:
                    questions = generate_interview_questions(r["resume_id"], requirements, resume_data["content"])
                    return {"messages": [AIMessage(content=questions)]}

    # General chat with context
    system_msg = f"""You are an expert recruitment assistant. You help analyze resumes,
compare candidates, and provide hiring recommendations.

Current Context:
{chr(10).join(context_parts)}

Available candidate resumes (IDs): {list(all_resumes.keys())}

Answer the user's question thoroughly using the context above.
If they ask about specific candidates, reference their actual resume data.
If they ask to adjust requirements or re-rank, explain how this would affect results."""

    resp = llm.invoke([
        SystemMessage(content=system_msg),
        HumanMessage(content=query),
    ])
    return {"messages": [AIMessage(content=resp.content)]}


# ── Routing Logic ────────────────────────────────────────────────────────


def route_after_report(state: AgentState) -> str:
    """Decide whether to get human feedback or end."""
    if state.get("human_feedback"):
        return "human_feedback"
    return END


def route_entry(state: AgentState) -> str:
    """Route between workflow mode and chat mode."""
    mode = state.get("mode", "workflow")
    if mode == "chat":
        return "chat"
    return "parse_jd"


# ── Graph Builder ────────────────────────────────────────────────────────


def build_agent_graph() -> StateGraph:
    """
    Build the LangGraph agent workflow:
    START → Parse JD → Extract Requirements → Search Resumes →
    Rank Candidates → Generate Report → Human Feedback → END
    """
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("parse_jd", parse_jd_node)
    graph.add_node("extract_requirements", extract_requirements_node)
    graph.add_node("search_resumes", search_resumes_node)
    graph.add_node("rank_candidates", rank_candidates_node)
    graph.add_node("generate_report", generate_report_node)
    graph.add_node("human_feedback", human_feedback_node)
    graph.add_node("chat", chat_node)

    # Entry routing
    graph.add_conditional_edges(START, route_entry, {"parse_jd": "parse_jd", "chat": "chat"})

    # Workflow edges
    graph.add_edge("parse_jd", "extract_requirements")
    graph.add_edge("extract_requirements", "search_resumes")
    graph.add_edge("search_resumes", "rank_candidates")
    graph.add_edge("rank_candidates", "generate_report")

    # After report: feedback or end
    graph.add_conditional_edges(
        "generate_report",
        route_after_report,
        {"human_feedback": "human_feedback", END: END},
    )
    graph.add_edge("human_feedback", END)

    # Chat always ends
    graph.add_edge("chat", END)

    return graph


def compile_agent():
    """Compile the agent graph into a runnable."""
    graph = build_agent_graph()
    return graph.compile()


# ── High-Level API ───────────────────────────────────────────────────────


class ProfileMatchingAgent:
    """
    High-level wrapper around the LangGraph agent for easy usage.
    Supports both full workflow runs and conversational queries.
    """

    def __init__(self, mcp_client: Optional[MCPClientManager] = None):
        # If mcp_client is passed, use it; otherwise create a new one
        self.mcp_client = mcp_client if mcp_client is not None else MCPClientManager()
        self._own_client = mcp_client is None
        self.app = compile_agent()
        self._state: dict = {
            "messages": [],
            "job_description": "",
            "requirements": {},
            "candidates": [],
            "rankings": [],
            "screening_round": 0,
            "report": "",
            "human_feedback": "",
            "mode": "workflow",
            "current_query": "",
        }

    def close(self):
        """Shut down the MCP client if we own it."""
        if hasattr(self, "_own_client") and self._own_client and hasattr(self, "mcp_client") and self.mcp_client:
            try:
                self.mcp_client.close()
            except Exception:
                pass
            self.mcp_client = None

    def __del__(self):
        self.close()

    def run_full_workflow(self, jd_text: str, feedback: str = "") -> dict:
        """Run the complete matching workflow for a job description."""
        state = {
            "messages": [HumanMessage(content=f"Match candidates for this job:\n{jd_text}")],
            "job_description": jd_text,
            "requirements": {},
            "candidates": [],
            "rankings": [],
            "screening_round": 0,
            "report": "",
            "human_feedback": feedback,
            "mode": "workflow",
            "current_query": "",
            "mcp_client": self.mcp_client,
        }

        result = self.app.invoke(state)
        self._state = result
        return result

    def chat(self, query: str) -> str:
        """Send a conversational query to the agent."""
        state = {
            **self._state,
            "messages": [HumanMessage(content=query)],
            "mode": "chat",
            "current_query": query,
            "mcp_client": self.mcp_client,
        }

        result = self.app.invoke(state)

        # Update persistent state with new rankings/requirements if changed
        for key in ("requirements", "rankings", "candidates", "report"):
            if result.get(key):
                self._state[key] = result[key]

        # Return the last AI message
        ai_messages = [m for m in result.get("messages", []) if isinstance(m, AIMessage)]
        return ai_messages[-1].content if ai_messages else "No response generated."

    def multi_round_screen(self, jd_text: str) -> dict:
        """
        Multi-round screening:
        Round 1: Initial screen (top N from all resumes)
        Round 2: Deep analysis of top candidates
        Round 3: Final hire/no-hire recommendation
        """
        # Round 1: Full workflow
        result = self.run_full_workflow(jd_text)
        round1_rankings = result.get("rankings", [])

        # Round 2: Deep analysis of top candidates
        if len(round1_rankings) > FINAL_SCREEN_COUNT:
            top_ids = [r["resume_id"] for r in round1_rankings[:FINAL_SCREEN_COUNT]]
            result["candidates"] = [r for r in round1_rankings if r["resume_id"] in top_ids]
            result["screening_round"] = 2
            result["mode"] = "workflow"
            result["mcp_client"] = self.mcp_client

            # Re-rank with deeper analysis
            deeper = rank_candidates_node(result)
            result["rankings"] = deeper.get("rankings", result["rankings"])

        # Round 3: Generate final recommendations
        llm = _get_llm()
        final_rankings = result.get("rankings", [])[:FINAL_SCREEN_COUNT]
        prompt = f"""Based on multi-round screening, provide FINAL hire/no-hire decisions.

Role: {result.get('requirements', {}).get('title', 'N/A')}

Final Candidates:
{json.dumps([{"name": r["candidate_name"], "analysis": r["analysis"]} for r in final_rankings], indent=2)}

For each candidate provide:
1. HIRE or NO HIRE decision
2. Confidence level (high/medium/low)
3. Key justification (2-3 sentences)
4. Suggested compensation range positioning (low/mid/high within band)

Be decisive. If borderline, provide specific improvement areas."""

        resp = llm.invoke([HumanMessage(content=prompt)])
        result["report"] = resp.content
        result["screening_round"] = 3
        self._state = result
        return result

    def get_state(self) -> dict:
        """Get the current agent state."""
        return self._state

    def explain_ranking(self, candidate_name: str) -> str:
        """Explain why a candidate received their ranking."""
        for r in self._state.get("rankings", []):
            if candidate_name.lower() in r.get("candidate_name", "").lower():
                a = r.get("analysis", {})
                return (
                    f"**{r['candidate_name']}** — Score: {a.get('overall_score', 'N/A')}/100\n\n"
                    f"**Recommendation:** {a.get('recommendation', 'N/A')}\n\n"
                    f"**Reasoning:** {a.get('reasoning', 'No reasoning available')}\n\n"
                    f"**Strengths:** {', '.join(a.get('strengths', []))}\n\n"
                    f"**Gaps:** {', '.join(a.get('gaps', []))}\n\n"
                    f"**Must-Have Match:** {a.get('must_have_match', 'N/A')}%\n"
                    f"**Nice-to-Have Match:** {a.get('nice_to_have_match', 'N/A')}%\n"
                    f"**Experience Match:** {a.get('experience_match', 'N/A')}%"
                )
        return f"Candidate '{candidate_name}' not found in current rankings."
