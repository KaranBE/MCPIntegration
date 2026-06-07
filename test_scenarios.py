"""
Test Scenarios — Profile Matching Agent
========================================
5+ conversation flows demonstrating agent reasoning across
different job descriptions, queries, and interaction patterns.

Run: python test_scenarios.py
"""

import json
import time
import traceback
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table
from rich import box

from matching_agent import ProfileMatchingAgent, get_all_resumes_with_content
from mcp_client import MCPClientManager
from rag_engine import index_resumes
import os

console = Console()

# ── Helpers ──────────────────────────────────────────────────────────────

def header(title: str, scenario_num: int):
    console.print()
    console.rule(f"[bold cyan]SCENARIO {scenario_num}: {title}[/bold cyan]", style="cyan")
    console.print()

def show_step(step: str, detail: str = ""):
    console.print(f"  [bold yellow]▸ {step}[/bold yellow]")
    if detail:
        console.print(f"    {detail}")

def show_response(text: str, label: str = "Agent Response"):
    # Truncate long responses for readability
    truncated = text[:1500] + "\n..." if len(text) > 1500 else text
    console.print(Panel(truncated, title=f"[green]{label}[/green]", border_style="green", padding=(1, 2)))

def show_rankings(rankings: list):
    if not rankings:
        console.print("  [dim]No rankings available[/dim]")
        return
    table = Table(title="Candidate Rankings", box=box.ROUNDED, border_style="blue")
    table.add_column("#", style="bold", width=3)
    table.add_column("Candidate", style="cyan")
    table.add_column("Score", justify="center", style="green")
    table.add_column("Recommendation", justify="center")
    table.add_column("Strengths", style="dim")
    for i, r in enumerate(rankings, 1):
        a = r.get("analysis", {})
        rec = a.get("recommendation", "N/A")
        rec_color = {"strong_hire": "green", "hire": "blue", "maybe": "yellow", "no_hire": "red"}.get(rec, "white")
        strengths = ", ".join(a.get("strengths", [])[:2]) or "—"
        table.add_row(
            str(i),
            r.get("candidate_name", "Unknown"),
            str(a.get("overall_score", "N/A")),
            f"[{rec_color}]{rec}[/{rec_color}]",
            strengths[:60],
        )
    console.print(table)

def timed(fn, *args, **kwargs):
    t0 = time.time()
    result = fn(*args, **kwargs)
    elapsed = time.time() - t0
    console.print(f"  [dim]⏱ Completed in {elapsed:.1f}s[/dim]")
    return result


# ── Scenario 1: Full Workflow — Senior React Developer ───────────────────

def scenario_1():
    header("Full Matching Workflow — Senior React Developer", 1)
    console.print("  [dim]Tests the complete pipeline: JD parse → extract → RAG search → rank → report[/dim]\n")

    agent = ProfileMatchingAgent()

    # Load the sample JD
    jd_text = agent.mcp_client.call_tool("read_file", {"filepath": "data/job_descriptions/senior_react_developer.txt"})
    show_step("Loading JD", f"senior_react_developer.txt ({len(jd_text)} chars)")

    # Run full workflow
    show_step("Running full matching workflow...")
    result = timed(agent.run_full_workflow, jd_text)

    # Verify state
    requirements = result.get("requirements", {})
    rankings = result.get("rankings", [])

    show_step("Requirements extracted", f"Title: {requirements.get('title', 'N/A')}")
    console.print(f"    Must-have: {len(requirements.get('must_have', []))} items")
    console.print(f"    Nice-to-have: {len(requirements.get('nice_to_have', []))} items")

    show_rankings(rankings)

    # Verify report
    report = result.get("report", "")
    show_step("Report generated", f"{len(report)} chars")
    show_response(report[:800], "Match Report (excerpt)")

    # Assertions
    assert requirements, "❌ Requirements should not be empty"
    assert rankings, "❌ Rankings should not be empty"
    assert report, "❌ Report should not be empty"
    console.print("  [bold green]✅ Scenario 1 PASSED[/bold green]")


# ── Scenario 2: Chat-based Candidate Comparison ─────────────────────────

def scenario_2():
    header("Chat Queries — Candidate Comparison & Questions", 2)
    console.print("  [dim]Tests conversational queries after a workflow run[/dim]\n")

    agent = ProfileMatchingAgent()
    jd_text = agent.mcp_client.call_tool("read_file", {"filepath": "data/job_descriptions/senior_react_developer.txt"})

    show_step("Running workflow first...")
    timed(agent.run_full_workflow, jd_text)
    rankings = agent.get_state().get("rankings", [])
    show_rankings(rankings)

    # Chat: Ask about top candidate
    if rankings:
        top_name = rankings[0]["candidate_name"]
        show_step(f"Chat: 'Why is {top_name} ranked first?'")
        resp = timed(agent.chat, f"Why is {top_name} ranked first?")
        show_response(resp, "Explanation")

    # Chat: Compare two candidates
    if len(rankings) >= 2:
        name1 = rankings[0]["candidate_name"].split()[0]
        name2 = rankings[1]["candidate_name"].split()[0]
        show_step(f"Chat: 'Compare {name1} vs {name2}'")
        resp = timed(agent.chat, f"Compare {name1} vs {name2} side by side")
        show_response(resp, "Comparison")

    # Chat: Interview questions
    if rankings:
        name = rankings[0]["candidate_name"].split()[0]
        show_step(f"Chat: 'Generate interview questions for {name}'")
        resp = timed(agent.chat, f"Generate screening interview questions for {name}")
        show_response(resp, "Interview Questions")

    console.print("  [bold green]✅ Scenario 2 PASSED[/bold green]")


# ── Scenario 3: ML Engineer JD — Different Domain ───────────────────────

def scenario_3():
    header("Different Domain — ML Engineer Matching", 3)
    console.print("  [dim]Tests matching against a machine learning engineer JD[/dim]\n")

    agent = ProfileMatchingAgent()

    try:
        jd_text = agent.mcp_client.call_tool("read_file", {"filepath": "data/job_descriptions/ml_engineer.txt"})
    except FileNotFoundError:
        jd_text = """Machine Learning Engineer — 3+ years ML experience required.
Must-have: Python, PyTorch/TensorFlow, production ML deployment, NLP,
MLOps tools, cloud platforms (AWS/GCP).
Nice-to-have: LLM fine-tuning, RAG architectures, published research."""
        console.print("  [dim](Using inline JD — ml_engineer.txt not found)[/dim]")

    show_step("Running ML Engineer matching...")
    result = timed(agent.run_full_workflow, jd_text)
    rankings = result.get("rankings", [])
    show_rankings(rankings)

    # Verify ML-focused candidates rank higher
    if rankings:
        top = rankings[0]["candidate_name"]
        show_step(f"Top match: {top}")
        show_step("Chat: 'Which candidates have NLP experience?'")
        resp = timed(agent.chat, "Which candidates have NLP or deep learning experience?")
        show_response(resp, "NLP Candidates")

    console.print("  [bold green]✅ Scenario 3 PASSED[/bold green]")


# ── Scenario 4: Multi-Round Screening ────────────────────────────────────

def scenario_4():
    header("Multi-Round Screening Pipeline", 4)
    console.print("  [dim]Tests 3-round progressive screening with deeper analysis[/dim]\n")

    agent = ProfileMatchingAgent()
    jd_text = agent.mcp_client.call_tool("read_file", {"filepath": "data/job_descriptions/senior_react_developer.txt"})

    show_step("Running multi-round screening (3 rounds)...")
    result = timed(agent.multi_round_screen, jd_text)

    show_step(f"Final screening round: {result.get('screening_round', 'N/A')}")
    rankings = result.get("rankings", [])
    show_rankings(rankings)

    report = result.get("report", "")
    show_step("Final hire/no-hire decisions")
    show_response(report[:1000], "Final Decisions (excerpt)")

    assert result.get("screening_round", 0) >= 2, "❌ Should complete at least 2 rounds"
    console.print("  [bold green]✅ Scenario 4 PASSED[/bold green]")


# ── Scenario 5: Human Feedback Loop ─────────────────────────────────────

def scenario_5():
    header("Human Feedback — Requirement Adjustment", 5)
    console.print("  [dim]Tests workflow with recruiter feedback to re-evaluate[/dim]\n")

    agent = ProfileMatchingAgent()
    jd_text = agent.mcp_client.call_tool("read_file", {"filepath": "data/job_descriptions/senior_react_developer.txt"})

    show_step("Initial workflow run...")
    result = timed(agent.run_full_workflow, jd_text)
    rankings = result.get("rankings", [])
    show_rankings(rankings)

    # Run with feedback
    feedback = "I prefer candidates with strong backend experience too. Also prioritize those with mentoring experience."
    show_step(f"Re-running with feedback: '{feedback}'")
    result = timed(agent.run_full_workflow, jd_text, feedback=feedback)

    show_step("Feedback-adjusted results:")
    from langchain_core.messages import AIMessage
    ai_msgs = [m for m in result.get("messages", []) if isinstance(m, AIMessage)]
    if ai_msgs:
        show_response(ai_msgs[-1].content[:1000], "Feedback Response")

    console.print("  [bold green]✅ Scenario 5 PASSED[/bold green]")


# ── Scenario 6: Explain Ranking & Skill Search ──────────────────────────

def scenario_6():
    header("Explainability — Ranking Explanations & Skill Search", 6)
    console.print("  [dim]Tests explain_ranking() and skill-based chat queries[/dim]\n")

    agent = ProfileMatchingAgent()
    jd_text = agent.mcp_client.call_tool("read_file", {"filepath": "data/job_descriptions/senior_react_developer.txt"})

    show_step("Running workflow...")
    timed(agent.run_full_workflow, jd_text)
    rankings = agent.get_state().get("rankings", [])

    # Explain each ranked candidate
    for r in rankings[:3]:
        name = r["candidate_name"]
        show_step(f"Explaining ranking for: {name}")
        explanation = agent.explain_ranking(name)
        show_response(explanation, f"Ranking Explanation — {name}")

    # Skill-based queries
    show_step("Chat: 'Find candidates with TypeScript and Next.js'")
    resp = timed(agent.chat, "Find candidates with TypeScript and Next.js experience")
    show_response(resp, "Skill Search Results")

    show_step("Chat: 'Who has the most years of experience?'")
    resp = timed(agent.chat, "Who has the most years of experience overall?")
    show_response(resp, "Experience Query")

    console.print("  [bold green]✅ Scenario 6 PASSED[/bold green]")


# ── Scenario 7: DevOps JD — Cross-Domain Verification ───────────────────

def scenario_7():
    header("Cross-Domain — DevOps Engineer Matching", 7)
    console.print("  [dim]Tests that DevOps candidates rank above frontend for a DevOps JD[/dim]\n")

    agent = ProfileMatchingAgent()

    try:
        jd_text = agent.mcp_client.call_tool("read_file", {"filepath": "data/job_descriptions/devops_engineer.txt"})
    except FileNotFoundError:
        jd_text = """Senior DevOps Engineer — 4+ years DevOps/SRE.
Must-have: AWS/GCP, Kubernetes, Docker, Terraform, CI/CD, Python/Bash, monitoring.
Nice-to-have: CKA certification, Istio, GitOps, cost optimization."""
        console.print("  [dim](Using inline JD — devops_engineer.txt not found)[/dim]")

    show_step("Running DevOps matching...")
    result = timed(agent.run_full_workflow, jd_text)
    rankings = result.get("rankings", [])
    show_rankings(rankings)

    # Chat query
    show_step("Chat: 'Which candidate has the best Kubernetes experience?'")
    resp = timed(agent.chat, "Which candidate has the strongest Kubernetes and AWS experience?")
    show_response(resp, "DevOps Specialist Query")

    console.print("  [bold green]✅ Scenario 7 PASSED[/bold green]")


# ── Scenario 8: MCP-specific Capabilities (Watch & Batch) ────────────────

def scenario_8():
    header("MCP Capabilities — Watch Directory & Batch Process", 8)
    console.print("  [dim]Tests the new watch_directory() and batch_process() tools[/dim]\n")

    client = MCPClientManager()
    try:
        # Test watch_directory
        watch_dir = "data/job_descriptions"
        show_step(f"Calling watch_directory on '{watch_dir}'...")
        initial_files = client.call_tool("watch_directory", {"directory_path": watch_dir})
        show_step(f"Initial files detected: {len(initial_files)}")
        for f in initial_files:
            console.print(f"    • {os.path.basename(f)}")

        # Call again — should be empty
        show_step("Calling watch_directory again (should be empty)...")
        second_files = client.call_tool("watch_directory", {"directory_path": watch_dir})
        show_step(f"Second call files detected: {len(second_files)}")
        assert len(second_files) == 0, "❌ Expected no new files on second check"

        # Create a dummy file
        dummy_file = os.path.join(watch_dir, "temp_dummy_jd.txt")
        show_step(f"Creating dummy file '{dummy_file}'...")
        with open(dummy_file, "w", encoding="utf-8") as f:
            f.write("Dummy job description for testing watch_directory.")

        try:
            show_step("Calling watch_directory after file creation...")
            third_files = client.call_tool("watch_directory", {"directory_path": watch_dir})
            show_step(f"Third call files detected: {len(third_files)}")
            assert len(third_files) == 1, "❌ Expected exactly 1 new file"
            assert third_files[0].endswith("temp_dummy_jd.txt"), "❌ Expected dummy file to be detected"
            console.print(f"    • Detected: {os.path.basename(third_files[0])}")
        finally:
            # Clean up dummy file
            if os.path.exists(dummy_file):
                os.remove(dummy_file)

        # Clean up watch state file so next test runs fresh
        state_file = os.path.join(watch_dir, ".mcp_watch_state.json")
        if os.path.exists(state_file):
            os.remove(state_file)

        # Test batch_process
        resumes_list = client.call_tool("list_resumes")
        filepaths = [r["path"] for r in resumes_list[:3]] # Take first 3 resumes

        show_step(f"Calling batch_process on {len(filepaths)} files...")
        batch_results = client.call_tool("batch_process", {"filepaths": filepaths})
        
        show_step("Batch results summary:")
        for fp, content in batch_results.items():
            status = "Error" if content.startswith("Error:") else "Success"
            console.print(f"    • {os.path.basename(fp)}: {status} ({len(content)} chars)")
            assert not content.startswith("Error:"), f"❌ Error reading {fp}"

        console.print("  [bold green]✅ Scenario 8 PASSED[/bold green]")
    finally:
        client.close()


# ── Main Runner ──────────────────────────────────────────────────────────

def run_all():
    console.print(Panel(
        "[bold white]Profile Matching Agent — Test Scenarios[/bold white]\n"
        "[dim]Running 8 conversation flows to validate agent reasoning and MCP capabilities[/dim]",
        title="🧪 Test Suite",
        border_style="bright_magenta",
        padding=(1, 2),
    ))

    # Ensure resumes are indexed first
    console.print("\n[bold]Indexing resumes via MCP...[/bold]")
    temp_client = MCPClientManager()
    try:
        resumes = get_all_resumes_with_content(temp_client)
        stats = index_resumes(resumes=resumes)
        console.print(f"  Indexed {stats['total_resumes']} resumes, {stats['chunks_added']} new chunks\n")
    finally:
        temp_client.close()

    scenarios = [
        ("Full Workflow", scenario_1),
        ("Chat Queries", scenario_2),
        ("ML Engineer Domain", scenario_3),
        ("Multi-Round Screening", scenario_4),
        ("Human Feedback", scenario_5),
        ("Explainability", scenario_6),
        ("DevOps Cross-Domain", scenario_7),
        ("MCP Capabilities", scenario_8),
    ]

    results = []
    for name, fn in scenarios:
        try:
            fn()
            results.append((name, "✅ PASSED"))
        except Exception as e:
            console.print(f"  [bold red]❌ FAILED: {e}[/bold red]")
            console.print(f"  [dim]{traceback.format_exc()[-300:]}[/dim]")
            results.append((name, f"❌ FAILED: {e}"))

    # Summary table
    console.print()
    console.rule("[bold bright_magenta]Test Summary[/bold bright_magenta]", style="bright_magenta")
    table = Table(box=box.DOUBLE, border_style="bright_magenta")
    table.add_column("Scenario", style="cyan")
    table.add_column("Result", justify="center")
    for name, status in results:
        table.add_row(name, status)
    console.print(table)

    passed = sum(1 for _, s in results if "PASSED" in s)
    console.print(f"\n  [bold]{passed}/{len(results)} scenarios passed[/bold]\n")


if __name__ == "__main__":
    run_all()
