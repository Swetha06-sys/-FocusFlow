"""Context-aware local task planner used when an LLM is unavailable."""

from __future__ import annotations

from datetime import date, timedelta
import re


_DOMAIN_TEMPLATES = {
    "genai_interview": [
        ("Refresh Python for interview coding", "Practice core data structures, problem decomposition, and clear time/space complexity explanations.", 75, "High", "Coding fundamentals are a frequent interview screen and support every later topic."),
        ("Review machine-learning foundations", "Revise train/validation splits, overfitting, evaluation metrics, feature engineering, and model trade-offs.", 60, "High", "ML fundamentals let you explain why a modeling approach fits a problem."),
        ("Explain LLM fundamentals aloud", "Review tokenization, embeddings, attention, context windows, inference, and common model trade-offs.", 55, "High", "LLM concepts are central to a GenAI Engineer interview."),
        ("Design a retrieval-augmented generation pipeline", "Walk through ingestion, chunking, retrieval, reranking, prompting, citations, and evaluation for one realistic use case.", 65, "High", "RAG design is a core applied GenAI skill and often needs an end-to-end explanation."),
        ("Compare vector databases and retrieval choices", "Compare indexing, metadata filters, hybrid search, latency, and update patterns for a small example corpus.", 40, "Medium", "Database trade-offs deepen the RAG design discussion after core retrieval concepts."),
        ("Build a small LangChain and LangGraph example", "Trace a LangChain retrieval chain, then sketch a LangGraph stateful workflow with branching or retries.", 65, "Medium", "Framework fluency is useful, but should follow understanding of the underlying LLM and RAG concepts."),
        ("Review GenAI MLOps and deployment", "Cover evaluation in CI, observability, model/version management, secrets, scaling, and safe production rollouts.", 55, "High", "Production readiness is essential for an engineering role, not just a prototype."),
        ("Run a timed technical mock interview", "Answer coding, ML, RAG architecture, and production questions; record gaps and revisit the weakest topic.", 60, "High", "A mock interview validates recall and communication across all technical areas."),
    ],
    "business_launch": [
        ("Research the market and validate target customers", "Compare competing stores, test demand, define the ideal customer, and note a focused product niche.", 75, "High", "Evidence of demand reduces the risk of investing in the wrong assortment."),
        ("Build the business plan and unit economics", "Set launch goals, pricing, budget, fulfilment assumptions, and a 30-day milestone checklist.", 60, "High", "A viable plan and margins guide inventory and launch decisions."),
        ("Create store branding and product positioning", "Choose a name, visual direction, value proposition, and consistent product tone for the target shopper.", 75, "High", "A clear identity helps shoppers distinguish the store and supports every launch message."),
        ("Select the opening range and confirm inventory", "Choose initial styles, sizes, quantities, suppliers, lead times, and a replenishment approach.", 90, "High", "Accurate stock and supplier timing are prerequisites for accepting orders."),
        ("Develop and test the online store website", "Configure product pages, size and fit details, checkout, shipping, returns, analytics, and mobile layouts.", 120, "High", "The storefront must support a complete, trustworthy purchase before launch."),
        ("Prepare launch marketing and a promotion calendar", "Create email and social content, a launch offer, audience segments, and a week-one posting schedule.", 90, "Medium", "Marketing converts the validated offer into launch traffic once the store is ready."),
        ("Run a pre-launch order and fulfilment check", "Place a test order and verify payment, inventory updates, confirmation emails, packing, and returns steps.", 45, "High", "A final operational check catches customer-facing launch failures before opening."),
    ],
    "software_development": [
        ("Turn the request into acceptance criteria", "Clarify user needs, edge cases, constraints, and observable success conditions before implementation.", 45, "High", "Clear acceptance criteria prevent building the wrong behavior."),
        ("Choose the architecture and implementation boundaries", "Identify interfaces, data flow, dependencies, security considerations, and the smallest viable design.", 60, "High", "A sound design reduces rework and exposes integration risks before coding."),
        ("Implement the core user-facing behavior", "Build the primary flow in small, reviewable increments and keep changes aligned with acceptance criteria.", 150, "High", "The core behavior delivers the requested capability."),
        ("Add integrations, validation, and failure handling", "Connect required services or persistence and handle invalid input, timeouts, and expected errors.", 90, "Medium", "Reliable boundaries make the feature usable beyond the happy path."),
        ("Run automated testing for acceptance criteria and edge cases", "Run focused unit and integration tests, then verify the primary workflow end to end.", 75, "High", "Testing protects expected behavior and catches regressions before release."),
        ("Deploy safely and verify production behavior", "Prepare configuration and secrets, deploy through the normal release path, and check logs and health.", 60, "Medium", "A verified deployment confirms the change works in its real environment."),
    ],
    "personal_productivity": [
        ("Choose the most important outcomes for today", "List your active commitments and select the one to three results that matter most.", 15, "High", "A short outcome list makes priorities explicit before the day fills up."),
        ("Prioritize tasks by impact, urgency, and dependencies", "Mark deadlines and blockers, then order the remaining tasks by importance rather than effort alone.", 15, "High", "Deadline and dependency awareness prevents urgent work from being overlooked."),
        ("Build a realistic daily schedule with focus blocks", "Place high-priority work into available time, add breaks and transition buffers, and leave slack for interruptions.", 20, "High", "A capacity-aware schedule turns priorities into achievable work blocks."),
        ("Track progress and reset the next actions", "Check off finished work, move incomplete tasks intentionally, and choose the next day's first action.", 10, "Medium", "A brief review preserves momentum without letting unfinished work disappear."),
    ],
}

_CATEGORY_TEMPLATES = {
    "create": [
        ("Define the outcome and success criteria", "Be specific about what finished looks like.", 10, "High"),
        ("Gather requirements, tools, and references", "Collect what you need before starting the main work.", 20, "High"),
        ("Complete the core work", "Focus on the essential deliverable before polishing.", 60, "Medium"),
        ("Review, test, and refine the result", "Check the outcome against your success criteria.", 25, "Low"),
    ],
    "research": [
        ("Clarify the question and scope", "Write down what you need to learn and what is out of scope.", 10, "High"),
        ("Find reliable sources and useful examples", "Prioritize current, credible information.", 25, "High"),
        ("Review and summarize the key findings", "Group the most relevant information into clear themes.", 40, "Medium"),
        ("Capture takeaways and decide next steps", "Turn what you learned into a short list of actions.", 15, "Low"),
    ],
    "organize": [
        ("Define the end state and list what needs attention", "Choose a clear, manageable area to start with.", 10, "High"),
        ("Gather supplies and sort items into groups", "Separate keep, move, donate, and discard items as needed.", 20, "High"),
        ("Organize the items or information", "Work through one group at a time and give everything a place.", 45, "Medium"),
        ("Review the result and set a simple upkeep routine", "Make sure the setup is easy to maintain.", 10, "Low"),
    ],
    "plan": [
        ("Set the goal, constraints, and must-haves", "Note the outcome, budget, timing, and any non-negotiables.", 15, "High"),
        ("Research options and gather requirements", "Compare a few practical options before committing.", 30, "High"),
        ("Build the plan and schedule the key actions", "Put the most important steps in a sensible order.", 35, "Medium"),
        ("Check for gaps and confirm the first next step", "Make the plan realistic and easy to begin.", 15, "Low"),
    ],
    "generic": [
        ("Define what done looks like", "Write down the result you want and any important constraints.", 10, "High"),
        ("Break the work into parts and gather what you need", "List dependencies, tools, and information before you begin.", 20, "High"),
        ("Work through the main task", "Handle the most important part first, then continue in order.", 45, "Medium"),
        ("Review progress and finish any loose ends", "Check the result and identify a clear follow-up if needed.", 15, "Low"),
    ],
}

_GENAI_INTERVIEW_WORDS = re.compile(
    r"\b(gen\s*ai|generative\s+ai|llm|machine\s+learning|ml|rag|langchain|langgraph|"
    r"vector\s+database|genai\s+engineer)\b",
    re.I,
)
_INTERVIEW_WORDS = re.compile(r"\b(interview|interviewing|job\s+screen)\b", re.I)
_BUSINESS_WORDS = re.compile(
    r"\b(launch|start|open)\b.{0,50}\b(store|business|shop|brand|startup|company)\b|"
    r"\b(store|business|shop|brand|startup|company)\b.{0,50}\b(launch|start|open)\b|"
    r"\b(e-?commerce|online\s+store|business\s+launch)\b",
    re.I,
)
_SOFTWARE_WORDS = re.compile(
    r"\b(software|application|app|website|web\s+site|web\s+app|mobile\s+app|api|feature|codebase|"
    r"programming|developer|develop|deployment|deploy)\b",
    re.I,
)
_PRODUCTIVITY_WORDS = re.compile(
    r"\b(daily|day|productivity|prioriti[sz]e|schedule|routine|"
    r"plan\s+my\s+work|organis[ez]\s+my\s+(daily\s+)?(work|tasks?))\b",
    re.I,
)
_RESEARCH_WORDS = re.compile(r"\b(research|learn|study|understand|investigate|compare|analyze|analyse)\b", re.I)
_ORGANIZE_WORDS = re.compile(r"\b(organize|organise|clean|declutter|sort)\b", re.I)
_PLAN_WORDS = re.compile(r"\b(plan|prepare|schedule|arrange|book|organize|organise)\b", re.I)
_RELATIVE_DEADLINE = re.compile(r"\b(?:in|within|over\s+the\s+next)\s+(\d{1,3})\s+days?\b", re.I)
_SCOPE_WORDS = re.compile(
    r"\b(complete|full|entire|major|comprehensive|launch|production[- ]ready|"
    r"from\s+scratch|end[- ]to[- ]end)\b",
    re.I,
)


def _category(task: str) -> str:
    """Choose the most specific matching domain before broad action categories."""
    if _GENAI_INTERVIEW_WORDS.search(task) and _INTERVIEW_WORDS.search(task):
        return "genai_interview"
    if _BUSINESS_WORDS.search(task):
        return "business_launch"
    if _SOFTWARE_WORDS.search(task):
        return "software_development"
    if _PRODUCTIVITY_WORDS.search(task):
        return "personal_productivity"
    if _RESEARCH_WORDS.search(task):
        return "research"
    if _ORGANIZE_WORDS.search(task):
        return "organize"
    if _PLAN_WORDS.search(task):
        return "plan"
    if re.search(r"\b(write|create|build|make|design|develop|launch|draft|code|ship)\b", task, re.I):
        return "create"
    return "generic"


def infer_deadline(task: str, start_date: date | None = None) -> date | None:
    """Infer a relative day deadline from common natural-language phrasing."""
    match = _RELATIVE_DEADLINE.search(task)
    if not match:
        return None
    days = int(match.group(1))
    if not 1 <= days <= 365:
        return None
    return (start_date or date.today()) + timedelta(days=days)


def format_duration(minutes: int) -> str:
    """Render a duration in a compact, human-readable form."""
    if minutes < 60:
        return f"{minutes} min"
    hours, remainder = divmod(minutes, 60)
    if not remainder:
        return f"{hours} hr" if hours == 1 else f"{hours} hrs"
    return f"{hours} hr {remainder} min"


def build_plan(task: str) -> dict:
    """Create actionable domain-aware steps with priorities and rough effort estimates."""
    clean_task = " ".join(task.split()).strip()
    if not clean_task:
        raise ValueError("Task description cannot be empty.")

    category = _category(clean_task)
    domain_specific = category in _DOMAIN_TEMPLATES
    templates = _DOMAIN_TEMPLATES[category] if domain_specific else _CATEGORY_TEMPLATES[category]

    complexity = 1.0
    if len(clean_task.split()) > 16:
        complexity *= 1.15
    if _SCOPE_WORDS.search(clean_task):
        complexity *= 1.2 if domain_specific else 1.35

    steps = []
    for index, template in enumerate(templates):
        if domain_specific:
            title, detail, minutes, priority, priority_reason = template
            if category == "business_launch":
                subject = re.search(r"\b(?:online|e-?commerce)\s+([a-z][a-z-]*)\s+(?:store|shop)\b", clean_task, re.I)
                if subject:
                    detail = detail.replace("target shopper", f"{subject.group(1)} shopper")
            elif category == "software_development":
                subject = re.search(r"\b(?:build|create|develop|ship)\s+(?:a|an|the)?\s*([^,.!?]{2,70})", clean_task, re.I)
                if subject and index == 2:
                    title = f"Implement the core behavior for {subject.group(1).strip()}"
            elif category == "genai_interview" and re.search(r"\b7\s+days?\b", clean_task, re.I):
                detail = f"{detail} Use the seven-day window to revisit weak areas before the mock interview."
        else:
            title, detail, minutes, priority = template
            priority_reason = ""
            if index == 2:
                title = f"{title}: {clean_task.rstrip('.!?')}"

        estimate = max(5, round(minutes * complexity / 5) * 5)
        step = {
            "title": title,
            "detail": detail,
            "priority": priority,
            "minutes": estimate,
            "completed": False,
        }
        if priority_reason:
            step["priority_reason"] = priority_reason
        steps.append(step)
    return {
        "task": clean_task,
        "category": category,
        "steps": steps,
        "total_minutes": sum(step["minutes"] for step in steps),
    }
