# FocusFlow — AI Task Assistant

FocusFlow is a Streamlit AI task-planning assistant that transforms natural-language goals into actionable, prioritized steps with focused-work estimates, intelligent daily scheduling, and progress tracking. It uses OpenAI when configured and includes an offline planning fallback. Completion state and progress remain available for the current browser session.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. Without an API key, FocusFlow uses a domain-aware offline planner for GenAI/ML interview preparation, business launches, software development, and personal productivity. Set an OpenAI API key to enable LLM-generated plans:

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="gpt-4o-mini"  # optional
streamlit run app.py
```

Alternatively, add `OPENAI_API_KEY = "your-key"` to `.streamlit/secrets.toml`. Never commit credentials. When configured, task text, deadline, and daily availability are sent to OpenAI. If credentials are missing or OpenAI cannot provide a valid response, FocusFlow clearly reports that it is using the local heuristic planner instead. The daily scheduler is local and respects the selected deadline and daily time budget; it flags work that cannot fit.

## Test

```bash
python -m unittest discover -s tests -v
```

## Structure

- `app.py` provides the responsive dashboard, task/deadline/availability inputs, and completion controls.
- `ai_planner.py` calls OpenAI using structured JSON output and validates the returned plan.
- `planning_service.py` selects the online planner or enriches the existing offline fallback.
- `scheduler.py` distributes pending estimated work across available days.
- `planner.py` preserves the local heuristic planner as an offline fallback.
- `tests/` covers provider output, fallback, task scheduling, and checkbox/progress behavior.
