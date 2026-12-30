from __future__ import annotations

from datetime import date
from html import escape
import os
import uuid

import streamlit as st

from ai_planner import DEFAULT_GEMINI_MODEL
from planner import format_duration, infer_deadline
from planning_service import create_task_plan, enrich_legacy_plan, load_gemini_api_key
from scheduler import build_daily_schedule


st.set_page_config(
    page_title="FocusFlow · AI Task Assistant",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: light;
        --ink: #252525;
        --muted: #6b7280;
        --burgundy: #9f293d;
        --burgundy-dark: #7f1f30;
        --ivory: #f8f7f3;
        --paper: #ffffff;
        --line: #e7e4dc;
        --green: #2f704a;
        --green-soft: #edf6ef;
        --red-soft: #fcebed;
        --amber-soft: #fff3d9;
    }
    *, *::before, *::after { box-sizing: border-box; }
    html, body, [class*="css"] {
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        color:var(--ink);
    }
    .stApp { background:var(--ivory); }
    .block-container { max-width:980px; padding:4rem 1.5rem 4rem; }
    h1, h2, h3 { font-family:Inter, ui-sans-serif, system-ui, sans-serif !important; color:var(--ink); }
    .app-brand {
        display:flex; align-items:center; gap:.58rem; color:var(--ink);
        font-family:Inter, ui-sans-serif, system-ui, sans-serif; font-weight:800; font-size:.96rem; letter-spacing:-.02em;
        margin-bottom:2.7rem;
    }
    .brand-mark {
        display:grid; place-items:center; width:2rem; height:2rem; border-radius:10px;
        color:#fff; background:var(--burgundy); font-size:1.15rem;
    }
    .brand-divider { color:#b7b2aa; font-weight:500; margin:0 .12rem; }
    .brand-section { color:var(--muted); font-size:.72rem; font-weight:700; letter-spacing:.11em; }
    .eyebrow, .section-kicker {
        color:var(--burgundy); font-size:.76rem; font-weight:700; letter-spacing:.14em;
        text-transform:uppercase;
    }
    .hero-title {
        font-family:Inter, ui-sans-serif, system-ui, sans-serif; max-width:720px; margin:.55rem 0 .75rem;
        color:var(--ink); font-size:clamp(2.35rem,6vw,4rem); line-height:1.08;
        font-weight:800; letter-spacing:-.055em;
    }
    .hero-copy { max-width:620px; color:var(--muted); font-size:1.08rem; line-height:1.65; margin-bottom:2rem; }
    div[data-testid="stForm"] {
        padding:1.35rem 1.4rem 1.2rem; background:var(--paper); border:1px solid var(--line);
        border-radius:20px; box-shadow:0 12px 32px rgba(48,39,29,.055);
    }
    div[data-testid="stDateInput"] label, div[data-testid="stNumberInput"] label {
        color:var(--ink); font-size:.88rem; font-weight:700;
    }
    div[data-testid="stDateInput"] input, div[data-testid="stNumberInput"] input {
        min-height:2.7rem; border-radius:11px; color:var(--ink);
    }
    .planning-input-note { margin:.6rem 0 0; color:var(--muted); font-size:.82rem; line-height:1.5; }
    div[data-testid="stTextArea"] label { color:var(--ink); font-size:.92rem; font-weight:700; }
    div[data-testid="stTextArea"] textarea {
        min-height:7rem; padding:.9rem 1rem; border:1px solid #dcd8ce; border-radius:13px;
        background:#fffefa; color:var(--ink); font-size:1rem; line-height:1.5;
        transition:border-color .18s ease, box-shadow .18s ease;
    }
    div[data-testid="stTextArea"] textarea::placeholder { color:#737373; opacity:1; }
    div[data-testid="stTextArea"] textarea:focus {
        border-color:var(--burgundy); box-shadow:0 0 0 3px rgba(159,41,61,.13);
    }
    .stApp button[data-testid="stBaseButton-primaryFormSubmit"] {
        min-height:3.1rem; border:1px solid var(--burgundy); border-radius:12px;
        background:var(--burgundy); color:#fff; font-size:.97rem; font-weight:700;
        transition:background .16s ease, border-color .16s ease, transform .16s ease, box-shadow .16s ease;
    }
    .stApp button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
        border-color:var(--burgundy-dark); background:var(--burgundy-dark);
        box-shadow:0 7px 18px rgba(127,31,48,.2); transform:translateY(-1px);
    }
    .stApp button[data-testid="stBaseButton-primaryFormSubmit"]:active { transform:translateY(0); box-shadow:none; }
    .stApp button[data-testid="stBaseButton-primaryFormSubmit"]:focus-visible {
        outline:3px solid rgba(159,41,61,.35); outline-offset:2px;
    }
    .how-card {
        margin-top:1.1rem; padding:1.2rem 1.3rem; border:1px solid var(--line);
        border-radius:16px; background:rgba(255,255,255,.62);
    }
    .how-card p { color:var(--muted); font-size:.92rem; line-height:1.6; margin:.45rem 0; }
    .how-card b { color:var(--ink); }
    .results-head { margin:2.7rem 0 1rem; }
    .results-title {
        margin:.35rem 0 .35rem; font-family:Inter, ui-sans-serif, system-ui, sans-serif; font-size:clamp(1.55rem,4vw,2rem);
        line-height:1.2; letter-spacing:-.035em; color:var(--ink); font-weight:800;
    }
    .plan-task { color:var(--muted); font-size:1rem; line-height:1.6; overflow-wrap:anywhere; }
    .plan-insights {
        display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr));
        gap:.8rem; margin:1rem 0 1.2rem;
    }
    .insight-card {
        min-width:0; padding:1rem 1.1rem; border:1px solid var(--line); border-radius:15px;
        background:rgba(255,255,255,.72);
    }
    .insight-label { color:var(--muted); font-size:.73rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase; }
    .insight-value { margin:.35rem 0 0; color:var(--ink); font-size:.91rem; line-height:1.55; overflow-wrap:anywhere; }
    .summary-grid {
        display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,190px),1fr));
        gap:.85rem; margin:1.25rem 0 1.2rem;
    }
    .summary-card {
        min-width:0; padding:1.05rem 1.15rem; border:1px solid var(--line);
        border-radius:16px; background:var(--paper); box-shadow:0 5px 16px rgba(48,39,29,.035);
    }
    .summary-label { color:var(--muted); font-size:.76rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase; }
    .summary-value {
        margin:.28rem 0 .15rem; color:var(--ink); font-family:Inter, ui-sans-serif, system-ui, sans-serif;
        font-size:clamp(1.5rem,4vw,1.9rem); line-height:1.15; font-weight:800; letter-spacing:-.04em;
        overflow-wrap:anywhere;
    }
    .summary-note { color:var(--muted); font-size:.82rem; line-height:1.4; }
    .progress-label {
        display:flex; justify-content:space-between; gap:.8rem; margin:.45rem 0 .4rem;
        color:var(--ink); font-size:.88rem; font-weight:700;
    }
    .progress-label span:last-child { color:var(--muted); font-weight:600; text-align:right; }
    div[data-testid="stProgressBar"] { margin:0 0 1.2rem; }
    div[data-testid="stProgressBar"] > div {
        height:.72rem; overflow:hidden; border-radius:999px; background:#e9e5dd;
    }
    div[data-testid="stProgressBar"] > div > div {
        border-radius:999px; background:var(--burgundy); transition:width .35s ease;
    }
    .stApp div[data-testid="stVerticalBlock"]:has(> div[data-testid="stLayoutWrapper"] > div[data-testid="stHorizontalBlock"]) {
        margin:.72rem 0; border:1px solid var(--line); border-radius:16px;
        background:var(--paper); box-shadow:0 5px 16px rgba(48,39,29,.035);
        padding:.75rem 1rem;
        transition:border-color .18s ease, box-shadow .18s ease, background .18s ease;
    }
    .stApp div[data-testid="stVerticalBlock"]:has(> div[data-testid="stLayoutWrapper"] > div[data-testid="stHorizontalBlock"]):hover {
        border-color:#d8d1c5; box-shadow:0 8px 22px rgba(48,39,29,.07);
    }
    .stApp div[data-testid="stVerticalBlock"]:has(> div[data-testid="stLayoutWrapper"] > div[data-testid="stHorizontalBlock"] input:checked) {
        border-color:#d6e5d9; background:#f7fbf7;
    }
    .stApp div[data-testid="stHorizontalBlock"]:has([data-testid="stCheckbox"]) {
        display:flex !important; flex-direction:row !important; flex-wrap:nowrap !important;
        align-items:center !important; gap:.3rem !important;
    }
    .stApp div[data-testid="stHorizontalBlock"]:has([data-testid="stCheckbox"]) > div[data-testid="stColumn"]:first-child {
        flex:0 0 2.25rem !important; width:2.25rem !important; min-width:2.25rem !important;
    }
    .stApp div[data-testid="stHorizontalBlock"]:has([data-testid="stCheckbox"]) > div[data-testid="stColumn"]:nth-child(2) {
        flex:1 1 0 !important; width:auto !important; min-width:0 !important;
    }
    div[data-testid="stCheckbox"] { padding:.35rem 0; }
    div[data-testid="stCheckbox"] label > span + div {
        width:1.15rem !important; height:1.15rem !important;
        border:1.5px solid #9a6b73 !important; border-radius:5px !important;
        transition:background .16s ease, border-color .16s ease, box-shadow .16s ease;
    }
    div[data-testid="stCheckbox"] label:has(input:checked) > span + div {
        border-color:var(--burgundy) !important; background:var(--burgundy) !important;
    }
    div[data-testid="stCheckbox"] label:focus-within > span + div {
        box-shadow:0 0 0 3px rgba(159,41,61,.18);
    }
    .task-heading {
        display:flex; align-items:flex-start; gap:.7rem; min-width:0;
        font-family:Inter, ui-sans-serif, system-ui, sans-serif;
    }
    .task-number {
        flex:0 0 auto; display:grid; place-items:center; width:2rem; height:2rem;
        border-radius:10px; background:#f2eee7; color:#514d47; font-size:.75rem; font-weight:800;
    }
    .task-number--done { background:var(--green-soft); color:var(--green); }
    .task-title { flex:1 1 auto; min-width:0; padding-top:.24rem; color:var(--ink); font-size:.98rem; line-height:1.45; font-weight:700; overflow-wrap:anywhere; }
    .task-title--done { color:#536b5a; text-decoration:line-through; text-decoration-thickness:1.5px; }
    .priority {
        flex:0 0 auto; display:inline-flex; align-items:center; padding:.27rem .66rem;
        border-radius:999px; font-size:.73rem; font-weight:700;
    }
    .priority--high { background:var(--red-soft); color:#8c2638; }
    .priority--medium { background:var(--amber-soft); color:#775000; }
    .priority--low { background:var(--green-soft); color:#28613e; }
    .task-detail { margin:.58rem 0 0 2.7rem; color:var(--muted); font-size:.87rem; line-height:1.55; overflow-wrap:anywhere; }
    .task-priority-reason { margin:.38rem 0 0 2.7rem; color:#555b61; font-size:.82rem; line-height:1.5; overflow-wrap:anywhere; }
    .task-priority-reason strong { color:var(--ink); }
    .task-time { margin:.45rem 0 0 2.7rem; color:#555b61; font-size:.8rem; font-weight:700; }
    .schedule-head { margin:2rem 0 .85rem; }
    .schedule-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr)); gap:.8rem; }
    .day-card {
        min-width:0; padding:1rem 1.05rem; border:1px solid var(--line); border-radius:15px;
        background:var(--paper); box-shadow:0 5px 16px rgba(48,39,29,.035);
    }
    .day-heading { display:flex; align-items:baseline; justify-content:space-between; gap:.7rem; margin-bottom:.75rem; }
    .day-name { color:var(--ink); font-family:Inter,ui-sans-serif,system-ui,sans-serif; font-size:.95rem; font-weight:800; }
    .day-capacity { color:var(--muted); font-size:.76rem; font-weight:600; text-align:right; }
    .schedule-entry { padding:.62rem 0; border-top:1px solid #eeece6; }
    .schedule-entry-title { color:var(--ink); font-size:.85rem; line-height:1.4; font-weight:700; overflow-wrap:anywhere; }
    .schedule-entry-meta { display:flex; align-items:center; gap:.45rem; margin-top:.32rem; color:var(--muted); font-size:.76rem; }
    .schedule-empty { color:var(--muted); font-size:.9rem; line-height:1.5; }
    .footer-note { margin-top:2.7rem; color:#626971; font-size:.81rem; line-height:1.55; text-align:center; }
    [data-testid="stAlert"] { border-radius:12px; }
    @media (max-width:640px) {
        .block-container { padding:3.9rem 1rem 2.8rem; }
        .app-brand { margin-bottom:2rem; }
        .hero-title { font-size:clamp(2.15rem,11vw,3rem); }
        .hero-copy { margin-bottom:1.35rem; font-size:1rem; }
        div[data-testid="stForm"] { padding:1rem; border-radius:16px; }
        .task-heading { flex-wrap:wrap; gap:.55rem; }
        .task-title { flex-basis:calc(100% - 2.75rem); }
        .priority { margin-left:2.55rem; }
        .task-detail, .task-time { margin-left:0; }
        .task-priority-reason { margin-left:0; }
        .progress-label { align-items:flex-start; font-size:.83rem; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { scroll-behavior:auto !important; transition-duration:.01ms !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="app-brand"><span class="brand-mark">✦</span><span>FocusFlow</span>'
    '<span class="brand-divider">/</span><span class="brand-section">TASK ASSISTANT</span></div>',
    unsafe_allow_html=True,
)
st.markdown('<div class="eyebrow">A little more focus, a lot more finished</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Make a plan.<br/>Make progress.</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-copy">Turn what’s on your mind into a thoughtful, realistic plan — then make progress one step at a time.</div>',
    unsafe_allow_html=True,
)

with st.form("task_form", clear_on_submit=False):
    task_text = st.text_area(
        "What would you like to get done?",
        placeholder="Try: Plan a launch for my handmade candle shop",
        height=112,
        max_chars=500,
    )
    deadline_column, availability_column = st.columns(2, gap="medium")
    with deadline_column:
        deadline = st.date_input(
            "Target deadline (optional)",
            value=None,
            min_value=date.today(),
            help="Leave blank to schedule the work across as many days as needed.",
        )
    with availability_column:
        available_hours = st.number_input(
            "Time available per day (hours)",
            min_value=0.5,
            max_value=16.0,
            value=2.0,
            step=0.5,
            help="The schedule will not place more work than this on a day.",
        )
    submitted = st.form_submit_button(
        "Build my plan",
        type="primary",
        use_container_width=True,
    )
st.markdown(
    '<div class="planning-input-note">With Gemini enabled, your task, deadline, and daily availability '
    'are sent to Google. Otherwise, planning stays local.</div>',
    unsafe_allow_html=True,
)

if submitted:
    if not task_text.strip():
        st.warning("Describe a task first, and I’ll turn it into a plan.")
    else:
        api_key = load_gemini_api_key(st.secrets)
        model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        planning_deadline = deadline or infer_deadline(task_text.strip())
        with st.spinner("Understanding your goal and building a practical plan..."):
            result = create_task_plan(
                task=task_text.strip(),
                deadline=planning_deadline,
                available_minutes_per_day=int(round(available_hours * 60)),
                api_key=api_key,
                model=model,
            )
        st.session_state.plan = result.plan
        st.session_state.plan_id = uuid.uuid4().hex
        st.session_state.plan_source = result.source
        st.session_state.plan_notice = result.notice
        st.session_state.plan_deadline = planning_deadline
        st.session_state.plan_available_minutes = int(round(available_hours * 60))

plan = st.session_state.get("plan")
if plan:
    plan = enrich_legacy_plan(plan)
    st.session_state.plan = plan
    st.session_state.setdefault("plan_id", uuid.uuid4().hex)
    st.session_state.setdefault("plan_source", "offline")
    st.session_state.setdefault("plan_notice", None)
    st.session_state.setdefault("plan_deadline", None)
    st.session_state.setdefault("plan_available_minutes", 120)
    steps = plan["steps"]
    for index, step in enumerate(steps):
        key = f"completed_{st.session_state.plan_id}_{index}"
        step["completed"] = st.session_state.get(key, step["completed"])
    done_count = sum(step["completed"] for step in steps)
    remaining_minutes = sum(step["minutes"] for step in steps if not step["completed"])

    if st.session_state.get("plan_source") == "gemini":
        st.success("AI-powered plan generated with Gemini.")
    elif st.session_state.get("plan_notice"):
        st.info(st.session_state.plan_notice)

    st.markdown(
        '<div class="results-head"><div class="section-kicker">YOUR PERSONAL ACTION PLAN</div>'
        '<div class="results-title">A clear path forward</div>'
        f'<div class="plan-task">{escape(plan["task"])}</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="plan-insights">'
        '<div class="insight-card"><div class="insight-label">Objective</div>'
        f'<div class="insight-value">{escape(plan["objective"])}</div></div>'
        '<div class="insight-card"><div class="insight-label">Domain &amp; context</div>'
        f'<div class="insight-value"><strong>{escape(plan["domain"])}</strong><br/>'
        f'{escape(plan["context"])}</div></div></div>',
        unsafe_allow_html=True,
    )
    summary_cards = (
        ("Steps", str(len(steps)), "Small, actionable moves"),
        ("Time estimate", format_duration(plan["total_minutes"]), "Estimated focused effort"),
        ("Progress", f"{done_count}/{len(steps)}", "Steps completed"),
    )
    cards_html = "".join(
        '<div class="summary-card">'
        f'<div class="summary-label">{label}</div>'
        f'<div class="summary-value">{value}</div>'
        f'<div class="summary-note">{note}</div></div>'
        for label, value, note in summary_cards
    )
    st.markdown(f'<div class="summary-grid">{cards_html}</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="progress-label"><span>Overall progress</span>'
        f'<span>{done_count} of {len(steps)} steps complete</span></div>',
        unsafe_allow_html=True,
    )
    st.progress(done_count / len(steps))

    for index, step in enumerate(steps):
        key = f"completed_{st.session_state.plan_id}_{index}"
        with st.container(border=True):
            checkbox_column, task_column = st.columns([0.75, 9.25], gap="small", vertical_alignment="center")
            checked = checkbox_column.checkbox(
                f"Mark step {index + 1} completed",
                value=step["completed"],
                key=key,
                help=f"Mark “{step['title']}” as completed.",
                label_visibility="collapsed",
            )
            step["completed"] = checked
            priority_class = {
                "High": "priority--high",
                "Medium": "priority--medium",
                "Low": "priority--low",
            }[step["priority"]]
            complete_class = "task-title--done" if checked else ""
            number_class = "task-number--done" if checked else ""
            number = "✓" if checked else f"{index + 1:02d}"
            task_column.markdown(
                f'<div class="task-heading">'
                f'<span class="task-number {number_class}">{number}</span>'
                f'<span class="task-title {complete_class}">{escape(step["title"])}</span>'
                f'<span class="priority {priority_class}">{escape(step["priority"])}</span></div>'
                f'<div class="task-detail">{escape(step["detail"])}</div>'
                f'<div class="task-priority-reason"><strong>Why {escape(step["priority"])}:</strong> '
                f'{escape(step["priority_reason"])}</div>'
                f'<div class="task-time">◷ &nbsp;{format_duration(step["minutes"])}</div>',
                unsafe_allow_html=True,
            )

    schedule = build_daily_schedule(
        steps=steps,
        available_minutes_per_day=st.session_state.plan_available_minutes,
        deadline=st.session_state.plan_deadline,
    )
    st.markdown(
        '<div class="schedule-head"><div class="section-kicker">DAILY PLAN</div>'
        '<div class="results-title">Make room for the work</div></div>',
        unsafe_allow_html=True,
    )
    if schedule["days"]:
        if schedule["deadline"]:
            st.caption(
                f"Scheduled through {schedule['deadline']} · "
                f"Up to {format_duration(schedule['available_minutes_per_day'])} available each day."
            )
        else:
            st.caption(
                f"No deadline selected · Distributed across {len(schedule['days'])} days "
                "at your available daily time."
            )
        day_cards = []
        for day in schedule["days"]:
            entries = []
            for entry in day["entries"]:
                priority_class = {
                    "High": "priority--high",
                    "Medium": "priority--medium",
                    "Low": "priority--low",
                }[entry["priority"]]
                entries.append(
                    '<div class="schedule-entry">'
                    f'<div class="schedule-entry-title">{escape(entry["title"])}</div>'
                    '<div class="schedule-entry-meta">'
                    f'<span class="priority {priority_class}">{escape(entry["priority"])}</span>'
                    f'<span>{format_duration(entry["minutes"])}</span></div></div>'
                )
            day_cards.append(
                '<div class="day-card"><div class="day-heading">'
                f'<span class="day-name">{escape(day["label"])}</span>'
                f'<span class="day-capacity">{format_duration(day["minutes"])} planned</span>'
                f'</div>{"".join(entries)}</div>'
            )
        st.markdown(
            f'<div class="schedule-grid">{"".join(day_cards)}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="schedule-empty">All planned work is complete — there’s nothing left to schedule.</div>',
            unsafe_allow_html=True,
        )

    if schedule["unscheduled_minutes"]:
        st.warning(
            f"{format_duration(schedule['unscheduled_minutes'])} of remaining work "
            "does not fit before the deadline at your daily availability. "
            "Consider adding time or moving the deadline."
        )

    if done_count == len(steps):
        st.success("All done — great work getting this across the finish line.")
    else:
        st.caption(
            f"{format_duration(remaining_minutes)} remaining · "
            "Priorities help you choose what to tackle first."
        )
else:
    st.markdown(
        '<div class="how-card"><div class="eyebrow">A SIMPLE WAY TO GET STARTED</div>'
        '<p><b>1. Describe it</b> — big, small, or somewhere in between.</p>'
        '<p><b>2. Get a plan</b> — actionable steps, priorities, and a time estimate.</p>'
        '<p style="margin-bottom:0"><b>3. Check things off</b> — keep your momentum as you go.</p></div>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="footer-note">Gemini generates task-specific plans when configured; '
    'otherwise the local planner is used. Estimates are a helpful starting point, not a deadline.</div>',
    unsafe_allow_html=True,
)
