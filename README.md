# StudioWeek

A smart AI & ML life and time coach for everybody — whether you work a 9–5, juggle family errands, or want to build new skills. Start `python3 server.py` and open http://localhost:8000.

Tell Stash things like:
- *"I work 9–5 weekdays. I wanna learn guitar 20 min a day after work."*
- *"Dentist Thursday at 2 pm. Practice Spanish 15 min every morning."*

StudioWeek reads your schedule and daily routine, finds open time slots using an online ML preference learner, and generates a structured daily framework with step-by-step drills and YouTube lesson links.

## Run locally

Requires Python 3 (zero third-party Python packages needed).

```bash
python3 server.py
```

Open http://localhost:8000. StudioWeek works out-of-the-box in **Offline + ML** mode (heuristic schedule/goal detection, ML slot ranking, SQLite persistence, and built-in daily curriculums). To unlock full multimodal AI extraction and custom AI-generated curriculums, set any supported provider key before starting:

```bash
# Pick one or more:
export GEMINI_API_KEY='your-gemini-key'        # Optional: GEMINI_MODEL (default gemini-3.5-flash-lite)
export OPENAI_API_KEY='your-openai-key'        # Optional: OPENAI_MODEL (default gpt-4o-mini)
export ANTHROPIC_API_KEY='your-anthropic-key'  # Optional: ANTHROPIC_MODEL (default claude-3-5-haiku-latest)
export OLLAMA_MODEL='llama3.2'                 # Local Ollama (default http://localhost:11434)

# Optional: fetch direct YouTube watch links instead of targeted search links
export YOUTUBE_API_KEY='your-youtube-data-api-key'

python3 server.py
```

Keys remain on the server (`server.py` / `providers.py`) and are never exposed to client JavaScript.

## Core capabilities

- **Zero-Cost Local ML & NLP Gate (`ml_planner.py`, `db.py`)**: By default (`cost_mode: smart_frugal`), a local Multinomial Naive Bayes intent/category classifier, rule-based date/time/recurrence parser, cosine-similarity blueprint matcher, and SQLite response cache handle routine notes and goals at **\$0 API cost**. Cloud/local LLMs are only called for PDFs/images, ambiguous prose, niche topics, or when clicking **Deep AI**.
- **Duration Calibration (`ml_planner.py`)**: Tracks planned vs. actual session minutes and uses empirical Bayes shrinkage to calibrate session duration estimates.
- **Multi-Model AI Router (`providers.py`)**: Supports Google Gemini, OpenAI, Anthropic Claude, local Ollama, or automatic selection (`auto`), configurable in **Routine & AI Settings**.
- **Smart Stash (`server.py`, `app.js`)**: Reads messy text, PDFs, images, TXT, Markdown, or CSV attachments (up to 4 files / 10 MB) and separates concrete/recurring events from personal goals (`"I wanna learn guitar"`).
- **Daily Goal Framework & YouTube Coach (`ml_planner.py`)**: Turns any goal (e.g., 20 min/day for 7 days) into daily timed mini-drills, milestones, clickable YouTube lessons, and a live focus timer.
- **Online ML Slot Learner (`ml_planner.py`)**: An online logistic regression / contextual bandit (`SlotPreferenceModel`) scores candidate time slots by time-of-day, weekday/weekend, transition buffers, gap fit, and daily load. Marking sessions **Done** or **Skip & Learn** updates your personal weights in `studioweek.db` (SQLite) and adapts future recommendations.
- **Daily Routine & `.ics` Export (`db.py`, `scheduler.js`)**: Configure workday hours (default `09:00–17:00` Mon–Fri), wake/sleep bounds, and transition buffers; export your calendar anytime via `/api/export.ics`.

## Checks

```bash
python3 -m unittest discover -s tests -v
```

If Node.js is installed, also run:

```bash
node --test tests/scheduler.test.js
```
