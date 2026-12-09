# StudioWeek

An AI-assisted student planner. Stash reads paragraphs and attachments and adds dated events to the calendar. It waits 1.8 seconds after typing, or you can click **Read Stash**. You can disable automatic reading. Unclear dates are reported instead of invented. Review extracted events; AI can make mistakes.

## Run locally

Requires Python 3 and a Gemini API key from https://aistudio.google.com/apikey. In your terminal:

```bash
export GEMINI_API_KEY='your-api-key'
python3 server.py
```

Open http://localhost:8000. The key stays on the server; never put it in JavaScript or commit it. Optionally set `GEMINI_MODEL` (default `gemini-3.5-flash-lite`). No Python packages are required.

Try: “Tomorrow I have CSCI 3080 from 10 am to 11:15 am. My essay is due Friday at 5 pm.”

Attach or paste PDF, PNG, JPEG, WebP, TXT, Markdown, or CSV files (four files, 10 MB combined). Clipboard file support depends on your browser; use the file picker when paste is unavailable. Word files can be exported as PDF. Notes and attachments are sent to Google Gemini. Each automatic read makes an API request and may incur usage charges. Files are processed in memory, not saved on the server.

Events are deduplicated by title/date/times and saved in this browser’s local storage. Remove incorrect events from the calendar. Manual event entry remains available. Recurring schedules without a clear date range and notes with missing dates need clarification.

## Hosting

GitHub Pages can display the interface and support manual entry, but cannot run the AI endpoint. AI requires this Python server. This server binds to localhost for personal development; public hosting needs a production server, user authentication, and request limits before exposing the paid API.

## Checks

```bash
python3 -m unittest discover -s tests
```

Integration follows the Gemini API documentation:
- https://ai.google.dev/api/generate-content
- https://ai.google.dev/gemini-api/docs/structured-output
- https://ai.google.dev/gemini-api/docs/document-processing

After changing the key or provider, stop the old server with Ctrl+C and restart it. The server does not automatically reload. Gemini has its own quotas; an OpenAI key will not work.

## Planner layout

Desktop shows Stash on the left, today’s tasks in the middle, and a monthly calendar on the right. Today uses your browser’s local date. Check off today’s events to mark them completed; completion is saved with your events. Select a calendar date to see or remove its events, use the arrows to browse months, or click Today to return. Dots mark dates containing events. On smaller screens the panels stack.
