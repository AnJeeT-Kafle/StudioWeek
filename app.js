const notes = document.querySelector('#notes');
const automatic = document.querySelector('#automatic');
const aiStatus = document.querySelector('#ai-status');
const readButton = document.querySelector('#read-stash');
const deepAiButton = document.querySelector('#deep-ai-stash');
const stagingEl = document.querySelector('#stash-staging');

const goalForm = document.querySelector('#goal-form');
const goalStatus = document.querySelector('#goal-status');
const findForm = document.querySelector('#find-time-form');
const findStatus = document.querySelector('#find-status');
const suggestionsEl = document.querySelector('#suggestions');
const eventForm = document.querySelector('#event-form');
const eventStatus = document.querySelector('#status');

const settingsDrawer = document.querySelector('#settings-drawer');
const toggleSettingsBtn = document.querySelector('#toggle-settings');
const prefForm = document.querySelector('#preferences-form');
const prefStatus = document.querySelector('#pref-status');

let state = {
  events: [],
  goals: [],
  preferences: {
    work_enabled: true,
    work_start: '09:00',
    work_end: '17:00',
    work_days: [1, 2, 3, 4, 5],
    wake_time: '07:00',
    sleep_time: '22:30',
    buffer_minutes: 15,
    ai_provider: 'auto',
    ai_model: '',
    cost_mode: 'smart_frugal',
  },
  providers: {},
  ml_insights: null,
  usage_stats: { ai_calls_made: 0, local_ml_handled: 0, cache_hits: 0 },
};

let files = [];
let timer;
let revision = 0;
let busy = false;
let lastInput = '';
let activeTimers = {}; // sessionId -> { intervalId, remainingSec, totalSec }

function dateKey(date) {
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`;
}

let selectedDate = dateKey(new Date());
let displayedMonth = new Date(new Date().getFullYear(), new Date().getMonth(), 1);
const longDate = date => date.toLocaleDateString(undefined, { weekday: 'long', month: 'long', day: 'numeric', year: 'numeric' });
const timeLabel = event => (event.start ? `${event.start}${event.end ? '–' + event.end : ''}` : 'Time unspecified');
const suggestionTime = new Intl.DateTimeFormat(undefined, { hour: 'numeric', minute: '2-digit' });
const labelTime = time => suggestionTime.format(new Date(`2000-01-01T${time}:00`));

function isServerMode() {
  return location.protocol !== 'file:';
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  const isJson = (res.headers.get('content-type') || '').includes('application/json');
  const body = isJson ? await res.json() : null;
  if (!res.ok) {
    throw new Error((body && body.error) || `Request failed (${res.status})`);
  }
  return body;
}

function isCompletedOnDate(event, dateStr) {
  if ((event.recurrence || 'none') !== 'none') {
    return Array.isArray(event.completed_dates) && event.completed_dates.includes(dateStr);
  }
  return Boolean(event.completed);
}

function applyState(nextState) {
  state = { ...state, ...nextState };
  render();
}

async function loadInitialState() {
  if (!isServerMode()) {
    try {
      const legacy = JSON.parse(localStorage.getItem('studioweek-events') || '[]');
      if (Array.isArray(legacy)) state.events = legacy;
    } catch { /* ignore */ }
    render();
    return;
  }

  try {
    // One-time seamless migration of any legacy localStorage events into SQLite.
    const legacyRaw = localStorage.getItem('studioweek-events');
    if (legacyRaw) {
      try {
        const parsed = JSON.parse(legacyRaw);
        if (Array.isArray(parsed) && parsed.length) {
          await api('/api/events/import', { method: 'POST', body: JSON.stringify({ events: parsed }) });
        }
        localStorage.removeItem('studioweek-events');
      } catch { /* keep going */ }
    }
    const fresh = await api('/api/state');
    applyState(fresh);
  } catch (err) {
    aiStatus.textContent = err.message;
    render();
  }
}

async function toggleEventCompletion(event, dateStr, checked) {
  if (event.synthetic) return;
  if (!isServerMode()) {
    event.completed = checked;
    localStorage.setItem('studioweek-events', JSON.stringify(state.events));
    render();
    return;
  }
  if (event.session_id) {
    const res = await api(`/api/sessions/${encodeURIComponent(event.session_id)}`, {
      method: 'PATCH',
      body: JSON.stringify({ status: checked ? 'completed' : 'scheduled' }),
    });
    if (res.state) applyState(res.state);
    return;
  }
  const payload = {};
  if ((event.recurrence || 'none') !== 'none') {
    const set = new Set(event.completed_dates || []);
    if (checked) set.add(dateStr);
    else set.delete(dateStr);
    payload.completed_dates = [...set];
  } else {
    payload.completed = checked;
  }
  await api(`/api/events/${encodeURIComponent(event.id)}`, {
    method: 'PATCH',
    body: JSON.stringify(payload),
  });
  const fresh = await api('/api/state');
  applyState(fresh);
}

async function deleteEventById(event) {
  if (event.synthetic) return;
  if (!isServerMode()) {
    state.events = state.events.filter(e => e !== event);
    localStorage.setItem('studioweek-events', JSON.stringify(state.events));
    render();
    return;
  }
  await api(`/api/events/${encodeURIComponent(event.id)}`, { method: 'DELETE' });
  const fresh = await api('/api/state');
  applyState(fresh);
}

function renderTopbarAndSettings() {
  const badge = document.querySelector('#provider-badge');
  const prefs = state.preferences || {};
  const providers = state.providers || {};
  const activeKey = prefs.ai_provider || 'auto';
  const configuredNames = Object.entries(providers).filter(([, v]) => v.configured).map(([k, v]) => `${k} (${v.model})`);
  badge.textContent = configuredNames.length
    ? `AI: ${activeKey === 'auto' ? configuredNames[0] : activeKey}`
    : 'AI: Offline + ML';

  const statusList = document.querySelector('#provider-status-list');
  if (statusList) {
    statusList.textContent = configuredNames.length
      ? `Connected providers: ${configuredNames.join(', ')}`
      : 'No API key detected. Built-in heuristic extractor, ML slot learner, and daily curriculum engine work offline; set GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, or OLLAMA_MODEL for full AI.';
  }

  const workCheck = document.querySelector('#pref-work-enabled');
  if (workCheck) workCheck.checked = Boolean(prefs.work_enabled);
  for (const field of ['work_start', 'work_end', 'wake_time', 'sleep_time', 'buffer_minutes', 'ai_provider', 'ai_model', 'cost_mode']) {
    const el = prefForm.elements[field];
    if (el && prefs[field] !== undefined) el.value = String(prefs[field]);
  }

  const costBadge = document.querySelector('#cost-badge');
  const stats = state.usage_stats || {};
  const saved = (stats.local_ml_handled || 0) + (stats.cache_hits || 0);
  if (costBadge) {
    costBadge.textContent = `Saved: ${saved} AI calls · Paid/AI: ${stats.ai_calls_made || 0}`;
  }

  const insights = state.ml_insights;
  const summaryEl = document.querySelector('#ml-insights-summary');
  const barsEl = document.querySelector('#ml-window-bars');
  if (insights && summaryEl && barsEl) {
    summaryEl.textContent = `Trained on ${insights.feedback_count} session/slot decisions. Top window: ${insights.top_window}. ${insights.prefers_buffer ? 'Prefers breathing-room buffers.' : ''}`;
    barsEl.replaceChildren();
    for (const [label, score] of Object.entries(insights.window_scores || {})) {
      const li = document.createElement('li');
      const span = document.createElement('span');
      span.textContent = label;
      const val = document.createElement('strong');
      val.textContent = `${Math.round(score * 100)}%`;
      li.append(span, val);
      barsEl.append(li);
    }
  }
}

function renderTodayCoach(todayStr) {
  const container = document.querySelector('#today-coach');
  const emptyEl = document.querySelector('#today-coach-empty');
  container.replaceChildren();

  const todaysSessions = [];
  for (const goal of state.goals || []) {
    for (const sess of goal.sessions || []) {
      if (sess.scheduled_date === todayStr) {
        todaysSessions.push({ goal, sess });
      }
    }
  }
  emptyEl.hidden = todaysSessions.length > 0;

  for (const { goal, sess } of todaysSessions) {
    const card = document.createElement('article');
    card.className = 'coach-card';

    const header = document.createElement('div');
    header.className = 'coach-header';
    const titleWrap = document.createElement('div');
    const title = document.createElement('strong');
    title.textContent = `${goal.title} — Day ${sess.day_index}/${goal.total_days}`;
    const sub = document.createElement('div');
    sub.className = 'hint';
    sub.textContent = `${sess.focus} · ${labelTime(sess.start_time)}–${labelTime(sess.end_time)} · ${sess.fit_reason}`;
    titleWrap.append(title, sub);

    const badge = document.createElement('span');
    badge.className = `badge ${goal.category || 'learning'}`;
    badge.textContent = sess.status === 'completed' ? 'Completed' : (sess.status === 'skipped' ? 'Skipped' : `${goal.minutes_per_day}m`);
    header.append(titleWrap, badge);
    card.append(header);

    if (sess.steps && sess.steps.length) {
      const ul = document.createElement('ul');
      ul.className = 'step-list';
      for (const step of sess.steps) {
        const li = document.createElement('li');
        li.textContent = `${step.minutes}m — ${step.label}`;
        ul.append(li);
      }
      card.append(ul);
    }

    if (sess.milestone) {
      const mile = document.createElement('p');
      mile.className = 'hint';
      mile.textContent = `Milestone: ${sess.milestone}`;
      card.append(mile);
    }

    if (sess.resources && sess.resources.length) {
      const links = document.createElement('div');
      links.className = 'resource-links';
      for (const res of sess.resources) {
        const a = document.createElement('a');
        a.className = 'resource-link';
        a.href = res.url;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        a.textContent = `▶ ${res.title} (${res.channel || 'YouTube'})`;
        links.append(a);
      }
      card.append(links);
    }

    if (sess.status !== 'completed') {
      const actions = document.createElement('div');
      actions.className = 'coach-actions';

      const timerBtn = document.createElement('button');
      timerBtn.type = 'button';
      const readout = document.createElement('span');
      readout.className = 'timer-readout';

      const syncTimerDisplay = () => {
        const t = activeTimers[sess.id];
        if (!t) {
          timerBtn.textContent = `Start ${goal.minutes_per_day}m Timer`;
          readout.textContent = '';
        } else {
          const mins = Math.floor(t.remainingSec / 60);
          const secs = String(t.remainingSec % 60).padStart(2, '0');
          timerBtn.textContent = t.intervalId ? 'Pause Timer' : 'Resume Timer';
          readout.textContent = `${mins}:${secs}`;
        }
      };
      syncTimerDisplay();

      timerBtn.addEventListener('click', () => {
        const existing = activeTimers[sess.id];
        if (existing && existing.intervalId) {
          clearInterval(existing.intervalId);
          existing.intervalId = null;
          syncTimerDisplay();
          return;
        }
        const entry = existing || {
          totalSec: goal.minutes_per_day * 60,
          remainingSec: goal.minutes_per_day * 60,
          intervalId: null,
        };
        entry.intervalId = setInterval(async () => {
          entry.remainingSec--;
          if (entry.remainingSec <= 0) {
            clearInterval(entry.intervalId);
            delete activeTimers[sess.id];
            const res = await api(`/api/sessions/${encodeURIComponent(sess.id)}`, {
              method: 'PATCH',
              body: JSON.stringify({ status: 'completed', actual_minutes: goal.minutes_per_day }),
            });
            if (res.state) applyState(res.state);
          } else {
            syncTimerDisplay();
          }
        }, 1000);
        activeTimers[sess.id] = entry;
        syncTimerDisplay();
      });

      const doneBtn = document.createElement('button');
      doneBtn.type = 'button';
      doneBtn.textContent = 'Mark Done';
      doneBtn.addEventListener('click', async () => {
        if (activeTimers[sess.id] && activeTimers[sess.id].intervalId) {
          clearInterval(activeTimers[sess.id].intervalId);
          delete activeTimers[sess.id];
        }
        const res = await api(`/api/sessions/${encodeURIComponent(sess.id)}`, {
          method: 'PATCH',
          body: JSON.stringify({ status: 'completed', actual_minutes: goal.minutes_per_day }),
        });
        if (res.state) applyState(res.state);
      });

      const skipBtn = document.createElement('button');
      skipBtn.type = 'button';
      skipBtn.className = 'secondary-btn';
      skipBtn.textContent = 'Skip & Learn';
      skipBtn.addEventListener('click', async () => {
        const res = await api(`/api/sessions/${encodeURIComponent(sess.id)}`, {
          method: 'PATCH',
          body: JSON.stringify({ status: 'skipped' }),
        });
        if (res.state) applyState(res.state);
      });

      actions.append(timerBtn, readout, doneBtn, skipBtn);
      card.append(actions);
    }

    container.append(card);
  }
}

function renderGoalsRoadmap() {
  const listEl = document.querySelector('#goals-list');
  const emptyEl = document.querySelector('#goals-empty');
  listEl.replaceChildren();
  const goals = state.goals || [];
  emptyEl.hidden = goals.length > 0;

  for (const goal of goals) {
    const card = document.createElement('article');
    card.className = 'goal-card';
    const done = (goal.sessions || []).filter(s => s.status === 'completed').length;
    const total = (goal.sessions || []).length || 1;
    const pct = Math.round((done / total) * 100);

    const header = document.createElement('div');
    header.className = 'goal-header';
    const left = document.createElement('div');
    const title = document.createElement('strong');
    title.textContent = `${goal.title} · ${goal.minutes_per_day} min/day`;
    const meta = document.createElement('div');
    meta.className = 'hint';
    meta.textContent = `${done} of ${total} sessions completed · ${goal.provider_used || 'smart planner'}`;
    left.append(title, meta);
    header.append(left);
    card.append(header);

    const bar = document.createElement('div');
    bar.className = 'progress-bar';
    const fill = document.createElement('div');
    fill.className = 'progress-fill';
    fill.style.width = `${pct}%`;
    bar.append(fill);
    card.append(bar);

    if (goal.summary) {
      const sum = document.createElement('p');
      sum.className = 'hint';
      sum.textContent = goal.summary;
      card.append(sum);
    }

    const details = document.createElement('details');
    const summary = document.createElement('summary');
    summary.textContent = `View ${total}-day framework & YouTube guides`;
    details.append(summary);

    const ul = document.createElement('ul');
    for (const s of goal.sessions || []) {
      const li = document.createElement('li');
      const wrap = document.createElement('div');
      const line = document.createElement('div');
      line.textContent = `Day ${s.day_index} (${s.scheduled_date} ${s.start_time}): ${s.focus}`;
      if (s.status === 'completed') line.className = 'completed';
      wrap.append(line);
      if (s.resources && s.resources[0]) {
        const a = document.createElement('a');
        a.href = s.resources[0].url;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        a.className = 'hint';
        a.textContent = `▶ YouTube: ${s.resources[0].title}`;
        wrap.append(a);
      }
      li.append(wrap);
      ul.append(li);
    }
    details.append(ul);
    card.append(details);

    const actions = document.createElement('div');
    actions.className = 'goal-actions';
    const replanBtn = document.createElement('button');
    replanBtn.type = 'button';
    replanBtn.className = 'secondary-btn';
    replanBtn.textContent = 'Replan Remaining';
    replanBtn.addEventListener('click', async () => {
      const res = await api(`/api/goals/${encodeURIComponent(goal.id)}/replan`, {
        method: 'POST',
        body: JSON.stringify({ start_date: dateKey(new Date()) }),
      });
      if (res.state) applyState(res.state);
    });
    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'secondary-btn';
    delBtn.textContent = 'Delete Goal';
    delBtn.addEventListener('click', async () => {
      const res = await api(`/api/goals/${encodeURIComponent(goal.id)}`, { method: 'DELETE' });
      if (res.state) applyState(res.state);
    });
    actions.append(replanBtn, delBtn);
    card.append(actions);

    listEl.append(card);
  }
}

function render() {
  const today = dateKey(new Date());
  const prefs = state.preferences;

  renderTopbarAndSettings();

  document.querySelector('#today-date').textContent = longDate(new Date());
  const todaysEvents = expandEventsForDate(state.events, today, prefs)
    .sort((a, b) => (a.start || '').localeCompare(b.start || ''));
  const remaining = todaysEvents.filter(e => !isCompletedOnDate(e, today)).length;
  document.querySelector('#today-summary').textContent = todaysEvents.length
    ? `${remaining} of ${todaysEvents.length} items left today${remaining ? '.' : ' — all done!'}`
    : 'Nothing scheduled today. Drop a note or goal in Stash to build your day.';

  const taskList = document.querySelector('#today-tasks');
  taskList.replaceChildren();
  for (const event of todaysEvents) {
    const item = document.createElement('li');
    const label = document.createElement('label');
    label.className = 'task-label';
    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.checked = isCompletedOnDate(event, today);
    checkbox.disabled = Boolean(event.synthetic);
    checkbox.addEventListener('change', () => toggleEventCompletion(event, today, checkbox.checked));
    const text = document.createElement('span');
    text.textContent = `${event.title} · ${timeLabel(event)}`;
    if (checkbox.checked) text.className = 'completed';
    label.append(checkbox, text);
    const badge = document.createElement('span');
    badge.className = `badge ${event.category || 'general'}`;
    badge.textContent = event.synthetic ? 'routine' : (event.category || 'general');
    item.append(label, badge);
    taskList.append(item);
  }

  renderTodayCoach(today);

  document.querySelector('#calendar-month').textContent = displayedMonth.toLocaleDateString(undefined, { month: 'long', year: 'numeric' });
  const days = document.querySelector('#calendar-days');
  days.replaceChildren();
  for (let i = 0; i < displayedMonth.getDay(); i++) days.append(document.createElement('span'));
  const count = new Date(displayedMonth.getFullYear(), displayedMonth.getMonth() + 1, 0).getDate();
  for (let day = 1; day <= count; day++) {
    const date = new Date(displayedMonth.getFullYear(), displayedMonth.getMonth(), day);
    const value = dateKey(date);
    const entries = expandEventsForDate(state.events, value, prefs).length;
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = day;
    button.className = 'calendar-day';
    if (entries) button.classList.add('has-events');
    if (value === today) button.setAttribute('aria-current', 'date');
    button.setAttribute('aria-pressed', String(value === selectedDate));
    button.setAttribute('aria-label', `${longDate(date)}, ${entries} events`);
    button.addEventListener('click', () => { selectedDate = value; render(); });
    days.append(button);
  }

  document.querySelector('#selected-date').textContent = longDate(new Date(selectedDate + 'T12:00:00'));
  const selectedEvents = expandEventsForDate(state.events, selectedDate, prefs)
    .sort((a, b) => (a.start || '').localeCompare(b.start || ''));
  document.querySelector('#calendar-empty').textContent = selectedEvents.length ? '' : 'No events on this date.';
  const eventsEl = document.querySelector('#events');
  eventsEl.replaceChildren();
  for (const event of selectedEvents) {
    const item = document.createElement('li');
    const text = document.createElement('span');
    const recTag = (event.recurrence && event.recurrence !== 'none') ? ` (${event.recurrence})` : '';
    text.textContent = `${event.title} · ${timeLabel(event)}${recTag}`;
    if (isCompletedOnDate(event, selectedDate)) text.className = 'completed';
    item.append(text);
    if (!event.synthetic) {
      const remove = document.createElement('button');
      remove.textContent = 'Remove';
      remove.setAttribute('aria-label', `Remove ${event.title}`);
      remove.addEventListener('click', () => deleteEventById(event));
      item.append(remove);
    }
    eventsEl.append(item);
  }

  renderGoalsRoadmap();
}

toggleSettingsBtn.addEventListener('click', () => {
  settingsDrawer.hidden = !settingsDrawer.hidden;
});

prefForm.addEventListener('submit', async event => {
  event.preventDefault();
  const fd = new FormData(prefForm);
  const payload = {
    work_enabled: Boolean(document.querySelector('#pref-work-enabled').checked),
    work_start: String(fd.get('work_start') || '09:00'),
    work_end: String(fd.get('work_end') || '17:00'),
    wake_time: String(fd.get('wake_time') || '07:00'),
    sleep_time: String(fd.get('sleep_time') || '22:30'),
    buffer_minutes: Number(fd.get('buffer_minutes') || 15),
    ai_provider: String(fd.get('ai_provider') || 'auto'),
    ai_model: String(fd.get('ai_model') || '').trim(),
    cost_mode: String(fd.get('cost_mode') || 'smart_frugal'),
  };
  try {
    const res = await api('/api/preferences', { method: 'POST', body: JSON.stringify(payload) });
    prefStatus.textContent = 'Saved routine & AI settings.';
    if (res.state) applyState(res.state);
  } catch (err) {
    prefStatus.textContent = err.message;
  }
});

for (const [id, offset] of [['#previous-month', -1], ['#next-month', 1]]) {
  document.querySelector(id).addEventListener('click', () => {
    displayedMonth = new Date(displayedMonth.getFullYear(), displayedMonth.getMonth() + offset, 1);
    selectedDate = dateKey(displayedMonth);
    render();
  });
}

document.querySelector('#go-today').addEventListener('click', () => {
  selectedDate = dateKey(new Date());
  displayedMonth = new Date(new Date().getFullYear(), new Date().getMonth(), 1);
  render();
});

let lastToday = dateKey(new Date());
setInterval(() => {
  const today = dateKey(new Date());
  if (today !== lastToday) { lastToday = today; render(); }
}, 60000);

eventForm.addEventListener('submit', async event => {
  event.preventDefault();
  const fields = new FormData(eventForm);
  const entry = {
    title: String(fields.get('title') || '').trim(),
    date: String(fields.get('date') || ''),
    start: String(fields.get('start') || ''),
    end: String(fields.get('end') || ''),
    recurrence: String(fields.get('recurrence') || 'none'),
    category: String(fields.get('category') || 'general'),
  };
  if (!entry.title || !entry.date || !entry.start || !entry.end) {
    eventStatus.textContent = 'Complete all event fields.';
    return;
  }
  if (entry.end <= entry.start) {
    eventStatus.textContent = 'End time must be after start time.';
    return;
  }
  try {
    const res = await api('/api/events', { method: 'POST', body: JSON.stringify(entry) });
    eventStatus.textContent = res.created ? `Added "${entry.title}".` : 'That event is already on your calendar.';
    eventForm.reset();
    eventForm.elements.date.value = selectedDate;
    applyState(await api('/api/state'));
  } catch (err) {
    eventStatus.textContent = err.message;
  }
});

goalForm.addEventListener('submit', async event => {
  event.preventDefault();
  const fd = new FormData(goalForm);
  const payload = {
    title: String(fd.get('title') || '').trim(),
    minutes_per_day: Number(fd.get('minutes_per_day') || 20),
    total_days: Number(fd.get('total_days') || 7),
    preferred_window: String(fd.get('preferred_window') || 'auto'),
    category: String(fd.get('category') || 'learning'),
    start_date: dateKey(new Date()),
  };
  goalStatus.textContent = 'Finding best open times & building your daily framework…';
  try {
    const res = await api('/api/goals', { method: 'POST', body: JSON.stringify(payload) });
    goalStatus.textContent = `Scheduled "${res.goal.title}" (${res.goal.sessions.length} daily sessions with guides)!`;
    goalForm.reset();
    goalForm.elements.minutes_per_day.value = '20';
    goalForm.elements.total_days.value = '7';
    if (res.state) applyState(res.state);
  } catch (err) {
    goalStatus.textContent = err.message;
  }
});

function clearSuggestions() {
  suggestionsEl.replaceChildren();
  findStatus.textContent = '';
}

findForm.addEventListener('input', clearSuggestions);
findForm.addEventListener('submit', async event => {
  event.preventDefault();
  clearSuggestions();
  const fields = new FormData(findForm);
  const title = String(fields.get('title') || '').trim();
  const date = String(fields.get('date') || '');
  const duration = Number(fields.get('duration'));
  const preferredWindow = String(fields.get('preferred_window') || 'auto');
  if (!title || !date) {
    findStatus.textContent = 'Enter a task title and date.';
    return;
  }
  try {
    const res = await api('/api/ml/slots', {
      method: 'POST',
      body: JSON.stringify({ date, duration, preferred_window: preferredWindow }),
    });
    const slots = res.slots || [];
    findStatus.textContent = slots.length
      ? 'ML-ranked times (click one to schedule & teach your preferences):'
      : 'No opening fits inside your wake/sleep window on that date.';
    for (const slot of slots.slice(0, 6)) {
      const item = document.createElement('li');
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = `${labelTime(slot.start)}–${labelTime(slot.end)} · ${slot.fit_reason}`;
      button.addEventListener('click', async () => {
        await api('/api/events', {
          method: 'POST',
          body: JSON.stringify({ title, date, start: slot.start, end: slot.end, category: 'general' }),
        });
        await api('/api/ml/feedback', {
          method: 'POST',
          body: JSON.stringify({ features: slot.features, reward: 0.85, label: title }),
        });
        selectedDate = date;
        displayedMonth = new Date(date + 'T12:00:00');
        displayedMonth.setDate(1);
        clearSuggestions();
        findStatus.textContent = `Added "${title}" (${labelTime(slot.start)}–${labelTime(slot.end)}). ML learned your preference!`;
        applyState(await api('/api/state'));
      });
      item.append(button);
      suggestionsEl.append(item);
    }
  } catch (err) {
    findStatus.textContent = err.message;
  }
});

function renderStashStaging(result) {
  const eventsList = result.events || [];
  const goalsList = result.goals || [];
  stagingEl.replaceChildren();
  if (!eventsList.length && !goalsList.length) {
    stagingEl.hidden = true;
    return;
  }
  stagingEl.hidden = false;

  if (eventsList.length) {
    const heading = document.createElement('strong');
    heading.textContent = `Detected ${eventsList.length} schedule item(s):`;
    stagingEl.append(heading);
    for (const ev of eventsList) {
      const row = document.createElement('div');
      row.className = 'staging-item';
      const label = document.createElement('span');
      const rec = ev.recurrence && ev.recurrence !== 'none' ? ` [${ev.recurrence}]` : '';
      label.textContent = `${ev.title} · ${ev.date} ${timeLabel(ev)}${rec}`;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = 'Add';
      btn.addEventListener('click', async () => {
        await api('/api/events', { method: 'POST', body: JSON.stringify(ev) });
        btn.disabled = true;
        btn.textContent = 'Added';
        applyState(await api('/api/state'));
      });
      row.append(label, btn);
      stagingEl.append(row);
    }
  }

  if (goalsList.length) {
    const heading = document.createElement('strong');
    heading.textContent = `Detected ${goalsList.length} personal goal(s):`;
    stagingEl.append(heading);
    for (const g of goalsList) {
      const row = document.createElement('div');
      row.className = 'staging-item';
      const label = document.createElement('span');
      label.textContent = `${g.title} · ${g.minutes_per_day} min/day · ${g.total_days} days (${g.preferred_window})`;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = 'Find Time & Build Plan';
      btn.addEventListener('click', async () => {
        btn.disabled = true;
        btn.textContent = 'Building…';
        try {
          const res = await api('/api/goals', {
            method: 'POST',
            body: JSON.stringify({ ...g, start_date: dateKey(new Date()) }),
          });
          btn.textContent = 'Scheduled!';
          if (res.state) applyState(res.state);
        } catch (err) {
          btn.disabled = false;
          btn.textContent = 'Retry';
          aiStatus.textContent = err.message;
        }
      });
      row.append(label, btn);
      stagingEl.append(row);
    }
  }
}

function changed() {
  revision++;
  clearTimeout(timer);
  if (automatic.checked) timer = setTimeout(readStash, 1800);
}
notes.addEventListener('input', changed);
automatic.addEventListener('change', changed);

function renderFiles() {
  const list = document.querySelector('#file-list');
  list.replaceChildren();
  files.forEach((file, index) => {
    const li = document.createElement('li');
    const label = document.createElement('span');
    label.textContent = file.name;
    const button = document.createElement('button');
    button.textContent = 'Remove';
    button.addEventListener('click', () => { files.splice(index, 1); renderFiles(); changed(); });
    li.append(label, button);
    list.append(li);
  });
}

function attach(incoming) {
  const next = [...files, ...incoming];
  if (next.length > 4 || next.reduce((sum, f) => sum + f.size, 0) > 10 * 1024 * 1024) {
    aiStatus.textContent = 'Use up to four files totaling 10 MB.';
    return;
  }
  if (next.some(f => !/\.(pdf|png|jpe?g|webp|txt|md|csv)$/i.test(f.name))) {
    aiStatus.textContent = 'Unsupported file. Use PDF, PNG, JPEG, WebP, TXT, Markdown, or CSV.';
    return;
  }
  files = next;
  renderFiles();
  changed();
}

document.querySelector('#attachments').addEventListener('change', event => { attach([...event.target.files]); event.target.value = ''; });
document.querySelector('#stash').addEventListener('paste', event => {
  const pasted = [...event.clipboardData.files];
  if (pasted.length) { event.preventDefault(); attach(pasted); }
});

function encode(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve({ name: file.name, data: reader.result });
    reader.onerror = () => reject(new Error(`Could not read ${file.name}.`));
    reader.readAsDataURL(file);
  });
}

async function readStash(forceAi = false) {
  clearTimeout(timer);
  if (busy || (!notes.value.trim() && !files.length)) return;
  if (!isServerMode()) {
    aiStatus.textContent = 'Start python3 server.py and open http://localhost:8000.';
    return;
  }
  const version = revision;
  const text = notes.value;
  busy = true;
  readButton.disabled = true;
  if (deepAiButton) deepAiButton.disabled = true;
  aiStatus.textContent = forceAi ? 'Reading with AI model…' : 'Analyzing with local ML…';
  try {
    const attachments = await Promise.all(files.map(encode));
    const signature = JSON.stringify([text, attachments, Boolean(forceAi)]);
    if (signature === lastInput) {
      aiStatus.textContent = 'This stash has already been read. Edit notes or add attachments to re-read.';
      return;
    }
    const result = await api('/api/extract', {
      method: 'POST',
      body: JSON.stringify({
        text,
        files: attachments,
        force_ai: Boolean(forceAi),
        today: dateKey(new Date()),
        timezone: Intl.DateTimeFormat().resolvedOptions().timeZone,
      }),
    });
    if (version !== revision) {
      aiStatus.textContent = 'Notes changed; waiting to read the latest version.';
      return;
    }
    lastInput = signature;
    renderStashStaging(result);
    const evCount = (result.events || []).length;
    const goalCount = (result.goals || []).length;
    aiStatus.textContent = `Found ${evCount} event(s) and ${goalCount} goal(s) via ${result.provider_used || 'local ML'}. ${result.notes || ''}`.trim();
    applyState(await api('/api/state'));
  } catch (error) {
    aiStatus.textContent = error.message;
  } finally {
    busy = false;
    readButton.disabled = false;
    if (deepAiButton) deepAiButton.disabled = false;
    if (version !== revision && automatic.checked) timer = setTimeout(() => readStash(false), 1800);
  }
}

readButton.addEventListener('click', () => readStash(false));
if (deepAiButton) deepAiButton.addEventListener('click', () => readStash(true));
findForm.elements.date.value = selectedDate;
eventForm.elements.date.value = selectedDate;
loadInitialState();
