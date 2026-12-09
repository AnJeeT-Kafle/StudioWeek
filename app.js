const form = document.querySelector('#event-form');
const status = document.querySelector('#status');
const events = document.querySelector('#events');
const notes = document.querySelector('#notes');
const automatic = document.querySelector('#automatic');
const aiStatus = document.querySelector('#ai-status');
const readButton = document.querySelector('#read-stash');
let calendar = [];
try { calendar = JSON.parse(localStorage.getItem('studioweek-events') || '[]'); if (!Array.isArray(calendar)) calendar = []; } catch { calendar = []; }
let files = [];
let timer;
let revision = 0;
let busy = false;
let lastInput = '';
const key = e => JSON.stringify([e.title.trim().toLowerCase(), e.date, e.start, e.end]);
function dateKey(date) {
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`;
}
let selectedDate = dateKey(new Date());
let displayedMonth = new Date(new Date().getFullYear(), new Date().getMonth(), 1);
const longDate = date => date.toLocaleDateString(undefined, {weekday: 'long', month: 'long', day: 'numeric', year: 'numeric'});
const timeLabel = event => event.start ? `${event.start}${event.end ? '–' + event.end : ''}` : 'Time unspecified';
function render() {
  const today = dateKey(new Date());
  calendar.sort((a, b) => `${a.date}${a.start}`.localeCompare(`${b.date}${b.start}`));
  document.querySelector('#today-date').textContent = longDate(new Date());
  const tasks = calendar.filter(event => event.date === today);
  const remaining = tasks.filter(event => !event.completed).length;
  document.querySelector('#today-summary').textContent = tasks.length
    ? `${remaining} of ${tasks.length} tasks left today${remaining ? '.' : ' — all done!'}`
    : 'Nothing scheduled today. Add a plan in Stash to get started.';
  const taskList = document.querySelector('#today-tasks');
  taskList.replaceChildren();
  for (const event of tasks) {
    const item = document.createElement('li');
    const label = document.createElement('label');
    label.className = 'task-label';
    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.checked = Boolean(event.completed);
    checkbox.addEventListener('change', () => { event.completed = checkbox.checked; save(); });
    const text = document.createElement('span');
    text.textContent = `${event.title} · ${timeLabel(event)}`;
    if (event.completed) text.className = 'completed';
    label.append(checkbox, text);
    item.append(label);
    taskList.append(item);
  }
  document.querySelector('#calendar-month').textContent = displayedMonth.toLocaleDateString(undefined, {month: 'long', year: 'numeric'});
  const days = document.querySelector('#calendar-days');
  days.replaceChildren();
  for (let i = 0; i < displayedMonth.getDay(); i++) days.append(document.createElement('span'));
  const count = new Date(displayedMonth.getFullYear(), displayedMonth.getMonth() + 1, 0).getDate();
  for (let day = 1; day <= count; day++) {
    const date = new Date(displayedMonth.getFullYear(), displayedMonth.getMonth(), day);
    const value = dateKey(date);
    const entries = calendar.filter(event => event.date === value).length;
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
  const selectedEvents = calendar.filter(event => event.date === selectedDate);
  document.querySelector('#calendar-empty').textContent = selectedEvents.length ? '' : 'No events on this date.';
  events.replaceChildren();
  for (const event of selectedEvents) {
    const item = document.createElement('li');
    const text = document.createElement('span');
    text.textContent = `${event.title} · ${timeLabel(event)}`;
    if (event.completed) text.className = 'completed';
    const remove = document.createElement('button');
    remove.textContent = 'Remove';
    remove.setAttribute('aria-label', `Remove ${event.title}`);
    remove.addEventListener('click', () => { calendar = calendar.filter(e => e !== event); save(); });
    item.append(text, remove);
    events.append(item);
  }
}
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
function save() {
  render();
  try { localStorage.setItem('studioweek-events', JSON.stringify(calendar)); }
  catch { status.textContent = 'Browser storage is unavailable. Events will be lost on refresh.'; }
}
function addEvent(event) {
  if (calendar.some(e => key(e) === key(event))) return false;
  calendar.push(event);
  return true;
}
form.addEventListener('submit', event => {
  event.preventDefault();
  const fields = new FormData(form);
  const entry = Object.fromEntries(['title', 'date', 'start', 'end'].map(k => [k, String(fields.get(k) || '').trim()]));
  if (!entry.title || !entry.date || !entry.start || !entry.end) { status.textContent = 'Complete all event fields.'; return; }
  if (entry.end <= entry.start) { status.textContent = 'End time must be after start time.'; return; }
  status.textContent = addEvent(entry) ? `Added "${entry.title}".` : 'That event is already on your calendar.';
  save();
  form.reset();
});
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
    li.append(label, button); list.append(li);
  });
}
function attach(incoming) {
  const next = [...files, ...incoming];
  if (next.length > 4 || next.reduce((sum, f) => sum + f.size, 0) > 10 * 1024 * 1024) { aiStatus.textContent = 'Use up to four files totaling 10 MB.'; return; }
  if (next.some(f => !/\.(pdf|png|jpe?g|webp|txt|md|csv)$/i.test(f.name))) { aiStatus.textContent = 'Unsupported file. Use PDF, PNG, JPEG, WebP, TXT, Markdown, or CSV.'; return; }
  files = next; renderFiles(); changed();
}
document.querySelector('#attachments').addEventListener('change', event => { attach([...event.target.files]); event.target.value = ''; });
document.querySelector('#stash').addEventListener('paste', event => {
  const pasted = [...event.clipboardData.files];
  if (pasted.length) { event.preventDefault(); attach(pasted); }
});
function encode(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve({name: file.name, data: reader.result});
    reader.onerror = () => reject(new Error(`Could not read ${file.name}.`));
    reader.readAsDataURL(file);
  });
}
async function readStash() {
  clearTimeout(timer);
  if (busy || (!notes.value.trim() && !files.length)) return;
  if (location.protocol === 'file:') { aiStatus.textContent = 'Start python3 server.py and open http://localhost:8000 to use AI.'; return; }
  const version = revision;
  const text = notes.value;
  busy = true; readButton.disabled = true; aiStatus.textContent = 'Reading your stash…';
  try {
    const attachments = await Promise.all(files.map(encode));
    const signature = JSON.stringify([text, attachments]);
    if (signature === lastInput) { aiStatus.textContent = 'This stash has already been read. Add new notes or attachments to continue.'; return; }
    const now = new Date();
    const today = `${now.getFullYear()}-${String(now.getMonth()+1).padStart(2,'0')}-${String(now.getDate()).padStart(2,'0')}`;
    const response = await fetch('/api/extract', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text, files: attachments, today, timezone: Intl.DateTimeFormat().resolvedOptions().timeZone})});
    if (!(response.headers.get('content-type') || '').includes('application/json')) throw new Error('AI requires the Python server. Open http://localhost:8000 after starting it.');
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Could not read stash. Please retry.');
    if (version !== revision) { aiStatus.textContent = 'Notes changed; waiting to read the latest version.'; return; }
    let count = 0;
    result.events.forEach(event => { if (addEvent(event)) count++; });
    save(); lastInput = signature;
    aiStatus.textContent = `${count ? `Added ${count} event${count === 1 ? '' : 's'}.` : 'No new dated events found.'} ${result.notes || ''}`;
  } catch (error) { aiStatus.textContent = error.message; }
  finally {
    busy = false; readButton.disabled = false;
    if (version !== revision && automatic.checked) timer = setTimeout(readStash, 1800);
  }
}
readButton.addEventListener('click', readStash);
render();
