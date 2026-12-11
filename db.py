"""SQLite persistence layer for StudioWeek."""
import datetime as dt
import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).resolve().parent / 'studioweek.db'

DEFAULT_PREFERENCES = {
    'work_enabled': True,
    'work_start': '09:00',
    'work_end': '17:00',
    'work_days': [1, 2, 3, 4, 5],  # 1=Mon .. 7=Sun (ISO weekday)
    'wake_time': '07:00',
    'sleep_time': '22:30',
    'buffer_minutes': 15,
    'ai_provider': 'auto',
    'ai_model': '',
    'cost_mode': 'smart_frugal',  # smart_frugal | local_only | always_ai
}


class Store:
    """Thread-safe SQLite store for events, goals, preferences, and ML weights."""

    def __init__(self, db_path=DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self._init_schema()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA foreign_keys = ON')
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self):
        with self.connect() as conn:
            conn.executescript(
                '''
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS events (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    date TEXT NOT NULL,
                    start TEXT NOT NULL,
                    end TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    recurrence TEXT NOT NULL DEFAULT 'none',
                    recurrence_end TEXT NOT NULL DEFAULT '',
                    goal_id TEXT DEFAULT NULL,
                    session_id TEXT DEFAULT NULL,
                    completed INTEGER NOT NULL DEFAULT 0,
                    completed_dates TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS goals (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'learning',
                    minutes_per_day INTEGER NOT NULL,
                    total_days INTEGER NOT NULL,
                    preferred_window TEXT NOT NULL DEFAULT 'auto',
                    summary TEXT NOT NULL DEFAULT '',
                    provider_used TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS goal_sessions (
                    id TEXT PRIMARY KEY,
                    goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
                    day_index INTEGER NOT NULL,
                    focus TEXT NOT NULL,
                    steps_json TEXT NOT NULL,
                    resources_json TEXT NOT NULL,
                    milestone TEXT NOT NULL DEFAULT '',
                    scheduled_date TEXT NOT NULL,
                    start_time TEXT NOT NULL,
                    end_time TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'scheduled',
                    actual_minutes INTEGER DEFAULT NULL,
                    fit_score REAL NOT NULL DEFAULT 0.5,
                    fit_reason TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS preferences (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS ml_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    features_json TEXT NOT NULL,
                    reward REAL NOT NULL,
                    context_label TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS ai_cache (
                    cache_key TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                '''
            )

    @staticmethod
    def _now_iso():
        return dt.datetime.now(dt.timezone.utc).isoformat()

    @staticmethod
    def _row_to_event(row):
        return {
            'id': row['id'],
            'title': row['title'],
            'date': row['date'],
            'start': row['start'],
            'end': row['end'],
            'category': row['category'],
            'recurrence': row['recurrence'],
            'recurrence_end': row['recurrence_end'],
            'goal_id': row['goal_id'],
            'session_id': row['session_id'],
            'completed': bool(row['completed']),
            'completed_dates': json.loads(row['completed_dates'] or '[]'),
        }

    @staticmethod
    def _row_to_session(row):
        return {
            'id': row['id'],
            'goal_id': row['goal_id'],
            'day_index': row['day_index'],
            'focus': row['focus'],
            'steps': json.loads(row['steps_json']),
            'resources': json.loads(row['resources_json']),
            'milestone': row['milestone'],
            'scheduled_date': row['scheduled_date'],
            'start_time': row['start_time'],
            'end_time': row['end_time'],
            'status': row['status'],
            'actual_minutes': row['actual_minutes'],
            'fit_score': row['fit_score'],
            'fit_reason': row['fit_reason'],
        }

    def get_preferences(self):
        prefs = dict(DEFAULT_PREFERENCES)
        with self.connect() as conn:
            for row in conn.execute('SELECT key, value_json FROM preferences'):
                prefs[row['key']] = json.loads(row['value_json'])
        return prefs

    def save_preferences(self, updates):
        prefs = self.get_preferences()
        for key, value in updates.items():
            if key in DEFAULT_PREFERENCES or key == 'ml_weights':
                prefs[key] = value
        with self.connect() as conn:
            for key, value in prefs.items():
                conn.execute(
                    'INSERT INTO preferences (key, value_json) VALUES (?, ?) '
                    'ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json',
                    (key, json.dumps(value)),
                )
        return prefs

    def get_ml_weights(self, default_weights):
        with self.connect() as conn:
            row = conn.execute("SELECT value_json FROM preferences WHERE key = 'ml_weights'").fetchone()
            if row:
                stored = json.loads(row['value_json'])
                merged = dict(default_weights)
                merged.update(stored)
                return merged
        return dict(default_weights)

    def save_ml_weights(self, weights):
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO preferences (key, value_json) VALUES ('ml_weights', ?) "
                'ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json',
                (json.dumps(weights),),
            )

    def record_feedback(self, features, reward, context_label=''):
        with self.connect() as conn:
            conn.execute(
                'INSERT INTO ml_feedback (features_json, reward, context_label, created_at) VALUES (?, ?, ?, ?)',
                (json.dumps(features), float(reward), context_label, self._now_iso()),
            )

    def get_feedback_count(self):
        with self.connect() as conn:
            row = conn.execute('SELECT COUNT(*) AS count FROM ml_feedback').fetchone()
            return int(row['count'])

    def get_cache(self, cache_key):
        with self.connect() as conn:
            row = conn.execute('SELECT response_json FROM ai_cache WHERE cache_key = ?', (cache_key,)).fetchone()
            return json.loads(row['response_json']) if row else None

    def set_cache(self, cache_key, kind, value):
        with self.connect() as conn:
            conn.execute(
                'INSERT INTO ai_cache (cache_key, kind, response_json, created_at) VALUES (?, ?, ?, ?) '
                'ON CONFLICT(cache_key) DO UPDATE SET response_json = excluded.response_json, created_at = excluded.created_at',
                (cache_key, kind, json.dumps(value), self._now_iso()),
            )

    def get_usage_stats(self):
        stats = {'ai_calls_made': 0, 'local_ml_handled': 0, 'cache_hits': 0}
        with self.connect() as conn:
            row = conn.execute("SELECT value_json FROM preferences WHERE key = 'usage_stats'").fetchone()
            if row:
                stats.update(json.loads(row['value_json']))
        return stats

    def increment_usage(self, metric, amount=1):
        stats = self.get_usage_stats()
        stats[metric] = int(stats.get(metric, 0)) + amount
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO preferences (key, value_json) VALUES ('usage_stats', ?) "
                'ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json',
                (json.dumps(stats),),
            )
        return stats

    def get_duration_samples(self):
        with self.connect() as conn:
            rows = conn.execute(
                '''SELECT g.category, g.minutes_per_day AS planned, s.actual_minutes AS actual
                   FROM goal_sessions s
                   JOIN goals g ON g.id = s.goal_id
                   WHERE s.actual_minutes IS NOT NULL AND s.actual_minutes > 0'''
            ).fetchall()
        return [dict(r) for r in rows]

    def list_events(self):
        with self.connect() as conn:
            rows = conn.execute('SELECT * FROM events ORDER BY date ASC, start ASC, title ASC').fetchall()
        return [self._row_to_event(r) for r in rows]

    def add_event(self, entry):
        title = entry['title'].strip()
        date = entry['date']
        start = entry.get('start', '') or ''
        end = entry.get('end', '') or ''
        recurrence = entry.get('recurrence', 'none') or 'none'
        recurrence_end = entry.get('recurrence_end', '') or ''
        category = entry.get('category', 'general') or 'general'
        goal_id = entry.get('goal_id')
        session_id = entry.get('session_id')
        completed = 1 if entry.get('completed') else 0
        completed_dates = json.dumps(entry.get('completed_dates', []))

        with self.connect() as conn:
            existing = conn.execute(
                'SELECT id FROM events WHERE lower(trim(title)) = lower(?) AND date = ? AND start = ? AND end = ? AND recurrence = ?',
                (title, date, start, end, recurrence),
            ).fetchone()
            if existing:
                return None
            event_id = entry.get('id') or str(uuid.uuid4())
            conn.execute(
                '''INSERT INTO events
                   (id, title, date, start, end, category, recurrence, recurrence_end, goal_id, session_id, completed, completed_dates, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                (event_id, title, date, start, end, category, recurrence, recurrence_end,
                 goal_id, session_id, completed, completed_dates, self._now_iso()),
            )
            row = conn.execute('SELECT * FROM events WHERE id = ?', (event_id,)).fetchone()
        return self._row_to_event(row)

    def update_event(self, event_id, updates):
        with self.connect() as conn:
            row = conn.execute('SELECT * FROM events WHERE id = ?', (event_id,)).fetchone()
            if not row:
                return None
            current = self._row_to_event(row)
            for field in ('title', 'date', 'start', 'end', 'category', 'recurrence', 'recurrence_end'):
                if field in updates and updates[field] is not None:
                    current[field] = updates[field]
            if 'completed' in updates:
                current['completed'] = bool(updates['completed'])
            if 'completed_dates' in updates and isinstance(updates['completed_dates'], list):
                current['completed_dates'] = updates['completed_dates']
            conn.execute(
                '''UPDATE events
                   SET title = ?, date = ?, start = ?, end = ?, category = ?, recurrence = ?, recurrence_end = ?,
                       completed = ?, completed_dates = ?
                   WHERE id = ?''',
                (current['title'], current['date'], current['start'], current['end'],
                 current['category'], current['recurrence'], current['recurrence_end'],
                 1 if current['completed'] else 0, json.dumps(current['completed_dates']), event_id),
            )
            updated = conn.execute('SELECT * FROM events WHERE id = ?', (event_id,)).fetchone()
        return self._row_to_event(updated)

    def delete_event(self, event_id):
        with self.connect() as conn:
            cur = conn.execute('DELETE FROM events WHERE id = ?', (event_id,))
            return cur.rowcount > 0

    def create_goal_with_sessions(self, goal_data, sessions_data):
        goal_id = str(uuid.uuid4())
        created_at = self._now_iso()
        created_sessions = []
        with self.connect() as conn:
            conn.execute(
                '''INSERT INTO goals (id, title, category, minutes_per_day, total_days, preferred_window, summary, provider_used, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                (goal_id, goal_data['title'], goal_data.get('category', 'learning'),
                 int(goal_data['minutes_per_day']), int(goal_data['total_days']),
                 goal_data.get('preferred_window', 'auto'), goal_data.get('summary', ''),
                 goal_data.get('provider_used', ''), created_at),
            )
            for s in sessions_data:
                session_id = str(uuid.uuid4())
                event_id = str(uuid.uuid4())
                conn.execute(
                    '''INSERT INTO goal_sessions
                       (id, goal_id, day_index, focus, steps_json, resources_json, milestone,
                        scheduled_date, start_time, end_time, status, actual_minutes, fit_score, fit_reason)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'scheduled', NULL, ?, ?)''',
                    (session_id, goal_id, int(s['day_index']), s['focus'],
                     json.dumps(s.get('steps', [])), json.dumps(s.get('resources', [])),
                     s.get('milestone', ''), s['scheduled_date'], s['start_time'], s['end_time'],
                     float(s.get('fit_score', 0.5)), s.get('fit_reason', '')),
                )
                event_title = f"{goal_data['title']}: {s['focus']}"
                conn.execute(
                    '''INSERT INTO events
                       (id, title, date, start, end, category, recurrence, recurrence_end, goal_id, session_id, completed, completed_dates, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, 'none', '', ?, ?, 0, '[]', ?)''',
                    (event_id, event_title, s['scheduled_date'], s['start_time'], s['end_time'],
                     goal_data.get('category', 'learning'), goal_id, session_id, created_at),
                )
                row = conn.execute('SELECT * FROM goal_sessions WHERE id = ?', (session_id,)).fetchone()
                created_sessions.append(self._row_to_session(row))
        return self.get_goal(goal_id)

    def get_goal(self, goal_id):
        with self.connect() as conn:
            g = conn.execute('SELECT * FROM goals WHERE id = ?', (goal_id,)).fetchone()
            if not g:
                return None
            sessions = conn.execute(
                'SELECT * FROM goal_sessions WHERE goal_id = ? ORDER BY day_index ASC', (goal_id,)
            ).fetchall()
        return {
            'id': g['id'],
            'title': g['title'],
            'category': g['category'],
            'minutes_per_day': g['minutes_per_day'],
            'total_days': g['total_days'],
            'preferred_window': g['preferred_window'],
            'summary': g['summary'],
            'provider_used': g['provider_used'],
            'created_at': g['created_at'],
            'sessions': [self._row_to_session(s) for s in sessions],
        }

    def list_goals(self):
        with self.connect() as conn:
            goals = conn.execute('SELECT id FROM goals ORDER BY created_at DESC').fetchall()
        return [self.get_goal(row['id']) for row in goals]

    def get_session(self, session_id):
        with self.connect() as conn:
            row = conn.execute('SELECT * FROM goal_sessions WHERE id = ?', (session_id,)).fetchone()
            return self._row_to_session(row) if row else None

    def update_session(self, session_id, updates):
        with self.connect() as conn:
            row = conn.execute('SELECT * FROM goal_sessions WHERE id = ?', (session_id,)).fetchone()
            if not row:
                return None
            status = updates.get('status', row['status'])
            scheduled_date = updates.get('scheduled_date', row['scheduled_date'])
            start_time = updates.get('start_time', row['start_time'])
            end_time = updates.get('end_time', row['end_time'])
            actual_minutes = updates.get('actual_minutes', row['actual_minutes'])
            fit_score = updates.get('fit_score', row['fit_score'])
            fit_reason = updates.get('fit_reason', row['fit_reason'])
            conn.execute(
                '''UPDATE goal_sessions
                   SET status = ?, scheduled_date = ?, start_time = ?, end_time = ?,
                       actual_minutes = ?, fit_score = ?, fit_reason = ?
                   WHERE id = ?''',
                (status, scheduled_date, start_time, end_time, actual_minutes, fit_score, fit_reason, session_id),
            )
            conn.execute(
                '''UPDATE events
                   SET date = ?, start = ?, end = ?, completed = ?
                   WHERE session_id = ?''',
                (scheduled_date, start_time, end_time, 1 if status == 'completed' else 0, session_id),
            )
            updated = conn.execute('SELECT * FROM goal_sessions WHERE id = ?', (session_id,)).fetchone()
        return self._row_to_session(updated)

    def delete_goal(self, goal_id):
        with self.connect() as conn:
            conn.execute('DELETE FROM events WHERE goal_id = ?', (goal_id,))
            cur = conn.execute('DELETE FROM goals WHERE id = ?', (goal_id,))
            return cur.rowcount > 0
