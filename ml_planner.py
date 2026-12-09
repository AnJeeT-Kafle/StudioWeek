"""Smart ML scheduling, preference learning, and goal curriculum engine."""
import datetime as dt
import json
import math
import os
import re
from urllib.parse import quote_plus, urlencode
from urllib.request import Request, urlopen

import providers

FEATURE_NAMES = (
    'bias',
    'morning',
    'midday',
    'evening',
    'late',
    'weekend',
    'has_buffer',
    'tight_fit',
    'low_load',
    'window_match',
)

# Priors tuned for everyday 9-5 life balance before personalization kicks in.
DEFAULT_WEIGHTS = {
    'bias': 0.15,
    'morning': 0.45,
    'midday': 0.10,
    'evening': 0.85,
    'late': -0.95,
    'weekend': 0.35,
    'has_buffer': 0.70,
    'tight_fit': 0.25,
    'low_load': 0.40,
    'window_match': 1.15,
}


def to_minutes(hhmm):
    """Convert HH:MM to minutes since midnight, or None if invalid."""
    if not isinstance(hhmm, str) or not re.match(r'^([01]\d|2[0-3]):[0-5]\d$', hhmm):
        return None
    h, m = map(int, hhmm.split(':'))
    return h * 60 + m


def to_clock(minutes):
    """Convert minutes since midnight to HH:MM."""
    minutes = max(0, min(23 * 60 + 59, int(minutes)))
    return f'{minutes // 60:02d}:{minutes % 60:02d}'


def sigmoid(z):
    z = max(-20.0, min(20.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def event_applies_on_date(event, target_date_str):
    """Return True if a single or recurring event applies on target_date_str."""
    rec = (event.get('recurrence') or 'none').lower()
    anchor = event.get('date', '')
    if not anchor:
        return False
    if rec == 'none':
        return anchor == target_date_str
    if target_date_str < anchor:
        return False
    rec_end = event.get('recurrence_end') or ''
    if rec_end and target_date_str > rec_end:
        return False
    target = dt.date.fromisoformat(target_date_str)
    origin = dt.date.fromisoformat(anchor)
    iso_day = target.isoweekday()
    if rec == 'daily':
        return True
    if rec == 'weekdays':
        return iso_day <= 5
    if rec == 'weekends':
        return iso_day >= 6
    if rec == 'weekly':
        return iso_day == origin.isoweekday()
    return False


def expand_busy_intervals(events, date_str, preferences):
    """Return sorted merged busy intervals [(start_min, end_min), ...] for date_str."""
    raw = []
    for ev in events:
        if not event_applies_on_date(ev, date_str):
            continue
        s = to_minutes(ev.get('start', ''))
        e = to_minutes(ev.get('end', ''))
        if s is not None and e is not None and e > s:
            raw.append((s, e))

    # Include recurring routine work block from preferences if enabled and not already duplicated.
    if preferences.get('work_enabled'):
        target = dt.date.fromisoformat(date_str)
        work_days = set(preferences.get('work_days') or [1, 2, 3, 4, 5])
        if target.isoweekday() in work_days:
            ws = to_minutes(preferences.get('work_start', '09:00'))
            we = to_minutes(preferences.get('work_end', '17:00'))
            if ws is not None and we is not None and we > ws:
                raw.append((ws, we))

    raw.sort()
    merged = []
    for s, e in raw:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    return [(s, e) for s, e in merged]


def candidate_slots_for_date(events, date_str, duration, preferences):
    """Generate candidate slots [(start_min, end_min, meta), ...] across free gaps."""
    wake = to_minutes(preferences.get('wake_time', '07:00'))
    sleep = to_minutes(preferences.get('sleep_time', '22:30'))
    if wake is None:
        wake = 7 * 60
    if sleep is None or sleep <= wake:
        sleep = 22 * 60 + 30
    buf = max(0, int(preferences.get('buffer_minutes', 15) or 0))

    busy = expand_busy_intervals(events, date_str, preferences)
    busy_minutes = sum(max(0, min(sleep, e) - max(wake, s)) for s, e in busy)

    gaps = []
    cursor = wake
    for s, e in busy:
        if e <= wake or s >= sleep:
            continue
        cs = max(wake, s)
        ce = min(sleep, e)
        if cs - cursor >= duration:
            gaps.append((cursor, cs, cursor > wake, True))
        cursor = max(cursor, ce)
    if sleep - cursor >= duration:
        gaps.append((cursor, sleep, cursor > wake, False))

    candidates = []
    seen = set()
    for gap_start, gap_end, bounded_left, bounded_right in gaps:
        gap_len = gap_end - gap_start
        # Offer exact start, buffered start, and midpoint / evening anchor inside wide gaps.
        starts = [gap_start]
        if bounded_left and gap_start + buf + duration <= gap_end:
            starts.append(gap_start + buf)
        if gap_len >= duration * 2 + 60:
            # Also sample afternoon/evening transitions inside large open gaps (e.g., weekends).
            for anchor in (9 * 60, 10 * 60 + 30, 14 * 60, 17 * 60 + 30, 19 * 60):
                if gap_start <= anchor and anchor + duration <= gap_end:
                    starts.append(anchor)
        if bounded_right and gap_end - buf - duration >= gap_start:
            starts.append(gap_end - buf - duration)

        for st in starts:
            if st in seen:
                continue
            seen.add(st)
            en = st + duration
            left_pad = (st - gap_start) if bounded_left else 60
            right_pad = (gap_end - en) if bounded_right else 60
            has_buffer = (left_pad >= buf and right_pad >= buf)
            candidates.append({
                'date': date_str,
                'start_min': st,
                'end_min': en,
                'start': to_clock(st),
                'end': to_clock(en),
                'gap_len': gap_len,
                'has_buffer': has_buffer,
                'busy_minutes': busy_minutes,
            })
    return candidates


def extract_slot_features(slot, preferred_window='auto'):
    """Extract normalized ML feature dict for a candidate time slot."""
    st = slot['start_min']
    date_obj = dt.date.fromisoformat(slot['date'])
    is_weekend = 1.0 if date_obj.isoweekday() >= 6 else 0.0

    morning = 1.0 if 360 <= st < 720 else 0.0
    midday = 1.0 if 720 <= st < 1020 else 0.0
    evening = 1.0 if 1020 <= st < 1260 else 0.0
    late = 1.0 if (st >= 1260 or st < 360) else 0.0

    pref = (preferred_window or 'auto').lower()
    window_match = 0.0
    if pref == 'morning' and morning:
        window_match = 1.0
    elif pref == 'midday' and midday:
        window_match = 1.0
    elif pref == 'evening' and evening:
        window_match = 1.0

    duration = max(1, slot['end_min'] - slot['start_min'])
    tight_fit = 1.0 if slot['gap_len'] <= duration * 3 else 0.0
    low_load = max(0.0, min(1.0, 1.0 - (slot['busy_minutes'] / 600.0)))

    return {
        'bias': 1.0,
        'morning': morning,
        'midday': midday,
        'evening': evening,
        'late': late,
        'weekend': is_weekend,
        'has_buffer': 1.0 if slot['has_buffer'] else 0.0,
        'tight_fit': tight_fit,
        'low_load': low_load,
        'window_match': window_match,
    }


def explain_slot(features, score):
    """Build a short human-readable rationale for a slot score."""
    reasons = []
    if features['window_match'] > 0:
        reasons.append('matches preferred time')
    elif features['evening'] > 0:
        reasons.append('post-work evening slot')
    elif features['morning'] > 0:
        reasons.append('fresh morning focus')
    elif features['midday'] > 0:
        reasons.append('midday opening')
    if features['has_buffer'] > 0:
        reasons.append('includes transition buffer')
    if features['weekend'] > 0 and features['low_load'] > 0.5:
        reasons.append('lighter weekend load')
    if not reasons:
        reasons.append('open slot in your day')
    pct = int(round(score * 100))
    return f"{pct}% fit · " + ' · '.join(reasons[:2])


class SlotPreferenceModel:
    """Online logistic regression / contextual bandit for personal time-slot preference."""

    def __init__(self, weights=None):
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)

    def score(self, features):
        z = sum(self.weights.get(k, 0.0) * features.get(k, 0.0) for k in FEATURE_NAMES)
        return sigmoid(z)

    def update(self, features, reward, lr=0.25, l2=0.01):
        """Online SGD update toward target reward in [0, 1] (or negative mapped to 0)."""
        target = max(0.0, min(1.0, (float(reward) + 1.0) / 2.0)) if reward < 0 else max(0.0, min(1.0, float(reward)))
        pred = self.score(features)
        err = pred - target
        for k in FEATURE_NAMES:
            if k == 'bias':
                self.weights[k] = self.weights.get(k, 0.0) - lr * err * features.get(k, 0.0)
                continue
            grad = err * features.get(k, 0.0) + l2 * (self.weights.get(k, 0.0) - DEFAULT_WEIGHTS[k])
            self.weights[k] = max(-3.0, min(3.0, self.weights.get(k, 0.0) - lr * grad))
        return self.weights

    def rank_slots(self, candidates, preferred_window='auto'):
        ranked = []
        for slot in candidates:
            feats = extract_slot_features(slot, preferred_window=preferred_window)
            s = self.score(feats)
            enriched = dict(slot)
            enriched['fit_score'] = round(s, 4)
            enriched['fit_reason'] = explain_slot(feats, s)
            enriched['features'] = feats
            ranked.append(enriched)
        ranked.sort(key=lambda item: (-item['fit_score'], item['start_min']))
        return ranked

    def insights(self, feedback_count=0):
        """Summarize learned preference weights for display."""
        windows = [
            ('Morning (6am–12pm)', self.weights.get('morning', 0.0)),
            ('Midday (12pm–5pm)', self.weights.get('midday', 0.0)),
            ('Evening (5pm–9pm)', self.weights.get('evening', 0.0)),
        ]
        windows.sort(key=lambda pair: -pair[1])
        return {
            'feedback_count': feedback_count,
            'top_window': windows[0][0],
            'window_scores': {label: round(sigmoid(val + self.weights.get('bias', 0.0)), 2) for label, val in windows},
            'prefers_buffer': self.weights.get('has_buffer', 0.0) > 0.2,
            'avoids_late_night': self.weights.get('late', 0.0) < -0.2,
        }


def plan_goal_slots(events, start_date_str, total_days, duration, preferences, model, preferred_window='auto'):
    """Select one optimal slot per day across total_days (expanding up to 21 days if busy)."""
    chosen = []
    virtual_events = list(events)
    start_date = dt.date.fromisoformat(start_date_str)
    max_search_days = max(total_days * 3, total_days + 14)

    for offset in range(max_search_days):
        if len(chosen) >= total_days:
            break
        day_str = (start_date + dt.timedelta(days=offset)).isoformat()
        cands = candidate_slots_for_date(virtual_events, day_str, duration, preferences)
        if not cands:
            continue
        best = model.rank_slots(cands, preferred_window=preferred_window)[0]
        chosen.append(best)
        virtual_events.append({
            'title': 'Planned Goal Block',
            'date': day_str,
            'start': best['start'],
            'end': best['end'],
            'recurrence': 'none',
        })
    return chosen


def youtube_search_url(query):
    return 'https://www.youtube.com/results?search_query=' + quote_plus(query)


def enrich_resources_with_youtube(sessions, goal_title):
    """Attach reliable YouTube watch or search links to every curriculum session."""
    yt_key = os.environ.get('YOUTUBE_API_KEY')
    for s in sessions:
        raw_queries = s.get('youtube_queries') or [f'{goal_title} {s["focus"]} tutorial']
        resources = []
        for q in raw_queries[:2]:
            item = {
                'title': q,
                'query': q,
                'url': youtube_search_url(q),
                'channel': 'YouTube Search',
                'kind': 'search',
            }
            if yt_key:
                try:
                    params = urlencode({
                        'part': 'snippet',
                        'type': 'video',
                        'maxResults': 1,
                        'q': q,
                        'key': yt_key,
                    })
                    req = Request(f'https://www.googleapis.com/youtube/v3/search?{params}')
                    with urlopen(req, timeout=5) as resp:
                        data = json.load(resp)
                    items = data.get('items', [])
                    if items:
                        vid = items[0]['id']['videoId']
                        snip = items[0]['snippet']
                        item = {
                            'title': snip.get('title', q),
                            'query': q,
                            'url': f'https://www.youtube.com/watch?v={vid}',
                            'channel': snip.get('channelTitle', 'YouTube'),
                            'kind': 'video',
                        }
                except Exception:
                    pass
            resources.append(item)
        s['resources'] = resources
    return sessions


def _allocate_step_minutes(duration, weights):
    raw = [max(2, round(duration * w)) for w in weights]
    diff = duration - sum(raw)
    if raw:
        raw[-1] = max(1, raw[-1] + diff)
    return raw


def build_fallback_curriculum(goal_title, minutes_per_day, total_days):
    """Create a progressive, actionable daily curriculum when offline or unkeyed."""
    lower = goal_title.lower()
    if any(k in lower for k in ('guitar', 'piano', 'ukulele', 'violin', 'music', 'instrument')):
        themes = [
            ('Setup, posture & first open chords', 'Clean fretting & chord shape memory', f'{goal_title} beginner lesson 1 posture basic chords'),
            ('Clean chord transitions & timing', 'Switch smoothly without pausing strums', f'{goal_title} beginner chord changes exercise'),
            ('Basic strumming & rhythm groove', 'Steady down-up rhythm with metronome', f'{goal_title} beginner strumming patterns'),
            ('Play your first simple 2-chord song', 'Hold tempo for 2 full minutes', f'{goal_title} easy 2 chord beginner song tutorial'),
            ('Adding a 3rd & 4th chord + finger strength', 'Reduce buzz on every string', f'{goal_title} essential beginner chords practice'),
            ('Chord progression + melody phrasing', 'Play a 4-bar loop smoothly', f'{goal_title} 4 chord progression play along'),
            ('Mini showcase & week review', 'Record yourself playing 1 full song', f'{goal_title} week 1 review beginner play along'),
        ]
        summary = f'A {total_days}-day hands-on {goal_title} path ({minutes_per_day} min/day) focused on muscle memory, rhythm, and playing real music fast.'
        step_labels = ['Warm-up & tuning', 'Focused technique drill', 'Play-along & song loop']
        weights = (0.2, 0.45, 0.35)
    elif any(k in lower for k in ('code', 'python', 'javascript', 'programming', 'rust', 'sql', 'ml', 'ai')):
        themes = [
            ('Environment setup & core syntax', 'Run your first working script', f'{goal_title} crash course first project'),
            ('Variables, loops & data structures', 'Solve 3 bite-sized exercises', f'{goal_title} data structures beginners practice'),
            ('Functions & modular problem solving', 'Write clean reusable helpers', f'{goal_title} functions examples tutorial'),
            ('Working with real files & APIs', 'Read and transform real data', f'{goal_title} files api practical tutorial'),
            ('Build a tiny end-to-end mini tool', 'Ship a working CLI or script', f'{goal_title} beginner mini project build'),
            ('Debugging, edge cases & tests', 'Write tests that catch bugs', f'{goal_title} debugging and testing guide'),
            ('Polish & extend your mini project', 'Review concepts and plan next week', f'{goal_title} next steps project ideas'),
        ]
        summary = f'A {total_days}-day project-first {goal_title} sprint ({minutes_per_day} min/day) mixing short concept briefs with immediate coding.'
        step_labels = ['Concept recap', 'Hands-on coding drill', 'Mini test & notes']
        weights = (0.2, 0.6, 0.2)
    elif any(k in lower for k in ('run', 'fitness', 'workout', 'gym', 'yoga', 'stretch', 'strength', 'health', 'exercise')):
        themes = [
            ('Baseline mobility & form check', 'Finish feeling energized, not drained', f'{goal_title} beginner form guide'),
            ('Easy aerobic & core foundation', 'Keep steady breathing cadence', f'{goal_title} {minutes_per_day} minute beginner routine'),
            ('Technique & tempo control', 'Focus on full range of motion', f'{goal_title} proper technique tutorial'),
            ('Active recovery & flexibility', 'Release tight shoulders and hips', f'post work mobility stretch {minutes_per_day} min'),
            ('Progressive intervals', 'Slightly higher intensity with rest', f'{goal_title} beginner interval workout'),
            ('Endurance & consistency block', 'Maintain clean posture under fatigue', f'{goal_title} steady pace follow along'),
            ('Week check-in & light flow', 'Log energy level & pick next week target', f'{goal_title} recovery flow {minutes_per_day} min'),
        ]
        summary = f'A sustainable {total_days}-day {goal_title} routine ({minutes_per_day} min/day) designed to fit smoothly around a busy workday.'
        step_labels = ['Warm-up & mobility', 'Main session block', 'Cooldown & hydration']
        weights = (0.2, 0.65, 0.15)
    elif any(k in lower for k in ('spanish', 'french', 'japanese', 'korean', 'language', 'chinese', 'german')):
        themes = [
            ('High-frequency sounds & greetings', 'Speak 10 core phrases aloud', f'{goal_title} beginner pronunciation greetings'),
            ('Everyday verbs & sentence building', 'Form 8 real-life sentences', f'{goal_title} most common verbs beginners'),
            ('Listening comprehension & shadowing', 'Repeat native audio at 0.85x speed', f'{goal_title} comprehensible input beginner'),
            ('Daily life scenario: ordering & directions', 'Roleplay a 2-minute dialogue', f'{goal_title} everyday conversation practice'),
            ('Spaced review & active recall', 'Recall 25 words without looking', f'{goal_title} beginner vocabulary story'),
            ('Short native media immersion', 'Spot familiar phrases in context', f'{goal_title} slow podcast beginner'),
            ('5-minute self-talk & week review', 'Summarize your day in target language', f'{goal_title} speaking practice beginner'),
        ]
        summary = f'A {total_days}-day {goal_title} habit ({minutes_per_day} min/day) combining listening, speaking aloud, and active recall.'
        step_labels = ['Quick flashcard recall', 'Core lesson & shadowing', 'Speak aloud recap']
        weights = (0.25, 0.5, 0.25)
    else:
        themes = [
            (f'Foundations & workspace setup for {goal_title}', 'Clear setup & define tiny daily win', f'{goal_title} beginner guide step by step'),
            ('Core fundamentals & first guided drill', 'Complete 1 foundational exercise', f'{goal_title} fundamentals tutorial'),
            ('Guided practice with feedback', 'Spot and fix 1 common mistake', f'{goal_title} common beginner mistakes'),
            ('Real-world mini application', 'Apply basics to a small concrete output', f'{goal_title} beginner practice project'),
            ('Speed, fluency & rhythm', 'Repeat core skill with less friction', f'{goal_title} daily practice routine'),
            ('Stretch challenge & synthesis', 'Combine two earlier skills together', f'{goal_title} intermediate tips for beginners'),
            ('Weekly showcase & next-step roadmap', 'Review progress & choose week 2 focus', f'{goal_title} next steps roadmap'),
        ]
        summary = f'A structured {total_days}-day framework for {goal_title} in focused {minutes_per_day}-minute daily blocks.'
        step_labels = ['2-min intention & recap', 'Focused deliberate practice', 'Wrap-up & log takeaway']
        weights = (0.15, 0.65, 0.2)

    mins = _allocate_step_minutes(minutes_per_day, weights)
    sessions = []
    for day in range(1, total_days + 1):
        focus, milestone, yt_q = themes[(day - 1) % len(themes)]
        if day > len(themes):
            focus = f'Cycle {((day - 1) // len(themes)) + 1}: {focus}'
        sessions.append({
            'day_index': day,
            'focus': focus,
            'steps': [{'label': lbl, 'minutes': m} for lbl, m in zip(step_labels, mins)],
            'milestone': milestone,
            'youtube_queries': [yt_q],
        })
    return {'summary': summary, 'sessions': sessions}


GOAL_SCHEMA = {
    'type': 'object',
    'additionalProperties': False,
    'required': ['summary', 'sessions'],
    'properties': {
        'summary': {'type': 'string'},
        'sessions': {
            'type': 'array',
            'items': {
                'type': 'object',
                'additionalProperties': False,
                'required': ['day_index', 'focus', 'steps', 'milestone', 'youtube_queries'],
                'properties': {
                    'day_index': {'type': 'integer'},
                    'focus': {'type': 'string'},
                    'steps': {
                        'type': 'array',
                        'items': {
                            'type': 'object',
                            'additionalProperties': False,
                            'required': ['label', 'minutes'],
                            'properties': {
                                'label': {'type': 'string'},
                                'minutes': {'type': 'integer'},
                            },
                        },
                    },
                    'milestone': {'type': 'string'},
                    'youtube_queries': {'type': 'array', 'items': {'type': 'string'}},
                },
            },
        },
    },
}


def build_goal_curriculum(goal_title, minutes_per_day, total_days, preferred='auto', model_override=''):
    """Generate a daily learning/action curriculum using AI when available, else fallback."""
    system_prompt = (
        'You are a practical life and skill coach helping busy people make daily progress in short blocks. '
        f'Create an actionable {total_days}-day curriculum for "{goal_title}" where EACH daily session fits strictly in {minutes_per_day} minutes. '
        'Each day must have: day_index (1..N), a concrete focus title, 2-4 timed steps whose minutes sum to the session duration, '
        'a tiny measurable milestone, and 1-2 specific YouTube search queries (like "JustinGuitar beginner lesson 1 open chords") '
        'that find great tutorial or follow-along videos. Keep tone encouraging and concrete.'
    )
    parts = [{'text': f'Goal: {goal_title}\nDaily budget: {minutes_per_day} minutes\nDays: {total_days}'}]
    try:
        data, used = providers.generate_structured_json(
            system_prompt, parts, GOAL_SCHEMA, preferred=preferred, model_override=model_override
        )
        sessions = data.get('sessions', [])[:total_days]
        if len(sessions) == total_days:
            return {'summary': data.get('summary', ''), 'sessions': sessions}, used
    except Exception:
        pass
    return build_fallback_curriculum(goal_title, minutes_per_day, total_days), 'local:curriculum-engine'


def heuristic_extract(text, today_str):
    """Lightweight offline intent & schedule detector when no cloud/local LLM is configured."""
    events = []
    goals = []
    notes = []
    lower = text.lower()

    # Detect recurring 9-5 / work schedules.
    work_match = re.search(r'\bwork\b[^.\n]*?(\d{1,2})(?::(\d{2}))?\s*(?:am)?\s*(?:-|to|–)\s*(\d{1,2})(?::(\d{2}))?\s*(?:pm)?', lower)
    if work_match:
        sh = int(work_match.group(1))
        sm = int(work_match.group(2) or 0)
        eh = int(work_match.group(3))
        em = int(work_match.group(4) or 0)
        if eh < 12 and eh <= sh:
            eh += 12
        elif eh < 12 and ('pm' in work_match.group(0) or sh >= 7):
            eh += 12
        events.append({
            'title': 'Work',
            'date': today_str,
            'start': f'{sh:02d}:{sm:02d}',
            'end': f'{eh:02d}:{em:02d}',
            'recurrence': 'weekdays',
            'category': 'work',
        })

    # Detect goal intent: "i wanna learn guitar", "want to practice piano 20 min", etc.
    goal_match = re.search(
        r'(?:i\s+(?:want\s+to|wanna|would\s+like\s+to|need\s+to)|goal[:\s]+)\s*([a-z0-9\s\-\+&]{3,60}?)(?=\s+(?:for\s+\d+|every|\d+\s*min)|[.,!\n]|$)',
        lower,
    )
    if goal_match:
        raw_goal = goal_match.group(1).strip().rstrip('.,!')
        dur_match = re.search(r'(\d{1,3})\s*(?:min|mins|minutes)', lower)
        minutes = int(dur_match.group(1)) if dur_match else 20
        minutes = max(5, min(180, minutes))
        window = 'evening' if ('after work' in lower or 'evening' in lower) else ('morning' if 'morning' in lower else 'auto')
        goals.append({
            'title': raw_goal.title(),
            'minutes_per_day': minutes,
            'total_days': 7,
            'preferred_window': window,
            'category': 'learning',
        })

    # Detect simple dated events like "tomorrow ... 10 am to 11:15 am" or "today at 6 pm"
    if not events and not goals:
        notes.append('No AI key is connected; offline mode detected no simple goal/work pattern. Add a Gemini/OpenAI/Anthropic key or Ollama for full natural-language parsing.')
    elif goals:
        notes.append('Detected your goal! Click "Build Plan & Find Time" to schedule daily sessions with a guided curriculum.')

    return {
        'events': events,
        'goals': goals,
        'notes': ' '.join(notes),
        'provider_used': 'offline:heuristic',
    }
