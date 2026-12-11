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


from collections import Counter, defaultdict

WEEKDAY_NAMES = {
    'monday': 0, 'mon': 0,
    'tuesday': 1, 'tue': 1, 'tues': 1,
    'wednesday': 2, 'wed': 2,
    'thursday': 3, 'thu': 3, 'thur': 3, 'thurs': 3,
    'friday': 4, 'fri': 4,
    'saturday': 5, 'sat': 5,
    'sunday': 6, 'sun': 6,
}

MONTH_NAMES = {
    'jan': 1, 'january': 1, 'feb': 2, 'february': 2, 'mar': 3, 'march': 3,
    'apr': 4, 'april': 4, 'may': 5, 'jun': 6, 'june': 6,
    'jul': 7, 'july': 7, 'aug': 8, 'august': 8, 'sep': 9, 'sept': 9, 'september': 9,
    'oct': 10, 'october': 10, 'nov': 11, 'november': 11, 'dec': 12, 'december': 12,
}


def _tokenize_ngrams(text):
    words = re.findall(r'[a-z0-9]+', (text or '').lower())
    bigrams = [f'{words[i]}_{words[i + 1]}' for i in range(len(words) - 1)]
    return words + bigrams


class NaiveBayesTextClassifier:
    """Lightweight Multinomial Naive Bayes classifier (unigrams + bigrams, Laplace smoothing)."""

    def __init__(self, labeled_samples, alpha=1.0):
        self.alpha = alpha
        self.class_counts = Counter()
        self.word_counts = defaultdict(Counter)
        self.total_words = Counter()
        self.vocab = set()
        for text, label in labeled_samples:
            self.class_counts[label] += 1
            for tok in _tokenize_ngrams(text):
                self.vocab.add(tok)
                self.word_counts[label][tok] += 1
                self.total_words[label] += 1
        self.total_docs = sum(self.class_counts.values()) or 1

    def predict(self, text):
        tokens = _tokenize_ngrams(text)
        if not tokens:
            top = self.class_counts.most_common(1)[0][0]
            return top, 0.5
        vocab_size = max(1, len(self.vocab))
        log_probs = {}
        for label, count in self.class_counts.items():
            lp = math.log(count / self.total_docs)
            denom = self.total_words[label] + self.alpha * vocab_size
            for tok in tokens:
                lp += math.log((self.word_counts[label][tok] + self.alpha) / denom)
            log_probs[label] = lp
        max_lp = max(log_probs.values())
        exps = {k: math.exp(v - max_lp) for k, v in log_probs.items()}
        z = sum(exps.values()) or 1.0
        probs = {k: v / z for k, v in exps.items()}
        best_label = max(probs, key=probs.get)
        return best_label, round(probs[best_label], 4)


INTENT_CLASSIFIER = NaiveBayesTextClassifier([
    ('i want to learn guitar 20 min a day', 'goal'),
    ('i wanna practice piano after work', 'goal'),
    ('start running 30 minutes every evening', 'goal'),
    ('learn python programming daily', 'goal'),
    ('practice spanish 15 min a day', 'goal'),
    ('read 20 minutes before sleep', 'goal'),
    ('improve cooking skills this week', 'goal'),
    ('meditate every morning for 10 min', 'goal'),
    ('goal build a portfolio website', 'goal'),
    ('get fit and stretch after work', 'goal'),
    ('i work 9 to 5 weekdays', 'event'),
    ('dentist appointment thursday at 2 pm', 'event'),
    ('team meeting tomorrow from 10 am to 11:15 am', 'event'),
    ('gym every saturday at 9 am', 'event'),
    ('flight on friday at 6:30 am', 'event'),
    ('dinner with alex tonight at 7 pm', 'event'),
    ('call mom sunday 4 pm', 'event'),
    ('standup daily 9:30 am to 9:45 am', 'event'),
    ('essay due friday at 5 pm', 'event'),
    ('grocery shopping tuesday 6 pm to 7 pm', 'event'),
])

CATEGORY_CLASSIFIER = NaiveBayesTextClassifier([
    ('learn guitar piano violin music singing drums drawing painting', 'creative'),
    ('photography sketching design illustration writing poetry', 'creative'),
    ('learn python javascript coding sql machine learning data spanish french japanese reading', 'learning'),
    ('study math physics exam lecture course book tutorial', 'learning'),
    ('workout gym running yoga stretching cycling swimming cardio meditation sleep health', 'health'),
    ('work shift office standup client meeting sprint review', 'work'),
    ('dentist doctor groceries laundry cleaning taxes haircut bank appointment', 'errand'),
])


def calibrate_duration(category, requested_minutes, samples):
    """Shrinkage-calibrated duration predictor from user's completed session actuals."""
    cat_ratios = [
        s['actual'] / max(1, s['planned'])
        for s in (samples or [])
        if s.get('category') == category and s.get('actual') and s.get('planned')
    ]
    if len(cat_ratios) < 2:
        return requested_minutes, None
    mean_ratio = sum(cat_ratios) / len(cat_ratios)
    # Empirical Bayes shrinkage toward 1.0 with prior weight k=4
    shrunk = (len(cat_ratios) * mean_ratio + 4.0 * 1.0) / (len(cat_ratios) + 4.0)
    predicted = max(5, min(240, int(round(requested_minutes * shrunk))))
    if abs(predicted - requested_minutes) < 3:
        return requested_minutes, None
    note = f'ML adjusted {requested_minutes}m -> {predicted}m based on your {len(cat_ratios)} completed {category} sessions'
    return predicted, note


LOCAL_BLUEPRINTS = [
    {
        'id': 'music',
        'keywords': 'guitar piano ukulele violin drums bass singing music chords strumming rhythm',
        'summary_tpl': 'A {days}-day hands-on {title} path ({mins} min/day) focused on muscle memory, rhythm, and playing real music fast.',
        'step_labels': ['Warm-up & tuning', 'Focused technique drill', 'Play-along & song loop'],
        'weights': (0.2, 0.45, 0.35),
        'themes': [
            ('Setup, posture & first open shapes', 'Clean technique & shape memory', '{title} beginner lesson 1 posture basics'),
            ('Clean transitions & steady timing', 'Switch smoothly without pausing', '{title} beginner transitions exercise'),
            ('Core rhythm & groove control', 'Hold steady tempo with metronome', '{title} beginner rhythm patterns'),
            ('Play your first simple 2-part piece', 'Hold tempo for 2 full minutes', '{title} easy beginner song tutorial'),
            ('Adding range & finger strength', 'Clean tone on every note', '{title} essential beginner practice'),
            ('Phrase loop & dynamic control', 'Play a 4-bar loop smoothly', '{title} beginner play along'),
            ('Mini showcase & week review', 'Record yourself playing 1 full piece', '{title} week 1 review play along'),
        ],
    },
    {
        'id': 'coding',
        'keywords': 'code coding python javascript typescript react rust go sql machine learning ai data web app programming',
        'summary_tpl': 'A {days}-day project-first {title} sprint ({mins} min/day) mixing short concept briefs with immediate coding.',
        'step_labels': ['Concept recap', 'Hands-on coding drill', 'Mini test & notes'],
        'weights': (0.2, 0.6, 0.2),
        'themes': [
            ('Environment setup & core syntax', 'Run your first working script', '{title} crash course first project'),
            ('Variables, loops & data structures', 'Solve 3 bite-sized exercises', '{title} data structures beginners practice'),
            ('Functions & modular problem solving', 'Write clean reusable helpers', '{title} functions examples tutorial'),
            ('Working with real files & APIs', 'Read and transform real data', '{title} files api practical tutorial'),
            ('Build a tiny end-to-end mini tool', 'Ship a working CLI or script', '{title} beginner mini project build'),
            ('Debugging, edge cases & tests', 'Write tests that catch bugs', '{title} debugging and testing guide'),
            ('Polish & extend your mini project', 'Review concepts and plan next week', '{title} next steps project ideas'),
        ],
    },
    {
        'id': 'fitness',
        'keywords': 'run running fitness workout gym yoga stretch strength cardio calisthenics exercise walk health',
        'summary_tpl': 'A sustainable {days}-day {title} routine ({mins} min/day) built to fit smoothly around a busy workday.',
        'step_labels': ['Warm-up & mobility', 'Main session block', 'Cooldown & hydration'],
        'weights': (0.2, 0.65, 0.15),
        'themes': [
            ('Baseline mobility & form check', 'Finish feeling energized, not drained', '{title} beginner form guide'),
            ('Easy aerobic & core foundation', 'Keep steady breathing cadence', '{title} {mins} minute beginner routine'),
            ('Technique & tempo control', 'Focus on full range of motion', '{title} proper technique tutorial'),
            ('Active recovery & flexibility', 'Release tight shoulders and hips', 'post work mobility stretch {mins} min'),
            ('Progressive intervals', 'Slightly higher intensity with rest', '{title} beginner interval workout'),
            ('Endurance & consistency block', 'Maintain clean posture under fatigue', '{title} steady pace follow along'),
            ('Week check-in & light flow', 'Log energy level & pick next week target', '{title} recovery flow {mins} min'),
        ],
    },
    {
        'id': 'language',
        'keywords': 'spanish french japanese korean mandarin chinese german italian portuguese language speaking vocabulary',
        'summary_tpl': 'A {days}-day {title} habit ({mins} min/day) combining listening, speaking aloud, and active recall.',
        'step_labels': ['Quick flashcard recall', 'Core lesson & shadowing', 'Speak aloud recap'],
        'weights': (0.25, 0.5, 0.25),
        'themes': [
            ('High-frequency sounds & greetings', 'Speak 10 core phrases aloud', '{title} beginner pronunciation greetings'),
            ('Everyday verbs & sentence building', 'Form 8 real-life sentences', '{title} most common verbs beginners'),
            ('Listening comprehension & shadowing', 'Repeat native audio at 0.85x speed', '{title} comprehensible input beginner'),
            ('Daily life scenario: ordering & directions', 'Roleplay a 2-minute dialogue', '{title} everyday conversation practice'),
            ('Spaced review & active recall', 'Recall 25 words without looking', '{title} beginner vocabulary story'),
            ('Short native media immersion', 'Spot familiar phrases in context', '{title} slow podcast beginner'),
            ('5-minute self-talk & week review', 'Summarize your day in target language', '{title} speaking practice beginner'),
        ],
    },
    {
        'id': 'mindfulness',
        'keywords': 'meditate meditation mindfulness breathwork focus calm journaling gratitude stress',
        'summary_tpl': 'A calming {days}-day {title} ritual ({mins} min/day) to decompress after work and reset attention.',
        'step_labels': ['Settle posture & breath', 'Guided practice', '1-line reflection'],
        'weights': (0.15, 0.7, 0.15),
        'themes': [
            ('Box breathing & nervous-system reset', 'Complete 10 slow breath cycles', '{title} guided beginner {mins} minutes'),
            ('Body scan & shoulder release', 'Notice and soften physical tension', '{title} body scan relaxation {mins} min'),
            ('Anchor attention on breath', 'Gently return from wandering thoughts', '{title} mindfulness breath awareness'),
            ('Open awareness & sound listening', 'Observe thoughts without judging', '{title} guided open awareness'),
            ('Gratitude & evening decompression', 'Note 3 grounded wins from today', '{title} evening wind down guided'),
            ('Walking or movement mindfulness', 'Stay present through slow movement', '{title} mindful movement guide'),
            ('Silent anchor & weekly check-in', 'Reflect on sleep and stress shifts', '{title} daily habit consistency tips'),
        ],
    },
    {
        'id': 'reading_writing',
        'keywords': 'read reading book books write writing journal essay blog newsletter study',
        'summary_tpl': 'A focused {days}-day {title} block ({mins} min/day) to build momentum without marathon sessions.',
        'step_labels': ['Review last note', 'Deep focus block', 'Capture 2 key takeaways'],
        'weights': (0.15, 0.7, 0.15),
        'themes': [
            ('Pick scope & clear distractions', 'Finish first uninterrupted sprint', '{title} deep focus habit tips'),
            ('Core chapter / outline draft', 'Capture 3 concrete ideas', '{title} active reading note taking'),
            ('Connect ideas to real life', 'Write 1 practical takeaway', '{title} Feynman technique summary'),
            ('Mid-week flow sprint', 'Beat yesterday word/page count gently', '{title} consistency without burnout'),
            ('Synthesis & critique', 'Highlight the single sharpest insight', '{title} critical synthesis method'),
            ('Edit, organize or discuss notes', 'Turn raw highlights into clean notes', '{title} evergreen notes tutorial'),
            ('Weekly wrap-up & next pick', 'Summarize week in 3 bullet points', '{title} weekly review workflow'),
        ],
    },
    {
        'id': 'cooking',
        'keywords': 'cook cooking meal prep recipe baking kitchen nutrition knife skills',
        'summary_tpl': 'A practical {days}-day {title} plan ({mins} min/day) for fast, confident weeknight meals.',
        'step_labels': ['Mise en place prep', 'Hands-on technique', 'Clean-as-you-go & taste'],
        'weights': (0.25, 0.6, 0.15),
        'themes': [
            ('Knife grip & 10-min prep setup', 'Dice cleanly and safely', '{title} basic knife skills tutorial'),
            ('Heat control & pan searing', 'Avoid crowding the pan', '{title} pan control fundamentals'),
            ('5-ingredient weeknight staple', 'Cook 1 complete quick dish', '{title} easy 20 minute healthy meal'),
            ('Flavor balance: acid, salt, fat, heat', 'Taste and adjust seasoning live', '{title} seasoning flavor balance guide'),
            ('Batch prep grains & proteins', 'Save 2 lunches for busy workdays', '{title} quick weeknight meal prep'),
            ('One-pan sauce & aromatics', 'Build flavor in under 15 minutes', '{title} quick pan sauce tutorial'),
            ('Freestyle fridge-cleanout meal', 'Cook confidently without a recipe', '{title} improvising weeknight dinner'),
        ],
    },
]


def _cosine_bow_similarity(a_text, b_text):
    ca = Counter(re.findall(r'[a-z0-9]+', a_text.lower()))
    cb = Counter(re.findall(r'[a-z0-9]+', b_text.lower()))
    if not ca or not cb:
        return 0.0
    common = set(ca) & set(cb)
    dot = sum(ca[w] * cb[w] for w in common)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb) if (na and nb) else 0.0


def match_local_blueprint(goal_title):
    """Find best local curriculum blueprint and similarity score via cosine BoW."""
    best_bp = None
    best_sim = 0.0
    for bp in LOCAL_BLUEPRINTS:
        sim = _cosine_bow_similarity(goal_title, bp['keywords'])
        if sim > best_sim:
            best_sim = sim
            best_bp = bp
    return best_bp, best_sim


def build_fallback_curriculum(goal_title, minutes_per_day, total_days):
    """Create a progressive, actionable daily curriculum locally using ML blueprint matching."""
    bp, sim = match_local_blueprint(goal_title)
    if bp and sim >= 0.15:
        summary = bp['summary_tpl'].format(title=goal_title, mins=minutes_per_day, days=total_days)
        step_labels = bp['step_labels']
        weights = bp['weights']
        themes = [
            (f.format(title=goal_title, mins=minutes_per_day), m, q.format(title=goal_title, mins=minutes_per_day))
            for f, m, q in bp['themes']
        ]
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


def build_goal_curriculum(goal_title, minutes_per_day, total_days, preferred='auto', model_override='',
                          cost_mode='smart_frugal', store=None):
    """Generate a daily curriculum, preferring cache & local ML blueprints to minimize API cost."""
    cache_key = f'goal:{goal_title.strip().lower()}:{minutes_per_day}:{total_days}'
    if store:
        cached = store.get_cache(cache_key)
        if cached:
            store.increment_usage('cache_hits')
            return cached, 'cache:local-ml'

    _, sim = match_local_blueprint(goal_title)
    use_local = (cost_mode == 'local_only') or (cost_mode == 'smart_frugal' and sim >= 0.15)
    if use_local:
        result = build_fallback_curriculum(goal_title, minutes_per_day, total_days)
        if store:
            store.set_cache(cache_key, 'goal', result)
            store.increment_usage('local_ml_handled')
        return result, 'local:ml-blueprint'

    system_prompt = (
        f'Build a {total_days}-day curriculum for "{goal_title}" fitting {minutes_per_day} min/day. '
        'Each day needs day_index (1..N), focus, 2-4 timed steps summing to minutes_per_day, milestone, and 1-2 YouTube search queries.'
    )
    parts = [{'text': f'Goal: {goal_title}, {minutes_per_day} min/day, {total_days} days'}]
    try:
        data, used = providers.generate_structured_json(
            system_prompt, parts, GOAL_SCHEMA, preferred=preferred, model_override=model_override
        )
        sessions = data.get('sessions', [])[:total_days]
        if len(sessions) == total_days:
            result = {'summary': data.get('summary', ''), 'sessions': sessions}
            if store:
                store.set_cache(cache_key, 'goal', result)
                store.increment_usage('ai_calls_made')
            return result, used
    except Exception:
        pass
    result = build_fallback_curriculum(goal_title, minutes_per_day, total_days)
    if store:
        store.increment_usage('local_ml_handled')
    return result, 'local:curriculum-engine'


def _parse_clock_token(hour_str, min_str, mer_str, default_pm_if_small=False):
    h = int(hour_str)
    m = int(min_str or 0)
    if m > 59 or h > 23:
        return None
    mer = (mer_str or '').lower()
    if mer == 'pm' and h < 12:
        h += 12
    elif mer == 'am' and h == 12:
        h = 0
    elif not mer and default_pm_if_small and 1 <= h <= 7:
        h += 12
    return f'{h:02d}:{m:02d}'


def _resolve_date_in_clause(clause_lower, today_obj):
    if 'day after tomorrow' in clause_lower:
        return (today_obj + dt.timedelta(days=2)).isoformat()
    if 'tomorrow' in clause_lower:
        return (today_obj + dt.timedelta(days=1)).isoformat()
    if 'today' in clause_lower or 'tonight' in clause_lower:
        return today_obj.isoformat()
    in_days = re.search(r'\bin\s+(\d{1,2})\s+days?\b', clause_lower)
    if in_days:
        return (today_obj + dt.timedelta(days=int(in_days.group(1)))).isoformat()
    iso_m = re.search(r'\b(20\d{2}-\d{2}-\d{2})\b', clause_lower)
    if iso_m:
        try:
            return dt.date.fromisoformat(iso_m.group(1)).isoformat()
        except ValueError:
            pass
    md_m = re.search(r'\b(' + '|'.join(MONTH_NAMES.keys()) + r')\s+(\d{1,2})(?:st|nd|rd|th)?\b', clause_lower)
    if md_m:
        month = MONTH_NAMES[md_m.group(1)]
        day = int(md_m.group(2))
        try:
            candidate = dt.date(today_obj.year, month, day)
            if candidate < today_obj:
                candidate = dt.date(today_obj.year + 1, month, day)
            return candidate.isoformat()
        except ValueError:
            pass
    wd_m = re.search(r'\b(next\s+|this\s+|every\s+)?(' + '|'.join(WEEKDAY_NAMES.keys()) + r')\b', clause_lower)
    if wd_m:
        target_wd = WEEKDAY_NAMES[wd_m.group(2)]
        delta = (target_wd - today_obj.weekday()) % 7
        if wd_m.group(1) and 'next' in wd_m.group(1) and delta == 0:
            delta = 7
        return (today_obj + dt.timedelta(days=delta)).isoformat()
    return None


def _parse_time_span(clause_lower):
    span = re.search(
        r'(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*(?:-|to|–|until)\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?',
        clause_lower,
    )
    if span:
        s_mer = span.group(3)
        e_mer = span.group(6)
        if not s_mer and e_mer == 'pm' and int(span.group(1)) <= int(span.group(4)):
            s_mer = 'pm' if int(span.group(1)) != 12 else 'pm'
        s = _parse_clock_token(span.group(1), span.group(2), s_mer)
        e = _parse_clock_token(span.group(4), span.group(5), e_mer, default_pm_if_small=True)
        if s and e and e <= s and not e_mer and int(span.group(4)) < 12:
            e = _parse_clock_token(int(span.group(4)) + 12, span.group(5), '')
        if s and e and e > s:
            return s, e

    single = re.search(r'(?:at|@|by|around)\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b', clause_lower)
    if single:
        s = _parse_clock_token(single.group(1), single.group(2), single.group(3), default_pm_if_small=('tonight' in clause_lower))
        if s:
            if any(w in clause_lower for w in ('due', 'deadline', 'submit')):
                return s, ''
            s_min = to_minutes(s)
            return s, to_clock(min(23 * 60 + 59, s_min + 60))
    return None


def _clean_event_title(clause):
    cleaned = re.sub(r'\b(day after tomorrow|tomorrow|today|tonight|every day|daily|weekdays|mon-fri|weekends|every\s+\w+|this\s+\w+|next\s+\w+)\b', '', clause, flags=re.I)
    cleaned = re.sub(r'\b(?:at|on|from|by|around)\b', '', cleaned, flags=re.I)
    cleaned = re.sub(r'\d{1,2}(?::\d{2})?\s*(?:am|pm)?\s*(?:-|to|–|until)\s*\d{1,2}(?::\d{2})?\s*(?:am|pm)?', '', cleaned, flags=re.I)
    cleaned = re.sub(r'\d{1,2}(?::\d{2})?\s*(?:am|pm)', '', cleaned, flags=re.I)
    cleaned = re.sub(r'\b(?:' + '|'.join(WEEKDAY_NAMES.keys()) + r')\b', '', cleaned, flags=re.I)
    cleaned = re.sub(r'^\s*(?:i\s+have\s+|my\s+|a\s+|an\s+|the\s+)+', '', cleaned, flags=re.I)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip(' .,-:;!')
    return cleaned.title() if cleaned else 'Scheduled Event'


def local_nlp_extract(text, today_str):
    """Zero-cost local ML + rule-based NLP extractor for schedules, routines, and goals."""
    today_obj = dt.date.fromisoformat(today_str)
    clauses = [c.strip() for c in re.split(r'[\n.;!?]+', text or '') if c.strip()]
    events = []
    goals = []
    unresolved = 0

    for clause in clauses:
        lower = clause.lower()
        intent, intent_conf = INTENT_CLASSIFIER.predict(lower)
        cat, _ = CATEGORY_CLASSIFIER.predict(lower)

        # Explicit goal phrase check
        goal_match = re.search(
            r'(?:i\s+(?:want\s+to|wanna|would\s+like\s+to|need\s+to|hope\s+to)|goal[:\s]+)\s*([a-z0-9\s\-\+&]{3,60}?)(?=\s+(?:for\s+\d+|every|\d+\s*min|\d+\s*hr|after|before|in\s+the)|$)',
            lower,
        )
        is_goal_clause = bool(goal_match) or (
            intent == 'goal' and intent_conf >= 0.72 and not _parse_time_span(lower)
        )

        if is_goal_clause:
            raw_goal = goal_match.group(1).strip() if goal_match else re.sub(r'\b(\d+\s*(?:min|mins|minutes|days|weeks)|every\s+\w+|daily)\b', '', lower)
            raw_goal = re.sub(r'^\s*(?:i\s+(?:want\s+to|wanna)\s+)+', '', raw_goal).strip(' .,-')
            if len(raw_goal) >= 3:
                dur_m = re.search(r'(\d{1,3})\s*(?:min|mins|minutes)', lower)
                hr_m = re.search(r'(\d{1,2})\s*(?:hr|hrs|hour|hours)', lower)
                minutes = int(dur_m.group(1)) if dur_m else (int(hr_m.group(1)) * 60 if hr_m else (30 if 'half hour' in lower else 20))
                minutes = max(5, min(180, minutes))
                days_m = re.search(r'(\d{1,2})\s*days?', lower)
                wks_m = re.search(r'(\d{1,2})\s*weeks?', lower)
                total_days = int(days_m.group(1)) if days_m else (int(wks_m.group(1)) * 7 if wks_m else 7)
                total_days = max(1, min(21, total_days))
                window = 'evening' if any(w in lower for w in ('after work', 'evening', 'night')) else (
                    'morning' if any(w in lower for w in ('morning', 'before work')) else (
                        'midday' if any(w in lower for w in ('lunch', 'midday', 'afternoon')) else 'auto'
                    )
                )
                g_cat, _ = CATEGORY_CLASSIFIER.predict(raw_goal)
                goals.append({
                    'title': raw_goal.title(),
                    'minutes_per_day': minutes,
                    'total_days': total_days,
                    'preferred_window': window,
                    'category': g_cat,
                })
                continue

        # Schedule / routine extraction
        span = _parse_time_span(lower)
        rec = 'none'
        if any(k in lower for k in ('weekdays', 'mon-fri', 'monday to friday', 'monday-friday')):
            rec = 'weekdays'
        elif 'weekends' in lower:
            rec = 'weekends'
        elif 'every day' in lower or 'daily' in lower:
            rec = 'daily'
        elif re.search(r'\bevery\s+(?:' + '|'.join(WEEKDAY_NAMES.keys()) + r')\b', lower):
            rec = 'weekly'

        date_str = _resolve_date_in_clause(lower, today_obj)
        if not date_str and rec in ('weekdays', 'weekends', 'daily'):
            date_str = today_str
        elif not date_str and 'work' in lower and span:
            date_str = today_str
            rec = 'weekdays'

        if span and date_str:
            title = 'Work' if re.search(r'\bwork\b', lower) else _clean_event_title(clause)
            ev_cat = 'work' if title == 'Work' else cat
            events.append({
                'title': title,
                'date': date_str,
                'start': span[0],
                'end': span[1],
                'recurrence': rec,
                'category': ev_cat,
            })
        else:
            unresolved += 1

    confident = (unresolved == 0) and bool(events or goals)
    notes = []
    if goals and events:
        notes.append('Parsed your schedule and goal locally using ML (0 AI API calls).')
    elif goals:
        notes.append('Detected your goal locally using ML! Click "Find Time & Build Plan" to schedule daily sessions.')
    elif events:
        notes.append('Extracted schedule locally using ML + NLP (0 AI API calls).')
    else:
        notes.append('Local ML could not parse all details; add dates/times or use AI mode.')

    return {
        'events': events,
        'goals': goals,
        'notes': ' '.join(notes),
        'confident': confident,
        'unresolved': unresolved,
        'provider_used': 'local:ml-nlp',
    }


def heuristic_extract(text, today_str):
    """Backward-compatible alias for local ML + NLP extraction."""
    return local_nlp_extract(text, today_str)
