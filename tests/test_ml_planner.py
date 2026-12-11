import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import db
import ml_planner
import server


class MLPlannerTests(unittest.TestCase):
    def test_workday_expansion_and_post_work_guitar_slots(self):
        prefs = dict(db.DEFAULT_PREFERENCES)
        events = []
        model = ml_planner.SlotPreferenceModel()
        # 2026-12-09 is a Wednesday (workday 09:00-17:00)
        cands = ml_planner.candidate_slots_for_date(events, '2026-12-09', 20, prefs)
        # Ensure none of the candidate slots overlap 09:00-17:00
        for c in cands:
            self.assertTrue(c['end_min'] <= 9 * 60 or c['start_min'] >= 17 * 60)
        ranked = model.rank_slots(cands, preferred_window='evening')
        self.assertGreater(len(ranked), 0)
        self.assertGreaterEqual(ranked[0]['start_min'], 17 * 60)

    def test_online_ml_learns_user_preference(self):
        morning_feats = {
            'bias': 1.0, 'morning': 1.0, 'midday': 0.0, 'evening': 0.0, 'late': 0.0,
            'weekend': 0.0, 'has_buffer': 1.0, 'tight_fit': 1.0, 'low_load': 0.6, 'window_match': 0.0,
        }
        evening_feats = {
            'bias': 1.0, 'morning': 0.0, 'midday': 0.0, 'evening': 1.0, 'late': 0.0,
            'weekend': 0.0, 'has_buffer': 1.0, 'tight_fit': 1.0, 'low_load': 0.6, 'window_match': 0.0,
        }
        m1 = ml_planner.SlotPreferenceModel()
        initial_morning = m1.score(morning_feats)
        for _ in range(5):
            m1.update(morning_feats, 1.0)
        self.assertGreater(m1.score(morning_feats), initial_morning)

        m2 = ml_planner.SlotPreferenceModel()
        before_evening = m2.score(evening_feats)
        self.assertGreater(before_evening, m2.score(morning_feats))
        for _ in range(8):
            m2.update(morning_feats, 1.0)
            m2.update(evening_feats, -0.8)
        self.assertLess(m2.score(evening_feats), before_evening)
        self.assertGreater(m2.score(morning_feats), m2.score(evening_feats))

    def test_multi_day_goal_plan_and_curriculum(self):
        prefs = dict(db.DEFAULT_PREFERENCES)
        model = ml_planner.SlotPreferenceModel()
        slots = ml_planner.plan_goal_slots([], '2026-12-09', 7, 20, prefs, model, preferred_window='evening')
        self.assertEqual(len(slots), 7)
        self.assertEqual(len({s['date'] for s in slots}), 7)

        curr = ml_planner.build_fallback_curriculum('Learn Guitar', 20, 7)
        self.assertEqual(len(curr['sessions']), 7)
        for s in curr['sessions']:
            self.assertEqual(sum(step['minutes'] for step in s['steps']), 20)
        ml_planner.enrich_resources_with_youtube(curr['sessions'], 'Learn Guitar')
        self.assertIn('youtube.com/results?search_query=', curr['sessions'][0]['resources'][0]['url'])

    def test_heuristic_extract_detects_work_and_goal(self):
        res = ml_planner.heuristic_extract('I work 9-5 weekdays. I wanna learn guitar 20 min a day after work', '2026-12-09')
        self.assertEqual(len(res['events']), 1)
        self.assertEqual(res['events'][0]['start'], '09:00')
        self.assertEqual(res['events'][0]['end'], '17:00')
        self.assertEqual(res['events'][0]['recurrence'], 'weekdays')
        self.assertEqual(len(res['goals']), 1)
        self.assertEqual(res['goals'][0]['minutes_per_day'], 20)
        self.assertEqual(res['goals'][0]['preferred_window'], 'evening')

    def test_end_to_end_goal_creation_and_ml_feedback_in_db(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = db.Store(Path(tmp) / 'test.db')
            goal = server.create_goal_plan(
                {
                    'title': 'Learn Guitar',
                    'minutes_per_day': 20,
                    'total_days': 5,
                    'preferred_window': 'evening',
                    'start_date': '2026-12-09',
                },
                store=store,
            )
            self.assertEqual(len(goal['sessions']), 5)
            self.assertEqual(len(store.list_events()), 5)
            first_session = goal['sessions'][0]
            updated = server.update_session_with_ml(
                first_session['id'], {'status': 'completed', 'actual_minutes': 20}, store=store
            )
            self.assertEqual(updated['status'], 'completed')
            self.assertEqual(store.get_feedback_count(), 1)
            replanned = server.replan_goal(goal['id'], '2026-12-10', store=store)
            pending = [s for s in replanned['sessions'] if s['status'] != 'completed']
            self.assertEqual(len(pending), 4)
            self.assertTrue(all(s['scheduled_date'] >= '2026-12-10' for s in pending))

    def test_naive_bayes_intent_and_category_classifiers(self):
        intent, conf = ml_planner.INTENT_CLASSIFIER.predict('i wanna learn guitar 20 min every evening')
        self.assertEqual(intent, 'goal')
        self.assertGreater(conf, 0.7)
        ev_intent, _ = ml_planner.INTENT_CLASSIFIER.predict('dentist appointment thursday at 2 pm')
        self.assertEqual(ev_intent, 'event')
        cat, _ = ml_planner.CATEGORY_CLASSIFIER.predict('learn guitar chords')
        self.assertEqual(cat, 'creative')
        health_cat, _ = ml_planner.CATEGORY_CLASSIFIER.predict('morning running workout')
        self.assertEqual(health_cat, 'health')

    def test_local_nlp_handles_multi_clause_without_ai(self):
        res = ml_planner.local_nlp_extract(
            'I work 9-5 weekdays. Dentist Thursday at 2 pm. Tomorrow team sync 10 am to 11:15 am. I wanna learn guitar 20 min a day after work.',
            '2026-12-09',
        )
        self.assertTrue(res['confident'])
        self.assertEqual(len(res['events']), 3)
        self.assertEqual(len(res['goals']), 1)
        self.assertEqual(res['events'][1]['date'], '2026-12-10')
        self.assertEqual(res['events'][1]['start'], '14:00')
        self.assertEqual(res['events'][2]['date'], '2026-12-10')
        self.assertEqual(res['events'][2]['start'], '10:00')
        self.assertEqual(res['events'][2]['end'], '11:15')

    @patch.dict('os.environ', {'GEMINI_API_KEY': 'test-key'}, clear=True)
    @patch('providers.urlopen')
    def test_smart_frugal_skips_paid_ai_and_uses_cache(self, mock_urlopen):
        with tempfile.TemporaryDirectory() as tmp:
            store = db.Store(Path(tmp) / 'frugal.db')
            r1 = server.extract_stash(
                {'text': 'I work 9-5 weekdays. I wanna learn guitar 20 min a day.', 'today': '2026-12-09'},
                store=store,
            )
            self.assertEqual(r1['provider_used'], 'local:ml-nlp')
            self.assertFalse(mock_urlopen.called)

            r2 = server.extract_stash(
                {'text': 'I work 9-5 weekdays. I wanna learn guitar 20 min a day.', 'today': '2026-12-09'},
                store=store,
            )
            self.assertEqual(r2['provider_used'], 'cache:zero-cost')
            self.assertFalse(mock_urlopen.called)

            goal = server.create_goal_plan(
                {'title': 'Learn Guitar', 'minutes_per_day': 20, 'total_days': 5, 'start_date': '2026-12-09'},
                store=store,
            )
            self.assertEqual(goal['provider_used'], 'local:ml-blueprint')
            self.assertFalse(mock_urlopen.called)

            stats = store.get_usage_stats()
            self.assertEqual(stats['ai_calls_made'], 0)
            self.assertEqual(stats['local_ml_handled'], 2)
            self.assertEqual(stats['cache_hits'], 1)

    def test_duration_calibration_from_actuals(self):
        samples = [
            {'category': 'learning', 'planned': 20, 'actual': 30},
            {'category': 'learning', 'planned': 20, 'actual': 32},
            {'category': 'learning', 'planned': 20, 'actual': 28},
            {'category': 'learning', 'planned': 20, 'actual': 30},
        ]
        calibrated, note = ml_planner.calibrate_duration('learning', 20, samples)
        self.assertGreater(calibrated, 20)
        self.assertIsNotNone(note)


if __name__ == '__main__':
    unittest.main()
