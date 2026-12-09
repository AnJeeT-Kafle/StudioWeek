import base64
import io
import json
import unittest
from unittest.mock import patch
import server

class ExtractionTests(unittest.TestCase):
    def test_text_context(self):
        content = server.build_content({'text': 'Class tomorrow', 'today': '2026-12-09'})
        self.assertIn('2026-12-09', content[0]['text'])

    def test_file_routes(self):
        for name, mime, data, kind in [('notes.txt', 'text/plain', b'Class Friday', 'text'),
                                      ('schedule.pdf', 'application/pdf', b'%PDF-test', 'inlineData'),
                                      ('image.png', 'image/png', b'image', 'inlineData')]:
            files = [{'name': name, 'data': f'data:{mime};base64,' + base64.b64encode(data).decode()}]
            self.assertIn(kind, server.build_content({'today': '2026-12-09', 'files': files})[1])

    def test_reject_empty_and_unsupported(self):
        for data in [{'text': '', 'today': '2026-12-09'}, {'today': '2026-12-09', 'files': [{'name': 'x.exe', 'data': 'data:application/octet-stream;base64,eA=='}]}]:
            with self.assertRaises(ValueError): server.build_content(data)

    def test_dates_and_times(self):
        good = {'events': [{'title': 'Essay', 'date': '2026-12-11', 'start': '17:00', 'end': ''}], 'notes': ''}
        self.assertEqual(server.validate_result(good), good)
        for change in [{'date': '2026-02-30'}, {'end': '16:00'}, {'start': '25:00'}]:
            bad = {'events': [dict(good['events'][0], **change)], 'notes': ''}
            with self.assertRaises(ValueError): server.validate_result(bad)

    @patch.dict('os.environ', {}, clear=True)
    def test_missing_key(self):
        with self.assertRaisesRegex(RuntimeError, 'GEMINI_API_KEY'): server.extract([])

    @patch.dict('os.environ', {'GEMINI_API_KEY': 'test-key'}, clear=True)
    @patch('server.urlopen')
    def test_gemini_request_and_response(self, request):
        result = {'events': [{'title': 'Class', 'date': '2026-12-10', 'start': '10:00', 'end': '11:00'}], 'notes': ''}
        request.return_value = io.BytesIO(json.dumps({'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': json.dumps(result)}]}}]}).encode())
        self.assertEqual(server.extract([{'text': 'Class tomorrow'}]), result)
        req = request.call_args.args[0]
        self.assertIn('generativelanguage.googleapis.com', req.full_url)
        self.assertEqual(req.get_header('X-goog-api-key'), 'test-key')
        body = json.loads(req.data)
        self.assertEqual(body['contents'][0]['parts'], [{'text': 'Class tomorrow'}])
        self.assertEqual(body['generationConfig']['responseJsonSchema'], server.SCHEMA)

    @patch.dict('os.environ', {'GEMINI_API_KEY': 'test-key'}, clear=True)
    @patch('server.urlopen')
    def test_incomplete_and_blocked(self, request):
        for response in [{}, {'candidates': [{'finishReason': 'MAX_TOKENS'}]}]:
            request.return_value = io.BytesIO(json.dumps(response).encode())
            with self.assertRaisesRegex(RuntimeError, 'could not finish'): server.extract([])

    @patch.dict('os.environ', {'OPENAI_API_KEY': 'sk-test'}, clear=True)
    def test_provider_resolution_and_ics_export(self):
        import providers
        name, model = providers.resolve_provider('auto')
        self.assertEqual(name, 'openai')
        self.assertEqual(model, 'gpt-4o-mini')
        ics = server.build_ics([{'id': '1', 'title': 'Work', 'date': '2026-12-09', 'start': '09:00', 'end': '17:00', 'recurrence': 'weekdays'}])
        self.assertIn('BEGIN:VCALENDAR', ics)
        self.assertIn('RRULE:FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR', ics)


class HandlerHttpTests(unittest.TestCase):
    def _invoke(self, method, path, payload=None, store=None):
        import tempfile
        from pathlib import Path
        import db

        class DummyHandler(server.Handler):
            def __init__(self, req_bytes, method_name, target_path, store_inst):
                self.store = store_inst
                self.rfile = io.BytesIO(req_bytes)
                self.wfile = io.BytesIO()
                self.command = method_name
                self.path = target_path
                self.request_version = 'HTTP/1.1'
                headers = {'Host': 'localhost:8000'}
                if req_bytes:
                    headers['Content-Length'] = str(len(req_bytes))
                    headers['Content-Type'] = 'application/json'
                self.headers = headers
                self._status = None
                self._resp_headers = []

            def send_response(self, code, message=None):
                self._status = code

            def send_header(self, keyword, value):
                self._resp_headers.append((keyword, value))

            def end_headers(self):
                pass

            def send_error(self, code, message=None, explain=None):
                self._status = code

        raw = json.dumps(payload).encode() if payload is not None else b''
        h = DummyHandler(raw, method, path, store)
        getattr(h, f'do_{method}')()
        return h._status, h.wfile.getvalue().decode()

    def test_handler_end_to_end_flow(self):
        import tempfile
        from pathlib import Path
        import db

        with tempfile.TemporaryDirectory() as tmp:
            store = db.Store(Path(tmp) / 'http.db')
            code, body = self._invoke('GET', '/api/state', store=store)
            self.assertEqual(code, 200)
            self.assertIn('ml_insights', json.loads(body))

            code, body = self._invoke('POST', '/api/extract', {'text': 'I work 9-5. I wanna learn guitar 20 min a day', 'today': '2026-12-09'}, store=store)
            self.assertEqual(code, 200)
            parsed = json.loads(body)
            self.assertEqual(len(parsed['goals']), 1)

            code, body = self._invoke('POST', '/api/goals', {'title': 'Learn Guitar', 'minutes_per_day': 20, 'total_days': 3, 'start_date': '2026-12-09'}, store=store)
            self.assertEqual(code, 200)
            goal = json.loads(body)['goal']
            self.assertEqual(len(goal['sessions']), 3)

            code, body = self._invoke('POST', '/api/ml/slots', {'date': '2026-12-09', 'duration': 20, 'preferred_window': 'evening'}, store=store)
            self.assertEqual(code, 200)
            self.assertGreater(len(json.loads(body)['slots']), 0)

            code, body = self._invoke('PATCH', f"/api/sessions/{goal['sessions'][0]['id']}", {'status': 'completed', 'actual_minutes': 20}, store=store)
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(body)['session']['status'], 'completed')

            code, body = self._invoke('GET', '/api/export.ics', store=store)
            self.assertEqual(code, 200)
            self.assertIn('BEGIN:VCALENDAR', body)

            code, html = self._invoke('GET', '/', store=store)
            self.assertEqual(code, 200)
            self.assertIn('StudioWeek', html)


if __name__ == '__main__': unittest.main()
