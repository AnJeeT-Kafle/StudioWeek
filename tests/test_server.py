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

if __name__ == '__main__': unittest.main()
