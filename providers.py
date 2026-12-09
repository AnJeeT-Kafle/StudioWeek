"""Multi-model AI provider router (Gemini, OpenAI, Anthropic, Ollama).

Uses only the Python standard library so StudioWeek runs without third-party packages.
"""
import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

DEFAULT_MODELS = {
    'gemini': 'gemini-3.5-flash-lite',
    'openai': 'gpt-4o-mini',
    'anthropic': 'claude-3-5-haiku-latest',
    'ollama': 'llama3.2',
}


def available_providers():
    """Return provider availability without exposing secret keys."""
    ollama_url = os.environ.get('OLLAMA_BASE_URL', 'http://localhost:11434')
    return {
        'gemini': {
            'configured': bool(os.environ.get('GEMINI_API_KEY')),
            'model': os.environ.get('GEMINI_MODEL', DEFAULT_MODELS['gemini']),
            'kind': 'cloud',
        },
        'openai': {
            'configured': bool(os.environ.get('OPENAI_API_KEY')),
            'model': os.environ.get('OPENAI_MODEL', DEFAULT_MODELS['openai']),
            'kind': 'cloud',
        },
        'anthropic': {
            'configured': bool(os.environ.get('ANTHROPIC_API_KEY')),
            'model': os.environ.get('ANTHROPIC_MODEL', DEFAULT_MODELS['anthropic']),
            'kind': 'cloud',
        },
        'ollama': {
            'configured': bool(os.environ.get('OLLAMA_BASE_URL') or os.environ.get('OLLAMA_MODEL')),
            'model': os.environ.get('OLLAMA_MODEL', DEFAULT_MODELS['ollama']),
            'base_url': ollama_url,
            'kind': 'local',
        },
    }


def resolve_provider(preferred='auto', model_override=''):
    """Pick the active (provider, model) pair based on preference and configured keys."""
    info = available_providers()
    pref = (preferred or 'auto').lower()
    if pref == 'offline':
        return 'offline', 'local-heuristic'
    if pref != 'auto':
        if pref not in info:
            raise ValueError(f'Unknown AI provider: {pref}')
        if pref != 'ollama' and not info[pref]['configured']:
            raise RuntimeError(f'{pref.title()} is not configured on the server.')
        return pref, (model_override or info[pref]['model'])

    for name in ('gemini', 'openai', 'anthropic', 'ollama'):
        if info[name]['configured']:
            return name, (model_override or info[name]['model'])
    return 'offline', 'local-heuristic'


def _gemini_call(model, system_prompt, parts, schema, timeout=90, transport=urlopen):
    key = os.environ.get('GEMINI_API_KEY')
    if not key:
        raise RuntimeError('Gemini is not connected. Set GEMINI_API_KEY on the server and restart it.')
    payload = {
        'systemInstruction': {'parts': [{'text': system_prompt}]},
        'contents': [{'role': 'user', 'parts': parts}],
        'generationConfig': {
            'responseMimeType': 'application/json',
            'responseJsonSchema': schema,
        },
    }
    url = 'https://generativelanguage.googleapis.com/v1beta/models/' + quote(model, safe='') + ':generateContent'
    req = Request(url, data=json.dumps(payload).encode(),
                  headers={'x-goog-api-key': key, 'Content-Type': 'application/json'})
    with transport(req, timeout=timeout) as resp:
        result = json.load(resp)
    candidates = result.get('candidates', [])
    if not candidates or candidates[0].get('finishReason') != 'STOP':
        raise RuntimeError('Gemini could not finish reading this request. Try rephrasing or using a smaller attachment.')
    texts = [p['text'] for p in candidates[0].get('content', {}).get('parts', [])
             if 'text' in p and not p.get('thought')]
    if not texts:
        raise RuntimeError('Gemini returned an empty response.')
    return json.loads(''.join(texts))


def _parts_to_openai_content(parts):
    out = []
    for p in parts:
        if 'text' in p:
            out.append({'type': 'text', 'text': p['text']})
        elif 'inlineData' in p and p['inlineData']['mimeType'].startswith('image/'):
            mime = p['inlineData']['mimeType']
            data = p['inlineData']['data']
            out.append({'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{data}'}})
        elif 'inlineData' in p:
            out.append({'type': 'text', 'text': f"[Attached {p['inlineData']['mimeType']} document]"})
    return out


def _openai_call(model, system_prompt, parts, schema, timeout=90, transport=urlopen):
    key = os.environ.get('OPENAI_API_KEY')
    if not key:
        raise RuntimeError('OpenAI is not connected. Set OPENAI_API_KEY on the server.')
    payload = {
        'model': model,
        'messages': [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': _parts_to_openai_content(parts)},
        ],
        'response_format': {
            'type': 'json_schema',
            'json_schema': {'name': 'studioweek_response', 'strict': True, 'schema': schema},
        },
    }
    req = Request('https://api.openai.com/v1/chat/completions',
                  data=json.dumps(payload).encode(),
                  headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
    with transport(req, timeout=timeout) as resp:
        result = json.load(resp)
    text = result['choices'][0]['message']['content']
    return json.loads(text)


def _parts_to_anthropic_content(parts):
    out = []
    for p in parts:
        if 'text' in p:
            out.append({'type': 'text', 'text': p['text']})
        elif 'inlineData' in p and p['inlineData']['mimeType'].startswith('image/'):
            out.append({
                'type': 'image',
                'source': {
                    'type': 'base64',
                    'media_type': p['inlineData']['mimeType'],
                    'data': p['inlineData']['data'],
                },
            })
        elif 'inlineData' in p:
            out.append({
                'type': 'document',
                'source': {
                    'type': 'base64',
                    'media_type': p['inlineData']['mimeType'],
                    'data': p['inlineData']['data'],
                },
            })
    return out


def _anthropic_call(model, system_prompt, parts, schema, timeout=90, transport=urlopen):
    key = os.environ.get('ANTHROPIC_API_KEY')
    if not key:
        raise RuntimeError('Anthropic is not connected. Set ANTHROPIC_API_KEY on the server.')
    prompt = f'{system_prompt}\nRespond ONLY with valid JSON matching this schema:\n{json.dumps(schema)}'
    payload = {
        'model': model,
        'max_tokens': 4096,
        'system': prompt,
        'messages': [{'role': 'user', 'content': _parts_to_anthropic_content(parts)}],
    }
    req = Request('https://api.anthropic.com/v1/messages',
                  data=json.dumps(payload).encode(),
                  headers={
                      'x-api-key': key,
                      'anthropic-version': '2023-06-01',
                      'Content-Type': 'application/json',
                  })
    with transport(req, timeout=timeout) as resp:
        result = json.load(resp)
    text = ''.join(b.get('text', '') for b in result.get('content', []) if b.get('type') == 'text').strip()
    if text.startswith('```'):
        text = text.strip('`').removeprefix('json').strip()
    return json.loads(text)


def _ollama_call(model, system_prompt, parts, schema, timeout=120, transport=urlopen):
    base = os.environ.get('OLLAMA_BASE_URL', 'http://localhost:11434').rstrip('/')
    text_parts = [p['text'] for p in parts if 'text' in p]
    images = [p['inlineData']['data'] for p in parts
              if 'inlineData' in p and p['inlineData']['mimeType'].startswith('image/')]
    msg = {'role': 'user', 'content': '\n'.join(text_parts)}
    if images:
        msg['images'] = images
    payload = {
        'model': model,
        'stream': False,
        'format': schema,
        'messages': [
            {'role': 'system', 'content': system_prompt},
            msg,
        ],
    }
    req = Request(f'{base}/api/chat', data=json.dumps(payload).encode(),
                  headers={'Content-Type': 'application/json'})
    try:
        with transport(req, timeout=timeout) as resp:
            result = json.load(resp)
    except URLError as err:
        raise RuntimeError(f'Could not reach local Ollama server at {base}. Make sure Ollama is running.') from err
    content = result.get('message', {}).get('content', '')
    return json.loads(content)


def generate_structured_json(system_prompt, parts, schema, preferred='auto', model_override='', transport=urlopen):
    """Route a structured JSON generation call to the chosen AI provider."""
    provider, model = resolve_provider(preferred, model_override)
    if provider == 'offline':
        raise RuntimeError('No AI provider configured.')
    try:
        if provider == 'gemini':
            data = _gemini_call(model, system_prompt, parts, schema, transport=transport)
        elif provider == 'openai':
            data = _openai_call(model, system_prompt, parts, schema, transport=transport)
        elif provider == 'anthropic':
            data = _anthropic_call(model, system_prompt, parts, schema, transport=transport)
        elif provider == 'ollama':
            data = _ollama_call(model, system_prompt, parts, schema, transport=transport)
        else:
            raise ValueError(f'Unsupported provider: {provider}')
        return data, f'{provider}:{model}'
    except HTTPError as error:
        if error.code == 429:
            raise RuntimeError(f'{provider.title()} rate limit or quota reached. Wait and retry.') from error
        raise RuntimeError(f'{provider.title()} returned HTTP {error.code}. Check your API key and model access.') from error
