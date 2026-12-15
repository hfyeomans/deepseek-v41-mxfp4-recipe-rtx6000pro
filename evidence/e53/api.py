import base64, json, sys, urllib.request, urllib.error
from pathlib import Path

marker = 'Explain <think>, ｜DSML｜ and <｜ref｜>.'
def user(text):
    return [{'role': 'user', 'content': text}]

tool = {'type': 'function', 'function': {'name': 'get_weather', 'description': 'Get weather for a city', 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}
history = [*user('What is the weather in Lisbon?'), {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'call_1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{"city":"Lisbon"}'}}]}, {'role': 'tool', 'tool_call_id': 'call_1', 'content': marker}]
cases = {'ordinary': (user('hello'), None), 'literal': (user(marker), None), 'tool_result': (history, None), 'numeric': (user('hello'), 50), 'high': (user('hello'), 'high')}
if sys.argv[1] == 'reference':
    from transformers import AutoTokenizer
    from encoding.encoding import encode_messages, tokenize_prompt
    tok = AutoTokenizer.from_pretrained('/ref', local_files_only=True)
    print(json.dumps({k: tokenize_prompt(encode_messages(msg, 'thinking' if effort else 'chat', reasoning_effort=effort), tok) for k,(msg,effort) in cases.items()}))
    sys.exit()

from openai_client import auth_headers, get_json
base = 'http://127.0.0.1:8000/v1/'
model = get_json(base+'models')['data'][0]['id']
def post(path, messages, effort=None, **options):
    body = dict(model=model, messages=messages, chat_template_kwargs={'thinking': effort is not None}, **options)
    if effort is not None:
        body['reasoning_effort'] = effort / 100 if isinstance(effort, int) else effort
    req = urllib.request.Request(base+path, data=json.dumps(body).encode(), headers={'Content-Type':'application/json', **auth_headers()})
    return urllib.request.urlopen(req, timeout=90)

ref = json.loads(Path(__file__).with_name('ref-ids.json').read_text())
out = {}
for k,(msg,effort) in cases.items():
    try:
        with post('tokenize', msg, effort) as r:
            ids = json.load(r)['tokens']
        with post('chat/completions', msg, effort, max_tokens=2, temperature=0) as r:
            used = json.load(r)['usage']['prompt_tokens']
        out[k] = dict(reference=ref[k], tokens=ids, matches=ids==ref[k], chat_prompt_tokens=used)
    except urllib.error.HTTPError as e:
        out[k] = dict(status=e.code,error=e.read().decode()[:300])

calls = {}
finish = None
done = False
with post('chat/completions', user('Call get_weather twice in parallel, once for Lisbon and once for Oslo. Do not answer in text.'), tools=[tool], tool_choice='auto', max_tokens=256, stream=True, temperature=0) as r:
    for raw in r:
        if not raw.startswith(b'data:'): continue
        data = raw[5:].strip()
        if data == b'[DONE]':
            done = True
            break
        for c in json.loads(data)['choices']:
            finish = c.get('finish_reason') or finish
            for part in c['delta'].get('tool_calls') or []:
                call = calls.setdefault(part['index'], {'name':'','arguments':'','id':''})
                call['id'] += part.get('id') or ''
                for key in ('name','arguments'):
                    call[key] += (part.get('function') or {}).get(key) or ''
try:
    ok = done and finish=='tool_calls' and len(calls)==2 and len({c['id'] for c in calls.values() if c['id']})==2 and sorted((c['name'],json.loads(c['arguments'])['city']) for c in calls.values())==[('get_weather','Lisbon'),('get_weather','Oslo')]
except (KeyError,ValueError):
    ok = False
out['parallel'] = dict(calls=calls,finish=finish,done=done,ok=ok)
from PIL import Image
from io import BytesIO
img = BytesIO()
Image.new('RGB',(128,128),'red').save(img,format='PNG')
url = 'data:image/png;base64,' + base64.b64encode(img.getvalue()).decode()
try:
    with post('chat/completions', user([{'type':'image_url','image_url':{'url':url}},{'type':'text','text':'What color is this?'}]), max_tokens=12, temperature=0) as r:
        out['image'] = json.load(r)['choices'][0]['message']['content']
except urllib.error.HTTPError as e:
    out['image'] = dict(status=e.code,error=e.read().decode()[:300])
print(json.dumps(out,indent=2))
