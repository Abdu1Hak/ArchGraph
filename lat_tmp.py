import time
from google import genai
from src.evaluation.api_keys import load_keys
for i in (0, 6):
    c = genai.Client(api_key=load_keys()[i]); t = time.perf_counter()
    try:
        r = c.interactions.create(model="gemini-3.5-flash-lite", input="Say ok", store=False); out = "ok"
    except Exception as e:
        out = str(e)[:110]
    print(f"key {i+1}: {time.perf_counter()-t:.1f}s  {out}")