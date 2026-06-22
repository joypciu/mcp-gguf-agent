import httpx, json
url = "http://127.0.0.1:8081/completion"
payload = {
    "prompt": "Write a python hello world function. Output ONLY code inside ```python blocks.",
    "n_predict": 200,
    "temperature": 0.2,
    "stream": False,
}
r = httpx.post(url, json=payload, timeout=30.0)
print("Status:", r.status_code)
data = r.json()
content = data.get("content", "")
print("Content repr:", repr(content[:500]))
print("Content raw:")
print(content[:1000])
