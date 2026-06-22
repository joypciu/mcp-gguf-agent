import subprocess, time, httpx, sys

print("Starting llama-server on port 8081...")
server = subprocess.Popen(
    [r"P:\llama cpp\llama-b9534-bin-win-cuda-13.3-x64\llama-server.exe",
     "-m", r"P:\LFM2.5-8B-A1B-Uncensored-Gaston-Q8_0.gguf",
     "--port", "8081", "-ngl", "99", "-c", "4096"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    creationflags=subprocess.CREATE_NO_WINDOW
)
time.sleep(5)

print("Testing simple prompt...")
try:
    r = httpx.post("http://127.0.0.1:8081/completion", json={
        "prompt": "Write a python hello world function. Output ONLY code inside ```python blocks. Do not add any explanation.",
        "n_predict": 200, "temperature": 0.2, "stream": False,
    }, timeout=30.0)
    print("Status:", r.status_code)
    data = r.json()
    content = data.get("content", "")
    print("Raw content repr:")
    print(repr(content))
    print("\nCleaned content:")
    # Apply same cleaning logic
    import re
    clean = re.sub(r'\[Start thinking\].*?\[End thinking\]', '', content, flags=re.DOTALL)
    clean = re.sub(r'\x1b\[[0-9;]*m', '', clean)
    clean = re.sub(r'\x1b\[[0-9;]*[a-zA-Z]', '', clean)
    print(clean)
except Exception as e:
    print("Error:", e)
    import traceback
    traceback.print_exc()
finally:
    print("\nStopping server...")
    server.terminate()
    try:
        server.wait(timeout=5)
    except:
        server.kill()
    print("Done")
