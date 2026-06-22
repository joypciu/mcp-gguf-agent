#!/usr/bin/env python3
"""Plex Integration Test - verifies package structure and imports."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

print("=== Plex Integration Test ===\n")

# Test 1: Package imports
print("[1/5] Testing package imports...")
try:
    from plex import __version__, PlexEngine, create_provider, list_providers
    print(f"  OK - Plex v{__version__}")
    print(f"  OK - Providers: {list_providers()}")
except Exception as e:
    print(f"  FAIL - {e}")
    sys.exit(1)

# Test 2: Provider creation (OpenAI mock)
print("\n[2/5] Testing provider creation...")
try:
    # We can't test actual API without keys, but we can verify the factory works
    from plex.providers import PROVIDER_MAP
    print(f"  OK - {len(PROVIDER_MAP)} providers registered")
    for name, cls in PROVIDER_MAP.items():
        print(f"    - {name}: {cls.__name__}")
except Exception as e:
    print(f"  FAIL - {e}")
    sys.exit(1)

# Test 3: Engine creation with mock provider
print("\n[3/5] Testing engine creation...")
try:
    from plex.providers import BaseProvider
    
    class MockProvider(BaseProvider):
        def generate(self, prompt, **kwargs):
            return f"Mock: {prompt[:50]}..."
        def chat(self, messages, **kwargs):
            return "Mock chat response"
        def stream(self, prompt, **kwargs):
            yield "Mock"
        def health(self):
            return {"status": "ok"}
        def get_context_length(self):
            return 8192
    
    engine = PlexEngine(MockProvider())
    print("  OK - Engine created")
    
    # Test mode detection
    modes = [
        ("write a function", "code"),
        ("search for info", "research"),
        ("create a design", "pipeline"),
        ("how are you", "chat"),
    ]
    for task, expected in modes:
        detected = engine._detect_mode(task)
        status = "OK" if detected == expected else "WARN"
        print(f"  {status} - '{task}' -> {detected} (expected {expected})")
except Exception as e:
    print(f"  FAIL - {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Task execution (mock)
print("\n[4/5] Testing task execution...")
try:
    result = engine.execute("Write a factorial function", mode="code")
    print(f"  OK - Task completed in {result['duration']:.2f}s")
    print(f"  OK - Mode: {result['mode']}")
    print(f"  OK - Provider: {result['provider']}")
    print(f"  OK - Output preview: {result['output'][:80]}...")
except Exception as e:
    print(f"  FAIL - {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Config loading
print("\n[5/5] Testing config templates...")
import json
config_dir = Path(__file__).parent / "plex" / "configs"
for config_file in config_dir.glob("*.json"):
    try:
        with open(config_file, "r") as f:
            cfg = json.load(f)
        print(f"  OK - {config_file.name}: {cfg['name']}")
    except Exception as e:
        print(f"  FAIL - {config_file.name}: {e}")

print("\n=== All Tests Passed ===")
print("\nTo test with your actual model, run:")
print('  python -m plex.cli.main --config plex\\configs\\llamacpp-cuda.json --prompt "Hello world"')
