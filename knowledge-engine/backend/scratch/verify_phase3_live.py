import urllib.request
import json
import time

def run_sse_query(query: str, session_id: str = "test-cache-sess"):
    url = "http://localhost:8000/api/chat"
    payload = json.dumps({
        "query": query,
        "session_id": session_id,
        "agent_mode": "single"
    }).encode("utf-8")
    
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"}
    )
    
    t0 = time.time()
    events = []
    with urllib.request.urlopen(req) as resp:
        for line in resp:
            line_str = line.decode("utf-8").strip()
            if line_str.startswith("data: "):
                raw_data = line_str[6:]
                try:
                    ev = json.loads(raw_data)
                    events.append(ev)
                except Exception:
                    pass
    t1 = time.time()
    total_time = t1 - t0
    return total_time, events

def main():
    print("=== Step 1: Checking Initial Cache Stats ===")
    with urllib.request.urlopen("http://localhost:8000/api/cache/stats") as resp:
        stats = json.loads(resp.read().decode("utf-8"))
        print("Initial Cache Stats:", stats)
        
    print("\n=== Step 2: First Query (Expected: Cache Miss -> LLM / RAG Agent) ===")
    q1 = "What is the primary role of the Knowledge Engine?"
    t_miss, events_miss = run_sse_query(q1)
    print(f"Miss Query completed in {t_miss:.2f}s, events count: {len(events_miss)}")
    
    # Check types of events
    types_miss = [ev.get("type") for ev in events_miss]
    print(f"Event types received: {set(types_miss)}")
    telemetry_miss = next((ev for ev in events_miss if ev.get("type") == "telemetry"), None)
    if telemetry_miss:
        print("Telemetry Miss:", telemetry_miss.get("data", {}))
    
    print("\n=== Step 3: Cache Stats After Miss ===")
    with urllib.request.urlopen("http://localhost:8000/api/cache/stats") as resp:
        stats = json.loads(resp.read().decode("utf-8"))
        print("Cache Stats after Q1:", stats)
        
    print("\n=== Step 4: Second Query (Slightly rephrased - Expected: Semantic Cache Hit) ===")
    q2 = "What is the main role of the Knowledge Engine?"
    t_hit, events_hit = run_sse_query(q2)
    print(f"Hit Query completed in {t_hit:.2f}s, events count: {len(events_hit)}")
    
    types_hit = [ev.get("type") for ev in events_hit]
    print(f"Event types received: {set(types_hit)}")
    thoughts = [ev.get("content") for ev in events_hit if ev.get("type") == "thought"]
    for th in thoughts:
        print("Thought:", th)
    telemetry_hit = next((ev for ev in events_hit if ev.get("type") == "telemetry"), None)
    if telemetry_hit:
        print("Telemetry Hit:", telemetry_hit.get("data", {}))

    print("\n=== Step 5: Final Cache Stats ===")
    with urllib.request.urlopen("http://localhost:8000/api/cache/stats") as resp:
        stats = json.loads(resp.read().decode("utf-8"))
        print("Final Cache Stats:", stats)

if __name__ == "__main__":
    main()
