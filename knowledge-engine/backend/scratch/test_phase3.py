import urllib.request
import json
import numpy as np
from cache.semantic_cache import SemanticResponseCache
from tasks.ingestion_worker import IngestionWorkerQueue, TaskStatus

print('=== Test 1: Direct Cache Embed & Match ===')
cache = SemanticResponseCache(similarity_threshold=0.92, max_entries=50)

v1 = np.random.randn(384).astype(np.float32)
v1 /= np.linalg.norm(v1)
noise = np.random.randn(384).astype(np.float32) * 0.15
v2 = v1 + noise
v2 /= np.linalg.norm(v2)
dot = float(np.dot(v1, v2))
print(f'Computed vector dot product: {dot:.4f}')

cache.store(
    query='What is the deployment procedure for microservice?',
    query_embedding=v1.tolist(),
    answer='Deployment procedure involves git tag and CI push to registry.',
    citations=[{'source': 'docs/deploy.md'}],
    agent_mode='single'
)
print('Total cached entries:', cache.size)

entry, score = cache.lookup(
    query='How do I deploy the microservice?',
    query_embedding=v2.tolist(),
    agent_mode='single'
)
assert entry is not None, 'Lookup should have succeeded!'
print(f'Lookup succeeded! Matched query: "{entry.query}" with similarity {score:.4f}')
print('Cache stats:', cache.get_stats())

print('\n=== Test 2: Ingestion Worker Queue ===')
queue = IngestionWorkerQueue()
task = queue.create_task('https://github.com/example/repo', branch='main')
print('Created task:', task.task_id, 'Status:', task.status.value)
queue.update_task(task.task_id, status=TaskStatus.CHUNKING, progress=45.0, processed_files=12)
t_updated = queue.get_task(task.task_id)
assert t_updated.status == TaskStatus.CHUNKING
assert t_updated.progress == 45.0
print('Updated task:', t_updated.task_id, 'Status:', t_updated.status.value, 'Progress:', t_updated.progress)

print('\n=== Test 3: HTTP API Validation ===')
with urllib.request.urlopen('http://localhost:8000/api/cache/stats') as r:
    print('HTTP /api/cache/stats:', r.status, json.loads(r.read().decode()))

with urllib.request.urlopen('http://localhost:8000/api/v1/ingest/tasks') as r:
    print('HTTP /api/v1/ingest/tasks:', r.status, json.loads(r.read().decode()))

print('\nALL PHASE 3 COMPONENT TESTS PASSED 100%!')
