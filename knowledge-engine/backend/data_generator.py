"""
Mock enterprise data generator.
Produces realistic Slack threads, Notion wiki pages, and Git commits.
"""
import random
from datetime import datetime, timedelta
from typing import List, Dict, Any


def _rand_date(days_back: int = 180) -> str:
    d = datetime.now() - timedelta(days=random.randint(0, days_back))
    return d.strftime("%Y-%m-%d %H:%M")


# ─────────────────────────────────────────────
# SLACK THREADS
# ─────────────────────────────────────────────
SLACK_THREADS: List[Dict[str, Any]] = [
    {
        "id": "slack-001",
        "channel": "#ml-platform",
        "date": "2026-08-12 10:23",
        "source_type": "slack",
        "title": "RAG pipeline latency optimization",
        "content": (
            "[Sarah Chen, 10:23] Hey team, our RAG pipeline p99 latency jumped to 4.2s "
            "after we upgraded the embedding model. Anyone else seeing this?\n\n"
            "[Raj Patel, 10:31] Yeah I noticed the same. I think the issue is we're running "
            "all-mpnet-base-v2 now which is 3x slower than MiniLM. We need to either "
            "quantize it or switch to async batching.\n\n"
            "[Sarah Chen, 10:38] Good call. Also, our ChromaDB queries are slower after "
            "we scaled to 500k documents. Might need to tune the HNSW index params — "
            "specifically ef_construction and M.\n\n"
            "[Marcus Webb, 10:45] I benchmarked this last week. Setting M=32, ef_construction=200 "
            "cuts search time by 40% at the cost of 15% more memory. For our use case "
            "that's a great trade-off. Also consider adding a metadata pre-filter before "
            "the ANN search to reduce the candidate pool.\n\n"
            "[Raj Patel, 10:52] Great, I'll open a PR today. Also flagging: we should "
            "explore BM25 hybrid search — pure dense retrieval misses exact keyword matches "
            "for ticket IDs and version strings.\n\n"
            "[Sarah Chen, 11:01] 100% agree. Let's schedule a spike for hybrid retrieval "
            "next sprint. I'll add it to the roadmap."
        ),
    },
    {
        "id": "slack-002",
        "channel": "#backend-eng",
        "date": "2026-07-30 14:05",
        "source_type": "slack",
        "title": "Database migration strategy for v3 schema",
        "content": (
            "[Priya Sharma, 14:05] We need to migrate 80M rows from the legacy users "
            "table to the new partitioned schema. The deadline is end of Q3. What's the "
            "safest approach?\n\n"
            "[Tom Liu, 14:12] Definitely a dual-write pattern. Write to both old and new "
            "schema simultaneously, then backfill historical data in batches of 10k rows "
            "with a small sleep between batches to avoid I/O spikes.\n\n"
            "[Priya Sharma, 14:19] What about the cutover? We can't have downtime during "
            "market hours.\n\n"
            "[Tom Liu, 14:24] Blue-green deployment. Keep both schemas live, use a feature "
            "flag to route 5% of reads to new schema first, monitor error rates, then "
            "gradually ramp to 100%. Rollback is instant — just flip the flag.\n\n"
            "[Ana Kowalski, 14:31] Make sure you add a checksum validation step after "
            "backfill. Last migration we had a 0.3% data loss due to timezone conversion "
            "bugs. Run: SELECT COUNT(*), SUM(hash) FROM both tables and compare.\n\n"
            "[Tom Liu, 14:38] Good catch Ana. I'll add that to the runbook. Also, "
            "we should pause background jobs that write to the users table during the "
            "5-minute cutover window to prevent race conditions."
        ),
    },
    {
        "id": "slack-003",
        "channel": "#data-science",
        "date": "2026-08-20 09:15",
        "source_type": "slack",
        "title": "Fine-tuning strategy for domain-specific LLM",
        "content": (
            "[Yuki Tanaka, 09:15] Team, we've been asked to fine-tune Llama 3.1 8B on "
            "our internal support tickets. What's the recommended approach given our "
            "compute budget (4x A100 80GB)?\n\n"
            "[Carlos Mendez, 09:22] With 4x A100s, QLoRA is your best bet. Use 4-bit "
            "quantization with LoRA rank r=64, alpha=128. You'll fit a batch size of 8 "
            "with gradient accumulation steps of 4, giving effective batch of 32. "
            "Expect ~6 hours for 3 epochs on 50k examples.\n\n"
            "[Yuki Tanaka, 09:30] What about the dataset format? We have raw ticket JSON "
            "with fields: subject, body, category, resolution.\n\n"
            "[Carlos Mendez, 09:36] Format it as instruction-following: "
            "<s>[INST] Given ticket: {subject}\\n{body} \\nProvide resolution category "
            "and suggested solution: [/INST] Category: {category}\\nResolution: {resolution}</s>. "
            "Use 80/10/10 train/val/test split. Filter out tickets < 50 tokens — "
            "they tend to be noise.\n\n"
            "[Priya Sharma, 09:43] Don't forget eval metrics. For this use case, "
            "use ROUGE-L for resolution quality and exact match accuracy for category "
            "classification. Also set up Weights & Biases for training monitoring.\n\n"
            "[Carlos Mendez, 09:50] Also, use DPO after SFT if you have human preference "
            "data — it significantly improves response quality without additional labeled data."
        ),
    },
    {
        "id": "slack-004",
        "channel": "#security",
        "date": "2026-08-01 16:30",
        "source_type": "slack",
        "title": "OAuth 2.0 implementation review findings",
        "content": (
            "[Alex Rivera, 16:30] Completed the OAuth 2.0 security review for the new "
            "partner API. Found 3 critical issues that need immediate attention.\n\n"
            "[Alex Rivera, 16:31] Issue 1: The authorization code exchange endpoint doesn't "
            "validate the redirect_uri strictly — it allows prefix matching, which enables "
            "open redirect attacks. Must use exact string comparison.\n\n"
            "[Alex Rivera, 16:32] Issue 2: Refresh tokens have no rotation policy. An "
            "attacker who compromises a refresh token can maintain access indefinitely. "
            "Implement token rotation: each refresh generates a new refresh token and "
            "invalidates the old one.\n\n"
            "[Alex Rivera, 16:33] Issue 3: The PKCE implementation accepts both S256 and "
            "plain code challenge methods. Plain method provides no security benefit — "
            "disable it and mandate S256 only.\n\n"
            "[Jordan Kim, 16:45] Thanks Alex. I'll patch all three today. For issue 2, "
            "should we also implement refresh token families for detecting token theft?\n\n"
            "[Alex Rivera, 16:52] Yes, token families (reuse detection) is best practice. "
            "If a previously used refresh token is presented, invalidate the entire family "
            "and require re-authentication. Log the event as a security incident."
        ),
    },
    {
        "id": "slack-005",
        "channel": "#platform-infra",
        "date": "2026-08-25 11:00",
        "source_type": "slack",
        "title": "Kubernetes autoscaling deep dive",
        "content": (
            "[Derek Walsh, 11:00] Our ML inference pods are taking 3+ minutes to scale "
            "up during traffic spikes. Users are seeing 503s. Need to solve this before "
            "the product launch next week.\n\n"
            "[Nina Patel, 11:08] Three approaches: (1) Pre-warming — keep minimum replicas "
            "higher (set minReplicas=3 instead of 1). (2) Custom metrics HPA — scale on "
            "queue depth instead of CPU, which is a leading indicator. "
            "(3) KEDA with SQS/Pub-Sub trigger for event-driven scaling.\n\n"
            "[Derek Walsh, 11:15] The model loading is the bottleneck — it takes 2.5 min "
            "to load the 7B parameter model from S3 into GPU memory.\n\n"
            "[Nina Patel, 11:22] Use model caching with a shared EFS volume mounted "
            "across nodes. First load hits S3, subsequent pod startups load from "
            "EFS (~15 seconds). Also consider ONNX-Runtime with TensorRT optimization "
            "— reduces model load time by 60% and inference latency by 40%.\n\n"
            "[Marcus Webb, 11:30] Another option: keep GPU nodes always warm with "
            "cluster-autoscaler buffer pools. More expensive but eliminates cold starts. "
            "Set a PodDisruptionBudget to ensure at least 2 replicas always available.\n\n"
            "[Derek Walsh, 11:38] Going with EFS caching + KEDA for now. Will evaluate "
            "TensorRT next quarter. Thanks everyone."
        ),
    },
    {
        "id": "slack-006",
        "channel": "#product-eng",
        "date": "2026-08-18 13:20",
        "source_type": "slack",
        "title": "A/B test results: new onboarding flow",
        "content": (
            "[Mei Lin, 13:20] Sharing A/B test results for the redesigned onboarding flow "
            "(variant B). Running for 14 days, 50k users per variant. Results are significant.\n\n"
            "[Mei Lin, 13:21] Key metrics: Day-1 retention: A=34%, B=47% (+38%). "
            "Time to first action: A=8.2 min, B=4.1 min (-50%). "
            "Support tickets in first week: A=2.3/user, B=0.9/user (-61%).\n\n"
            "[James O'Brien, 13:28] These are exceptional results. What were the main "
            "changes in variant B?\n\n"
            "[Mei Lin, 13:35] Three main changes: (1) Progressive disclosure — show 3 "
            "core features first, unlock others after user completes setup. "
            "(2) Personalized sample data — pre-populate workspace with industry-relevant "
            "examples based on signup survey. "
            "(3) Inline tooltips instead of a separate tutorial modal.\n\n"
            "[James O'Brien, 13:42] The personalized sample data is the killer feature. "
            "We've seen this pattern at Notion, Linear, and Figma. Ship it.\n\n"
            "[Mei Lin, 13:48] Agreed. Rolling out to 100% next Tuesday. I'll write up "
            "the full analysis in Notion for the quarterly review."
        ),
    },
    {
        "id": "slack-007",
        "channel": "#ml-platform",
        "date": "2026-09-01 10:00",
        "source_type": "slack",
        "title": "Vector database comparison: Pinecone vs Weaviate vs ChromaDB",
        "content": (
            "[Sarah Chen, 10:00] We need to pick a vector DB for production. I benchmarked "
            "Pinecone, Weaviate, and ChromaDB on our workload (1M docs, hybrid search, "
            "multi-tenant). Here's what I found.\n\n"
            "[Sarah Chen, 10:01] Pinecone: 8ms p99 latency, fully managed, excellent "
            "scaling, but expensive ($700/mo for our scale) and no self-hosting option. "
            "Hybrid search support is good via sparse-dense fusion.\n\n"
            "[Sarah Chen, 10:02] Weaviate: 15ms p99, self-hostable, excellent GraphQL API, "
            "built-in BM25+vector hybrid search, modules for OpenAI/Cohere integration. "
            "More operational overhead but full data control.\n\n"
            "[Sarah Chen, 10:03] ChromaDB: 45ms p99 at 1M scale (needs tuning), great "
            "for development and small-medium scale, simple Python API, free. Not ideal "
            "for multi-tenant production without significant customization.\n\n"
            "[Raj Patel, 10:15] For production multi-tenant, I'd go Weaviate. You get "
            "RBAC, multi-tenancy, and hybrid search out of the box. The 15ms p99 is "
            "acceptable for our use case (target SLA is 200ms end-to-end).\n\n"
            "[Sarah Chen, 10:22] Agreed. I'll start the Weaviate migration plan. "
            "Will keep ChromaDB for local development and testing."
        ),
    },
]

# ─────────────────────────────────────────────
# NOTION WIKI PAGES
# ─────────────────────────────────────────────
NOTION_PAGES: List[Dict[str, Any]] = [
    {
        "id": "notion-001",
        "space": "Engineering",
        "date": "2026-08-10",
        "source_type": "notion",
        "title": "ML Platform Architecture — RAG System Design",
        "content": (
            "# ML Platform Architecture — RAG System Design\n\n"
            "## Overview\n"
            "Our Retrieval-Augmented Generation (RAG) system enables internal teams to query "
            "across all company knowledge sources — Slack, Notion, GitHub, Confluence, and "
            "Jira — using natural language. The system processes 50,000+ queries per day.\n\n"
            "## Architecture Components\n\n"
            "### 1. Ingestion Pipeline\n"
            "- **Data Sources**: Slack (webhooks), Notion (API polling every 15 min), "
            "GitHub (commit hooks), Jira (webhook)\n"
            "- **Chunking Strategy**: Semantic chunking with 512-token windows, 64-token "
            "overlap. Documents > 2000 tokens split at paragraph boundaries.\n"
            "- **Embedding Model**: `BAAI/bge-large-en-v1.5` (1024 dims). Chosen for "
            "top MTEB performance on retrieval tasks (NDCG@10: 0.633).\n"
            "- **Throughput**: 500 chunks/second on 4x T4 GPUs with async batching.\n\n"
            "### 2. Vector Store\n"
            "- **Production**: Weaviate 1.24 with HNSW index (M=32, ef=128)\n"
            "- **Multi-tenancy**: Each workspace isolated in separate Weaviate tenant\n"
            "- **Hybrid Search**: BM25 (alpha=0.3) + dense vector (alpha=0.7)\n"
            "- **Index Size**: 12M vectors, 95GB storage\n\n"
            "### 3. Retrieval Pipeline\n"
            "- **Stage 1**: Hybrid vector search, top-50 candidates, <20ms\n"
            "- **Stage 2**: Cross-encoder reranking with `BAAI/bge-reranker-large`, top-5\n"
            "- **Context Window**: 3,500 tokens passed to LLM\n"
            "- **End-to-end Latency**: p50=1.2s, p99=3.8s\n\n"
            "### 4. LLM Layer\n"
            "- **Primary**: GPT-4o (for complex synthesis)\n"
            "- **Fast Path**: GPT-4o-mini (for simple factual queries)\n"
            "- **Routing**: Query complexity classifier (fine-tuned DistilBERT)\n"
            "- **Guardrails**: LlamaGuard 2 for content safety\n\n"
            "## Performance Metrics\n"
            "| Metric | Value | Target |\n"
            "|--------|-------|--------|\n"
            "| Retrieval Precision@5 | 0.84 | >0.80 |\n"
            "| Answer Faithfulness | 0.91 | >0.85 |\n"
            "| End-to-end Latency p99 | 3.8s | <5s |\n"
            "| Daily Active Users | 1,240 | - |\n\n"
            "## Known Limitations\n"
            "- Code-heavy documents: retrieval quality drops when queries involve specific "
            "function names. Mitigation: add code-specific BM25 index.\n"
            "- Temporal queries ('what changed last week') need metadata filtering improvements.\n"
        ),
    },
    {
        "id": "notion-002",
        "space": "Engineering",
        "date": "2026-07-15",
        "source_type": "notion",
        "title": "Incident Runbook — Production Outage Response",
        "content": (
            "# Incident Runbook — Production Outage Response\n\n"
            "## Severity Definitions\n"
            "- **SEV-1**: Complete service outage or data loss. PagerDuty immediate, "
            "all hands. CEO notified within 30 min. SLA: resolved within 4 hours.\n"
            "- **SEV-2**: Major feature broken, >20% users affected. On-call engineer + "
            "team lead. SLA: resolved within 8 hours.\n"
            "- **SEV-3**: Minor bug, <5% users affected. Normal sprint process.\n\n"
            "## SEV-1 Response Protocol\n\n"
            "### T+0 to T+15 (Triage)\n"
            "1. Acknowledge PagerDuty alert, join #incidents Slack channel\n"
            "2. Declare incident in StatusPage (set to 'Investigating')\n"
            "3. Identify incident commander (IC) — senior engineer on-call\n"
            "4. Pull metrics dashboard: Datadog APM, error rates, p99 latency\n\n"
            "### T+15 to T+60 (Diagnosis)\n"
            "1. Check recent deployments (last 2 hours): `kubectl rollout history`\n"
            "2. Review error logs: Elasticsearch index `prod-errors-{date}`\n"
            "3. Check database replication lag: `SHOW SLAVE STATUS\\G`\n"
            "4. Verify third-party dependencies: OpenAI, Stripe, Twilio status pages\n\n"
            "### T+60+ (Resolution)\n"
            "1. If deployment-related: `kubectl rollout undo deployment/{name}`\n"
            "2. If database issue: failover to read replica, page DBA\n"
            "3. Update StatusPage every 30 minutes\n"
            "4. Post-incident review within 48 hours (blameless, focus on systems)\n\n"
            "## Post-Incident Review Template\n"
            "- **Timeline**: Exact sequence of events with timestamps\n"
            "- **Root Cause**: 5 Whys analysis\n"
            "- **Impact**: Users affected, revenue impact, data affected\n"
            "- **Resolution**: What fixed it\n"
            "- **Action Items**: Preventive measures with owners and due dates\n\n"
            "## On-Call Rotation\n"
            "Weekly rotation. Handoff every Monday 9am PST. Shadow pairing for new engineers "
            "for 4 weeks before solo on-call. Compensation: $200/week on-call stipend.\n"
        ),
    },
    {
        "id": "notion-003",
        "space": "Data Science",
        "date": "2026-08-05",
        "source_type": "notion",
        "title": "Deep Learning Model Registry — Production Models",
        "content": (
            "# Deep Learning Model Registry — Production Models\n\n"
            "## Active Models (Last Updated: 2026-08-05)\n\n"
            "### 1. Query Intent Classifier\n"
            "- **Model**: Fine-tuned DistilBERT-base-uncased\n"
            "- **Task**: Classify user query intent into 12 categories\n"
            "- **Dataset**: 85,000 annotated queries (internal + MTurk)\n"
            "- **Accuracy**: 94.2% macro-F1 on test set\n"
            "- **Latency**: 8ms on CPU, 2ms on GPU\n"
            "- **Serving**: TorchServe, 3 replicas, auto-scaled\n"
            "- **Version**: v2.3.1 | Deployed: 2026-07-20\n\n"
            "### 2. Document Embedding Model\n"
            "- **Model**: BAAI/bge-large-en-v1.5 (fine-tuned on internal corpus)\n"
            "- **Task**: Dense retrieval embedding generation\n"
            "- **Fine-tuning**: Contrastive learning on 120k (query, positive, hard-negative) "
            "triplets mined from user click data\n"
            "- **NDCG@10**: 0.71 (vs 0.63 pre-fine-tuning, +12.7% improvement)\n"
            "- **Latency**: 45ms/batch (32 docs) on T4\n"
            "- **Version**: v1.8.0 | Deployed: 2026-08-01\n\n"
            "### 3. Cross-Encoder Reranker\n"
            "- **Model**: BAAI/bge-reranker-large fine-tuned\n"
            "- **Task**: Pointwise relevance scoring for retrieved candidates\n"
            "- **Training Data**: 200k (query, passage, label) pairs from click-through data\n"
            "- **MRR@10**: 0.89 (vs 0.81 baseline, +9.9% improvement)\n"
            "- **Latency**: 120ms for top-50 candidates on GPU\n"
            "- **Version**: v1.2.0 | Deployed: 2026-07-15\n\n"
            "### 4. Answer Faithfulness Checker\n"
            "- **Model**: Fine-tuned DeBERTa-v3-large\n"
            "- **Task**: NLI-based hallucination detection (entailment/contradiction/neutral)\n"
            "- **Accuracy**: 96.1% on TruthfulQA benchmark\n"
            "- **Use**: Post-generation validation. Responses with >30% contradiction "
            "rate are flagged for human review.\n"
            "- **Version**: v0.9.2 | Deployed: 2026-06-01\n\n"
            "## Model Deployment Checklist\n"
            "1. ✅ Model card completed (training data, eval metrics, limitations)\n"
            "2. ✅ Shadow mode testing (1 week, no traffic impact)\n"
            "3. ✅ A/B test (10% traffic, 2 weeks, primary metric improvement >2%)\n"
            "4. ✅ Rollback plan documented\n"
            "5. ✅ Monitoring dashboards created (drift detection, latency, error rate)\n"
        ),
    },
    {
        "id": "notion-004",
        "space": "Engineering",
        "date": "2026-06-20",
        "source_type": "notion",
        "title": "API Design Standards & Versioning Policy",
        "content": (
            "# API Design Standards & Versioning Policy\n\n"
            "## RESTful Design Principles\n\n"
            "### Resource Naming\n"
            "- Use nouns, not verbs: `/users` not `/getUsers`\n"
            "- Plural resources: `/documents/123` not `/document/123`\n"
            "- Nested resources max 2 levels: `/workspaces/{id}/documents` ✅ "
            "`/workspaces/{id}/documents/{id}/chunks/{id}` ❌\n"
            "- Use kebab-case for multi-word: `/knowledge-bases` not `/knowledgeBases`\n\n"
            "### HTTP Methods\n"
            "- `GET`: Read-only, idempotent, no body\n"
            "- `POST`: Create new resource, return 201 with Location header\n"
            "- `PUT`: Replace entire resource (idempotent)\n"
            "- `PATCH`: Partial update, use JSON Merge Patch (RFC 7396)\n"
            "- `DELETE`: Return 204 on success, 404 if not found\n\n"
            "### Response Format\n"
            "```json\n"
            "{\n"
            "  \"data\": { ... },\n"
            "  \"meta\": { \"timestamp\": \"2026-08-01T10:00:00Z\", \"request_id\": \"uuid\" },\n"
            "  \"pagination\": { \"page\": 1, \"per_page\": 20, \"total\": 500 }\n"
            "}\n"
            "```\n\n"
            "### Error Format\n"
            "```json\n"
            "{\n"
            "  \"error\": { \"code\": \"VALIDATION_ERROR\", \"message\": \"...\", "
            "\"details\": [{ \"field\": \"email\", \"issue\": \"Invalid format\" }] }\n"
            "}\n"
            "```\n\n"
            "## Versioning Policy\n"
            "- Version in URL path: `/api/v1/`, `/api/v2/`\n"
            "- **Breaking changes** require new major version\n"
            "- **Non-breaking additions** allowed in current version\n"
            "- Old versions supported for **12 months** after deprecation notice\n"
            "- Deprecation notice via `Deprecation` and `Sunset` response headers\n\n"
            "## Rate Limiting\n"
            "- Default: 1000 req/min per API key\n"
            "- Burst: 100 req/sec for 5 seconds\n"
            "- Headers: `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`\n"
            "- Exceeded: 429 Too Many Requests with `Retry-After` header\n\n"
            "## Authentication\n"
            "- All endpoints require Bearer JWT token\n"
            "- JWT expiry: 1 hour (access), 30 days (refresh)\n"
            "- API keys for server-to-server: SHA-256 hashed in DB, prefix shown to user\n"
        ),
    },
    {
        "id": "notion-005",
        "space": "Product",
        "date": "2026-08-22",
        "source_type": "notion",
        "title": "Q3 2026 Product Roadmap",
        "content": (
            "# Q3 2026 Product Roadmap\n\n"
            "## Theme: Intelligence & Scale\n\n"
            "### Milestone 1: Enhanced RAG (July — ship date July 31)\n"
            "- ✅ Hybrid BM25 + vector search (shipped July 28)\n"
            "- ✅ Cross-encoder reranking in production (shipped July 15)\n"
            "- 🚧 Multi-modal search (images + text) — 80% complete\n"
            "- 📋 Query expansion with HyDE (Hypothetical Document Embeddings) — planned\n\n"
            "### Milestone 2: Enterprise Features (August)\n"
            "- ✅ SSO via SAML 2.0 (shipped Aug 5)\n"
            "- ✅ Audit logs with immutable storage (shipped Aug 12)\n"
            "- 🚧 Role-based access control for knowledge sources — in progress\n"
            "- 📋 Data residency (EU, US regions) — planned\n\n"
            "### Milestone 3: Developer Platform (September)\n"
            "- 📋 Public REST API v2 with webhook support\n"
            "- 📋 SDK: Python, TypeScript, Go\n"
            "- 📋 Custom embedding model support (BYOM)\n"
            "- 📋 Slack bot integration GA\n\n"
            "## Success Metrics\n"
            "| Metric | Q2 Actual | Q3 Target |\n"
            "|--------|-----------|----------|\n"
            "| ARR | $4.2M | $7.0M |\n"
            "| Enterprise Customers | 12 | 25 |\n"
            "| DAU | 1,240 | 3,000 |\n"
            "| Retrieval Precision@5 | 0.79 | 0.88 |\n"
            "| NPS | 42 | 55 |\n\n"
            "## Risks & Mitigations\n"
            "- **Risk**: LLM API costs scaling with usage. "
            "**Mitigation**: Implement response caching for common queries (est. 30% cost reduction).\n"
            "- **Risk**: Cross-encoder reranker latency at scale. "
            "**Mitigation**: GPU autoscaling + model quantization to INT8.\n"
        ),
    },
    {
        "id": "notion-006",
        "space": "Engineering",
        "date": "2026-08-28",
        "source_type": "notion",
        "title": "Observability Stack — Monitoring & Alerting Guide",
        "content": (
            "# Observability Stack — Monitoring & Alerting Guide\n\n"
            "## Three Pillars\n\n"
            "### Metrics (Prometheus + Grafana)\n"
            "All services expose `/metrics` endpoint in Prometheus format. "
            "Key dashboards:\n"
            "- **RAG Pipeline**: retrieval_latency_seconds (histogram), "
            "reranker_score_distribution, llm_tokens_used_total\n"
            "- **Infrastructure**: pod_cpu_usage, memory_working_set, "
            "network_transmit_bytes, gpu_utilization\n"
            "- **Business**: queries_per_minute, user_satisfaction_score (thumbs up/down)\n\n"
            "### Logs (ELK Stack)\n"
            "Structured JSON logging. Required fields: timestamp, level, service, "
            "trace_id, user_id (anonymized), message, duration_ms.\n"
            "Log retention: ERROR=90 days, INFO=30 days, DEBUG=7 days.\n"
            "Kibana saved searches: 'RAG Errors', 'Slow Queries', 'Reranker Anomalies'.\n\n"
            "### Traces (OpenTelemetry + Jaeger)\n"
            "Full distributed tracing across all services. Trace every query "
            "end-to-end: API gateway → retrieval → reranker → LLM → response.\n"
            "Sample rate: 10% for INFO, 100% for ERROR traces.\n\n"
            "## Alerting Rules\n"
            "| Alert | Condition | Severity | Action |\n"
            "|-------|-----------|----------|--------|\n"
            "| High Latency | p99 > 5s for 5min | SEV-2 | Page on-call |\n"
            "| Error Rate | >1% for 3min | SEV-2 | Page on-call |\n"
            "| Embedding Drift | cosine_sim_avg < 0.6 | SEV-3 | Slack alert |\n"
            "| LLM Cost Spike | hourly spend > $500 | SEV-3 | Slack alert |\n"
            "| GPU OOM | gpu_memory_usage > 95% | SEV-2 | Auto-scale + page |\n\n"
            "## SLOs\n"
            "- Query success rate: 99.5%\n"
            "- P99 end-to-end latency: <5 seconds\n"
            "- Embedding ingestion lag: <5 minutes\n"
            "- Uptime: 99.9% (43.8 minutes downtime/month budget)\n"
        ),
    },
]

# ─────────────────────────────────────────────
# GIT COMMITS
# ─────────────────────────────────────────────
GIT_COMMITS: List[Dict[str, Any]] = [
    {
        "id": "git-001",
        "repo": "ml-platform",
        "date": "2026-08-29 15:43",
        "source_type": "github",
        "author": "sarah.chen@company.com",
        "sha": "a7f3c912e",
        "title": "feat(reranker): add BGE cross-encoder reranking stage",
        "content": (
            "Commit: a7f3c912e\n"
            "Author: Sarah Chen <sarah.chen@company.com>\n"
            "Date: 2026-08-29 15:43\n"
            "Repo: ml-platform\n\n"
            "feat(reranker): add BGE cross-encoder reranking stage\n\n"
            "Implements the second-stage cross-encoder reranker using BAAI/bge-reranker-large.\n"
            "This replaces the previous simple similarity threshold filter.\n\n"
            "Changes:\n"
            "+ src/retrieval/reranker.py: CrossEncoderReranker class\n"
            "  - Loads bge-reranker-large with 4-bit quantization (BitsAndBytes)\n"
            "  - Processes (query, passage) pairs in batches of 16\n"
            "  - Returns sigmoid-normalized relevance scores [0, 1]\n"
            "  - GPU-accelerated with CPU fallback\n\n"
            "+ src/retrieval/pipeline.py: Two-stage retrieval orchestration\n"
            "  - Stage 1: ChromaDB dense search, top_k=50\n"
            "  - Stage 2: CrossEncoderReranker, top_k=5\n"
            "  - Async execution with asyncio.gather for parallel processing\n\n"
            "+ tests/test_reranker.py: Unit tests\n"
            "  - Test reranker correctly prioritizes relevant passages\n"
            "  - Benchmark: 120ms for 50 candidates on T4 GPU\n\n"
            "Perf results on eval set:\n"
            "  MRR@10: 0.81 → 0.89 (+9.9%)\n"
            "  NDCG@10: 0.77 → 0.85 (+10.4%)\n"
            "  P99 latency: 3.2s → 3.8s (+0.6s for reranking step)\n\n"
            "Breaking change: None\n"
            "PR: #847 | Reviewers: raj.patel, marcus.webb"
        ),
    },
    {
        "id": "git-002",
        "repo": "backend-api",
        "date": "2026-08-27 11:20",
        "source_type": "github",
        "author": "tom.liu@company.com",
        "sha": "b2e8d451f",
        "title": "fix(auth): enforce PKCE S256 only, remove plain method",
        "content": (
            "Commit: b2e8d451f\n"
            "Author: Tom Liu <tom.liu@company.com>\n"
            "Date: 2026-08-27 11:20\n"
            "Repo: backend-api\n\n"
            "fix(auth): enforce PKCE S256 only, remove plain method\n\n"
            "Addresses security finding from OAuth 2.0 review (SEC-2024-089).\n"
            "The 'plain' code challenge method provides no security benefit over\n"
            "transmitting the verifier directly. Mandating S256 ensures the\n"
            "authorization server cannot learn the verifier from the challenge.\n\n"
            "Changes:\n"
            "- src/auth/oauth.py:\n"
            "  - Removed CodeChallengeMethod.PLAIN from allowed methods enum\n"
            "  - Added validation: reject auth requests with method=plain, return 400\n"
            "  - Updated error message to guide clients to use S256\n\n"
            "- src/auth/token.py:\n"
            "  - Added refresh token rotation: each /token refresh generates new RT\n"
            "  - Implemented token family tracking for reuse detection\n"
            "  - Compromised family detection: all family tokens invalidated on reuse\n\n"
            "- src/auth/validators.py:\n"
            "  - Strict redirect_uri comparison (exact match only)\n"
            "  - Reject any redirect_uri not in pre-registered allowlist\n\n"
            "Security: CVE mitigated — open redirect via prefix redirect_uri matching\n"
            "Tests: 47 new test cases covering auth attack scenarios\n"
            "Reviewed-by: alex.rivera (security), jordan.kim"
        ),
    },
    {
        "id": "git-003",
        "repo": "ml-platform",
        "date": "2026-08-22 09:15",
        "source_type": "github",
        "author": "carlos.mendez@company.com",
        "sha": "c4a1f789d",
        "title": "feat(training): QLoRA fine-tuning pipeline for Llama 3.1 8B",
        "content": (
            "Commit: c4a1f789d\n"
            "Author: Carlos Mendez <carlos.mendez@company.com>\n"
            "Date: 2026-08-22 09:15\n"
            "Repo: ml-platform\n\n"
            "feat(training): QLoRA fine-tuning pipeline for Llama 3.1 8B\n\n"
            "Implements the fine-tuning pipeline for support ticket classification\n"
            "and resolution generation using QLoRA on Llama 3.1 8B.\n\n"
            "Configuration:\n"
            "  base_model: meta-llama/Meta-Llama-3.1-8B-Instruct\n"
            "  quantization: 4-bit NF4 (BitsAndBytesConfig)\n"
            "  lora_r: 64\n"
            "  lora_alpha: 128\n"
            "  lora_dropout: 0.05\n"
            "  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj]\n"
            "  learning_rate: 2e-4 with cosine schedule\n"
            "  warmup_ratio: 0.03\n"
            "  batch_size: 8, gradient_accumulation: 4 (effective: 32)\n"
            "  epochs: 3, max_seq_len: 2048\n\n"
            "Dataset:\n"
            "  Total: 52,340 examples (post-filtering)\n"
            "  Split: 80/10/10 train/val/test\n"
            "  Format: Alpaca instruction template with ticket fields\n"
            "  Hard negatives: sampled from same category, different resolution\n\n"
            "Results (vs base model):\n"
            "  Category accuracy: 67.2% → 94.8% (+41.1%)\n"
            "  ROUGE-L (resolution): 0.23 → 0.61 (+165.2%)\n"
            "  Training time: 5.8 hours on 4x A100 80GB\n\n"
            "Infrastructure:\n"
            "+ training/qlora_trainer.py: Main training script\n"
            "+ training/dataset.py: Dataset loading and preprocessing\n"
            "+ training/eval.py: Evaluation metrics (accuracy, ROUGE, BLEU)\n"
            "+ configs/llama31_qlora.yaml: Hyperparameter config\n"
            "+ Makefile: targets for train, eval, export-gguf, push-hub"
        ),
    },
    {
        "id": "git-004",
        "repo": "platform-infra",
        "date": "2026-08-24 16:00",
        "source_type": "github",
        "author": "nina.patel@company.com",
        "sha": "d9b3e215a",
        "title": "infra(k8s): EFS model caching + KEDA autoscaling for inference pods",
        "content": (
            "Commit: d9b3e215a\n"
            "Author: Nina Patel <nina.patel@company.com>\n"
            "Date: 2026-08-24 16:00\n"
            "Repo: platform-infra\n\n"
            "infra(k8s): EFS model caching + KEDA autoscaling for inference pods\n\n"
            "Resolves cold-start latency for ML inference pods (was 3+ minutes,\n"
            "now <20 seconds). Implements KEDA-based autoscaling on SQS queue depth.\n\n"
            "Changes:\n\n"
            "k8s/inference-deployment.yaml:\n"
            "  + EFS PersistentVolume mounted at /mnt/model-cache\n"
            "  + Init container: sync model from S3 to EFS if not cached\n"
            "  + ReadinessProbe: check GPU memory allocation (not just HTTP)\n"
            "  + PodDisruptionBudget: minAvailable=2\n"
            "  + resources.limits.nvidia.com/gpu: '1'\n\n"
            "k8s/keda-scaledobject.yaml:\n"
            "  + ScaledObject for inference-deployment\n"
            "  + trigger: aws-sqs-queue (inference-requests)\n"
            "  + targetQueueLength: 10 (scale up when >10 msgs/pod)\n"
            "  + minReplicaCount: 2, maxReplicaCount: 20\n"
            "  + scaleDown.stabilizationWindowSeconds: 300\n\n"
            "terraform/efs.tf:\n"
            "  + EFS file system with encryption at rest\n"
            "  + Access points per environment (dev/staging/prod)\n"
            "  + Throughput mode: elastic (auto-scales with load)\n\n"
            "Results:\n"
            "  Cold start: 185s → 18s (-90.3%)\n"
            "  Scale-up time: 3min → 45s (with pre-warmed EFS)\n"
            "  503 error rate during spikes: 8.2% → 0.1%"
        ),
    },
    {
        "id": "git-005",
        "repo": "backend-api",
        "date": "2026-08-15 14:30",
        "source_type": "github",
        "author": "priya.sharma@company.com",
        "sha": "e5c7f342b",
        "title": "feat(db): dual-write migration pattern for users table v3",
        "content": (
            "Commit: e5c7f342b\n"
            "Author: Priya Sharma <priya.sharma@company.com>\n"
            "Date: 2026-08-15 14:30\n"
            "Repo: backend-api\n\n"
            "feat(db): dual-write migration pattern for users table v3\n\n"
            "Implements zero-downtime migration from users_v2 to users_v3 schema.\n"
            "users_v3 uses range partitioning by created_at (monthly partitions)\n"
            "and adds JSONB metadata column for extensible attributes.\n\n"
            "Migration strategy:\n"
            "  Phase 1 (this PR): Dual-write activated via feature flag USERS_V3_WRITES\n"
            "  Phase 2 (next week): Backfill job with 10k row batches\n"
            "  Phase 3: Read traffic migration (1% → 10% → 50% → 100%)\n"
            "  Phase 4: Cleanup old schema after 2 weeks monitoring\n\n"
            "src/db/migrations/0047_users_v3_schema.sql:\n"
            "  + CREATE TABLE users_v3 (PARTITION BY RANGE (created_at))\n"
            "  + Monthly partitions pre-created: 2020-01 through 2027-12\n"
            "  + GIN index on metadata JSONB column\n"
            "  + Checksum validation trigger\n\n"
            "src/db/repositories/user_repository.py:\n"
            "  + DualWriteUserRepository: writes to both v2 and v3\n"
            "  + Async write with error isolation (v3 failure doesn't affect v2)\n"
            "  + Metrics: dual_write_success_rate, v3_write_latency_ms\n\n"
            "src/jobs/backfill_users_v3.py:\n"
            "  + Batch backfill with configurable batch_size and sleep_ms\n"
            "  + Checksum validation: SELECT COUNT(*), SUM(crc32(concat_ws(fields)))\n"
            "  + Idempotent: safe to re-run after failure\n"
            "  + Progress: writes to Redis for monitoring"
        ),
    },
    {
        "id": "git-006",
        "repo": "ml-platform",
        "date": "2026-09-02 10:45",
        "source_type": "github",
        "author": "raj.patel@company.com",
        "sha": "f1d6a897c",
        "title": "perf(embeddings): async batching + HNSW tuning for 40% latency reduction",
        "content": (
            "Commit: f1d6a897c\n"
            "Author: Raj Patel <raj.patel@company.com>\n"
            "Date: 2026-09-02 10:45\n"
            "Repo: ml-platform\n\n"
            "perf(embeddings): async batching + HNSW tuning for 40% latency reduction\n\n"
            "Addresses the embedding pipeline performance regression introduced in v0.9.0\n"
            "when upgrading to all-mpnet-base-v2. This commit:\n"
            "1. Replaces synchronous embedding with async batching queue\n"
            "2. Tunes ChromaDB HNSW parameters for our dataset size (500k docs)\n\n"
            "src/embeddings/async_embedder.py:\n"
            "  + AsyncEmbeddingQueue: collects requests, flushes every 50ms or 32 items\n"
            "  + Backpressure: queue max 1000, reject with 503 if full\n"
            "  + Metrics: batch_size_histogram, queue_wait_time_ms\n\n"
            "src/vectorstore/chroma_client.py:\n"
            "  + HNSW config: M=32 (was 16), ef_construction=200 (was 100)\n"
            "  + ef_search=128 (was 64) for better recall\n"
            "  + Metadata pre-filter: source_type filter before ANN reduces candidates\n\n"
            "Benchmarks (500k document index):\n"
            "  Embedding throughput: 180 docs/s → 490 docs/s (+172%)\n"
            "  Query p99 latency: 380ms → 220ms (-42%)\n"
            "  Recall@10: 0.94 → 0.97 (+3.2% due to HNSW tuning)\n"
            "  Memory: +800MB for larger HNSW graph (acceptable)\n\n"
            "Note: HNSW index rebuild required on existing collections.\n"
            "Use: python scripts/rebuild_hnsw_index.py --collection all"
        ),
    },
    {
        "id": "git-007",
        "repo": "knowledge-engine",
        "date": "2026-09-03 09:00",
        "source_type": "github",
        "author": "yuki.tanaka@company.com",
        "sha": "g7e2b563h",
        "title": "feat(rag): HyDE query expansion for improved retrieval recall",
        "content": (
            "Commit: g7e2b563h\n"
            "Author: Yuki Tanaka <yuki.tanaka@company.com>\n"
            "Date: 2026-09-03 09:00\n"
            "Repo: knowledge-engine\n\n"
            "feat(rag): HyDE query expansion for improved retrieval recall\n\n"
            "Implements Hypothetical Document Embeddings (HyDE) for query expansion.\n"
            "Instead of embedding the query directly, we generate a hypothetical\n"
            "answer using GPT-4o-mini and embed that instead, improving recall\n"
            "for complex or ambiguous queries.\n\n"
            "Algorithm:\n"
            "  1. Receive user query Q\n"
            "  2. Generate hypothetical document H = LLM(f'Write a short passage that would answer: {Q}')\n"
            "  3. Embed H to get h_emb\n"
            "  4. Retrieve using h_emb (dense search)\n"
            "  5. Also retrieve using Q_emb (original query embedding)\n"
            "  6. Merge and deduplicate results, pass to reranker\n\n"
            "src/retrieval/hyde.py:\n"
            "  + HyDEExpander: generates hypothetical documents\n"
            "  + Caching: LRU cache on (query, temperature) key, 1hr TTL\n"
            "  + Fallback: if LLM fails, use original query only\n\n"
            "Results on eval set (100 complex queries):\n"
            "  Recall@10: 0.71 → 0.84 (+18.3%)\n"
            "  Precision@5: unchanged (reranker handles this)\n"
            "  Latency: +180ms (LLM call for hypothesis)\n"
            "  Cost: +$0.0008/query (GPT-4o-mini)\n\n"
            "Feature flag: HYDE_ENABLED=true (disabled by default)\n"
            "Gradual rollout: 10% of queries initially"
        ),
    },
]


def get_all_documents() -> List[Dict[str, Any]]:
    """Return all mock documents with unified schema."""
    docs = []
    docs.extend(SLACK_THREADS)
    docs.extend(NOTION_PAGES)
    docs.extend(GIT_COMMITS)
    return docs
