"""
Generator script: Enterprise AI Architecture & Engineering Handbook (PDF)
Includes complete coverage of:
- Core Two-Stage RAG & Vector Mathematics
- Model Context Protocol (MCP) & ReAct Multi-Agent Orchestration
- Data Privacy & Compliance Guardrails (BERT NER + Regex Redaction)
- 6 Production Differentiators & Verbatim Presentation Pitches
- 6-Slide Portfolio Presentation Blueprint
"""

import os
import subprocess
import sys
from pathlib import Path

# Paths
DOCS_DIR = Path(r"c:\Users\hongj\OneDrive\Desktop\Personal Project\knowledge-engine\docs")
HTML_OUT = DOCS_DIR / "ai_engineering_guide.html"
PDF_OUT_1 = DOCS_DIR / "Enterprise_AI_Architecture_and_Engineering_Guide.pdf"
PDF_OUT_2 = Path(r"c:\Users\hongj\OneDrive\Desktop\Personal Project\Enterprise_AI_Architecture_and_Engineering_Guide.pdf")

HTML_CONTENT = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Enterprise AI Architecture & Engineering Master Handbook</title>
<style>
  @page {
    size: A4;
    margin: 18mm 16mm 18mm 16mm;
    @top-right {
      content: "Enterprise AI Architecture & Engineering Handbook";
      font-size: 8pt;
      color: #64748b;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    @bottom-center {
      content: "Page " counter(page) " of " counter(pages);
      font-size: 8pt;
      color: #64748b;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
  }

  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #1e293b;
    line-height: 1.55;
    font-size: 9.5pt;
    background-color: #ffffff;
    margin: 0;
    padding: 0;
  }

  .cover {
    page-break-after: always;
    display: flex;
    flex-direction: column;
    justify-content: center;
    min-height: 88vh;
    padding: 30px 20px;
    border-left: 6px solid #2563eb;
    padding-left: 32px;
  }

  .cover-badge {
    display: inline-block;
    background: #eff6ff;
    color: #1d4ed8;
    font-weight: 700;
    font-size: 8.5pt;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 5px 12px;
    border-radius: 4px;
    margin-bottom: 20px;
    border: 1px solid #bfdbfe;
    width: fit-content;
  }

  .cover h1 {
    font-size: 26pt;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.15;
    margin: 0 0 14px 0;
    letter-spacing: -0.02em;
  }

  .cover-subtitle {
    font-size: 12pt;
    color: #475569;
    font-weight: 400;
    line-height: 1.5;
    margin-bottom: 36px;
    max-width: 650px;
  }

  .cover-meta {
    font-size: 9pt;
    color: #64748b;
    border-top: 1px solid #e2e8f0;
    padding-top: 20px;
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 16px;
    max-width: 520px;
  }

  .cover-meta strong {
    color: #0f172a;
    display: block;
    font-size: 8pt;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 2px;
  }

  h1, h2, h3, h4 {
    color: #0f172a;
    font-weight: 700;
    letter-spacing: -0.01em;
  }

  h1 {
    font-size: 16.5pt;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 6px;
    margin-top: 32px;
    margin-bottom: 14px;
    page-break-before: always;
  }

  .first-section {
    page-break-before: avoid !important;
  }

  h2 {
    font-size: 12.5pt;
    margin-top: 20px;
    margin-bottom: 8px;
    color: #1e3a8a;
  }

  h3 {
    font-size: 10.5pt;
    margin-top: 16px;
    margin-bottom: 6px;
    color: #334155;
  }

  p {
    margin-top: 0;
    margin-bottom: 10px;
    text-align: justify;
  }

  ul, ol {
    margin-top: 0;
    margin-bottom: 12px;
    padding-left: 20px;
  }

  li {
    margin-bottom: 4px;
  }

  code {
    font-family: "Cascadia Code", "Fira Code", Consolas, "Courier New", monospace;
    font-size: 8pt;
    background: #f1f5f9;
    color: #0f172a;
    padding: 1.5px 4px;
    border-radius: 3px;
    border: 1px solid #e2e8f0;
  }

  pre {
    background: #0f172a;
    color: #f8fafc;
    padding: 10px 14px;
    border-radius: 6px;
    font-family: "Cascadia Code", "Fira Code", Consolas, monospace;
    font-size: 7.8pt;
    line-height: 1.4;
    overflow-x: auto;
    margin: 12px 0;
    page-break-inside: avoid;
    box-shadow: inset 0 1px 3px rgba(0,0,0,0.3);
  }

  pre code {
    background: transparent;
    color: inherit;
    padding: 0;
    border: none;
  }

  .callout {
    border-left: 4px solid #2563eb;
    background: #f8fafc;
    padding: 10px 14px;
    border-radius: 0 6px 6px 0;
    margin: 14px 0;
    page-break-inside: avoid;
    border-top: 1px solid #f1f5f9;
    border-right: 1px solid #f1f5f9;
    border-bottom: 1px solid #f1f5f9;
  }

  .callout-title {
    font-weight: 700;
    font-size: 8.5pt;
    color: #1e40af;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 3px;
    display: flex;
    align-items: center;
    gap: 6px;
  }

  .callout.tip {
    border-left-color: #0d9488;
    background: #f0fdfa;
  }
  .callout.tip .callout-title {
    color: #0f766e;
  }

  .callout.warning {
    border-left-color: #eab308;
    background: #fefce8;
  }
  .callout.warning .callout-title {
    color: #a16207;
  }

  .callout.pitch {
    border-left-color: #9333ea;
    background: #faf5ff;
  }
  .callout.pitch .callout-title {
    color: #7e22ce;
  }

  table {
    width: 100%;
    border-collapse: collapse;
    margin: 14px 0;
    font-size: 8pt;
    page-break-inside: avoid;
  }

  th, td {
    padding: 7px 9px;
    text-align: left;
    border-bottom: 1px solid #e2e8f0;
  }

  th {
    background-color: #f1f5f9;
    color: #0f172a;
    font-weight: 700;
    border-top: 1px solid #cbd5e1;
    border-bottom: 2px solid #94a3b8;
  }

  tr:nth-child(even) td {
    background-color: #f8fafc;
  }

  .diagram-box {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 12px;
    margin: 14px 0;
    page-break-inside: avoid;
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 7.5pt;
    line-height: 1.35;
    color: #334155;
  }

  .stat-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin: 14px 0;
    page-break-inside: avoid;
  }

  .stat-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 10px;
    text-align: center;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
  }

  .stat-val {
    font-size: 15pt;
    font-weight: 800;
    color: #2563eb;
    margin-bottom: 2px;
  }

  .stat-label {
    font-size: 7.2pt;
    color: #64748b;
    text-transform: uppercase;
    font-weight: 600;
    letter-spacing: 0.05em;
  }

  .formula {
    text-align: center;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 10pt;
    margin: 10px 0;
    padding: 6px;
    background: #faf5ff;
    border-radius: 4px;
    border: 1px dashed #d8b4fe;
    color: #4c1d95;
  }

  .slide-card {
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 12px 16px;
    margin: 14px 0;
    background: #ffffff;
    page-break-inside: avoid;
    box-shadow: 0 2px 4px rgba(0,0,0,0.02);
  }

  .slide-num {
    font-size: 8pt;
    font-weight: 800;
    color: #2563eb;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 4px;
  }

  .slide-title {
    font-size: 11pt;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 6px;
  }
</style>
</head>
<body>

<!-- COVER PAGE -->
<div class="cover">
  <span class="cover-badge">Engineering Master Handbook & Architecture Whitepaper</span>
  <h1>Enterprise Multi-Agent Knowledge Engine</h1>
  <div class="cover-subtitle">
    The Complete Production Blueprint: Two-Stage Neural RAG, Model Context Protocol (MCP), BERT NER Privacy Guardrails, 6 Advanced Enterprise Differentiators, and Portfolio Presentation Guide.
  </div>
  <div class="cover-meta">
    <div>
      <strong>Target Audience</strong>
      Senior AI Engineers, System Architects & Interview Panels
    </div>
    <div>
      <strong>System Version</strong>
      Version 3.1.0 Enterprise Production Build
    </div>
    <div>
      <strong>Core Technologies</strong>
      FastAPI, ChromaDB, BGE-Small, BGE-Reranker, MCP, dslim/bert-base-NER
    </div>
    <div>
      <strong>Verification</strong>
      CI/CD RAG Triad Automated Regression Testing
    </div>
  </div>
</div>

<!-- SECTION 1 -->
<h1 class="first-section">1. Holistic Application Architecture</h1>

<p>
The <strong>Enterprise Knowledge Engine</strong> is a production-grade AI platform that resolves the two fatal vulnerabilities of naked LLMs: <strong>hallucination</strong> (confidently stating falsehoods) and <strong>context blindness</strong> (inability to read private enterprise repos, wikis, and databases).
</p>

<p>
Rather than merely passing user prompts to a cloud model, this system functions as an autonomous, multi-tiered cognitive runtime. It couples real-time semantic search with autonomous agent tool execution, safe Human-in-the-Loop (HITL) gates, BERT NER privacy guardrails, and continuous automated quality evaluation.
</p>

<div class="stat-grid">
  <div class="stat-card">
    <div class="stat-val">384-d</div>
    <div class="stat-label">BGE Dense Embedding Space</div>
  </div>
  <div class="stat-card">
    <div class="stat-val">&lt; 30 ms</div>
    <div class="stat-label">Semantic Cache Latency</div>
  </div>
  <div class="stat-card">
    <div class="stat-val">100%</div>
    <div class="stat-label">HITL Safety on Write Actions</div>
  </div>
</div>

<h2>High-Level System Diagram</h2>
<div class="diagram-box">
[ User Client / Browser ]
         │ (HTTP / Server-Sent Events :3000)
         ▼
[ Nginx Reverse Proxy Container ] ── (Static SPA Assets & SSE Buffer-Bypass)
         │
         ▼ (Internal Docker Network :8000)
[ FastAPI Asynchronous Backend ]
  ├── 1. Privacy Guardrails (dslim/bert-base-NER + Regex Secret Redaction)
  ├── 2. Semantic Vector Cache (Cosine &ge; 0.92 &rarr; 30ms Instant Return / $0.00 Cost)
  ├── 3. Asynchronous Ingestion Queue (7-stage state machine + cooperative cancellation)
  ├── 4. Two-Stage Retrieval Pipeline:
  │      ├── Dense Bi-Encoder Retrieval (BGE-Small-EN-v1.5 &rarr; Top 20 Candidates)
  │      └── Cross-Encoder Neural Reranking (BGE-Reranker-Base &rarr; Top 5 Final)
  ├── 5. ReAct Autonomous Agent Harness:
  │      ├── Tool Retriever ("RAG for Tools" &rarr; Top 8 dynamic schemas)
  │      ├── Model Context Protocol (MCP) GitHub Client over stdio JSON-RPC
  │      └── Human-in-the-Loop (HITL) Manager (Deterministic async pause)
  └── 6. Telemetry, FinOps & SRE Probes (/health &lt;1ms vs /ready deep dependency checks)
</div>

<!-- SECTION 2 -->
<h1>2. Vector Embeddings: The Mathematics of Meaning</h1>

<h2>What is an Embedding?</h2>
<p>
An <strong>embedding model</strong> is a transformer encoder trained to project unstructured text tokens into a continuous geometric vector space:
</p>

<div class="formula">
  E : \text{Text} \longrightarrow \mathbb{R}^d \quad (d = 384 \text{ for BAAI/bge-small-en-v1.5})
</div>

<p>
In this space, sentences with similar semantic meanings are placed closely together (high cosine similarity), while dissimilar sentences are far apart—regardless of lexical overlap.
</p>

<h2>Cosine Similarity & Geometric Comparison</h2>
<div class="formula">
  \text{Similarity}(\mathbf{u}, \mathbf{v}) = \cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|} = \sum_{i=1}^{384} u_i v_i \quad (\text{for } L_2\text{-normalized vectors})
</div>

<h2>The Model: BAAI/bge-small-en-v1.5</h2>
<ul>
  <li><strong>Dimensionality:</strong> 384 dimensions (~1.5 KB RAM per stored chunk vs 6 KB for OpenAI 1536-d).</li>
  <li><strong>Asymmetric Query Prefixing:</strong> For queries, the engine prepends:
    <code>"Represent this sentence for searching relevant passages: "</code>. This signals the transformer that the text represents an information need rather than an informational passage.</li>
  <li><strong>Local & Free:</strong> Runs CPU-optimized on disk, eliminating per-token embedding API costs.</li>
</ul>

<!-- SECTION 3 -->
<h1>3. Ingestion, Chunking & ChromaDB HNSW Indexing</h1>

<h2>Recursive Character Chunking</h2>
<ul>
  <li><strong>Chunk Size:</strong> $500$ to $800$ characters (capturing 1–2 coherent paragraphs or a discrete Python function).</li>
  <li><strong>Chunk Overlap:</strong> $50$ to $100$ characters. Overlap prevents context loss across split boundaries.</li>
  <li><strong>Structured Metadata:</strong> Each chunk retains <code>filepath</code>, <code>source</code> (slack, notion, github), and <code>timestamp</code>.</li>
</ul>

<h2>Hierarchical Navigable Small World (HNSW) Indexing</h2>
<p>
Linear vector scanning ($O(N \cdot d)$) degrades quickly at scale. ChromaDB organizes vectors into a multi-layer geometric skip-graph (HNSW). Search complexity drops to <strong>$O(\log N)$</strong>, completing top-20 candidate retrieval in &lt;5ms across tens of thousands of chunks.
</p>

<!-- SECTION 4 -->
<h1>4. The Two-Stage Retrieval Funnel & Neural Reranking</h1>

<table>
  <thead>
    <tr>
      <th>Stage</th>
      <th>Architecture</th>
      <th>Model</th>
      <th>Attention Type</th>
      <th>Latency</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Stage 1: Retrieval</strong></td>
      <td>Bi-Encoder (ChromaDB)</td>
      <td><code>bge-small-en-v1.5</code></td>
      <td>No Cross-Attention (Independent Vectors)</td>
      <td>~5 ms</td>
    </tr>
    <tr>
      <td><strong>Stage 2: Reranking</strong></td>
      <td>Cross-Encoder</td>
      <td><code>bge-reranker-base</code></td>
      <td>Full Token-to-Token Self-Attention ($O(L^2)$)</td>
      <td>~80 ms</td>
    </tr>
  </tbody>
</table>

<h2>Why Dense Search Alone Fails (The Bi-Encoder Flaw)</h2>
<p>
Bi-encoders embed query and document independently into fixed vectors. They cannot calculate interaction between specific query terms and document tokens. This causes dense search to retrieve topically similar but factually irrelevant documents.
</p>

<h2>The Cross-Encoder Solution: BAAI/bge-reranker-base</h2>
<p>
The reranker processes the concatenated sequence <code>[CLS] Query [SEP] Document [SEP]</code> through 12 transformer layers. Every query token attends directly to every document token, scoring true semantic relevance. The top 5 highest-scoring chunks are delivered to the LLM.
</p>

<!-- SECTION 5 -->
<h1>5. Data Privacy & Compliance Guardrail Engine</h1>

<p>
Enterprise AI systems must guarantee that proprietary secrets, credentials, and Personally Identifiable Information (PII) are never indexed into public vector stores or leaked to external LLM providers.
</p>

<p>
Our system implements a <strong>Dual-Stage Defense-in-Depth Guardrail</strong> in <code>backend/guardrails/pii_redactor.py</code>:
</p>

<h2>1. HuggingFace NER Layer: dslim/bert-base-NER</h2>
<ul>
  <li>Runs locally on CPU (~400MB) using Hugging Face <code>token-classification</code> pipeline.</li>
  <li>Detects Named Entity Recognition tags: <code>PER</code>, <code>B-PER</code>, <code>I-PER</code> (Person names).</li>
  <li>Automatically masks real employee/user names into <code>[REDACTED_NAME]</code>.</li>
</ul>

<h2>2. Regex Secrets & Pattern Redaction Catalog</h2>
<table>
  <thead>
    <tr>
      <th>Category</th>
      <th>Pattern Matching Target</th>
      <th>Redaction Token</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>GitHub Secrets</td>
      <td><code>ghp_[A-Za-z0-9]{36,}</code> / <code>gho_...</code></td>
      <td><code>[REDACTED_GITHUB_TOKEN]</code></td>
    </tr>
    <tr>
      <td>AI Model Keys</td>
      <td><code>sk-[A-Za-z0-9]{32,}</code> (OpenAI / Anthropic)</td>
      <td><code>[REDACTED_API_KEY]</code></td>
    </tr>
    <tr>
      <td>Cloud Credentials</td>
      <td><code>AKIA[0-9A-Z]{16}</code> / AWS Secret Keys</td>
      <td><code>[REDACTED_AWS_SECRET]</code></td>
    </tr>
    <tr>
      <td>Auth & Tokens</td>
      <td>JSON Web Tokens (<code>eyJ...</code>) / Generic Passwords</td>
      <td><code>[REDACTED_JWT]</code></td>
    </tr>
    <tr>
      <td>PII</td>
      <td>RFC 5322 Emails, US Phone Numbers, IPv4 Addresses</td>
      <td><code>[REDACTED_EMAIL]</code> / <code>[REDACTED_IP]</code></td>
    </tr>
  </tbody>
</table>

<h2>Dual Enforcement Hooks: Ingestion & Egress</h2>
<ul>
  <li><strong>Ingestion Hook:</strong> Strips PII and credentials <em>before</em> chunks are embedded and committed to ChromaDB.</li>
  <li><strong>Egress Hook:</strong> Scans LLM-bound prompts <em>before</em> sending payloads over external network boundaries.</li>
</ul>

<!-- SECTION 6 -->
<h1>6. The 6 Production Differentiators (Setting You Apart)</h1>

<p>
Most portfolio projects show basic chatbots. These 6 advanced features demonstrate mastery of DevOps, FinOps, SRE, and Distributed Systems.
</p>

<h2>Feature 1: Automated LLM Evaluation Harness & CI Regression</h2>
<p>
<strong>Files:</strong> <code>backend/eval/evaluator.py</code>, <code>backend/eval/run_eval.py</code>, <code>.github/workflows/eval.yml</code>
</p>
<ul>
  <li><strong>The Problem:</strong> Junior developers test LLMs by asking 3 random questions. In production, a prompt tweak can quietly break 20% of other queries.</li>
  <li><strong>What Was Built:</strong> A benchmark suite with a <strong>Golden Dataset of 30 enterprise questions</strong> across 5 categories (factual retrieval, cross-system synthesis, code reasoning, negative queries, edge cases). Scores the <strong>RAG Triad</strong>: Context Relevance, Groundedness (Faithfulness), and Answer Relevancy.</li>
  <li><strong>CI Integration:</strong> In GitHub Actions, pull requests automatically run smoke evaluation tests and upload scorecards as build artifacts.</li>
</ul>
<div class="callout pitch">
  <div class="callout-title">Portfolio Presentation Pitch</div>
  "I don't rely on gut feelings to evaluate AI quality. I built an automated evaluation harness with a golden benchmark dataset and CI regression testing that quantifies hallucination and faithfulness before any prompt change merges into production."
</div>

<h2>Feature 2: Dynamic Semantic Tool Retrieval ("RAG for Tools")</h2>
<p>
<strong>File:</strong> <code>backend/agent/tool_retriever.py</code>
</p>
<ul>
  <li><strong>The Problem ("Tool Explosion"):</strong> Shoving 28+ MCP tool schemas into every prompt wastes 10,000+ context tokens per request ($$$ cost and latency) and confuses the model.</li>
  <li><strong>What Was Built:</strong> Applied RAG to tools themselves! Tool descriptions are embedded into vectors. When a user asks a question, <code>ToolRetriever</code> runs a vector search over the tool catalog and dynamically injects only the <strong>Top-8 most relevant tools</strong> for that specific turn.</li>
</ul>
<div class="callout pitch">
  <div class="callout-title">Portfolio Presentation Pitch</div>
  "To scale past dozens of MCP integrations without context bloat or tool confusion, I implemented Dynamic Tool Retrieval—using vector search to semantically inject only the top 8 relevant tool definitions per reasoning turn."
</div>

<h2>Feature 3: Hybrid Database with Cloud-to-Local Fallback</h2>
<p>
<strong>File:</strong> <code>backend/db/session_manager.py</code>
</p>
<ul>
  <li><strong>The Problem:</strong> Cloud database connections (Supabase PostgreSQL over AWS) occasionally blip or drop during network interruptions.</li>
  <li><strong>What Was Built:</strong> Primary connection uses Supabase PostgreSQL with asynchronous connection pooling via <code>asyncpg</code>. If PostgreSQL drops or is unreachable, the session manager automatically degrades to local SQLite (<code>aiosqlite</code>) without throwing a 500 error to the user.</li>
</ul>
<div class="callout pitch">
  <div class="callout-title">Portfolio Presentation Pitch</div>
  "For session persistence, I implemented an asynchronous connection pool with Supabase PostgreSQL, paired with an automatic, zero-downtime fallback to local SQLite so network blips never crash the user experience."
</div>

<h2>Feature 4: Unidirectional SSE Streaming & Nginx Buffer-Bypass</h2>
<p>
<strong>Files:</strong> <code>backend/main.py</code>, <code>frontend/nginx.conf</code>
</p>
<ul>
  <li><strong>The Problem:</strong> LLM generation takes 5–15 seconds. Standard REST hangs the browser. Standard Nginx reverse proxies buffer data, causing all tokens to dump at once at the end.</li>
  <li><strong>What Was Built:</strong> Server-Sent Events (SSE) via <code>StreamingResponse</code> with explicit Nginx directives: <code>proxy_buffering off;</code>, <code>proxy_cache off;</code>, and <code>chunked_transfer_encoding on;</code>. Tokens arrive in &lt;10ms intervals.</li>
</ul>
<div class="callout pitch">
  <div class="callout-title">Portfolio Presentation Pitch</div>
  "Rather than relying on heavy WebSockets or blocking REST calls, I designed a real-time SSE streaming architecture with explicit Nginx buffer-bypassing to push tokens, intermediate reasoning thoughts, and citation cards to the client with sub-10ms delivery."
</div>

<h2>Feature 5: Production Liveness vs. Deep Readiness Probes</h2>
<p>
<strong>File:</strong> <code>backend/main.py:L196-L230</code>
</p>
<ul>
  <li><strong>The Problem:</strong> Container orchestrators (Docker / Kubernetes) need to distinguish whether an app is merely running versus actually ready to serve traffic.</li>
  <li><strong>What Was Built:</strong>
    <ul>
      <li><code>/health</code> (Liveness Probe): Returns HTTP 200 immediately in &lt;1ms if the Python process is alive.</li>
      <li><code>/ready</code> (Deep Readiness Probe): Validates ChromaDB connectivity, PostgreSQL connection pool ping, Hugging Face model cache on disk, and upstream LLM API key readiness.</li>
    </ul>
  </li>
</ul>
<div class="callout pitch">
  <div class="callout-title">Portfolio Presentation Pitch</div>
  "I followed enterprise site reliability (SRE) patterns by decoupling /health liveness checks from deep /ready dependency validation, ensuring the orchestrator only routes traffic when models, vector databases, and connection pools are fully initialized."
</div>

<h2>Feature 6: Asynchronous Ingestion Queue with Cancellation Tokens</h2>
<p>
<strong>File:</strong> <code>backend/tasks/ingestion_worker.py</code>
</p>
<ul>
  <li><strong>The Problem:</strong> Ingesting 50 code files blocks the web server event loop. Accidental submission of huge repos freezes the app or causes out-of-memory crashes.</li>
  <li><strong>What Was Built:</strong> Asynchronous background worker queue returning a <code>task_id</code> in &lt;10ms. Features a thread-safe <strong>7-stage state machine</strong>:
    <div class="formula">
      \text{queued} \longrightarrow \text{cloning} \longrightarrow \text{redacting\_pii} \longrightarrow \text{chunking} \longrightarrow \text{embedding} \longrightarrow \text{indexing} \longrightarrow \text{completed}
    </div>
    Cooperative cancellation via <code>POST /api/v1/ingest/cancel/{task_id}</code> checks tokens between stages and aborts cleanly without corrupting ChromaDB.</li>
</ul>
<div class="callout pitch">
  <div class="callout-title">Portfolio Presentation Pitch</div>
  "To handle heavy repository ingestion without freezing the web event loop, I built an asynchronous worker queue featuring a 7-stage state machine, real-time progress polling, and cooperative cancellation tokens."
</div>

<!-- SECTION 7 -->
<h1>7. Model Context Protocol (MCP) & ReAct Multi-Agent Harness</h1>

<h2>Anthropic's Open MCP Standard</h2>
<p>
Model Context Protocol standardizes AI-to-tool communication over JSON-RPC 2.0. Our system spawns <code>@modelcontextprotocol/server-github</code> via standard I/O (<code>stdio</code>) subprocesses. Tools, schemas, and parameter requirements are discovered dynamically at runtime via <code>list_tools()</code>.
</p>

<h2>The ReAct Reasoning Loop</h2>
<p>
The agent executes an iterative <strong>Thought &rarr; Action &rarr; Observation &rarr; Synthesis</strong> cycle. When an action is required, it dynamically selects the appropriate MCP tool or RAG retrieval function.
</p>

<h2>Human-in-the-Loop (HITL) Safety Gate</h2>
<p>
All write operations (<code>create_issue</code>, <code>create_pull_request</code>, <code>create_or_update_file</code>) are classified as state-mutating. The agent automatically halts execution, emits an SSE authorization event, and waits on an <code>asyncio.Event</code> until an operator clicks Approve in the web UI modal.
</p>

<!-- SECTION 8 -->
<h1>8. Portfolio Presentation Blueprint (6-Slide Masterclass)</h1>

<p>
Use this exact 6-slide structure when presenting this project in technical interviews or portfolio reviews:
</p>

<div class="slide-card">
  <div class="slide-num">Slide 1</div>
  <div class="slide-title">System Architecture & Problem Framing</div>
  <p><strong>Core Narrative:</strong> Enterprise knowledge is fragmented across repos, wikis, and chats. Direct LLM querying produces hallucinations and context blindness.</p>
  <p><strong>Visual:</strong> End-to-end architecture diagram: Nginx SPA &rarr; Semantic Cache &rarr; Multi-Agent Supervisor &rarr; Two-Stage Neural RAG &rarr; MCP Subprocesses.</p>
</div>

<div class="slide-card">
  <div class="slide-num">Slide 2</div>
  <div class="slide-title">Two-Stage Neural RAG Pipeline</div>
  <p><strong>Core Narrative:</strong> Why vector search alone fails in production. Dense Bi-Encoder (BGE-Small) retrieves Top 20 candidates in 5ms; Cross-Encoder (BGE-Reranker) scores token-to-token cross-attention to isolate Top 5 high-accuracy chunks.</p>
  <p><strong>Visual:</strong> Side-by-side comparison of Bi-Encoder vs Cross-Encoder attention matrices.</p>
</div>

<div class="slide-card">
  <div class="slide-num">Slide 3</div>
  <div class="slide-title">Multi-Agent Orchestration & Model Context Protocol (MCP)</div>
  <p><strong>Core Narrative:</strong> Moving from simple prompt-response to autonomous action. Standardized tool execution over JSON-RPC 2.0 with dynamic tool retrieval and deterministic Human-in-the-Loop (HITL) approval gates.</p>
  <p><strong>Visual:</strong> ReAct execution trace showing tool discovery, thought reasoning, and the HITL modal authorization flow.</p>
</div>

<div class="slide-card">
  <div class="slide-num">Slide 4</div>
  <div class="slide-title">Defense-in-Depth Guardrails & Privacy Compliance</div>
  <p><strong>Core Narrative:</strong> Guaranteeing enterprise data protection. Ingestion and egress sanitization using local BERT NER (dslim/bert-base-NER) for person names and regex catalogs for API tokens, AWS keys, and emails.</p>
  <p><strong>Visual:</strong> Before & after redaction diff showing raw code with credentials masked into audit-safe tokens.</p>
</div>

<div class="slide-card">
  <div class="slide-num">Slide 5</div>
  <div class="slide-title">Reliability Engineering & FinOps Subsystems</div>
  <p><strong>Core Narrative:</strong> Building for high availability and low operating costs. Semantic caching (&ge;0.92 cosine similarity &rarr; 30ms latency, $0.00 cost), hybrid Supabase PostgreSQL to SQLite fallback, and decoupled /health vs /ready probes.</p>
  <p><strong>Visual:</strong> Latency and cost waterfall charts showing 98% savings on cached queries.</p>
</div>

<div class="slide-card">
  <div class="slide-num">Slide 6</div>
  <div class="slide-title">Quality Assurance & Automated CI/CD Regression</div>
  <p><strong>Core Narrative:</strong> Moving beyond subjective testing. Continuous evaluation using a 30-question Golden Dataset measuring Context Relevance, Groundedness, and Answer Relevance in GitHub Actions.</p>
  <p><strong>Visual:</strong> Real CI scorecard artifact blocking a PR when groundedness drops below 0.85.</p>
</div>

<!-- SECTION 9 -->
<h1>9. Senior AI Engineer Mental Models</h1>

<ol>
  <li><strong>Vector Distance &ne; Factual Truth:</strong> Embeddings measure semantic proximity, not factual accuracy. Always pair vector search with a Cross-Encoder reranker or metadata filter for mission-critical retrieval.</li>
  <li><strong>RAG for Tools Beats Prompt Bloat:</strong> When managing dozens of tools, treat tool descriptions as documents and use vector search to retrieve only the relevant tools per step.</li>
  <li><strong>Deterministic Scaffolding Around Probabilistic Models:</strong> The engineering value is not in calling the LLM; it is in building strict schemas (Pydantic), state machines, fallback databases, and automated regression scorecards.</li>
  <li><strong>Decouple State from Containers:</strong> Keep model weights and vector indices in named persistent volumes to maintain fast, reproducible CI/CD pipelines without multi-gigabyte build bloat.</li>
</ol>

<div class="callout tip">
  <div class="callout-title">Summary</div>
  You have architected and deployed a complete, production-grade enterprise platform. It demonstrates mastery across the full spectrum of modern AI Engineering: RAG, MCP, Multi-Agent loops, Privacy Guardrails, SRE Probes, FinOps Caching, and Continuous Automated Evaluation.
</div>

</body>
</html>
"""

def generate_pdf():
    print(f"[*] Writing expanded HTML documentation to: {HTML_OUT}")
    with open(HTML_OUT, "w", encoding="utf-8") as f:
        f.write(HTML_CONTENT)

    edge_path = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    if not os.path.exists(edge_path):
        edge_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

    if not os.path.exists(edge_path):
        print("[-] Error: Neither Edge nor Chrome found on system.")
        sys.exit(1)

    print(f"[*] Rendering publication-grade PDF using: {edge_path}")
    
    cmd = [
        edge_path,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_OUT_1}",
        f"file:///{str(HTML_OUT).replace(os.sep, '/')}"
    ]
    
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and PDF_OUT_1.exists():
        print(f"[+] Success! Primary PDF generated at: {PDF_OUT_1}")
        
        import shutil
        shutil.copyfile(PDF_OUT_1, PDF_OUT_2)
        print(f"[+] Success! Duplicate PDF saved at root: {PDF_OUT_2}")
        
        size_kb = os.path.getsize(PDF_OUT_1) / 1024
        print(f"[+] File Size: {size_kb:.2f} KB")
    else:
        print(f"[-] Rendering failed: {res.stderr}")
        sys.exit(1)

if __name__ == "__main__":
    generate_pdf()
