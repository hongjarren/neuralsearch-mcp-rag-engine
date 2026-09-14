import React, { useState } from "react";
import { useAgentStream } from "../hooks/useAgentStream";
import { AgentMonologue } from "./AgentMonologue";
import { ActionApprovalCard } from "./ActionApprovalCard";

export const AgentChatView: React.FC = () => {
  const [inputQuery, setInputQuery] = useState("");
  const {
    steps,
    content,
    citations,
    hitlRequest,
    telemetry,
    isStreaming,
    error,
    submitQuery,
    handleHITLDecision,
  } = useAgentStream();

  const handleSearch = (e: React.FormEvent) => {
    e.preventDefault();
    if (!inputQuery.trim() || isStreaming) return;
    submitQuery(inputQuery);
  };

  return (
    <div className="flex flex-col h-screen max-w-4xl mx-auto px-4 py-6 text-zinc-100 font-sans">
      {/* Messages / Execution Workspace */}
      <div className="flex-1 overflow-y-auto space-y-4 mb-4 pr-1">
        {/* Collapsible Glass Box Trace */}
        <AgentMonologue steps={steps} isStreaming={isStreaming} />

        {/* Human Authorization Gate (MCP Write Action) */}
        <ActionApprovalCard request={hitlRequest} onDecision={handleHITLDecision} />

        {/* Synthesized Output Bubble */}
        {content && (
          <div className="p-4 rounded-md border border-zinc-800 bg-[#121215] text-zinc-200 shadow-lg">
            <div className="flex items-center justify-between mb-2">
              <div className="text-[11px] font-semibold text-zinc-400 uppercase tracking-wider">
                Synthesized Findings
              </div>
              {telemetry && (
                <div className="flex items-center gap-2 text-[10px] font-mono text-zinc-400">
                  <span className="px-1.5 py-0.5 rounded bg-zinc-900 border border-zinc-800 text-zinc-300">
                    ID: {telemetry.trace_id}
                  </span>
                  <span className="px-1.5 py-0.5 rounded bg-emerald-950/60 border border-emerald-800/80 text-emerald-400 font-semibold">
                    ${telemetry.estimated_cost_usd.toFixed(5)}
                  </span>
                  <span className="px-1.5 py-0.5 rounded bg-sky-950/60 border border-sky-800/80 text-sky-300">
                    {telemetry.total_tokens.toLocaleString()} tok
                  </span>
                  <span className="px-1.5 py-0.5 rounded bg-zinc-900 border border-zinc-800 text-zinc-300">
                    {telemetry.duration_ms.toFixed(0)}ms
                  </span>
                  {telemetry.failover_count > 0 && (
                    <span className="px-1.5 py-0.5 rounded bg-amber-950/80 border border-amber-700 text-amber-300">
                      ⚡ {telemetry.failover_count} failover
                    </span>
                  )}
                </div>
              )}
            </div>
            <div className="prose prose-invert prose-sm max-w-none whitespace-pre-wrap leading-relaxed">
              {content}
            </div>

            {/* Citations Footer */}
            {citations.length > 0 && (
              <div className="mt-4 pt-3 border-t border-zinc-800/80 flex flex-wrap gap-2">
                {citations.map((c) => (
                  <span
                    key={c.n}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-zinc-900 border border-zinc-800 text-[11px] text-zinc-300"
                  >
                    <span className="text-sky-400 font-bold">[{c.n}]</span>
                    <span>{c.label}</span>
                  </span>
                ))}
              </div>
            )}
          </div>
        )}

        {error && (
          <div className="p-3 rounded bg-rose-950/40 border border-rose-800 text-rose-300 text-xs">
            {error}
          </div>
        )}
      </div>

      {/* Input Query Bar */}
      <form onSubmit={handleSearch} className="flex gap-2">
        <input
          type="text"
          value={inputQuery}
          onChange={(e) => setInputQuery(e.target.value)}
          placeholder="Ask internal docs, check live PRs (#104), or create Jira tickets..."
          className="flex-1 bg-zinc-900 border border-zinc-800 rounded px-3.5 py-2 text-sm text-zinc-100 placeholder-zinc-500 focus:outline-none focus:border-sky-500 transition-colors"
        />
        <button
          type="submit"
          disabled={isStreaming || !inputQuery.trim()}
          className="px-4 py-2 bg-sky-500 hover:bg-sky-400 text-white rounded text-sm font-medium disabled:opacity-50 transition-colors"
        >
          {isStreaming ? "Thinking..." : "Execute"}
        </button>
      </form>
    </div>
  );
};

export default AgentChatView;
