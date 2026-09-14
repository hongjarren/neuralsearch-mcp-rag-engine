import React, { useState } from "react";
import { AgentStep } from "../hooks/useAgentStream";

interface AgentMonologueProps {
  steps: AgentStep[];
  isStreaming: boolean;
}

export const AgentMonologue: React.FC<AgentMonologueProps> = ({ steps, isStreaming }) => {
  const [isOpen, setIsOpen] = useState<boolean>(true);

  if (steps.length === 0 && !isStreaming) return null;

  return (
    <div className="w-full border border-zinc-800 bg-[#0c0c0e] rounded-md overflow-hidden mb-3 font-mono text-xs shadow-sm">
      {/* Terminal Accordion Header */}
      <div
        role="button"
        tabIndex={0}
        onClick={() => setIsOpen(!isOpen)}
        className="flex items-center justify-between px-3.5 py-2 bg-zinc-900/60 border-b border-zinc-800 cursor-pointer select-none hover:bg-zinc-900 transition-colors"
      >
        <div className="flex items-center gap-2.5">
          {isStreaming ? (
            <span className="relative flex h-2 w-2">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-sky-400 opacity-75"></span>
              <span className="relative inline-flex rounded-full h-2 w-2 bg-sky-500"></span>
            </span>
          ) : (
            <span className="h-2 w-2 rounded-full bg-emerald-500"></span>
          )}
          <span className="font-semibold tracking-wider uppercase text-[11px] text-zinc-200">
            ReAct Agent Trace
          </span>
          <span className="bg-zinc-800 text-zinc-400 px-1.5 py-0.5 rounded text-[10px]">
            {steps.length} {steps.length === 1 ? "step" : "steps"}
          </span>
        </div>

        <button
          type="button"
          aria-label="Toggle agent execution trace"
          className="flex items-center gap-1.5 text-zinc-400 hover:text-zinc-200 transition-colors text-[11px]"
        >
          <span>{isOpen ? "Hide trace" : "Show trace"}</span>
          <svg
            className={`w-3 h-3 transform transition-transform duration-200 ${isOpen ? "" : "-rotate-90"}`}
            fill="none"
            stroke="currentColor"
            viewBox="0 0 24 24"
          >
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M19 9l-7 7-7-7" />
          </svg>
        </button>
      </div>

      {/* Terminal Step Sequence */}
      {isOpen && (
        <div className="p-3.5 space-y-3 max-h-72 overflow-y-auto bg-black/40 text-zinc-300">
          {steps.map((step) => {
            switch (step.type) {
              case "thought":
                return (
                  <div key={step.id} className="flex flex-col gap-1 text-[11.5px]">
                    <div className="flex items-center gap-2">
                      <span className="px-1.5 py-0.5 rounded bg-sky-950/80 text-sky-400 border border-sky-800/40 text-[10px] font-bold">
                        THOUGHT
                      </span>
                    </div>
                    <p className="text-zinc-300 leading-relaxed pl-1">{step.content}</p>
                  </div>
                );

              case "tool_call":
                return (
                  <div key={step.id} className="flex flex-col gap-1 text-[11.5px]">
                    <div className="flex items-center gap-2">
                      <span className="px-1.5 py-0.5 rounded bg-amber-950/80 text-amber-400 border border-amber-800/40 text-[10px] font-bold">
                        ACTION: {step.tool}
                      </span>
                    </div>
                    <pre className="p-2 rounded bg-zinc-950 border border-zinc-800/80 text-zinc-300 overflow-x-auto text-[11px] leading-snug">
                      {JSON.stringify(step.arguments, null, 2)}
                    </pre>
                  </div>
                );

              case "tool_result":
                return (
                  <div key={step.id} className="flex flex-col gap-1 text-[11.5px]">
                    <div className="flex items-center gap-2">
                      <span className="px-1.5 py-0.5 rounded bg-emerald-950/80 text-emerald-400 border border-emerald-800/40 text-[10px] font-bold">
                        OBSERVATION
                      </span>
                      <span className="text-[10px] text-zinc-500">{step.tool}</span>
                    </div>
                    <p className="text-zinc-300 pl-1">{step.summary || "Step completed successfully."}</p>
                  </div>
                );

              case "action_approved":
                return (
                  <div key={step.id} className="text-emerald-400 text-[11px] font-medium pl-1">
                    ✓ {step.content}
                  </div>
                );

              case "action_rejected":
                return (
                  <div key={step.id} className="text-rose-400 text-[11px] font-medium pl-1">
                    ✕ {step.content}
                  </div>
                );

              case "tool_error":
                return (
                  <div key={step.id} className="flex flex-col gap-1 text-[11.5px]">
                    <div className="flex items-center gap-2">
                      <span className="px-1.5 py-0.5 rounded bg-rose-950/80 text-rose-400 border border-rose-800/40 text-[10px] font-bold">
                        TOOL ERROR: {step.tool || "FAILURE"}
                      </span>
                      {step.error && (
                        <span className="text-[10px] text-rose-500 font-mono">({step.error})</span>
                      )}
                    </div>
                    <p className="text-rose-300 pl-1">{step.message || step.summary || "Tool execution failed."}</p>
                    {step.hint && (
                      <p className="text-zinc-500 text-[10.5px] pl-1 italic">{step.hint}</p>
                    )}
                  </div>
                );

              default:
                return null;
            }
          })}

          {isStreaming && (
            <div className="flex items-center gap-2 text-zinc-500 text-[11px] pt-1">
              <span className="inline-block animate-pulse font-bold">_</span>
              <span>Executing ReAct cycle...</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
