import React, { useState } from "react";
import { HITLRequest } from "../hooks/useAgentStream";

interface ActionApprovalCardProps {
  request: HITLRequest | null;
  onDecision: (approved: boolean) => Promise<void>;
}

export const ActionApprovalCard: React.FC<ActionApprovalCardProps> = ({
  request,
  onDecision,
}) => {
  const [submitting, setSubmitting] = useState<boolean>(false);

  if (!request) return null;

  const handleAction = async (approved: boolean) => {
    setSubmitting(true);
    try {
      await onDecision(approved);
    } finally {
      setSubmitting(false);
    }
  };

  const isResolved = request.status !== "pending";

  return (
    <div className="w-full my-3 p-4 rounded-md border border-amber-500/40 bg-amber-500/5 font-sans transition-all">
      {/* Header bar */}
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-2 text-amber-400 font-semibold text-xs tracking-wide">
          <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M12 15v2m-6 4h12a2 2 0 002-2v-6a2 2 0 00-2-2H6a2 2 0 00-2 2v6a2 2 0 002 2zm10-10V7a4 4 0 00-8 0v4h8z"
            />
          </svg>
          <span>HUMAN AUTHORIZATION GATE (MCP WRITE ACTION)</span>
        </div>
        <span className="text-[10px] uppercase font-mono px-2 py-0.5 rounded bg-zinc-800 text-zinc-400">
          ID: {request.action_id}
        </span>
      </div>

      {/* Description */}
      <p className="text-zinc-300 text-xs mb-3">
        The agent has paused execution to request permission before dispatching external write call to{" "}
        <code className="px-1.5 py-0.5 rounded bg-zinc-900 border border-zinc-700 text-sky-400 font-mono text-[11px]">
          {request.tool}
        </code>
        .
      </p>

      {/* Payload Parameters */}
      <div className="p-2.5 rounded bg-zinc-950 border border-zinc-800 font-mono text-[11px] text-zinc-200 space-y-1 mb-3">
        {Object.entries(request.payload || {}).map(([key, val]) => (
          <div key={key} className="flex items-start gap-2">
            <span className="text-zinc-500 min-w-[90px] font-medium">{key}:</span>
            <span className="text-zinc-200 break-words flex-1">
              {typeof val === "object" ? JSON.stringify(val) : String(val)}
            </span>
          </div>
        ))}
      </div>

      {/* Action Buttons & Resolution States */}
      {isResolved ? (
        <div className="flex items-center gap-2 text-xs font-medium">
          {request.status === "approved" ? (
            <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded bg-emerald-950/60 border border-emerald-700/50 text-emerald-400">
              <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M5 13l4 4L19 7" />
              </svg>
              Authorized by Operator — Executed via MCP
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded bg-rose-950/60 border border-rose-700/50 text-rose-400">
              <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M6 18L18 6M6 6l12 12" />
              </svg>
              Rejected by Operator — Action Aborted
            </span>
          )}
        </div>
      ) : (
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={submitting}
            onClick={() => handleAction(true)}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded bg-sky-500 hover:bg-sky-400 text-white font-medium text-xs transition-colors disabled:opacity-50 shadow-sm"
          >
            <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M5 13l4 4L19 7" />
            </svg>
            Approve Action
          </button>
          <button
            type="button"
            disabled={submitting}
            onClick={() => handleAction(false)}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded bg-zinc-800 hover:bg-zinc-700 border border-zinc-700 text-zinc-300 font-medium text-xs transition-colors disabled:opacity-50"
          >
            <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M6 18L18 6M6 6l12 12" />
            </svg>
            Reject
          </button>
        </div>
      )}
    </div>
  );
};
