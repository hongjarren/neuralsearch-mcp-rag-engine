import { useState, useCallback, useRef } from "react";

export type SSEEventType =
  | "agent_start"
  | "thought"
  | "tool_call"
  | "tool_result"
  | "tool_error"
  | "hitl_request"
  | "action_approved"
  | "action_rejected"
  | "content"
  | "citations"
  | "telemetry"
  | "done"
  | "error";

export interface TelemetryData {
  trace_id: string;
  session_id?: string;
  duration_ms: number;
  total_tokens: number;
  prompt_tokens: number;
  completion_tokens: number;
  estimated_cost_usd: number;
  models_used: string[];
  failover_count: number;
}

export interface AgentStep {
  id: string;
  type: "thought" | "tool_call" | "tool_result" | "tool_error" | "action_approved" | "action_rejected";
  content?: string;
  tool?: string;
  arguments?: Record<string, any>;
  data?: any;
  summary?: string;
  error?: string;
  message?: string;
  hint?: string;
  timestamp: number;
}

export interface HITLRequest {
  action_id: string;
  tool: string;
  payload: Record<string, any>;
  prompt: string;
  status: "pending" | "approved" | "rejected";
}

export interface SourceCitation {
  n: number;
  type: "slack" | "notion" | "github" | string;
  label: string;
  title: string;
}

export interface UseAgentStreamReturn {
  steps: AgentStep[];
  content: string;
  citations: SourceCitation[];
  hitlRequest: HITLRequest | null;
  telemetry: TelemetryData | null;
  isStreaming: boolean;
  error: string | null;
  submitQuery: (query: string, filters?: { source?: string; timeframe?: string }) => Promise<void>;
  handleHITLDecision: (approved: boolean) => Promise<void>;
  reset: () => void;
}

export function useAgentStream(apiBaseUrl = "http://127.0.0.1:8000"): UseAgentStreamReturn {
  const [steps, setSteps] = useState<AgentStep[]>([]);
  const [content, setContent] = useState<string>("");
  const [citations, setCitations] = useState<SourceCitation[]>([]);
  const [hitlRequest, setHitlRequest] = useState<HITLRequest | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryData | null>(null);
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);

  const reset = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    setSteps([]);
    setContent("");
    setCitations([]);
    setHitlRequest(null);
    setTelemetry(null);
    setIsStreaming(false);
    setError(null);
  }, []);

  /**
   * Callback to resolve Human-in-the-Loop gates.
   * Sends POST /api/agent/action to unpause the backend ReAct loop.
   */
  const handleHITLDecision = useCallback(
    async (approved: boolean) => {
      if (!hitlRequest || hitlRequest.status !== "pending") return;

      // Optimistically update card UI
      setHitlRequest((prev) =>
        prev ? { ...prev, status: approved ? "approved" : "rejected" } : null
      );

      try {
        const res = await fetch(`${apiBaseUrl}/api/agent/action`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            action_id: hitlRequest.action_id,
            approved,
            user: "Security Operator",
          }),
        });

        if (!res.ok) {
          throw new Error(`Failed to unpause agent: HTTP ${res.status}`);
        }
      } catch (err: any) {
        setError(err.message || "Failed to dispatch authorization decision");
      }
    },
    [apiBaseUrl, hitlRequest]
  );

  const submitQuery = useCallback(
    async (query: string, filters?: { source?: string; timeframe?: string }) => {
      reset();
      setIsStreaming(true);

      abortControllerRef.current = new AbortController();

      try {
        const response = await fetch(`${apiBaseUrl}/api/chat`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Accept: "text/event-stream",
          },
          body: JSON.stringify({
            query,
            source_filter: filters?.source || null,
            date_filter: filters?.timeframe || null,
            stream: true,
          }),
          signal: abortControllerRef.current.signal,
        });

        if (!response.ok) {
          throw new Error(`Server returned HTTP ${response.status}`);
        }

        const reader = response.body?.getReader();
        if (!reader) throw new Error("No readable stream received from server");

        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const blocks = buffer.split("\n\n");
          buffer = blocks.pop() || "";

          for (const block of blocks) {
            let line = block.trim();
            if (!line) continue;

            // Strip redundant SSE prefixes
            while (line.startsWith("data:")) {
              line = line.slice(5).trim();
            }
            if (!line) continue;

            try {
              const event = JSON.parse(line);

              switch (event.type) {
                case "thought":
                  setSteps((prev) => [
                    ...prev,
                    {
                      id: `thought_${Date.now()}_${Math.random()}`,
                      type: "thought",
                      content: event.content,
                      timestamp: Date.now(),
                    },
                  ]);
                  break;

                case "tool_call":
                case "action":
                  setSteps((prev) => [
                    ...prev,
                    {
                      id: `call_${Date.now()}_${Math.random()}`,
                      type: "tool_call",
                      tool: event.tool,
                      arguments: event.tool_input || event.arguments || event.payload,
                      timestamp: Date.now(),
                    },
                  ]);
                  break;

                case "hitl_request":
                case "approval_required":
                  setHitlRequest({
                    action_id: event.action_id,
                    tool: event.tool,
                    payload: event.tool_input || event.payload || event.arguments,
                    prompt: event.prompt || `Authorize external call to ${event.tool}`,
                    status: "pending",
                  });
                  break;

                case "action_approved":
                  setSteps((prev) => [
                    ...prev,
                    {
                      id: `appr_${Date.now()}`,
                      type: "action_approved",
                      content: event.message || "Action approved by operator.",
                      timestamp: Date.now(),
                    },
                  ]);
                  break;

                case "action_rejected":
                  setSteps((prev) => [
                    ...prev,
                    {
                      id: `rej_${Date.now()}`,
                      type: "action_rejected",
                      content: event.message || "Action rejected by operator.",
                      timestamp: Date.now(),
                    },
                  ]);
                  break;

                case "tool_result":
                case "observation":
                  setSteps((prev) => [
                    ...prev,
                    {
                      id: `res_${Date.now()}_${Math.random()}`,
                      type: "tool_result",
                      tool: event.tool,
                      summary: event.summary,
                      data: event.data,
                      timestamp: Date.now(),
                    },
                  ]);
                  break;

                case "tool_error":
                  setSteps((prev) => [
                    ...prev,
                    {
                      id: `err_${Date.now()}_${Math.random()}`,
                      type: "tool_error",
                      tool: event.tool,
                      error: event.error,
                      message: event.message,
                      hint: event.hint,
                      summary: event.message || `Error executing ${event.tool || "tool"}`,
                      timestamp: Date.now(),
                    },
                  ]);
                  break;

                case "citations":
                  if (Array.isArray(event.sources)) {
                    setCitations(event.sources);
                  }
                  break;

                case "content":
                case "llm_token":
                  const token = event.content || event.token || "";
                  setContent((prev) => prev + token);
                  break;

                case "llm_done":
                  if (event.full_response) {
                    setContent(event.full_response);
                  }
                  break;

                case "telemetry":
                  const telData = event.data || event;
                  setTelemetry({
                    trace_id: telData.trace_id,
                    session_id: telData.session_id,
                    duration_ms: telData.duration_ms,
                    total_tokens: telData.total_tokens,
                    prompt_tokens: telData.prompt_tokens,
                    completion_tokens: telData.completion_tokens,
                    estimated_cost_usd: telData.estimated_cost_usd,
                    models_used: telData.models_used || [],
                    failover_count: telData.failover_count || 0,
                  });
                  break;

                case "done":
                  setIsStreaming(false);
                  break;
              }
            } catch (err) {
              console.warn("Malformed SSE payload ignored:", line, err);
            }
          }
        }
      } catch (err: any) {
        if (err.name !== "AbortError") {
          setError(err.message || "Stream connection failed");
        }
      } finally {
        setIsStreaming(false);
      }
    },
    [apiBaseUrl, reset]
  );

  return {
    steps,
    content,
    citations,
    hitlRequest,
    telemetry,
    isStreaming,
    error,
    submitQuery,
    handleHITLDecision,
    reset,
  };
}
