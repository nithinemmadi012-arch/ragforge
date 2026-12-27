import { useCallback, useRef, useState } from "react";
import { streamQuery } from "../api/sse";
import type { Answer, QueryOptions, ScoredChunk } from "../api/types";

export type StreamPhase = "idle" | "retrieving" | "generating" | "done" | "error";

export interface QueryStreamState {
  phase: StreamPhase;
  retrieved: ScoredChunk[];
  contexts: ScoredChunk[];
  text: string;
  answer: Answer | null;
  error: string | null;
}

const initial: QueryStreamState = { phase: "idle", retrieved: [], contexts: [], text: "", answer: null, error: null };

/** Runs a streamed query and exposes its progressive state to the UI. */
export function useQueryStream() {
  const [state, setState] = useState<QueryStreamState>(initial);
  const abortRef = useRef<AbortController | null>(null);

  const run = useCallback(async (collectionId: string, question: string, options: QueryOptions) => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setState({ ...initial, phase: "retrieving" });
    await streamQuery(
      collectionId,
      question,
      options,
      {
        onRetrieved: (retrieved) => setState((s) => ({ ...s, retrieved })),
        onReranked: (contexts) => setState((s) => ({ ...s, contexts, phase: options.llm ? "generating" : s.phase })),
        onToken: (t) => setState((s) => ({ ...s, text: s.text + t })),
        onDone: (answer) => setState((s) => ({ ...s, answer, phase: "done", text: answer.answer ?? s.text })),
        onError: (error) => setState((s) => ({ ...s, error, phase: "error" })),
      },
      controller.signal,
    );
    // The body ended without a "done" or "error" event (proxy cut, server restart)
    if (!controller.signal.aborted) {
      setState((s) =>
        s.phase === "retrieving" || s.phase === "generating"
          ? { ...s, phase: "error", error: "The connection closed before the answer finished. Try again." }
          : s,
      );
    }
  }, []);

  const stop = useCallback(() => {
    abortRef.current?.abort();
    setState((s) => ({ ...s, phase: s.phase === "done" ? "done" : "idle" }));
  }, []);

  const reset = useCallback(() => setState(initial), []);

  return { state, run, stop, reset };
}
