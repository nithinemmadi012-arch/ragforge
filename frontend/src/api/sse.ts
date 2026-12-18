import { API_BASE, ApiError } from "./client";
import type { Answer, Job, QueryOptions, ScoredChunk } from "./types";

export interface SSEMessage {
  event: string;
  data: string;
}

/**
 * Incremental Server-Sent Events parser. EventSource only supports GET, but
 * the query stream is a POST, so we read the fetch body ourselves and split
 * it into events on blank lines (the SSE framing rule).
 */
export async function* readSSE(response: Response, signal?: AbortSignal): AsyncGenerator<SSEMessage> {
  if (!response.body) return;
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (true) {
      if (signal?.aborted) return;
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value.replace(/\r\n/g, "\n");
      let boundary: number;
      while ((boundary = buffer.indexOf("\n\n")) >= 0) {
        const raw = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        let event = "message";
        const data: string[] = [];
        for (const line of raw.split("\n")) {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
        }
        if (data.length) yield { event, data: data.join("\n") };
      }
    }
  } finally {
    reader.releaseLock();
  }
}

export interface QueryStreamHandlers {
  onRetrieved?: (chunks: ScoredChunk[]) => void;
  onReranked?: (chunks: ScoredChunk[]) => void;
  onToken?: (text: string) => void;
  onDone?: (answer: Answer) => void;
  onError?: (message: string) => void;
}

/** POST a question and dispatch the streamed events to the handlers. */
export async function streamQuery(
  collectionId: string,
  question: string,
  options: QueryOptions,
  handlers: QueryStreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/collections/${collectionId}/query/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, ...options }),
      signal,
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") return;
    handlers.onError?.("Cannot reach the RAGForge API. Is the backend running?");
    return;
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({ error: "HttpError", message: response.statusText }));
    handlers.onError?.(new ApiError(response.status, body).detail);
    return;
  }
  try {
    for await (const msg of readSSE(response, signal)) {
      const payload = JSON.parse(msg.data);
      switch (msg.event) {
        case "retrieved":
          handlers.onRetrieved?.(payload);
          break;
        case "reranked":
          handlers.onReranked?.(payload);
          break;
        case "token":
          handlers.onToken?.(payload.text);
          break;
        case "done":
          handlers.onDone?.(payload);
          break;
        case "error":
          handlers.onError?.(payload.message);
          break;
      }
    }
  } catch (err) {
    if ((err as Error).name !== "AbortError") handlers.onError?.(String(err));
  }
}

/** Subscribe to a job's progress (GET SSE, so the native EventSource works). */
export function watchJob(jobId: string, onUpdate: (job: Job) => void): () => void {
  const source = new EventSource(`${API_BASE}/jobs/${jobId}/events`);
  source.addEventListener("job", (e) => {
    const job = JSON.parse((e as MessageEvent).data) as Job;
    onUpdate(job);
    if (job.status === "succeeded" || job.status === "failed") source.close();
  });
  source.onerror = () => source.close();
  return () => source.close();
}
