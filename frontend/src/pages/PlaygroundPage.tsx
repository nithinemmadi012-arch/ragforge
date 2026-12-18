import clsx from "clsx";
import { Send, Square, Sparkles } from "lucide-react";
import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import { Link, useSearchParams } from "react-router-dom";
import { useCollections } from "../api/hooks";
import type { QueryOptions, ScoredChunk } from "../api/types";
import { DEFAULT_OPTIONS, QueryOptionsPanel } from "../components/QueryOptionsPanel";
import { SourceCard, TimingBar } from "../components/results";
import { Button, Card, Empty, ErrorBox } from "../components/ui";
import { useQueryStream, type QueryStreamState } from "../hooks/useQueryStream";
import { PageHeader } from "./CollectionsPage";

export function PlaygroundPage() {
  const { data: collections } = useCollections();
  const [params, setParams] = useSearchParams();
  const collectionId = params.get("collection") ?? collections?.[0]?.id ?? "";
  const [options, setOptions] = useState<QueryOptions>(DEFAULT_OPTIONS);
  const [question, setQuestion] = useState("");
  const { state, run, stop } = useQueryStream();
  const busy = state.phase === "retrieving" || state.phase === "generating";

  useEffect(() => {
    if (!params.get("collection") && collections?.[0]) setParams({ collection: collections[0].id }, { replace: true });
  }, [collections, params, setParams]);

  if (collections && collections.length === 0) {
    return (
      <Empty title="No collections to query">
        <Link to="/" className="text-indigo-600 hover:underline">Create a collection</Link> and upload a document first.
      </Empty>
    );
  }

  const ask = () => question.trim() && collectionId && run(collectionId, question.trim(), options);

  return (
    <div className="space-y-6">
      <PageHeader title="Playground" subtitle="Ask questions and watch each stage: retrieval, reranking, then a streamed, cited answer." />
      <div className="grid gap-6 lg:grid-cols-[320px_1fr]">
        <aside className="space-y-4">
          <Card title="Collection">
            <select className="input" value={collectionId} onChange={(e) => setParams({ collection: e.target.value })}>
              {collections?.map((c) => (
                <option key={c.id} value={c.id}>{c.name} ({c.chunk_count} chunks)</option>
              ))}
            </select>
          </Card>
          <Card title="Query pipeline">
            <QueryOptionsPanel value={options} onChange={setOptions} disabled={busy} />
          </Card>
        </aside>
        <div className="space-y-4">
          <div className="flex gap-2">
            <textarea
              className="input min-h-[52px] resize-y"
              rows={2}
              placeholder="e.g. What is the total amount due and who is the seller?"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); } }}
            />
            {busy ? (
              <Button variant="secondary" onClick={stop}><Square className="h-4 w-4" /> Stop</Button>
            ) : (
              <Button onClick={ask} disabled={!question.trim() || !collectionId}><Send className="h-4 w-4" /> Ask</Button>
            )}
          </div>
          <AnswerView state={state} />
        </div>
      </div>
    </div>
  );
}

/** Answer + sources for one streamed query (reused by the Compare page). */
export function AnswerView({ state, compact }: { state: QueryStreamState; compact?: boolean }) {
  const [tab, setTab] = useState<"contexts" | "retrieved">("contexts");
  if (state.phase === "idle") {
    return <Empty icon={<Sparkles className="h-8 w-8" />} title="Ask something about your documents" />;
  }
  const sources: ScoredChunk[] = tab === "contexts" ? state.contexts : state.retrieved;
  const reranked = state.answer ? state.answer.options.reranker.name !== "none" : false;

  return (
    <div className="space-y-4">
      <ErrorBox error={state.error} />
      {(state.text || state.phase === "generating") && (
        <Card title="Answer">
          <div className={clsx("prose-answer text-[15px] text-slate-800", state.phase === "generating" && "cursor-blink")}>
            <ReactMarkdown>{state.text || " "}</ReactMarkdown>
          </div>
        </Card>
      )}
      {state.phase === "retrieving" && !state.retrieved.length && <p className="text-sm text-slate-500">Retrieving...</p>}
      {state.answer && <TimingBar timings={state.answer.timings_ms} />}
      {(state.contexts.length > 0 || state.retrieved.length > 0) && (
        <div>
          <div className="mb-2 flex items-center gap-1 border-b border-slate-200">
            <TabButton active={tab === "contexts"} onClick={() => setTab("contexts")}>
              Sources sent to LLM ({state.contexts.length})
            </TabButton>
            <TabButton active={tab === "retrieved"} onClick={() => setTab("retrieved")}>
              Retrieved before rerank ({state.retrieved.length})
            </TabButton>
          </div>
          <div className={clsx("grid gap-2", !compact && "xl:grid-cols-2")}>
            {sources.map((item, i) => (
              <SourceCard key={`${tab}-${item.chunk.id}`} item={item} position={i + 1} showShift={tab === "contexts" && reranked} />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function TabButton({ active, onClick, children }: { active: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      onClick={onClick}
      className={clsx(
        "-mb-px border-b-2 px-3 py-2 text-sm font-medium",
        active ? "border-indigo-600 text-indigo-700" : "border-transparent text-slate-500 hover:text-slate-800",
      )}
    >
      {children}
    </button>
  );
}
