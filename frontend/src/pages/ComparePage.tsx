import { GitCompare, Send } from "lucide-react";
import { useState } from "react";
import { useCollections } from "../api/hooks";
import type { QueryOptions } from "../api/types";
import { DEFAULT_OPTIONS, QueryOptionsPanel } from "../components/QueryOptionsPanel";
import { Button, Card, Empty } from "../components/ui";
import { useQueryStream } from "../hooks/useQueryStream";
import { PageHeader } from "./CollectionsPage";
import { AnswerView } from "./PlaygroundPage";

/** Same question, two query pipelines, side by side. */
export function ComparePage() {
  const { data: collections } = useCollections();
  const [collectionId, setCollectionId] = useState("");
  const [question, setQuestion] = useState("");
  const [left, setLeft] = useState<QueryOptions>({ ...DEFAULT_OPTIONS, reranker: { name: "none", params: {} } });
  const [right, setRight] = useState<QueryOptions>({
    ...DEFAULT_OPTIONS,
    reranker: { name: "cross-encoder-minilm", params: {} },
  });
  const a = useQueryStream();
  const b = useQueryStream();
  const target = collectionId || collections?.[0]?.id || "";
  const isBusy = (phase: string) => phase === "retrieving" || phase === "generating";
  const busy = isBusy(a.state.phase) || isBusy(b.state.phase);

  const run = () => {
    if (!question.trim() || !target) return;
    void a.run(target, question.trim(), left);
    void b.run(target, question.trim(), right);
  };

  if (collections && collections.length === 0) {
    return <Empty icon={<GitCompare className="h-8 w-8" />} title="Create a collection first" />;
  }

  const sides = [
    { label: "A", options: left, setOptions: setLeft, stream: a },
    { label: "B", options: right, setOptions: setRight, stream: b },
  ];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Compare"
        subtitle="Run one question through two query pipelines at once, e.g. with and without a reranker, or two LLMs."
      />
      <div className="flex flex-wrap gap-2">
        <select className="input w-56" value={target} onChange={(e) => setCollectionId(e.target.value)}>
          {collections?.map((c) => (
            <option key={c.id} value={c.id}>{c.name}</option>
          ))}
        </select>
        <input
          className="input min-w-[280px] flex-1"
          placeholder="Question to compare..."
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && run()}
        />
        <Button onClick={run} loading={busy} disabled={!question.trim()}>
          <Send className="h-4 w-4" /> Run both
        </Button>
      </div>
      <div className="grid gap-6 xl:grid-cols-2">
        {sides.map(({ label, options, setOptions, stream }) => (
          <div key={label} className="space-y-4">
            <Card title={`Pipeline ${label}`}>
              <QueryOptionsPanel value={options} onChange={setOptions} disabled={busy} compact />
            </Card>
            <AnswerView state={stream.state} compact />
          </div>
        ))}
      </div>
    </div>
  );
}
