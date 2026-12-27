import { ArrowRight, Database, Plus, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useCatalogue, useCollections, useCreateCollection, useDeleteCollection } from "../api/hooks";
import type { CollectionConfig, ComponentKind } from "../api/types";
import { ComponentPicker, defaultChoice, KIND_LABELS } from "../components/ComponentPicker";
import { Badge, Button, Card, Empty, ErrorBox, Spinner, plural } from "../components/ui";

const INGESTION_KINDS = ["parser", "chunker", "embedder", "vector_store"] as const;

const PREFERRED: Record<(typeof INGESTION_KINDS)[number], string[]> = {
  parser: ["auto", "pymupdf"],
  chunker: ["recursive"],
  // Local model first; the hosted demo has no local models and uses the APIs
  embedder: ["bge-small-en-v1.5", "jina-embed", "cohere-embed", "all-MiniLM-L6-v2", "hashing"],
  // pgvector is offered only when Postgres is configured (the hosted demo)
  vector_store: ["pgvector", "in-memory", "qdrant"],
};

export function CollectionsPage() {
  const [creating, setCreating] = useState(false);
  const { data, isLoading, error } = useCollections();

  return (
    <div className="space-y-6">
      <PageHeader
        title="Collections"
        subtitle="A collection fixes the ingestion pipeline (parser, chunker, embedder, vector DB). Retriever, reranker and LLM are chosen per question."
        action={!creating && <Button onClick={() => setCreating(true)}><Plus className="h-4 w-4" /> New collection</Button>}
      />
      {creating && <PipelineBuilder onClose={() => setCreating(false)} />}
      {isLoading && <Spinner />}
      <ErrorBox error={error} />
      {data && data.length === 0 && !creating && (
        <Empty icon={<Database className="h-8 w-8" />} title="No collections yet">
          Create one to choose your ingestion pipeline, then upload documents.
        </Empty>
      )}
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        {data?.map((c) => <CollectionCard key={c.id} id={c.id} name={c.name} description={c.description}
          config={c.config} dimension={c.dimension} documents={c.document_count} chunks={c.chunk_count} />)}
      </div>
    </div>
  );
}

function CollectionCard(props: {
  id: string; name: string; description: string; config: CollectionConfig;
  dimension: number; documents: number; chunks: number;
}) {
  const del = useDeleteCollection();
  return (
    <div className="flex flex-col rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition hover:shadow-md">
      <div className="flex items-start justify-between gap-2">
        <Link to={`/collections/${props.id}`} className="font-semibold text-slate-800 hover:text-indigo-600">{props.name}</Link>
        <button
          className="rounded p-1 text-slate-400 hover:bg-red-50 hover:text-red-600 disabled:opacity-40"
          title="Delete collection"
          disabled={del.isPending}
          onClick={() => confirm(`Delete "${props.name}" and all its documents?`) && del.mutate(props.id)}
        >
          <Trash2 className="h-4 w-4" />
        </button>
      </div>
      {props.description && <p className="mt-1 text-sm text-slate-500">{props.description}</p>}
      {del.error && <div className="mt-2"><ErrorBox error={del.error} /></div>}
      <dl className="mt-3 grid grid-cols-2 gap-x-3 gap-y-1 text-xs">
        {INGESTION_KINDS.map((k) => (
          <div key={k} className="contents">
            <dt className="text-slate-400">{KIND_LABELS[k]}</dt>
            <dd className="truncate font-medium text-slate-700">{props.config[k].name}</dd>
          </div>
        ))}
      </dl>
      <div className="mt-4 flex items-center gap-2 border-t border-slate-100 pt-3">
        <Badge>{plural(props.documents, "doc")}</Badge>
        <Badge>{plural(props.chunks, "chunk")}</Badge>
        <Badge tone="indigo">{props.dimension}d</Badge>
        <Link to={`/playground?collection=${props.id}`} className="ml-auto flex items-center gap-1 text-sm font-medium text-indigo-600 hover:text-indigo-500">
          Ask <ArrowRight className="h-4 w-4" />
        </Link>
      </div>
    </div>
  );
}

function PipelineBuilder({ onClose }: { onClose: () => void }) {
  const { data: catalogue } = useCatalogue();
  const create = useCreateCollection();
  const navigate = useNavigate();
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [config, setConfig] = useState<CollectionConfig | null>(null);

  useEffect(() => {
    if (catalogue && !config) {
      setConfig({
        parser: defaultChoice(PREFERRED.parser, catalogue.parser),
        chunker: defaultChoice(PREFERRED.chunker, catalogue.chunker),
        embedder: defaultChoice(PREFERRED.embedder, catalogue.embedder),
        vector_store: defaultChoice(PREFERRED.vector_store, catalogue.vector_store),
      });
    }
  }, [catalogue, config]);

  if (!config) return <Card><Spinner label="Loading components..." /></Card>;

  const submit = () =>
    create.mutate(
      { name: name.trim(), description, config },
      { onSuccess: (c) => navigate(`/collections/${c.id}`) },
    );

  return (
    <Card title="Pipeline builder" actions={<Button variant="ghost" onClick={onClose}>Cancel</Button>}>
      <div className="grid gap-4 md:grid-cols-2">
        <label>
          <span className="label">Name</span>
          <input className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. invoices-2024" autoFocus />
        </label>
        <label>
          <span className="label">Description</span>
          <input className="input" value={description} onChange={(e) => setDescription(e.target.value)} placeholder="optional" />
        </label>
      </div>
      <div className="mt-4 flex items-center gap-2 text-xs text-slate-400">
        {INGESTION_KINDS.map((k, i) => (
          <span key={k} className="flex items-center gap-2">
            {i > 0 && <ArrowRight className="h-3 w-3" />}
            <span className="font-medium text-slate-600">{KIND_LABELS[k]}</span>
          </span>
        ))}
      </div>
      <div className="mt-3 grid gap-3 md:grid-cols-2 xl:grid-cols-4">
        {INGESTION_KINDS.map((kind: ComponentKind & keyof CollectionConfig) => (
          <ComponentPicker key={kind} kind={kind} value={config[kind]}
            onChange={(choice) => setConfig({ ...config, [kind]: choice })} />
        ))}
      </div>
      <div className="mt-4 space-y-3">
        <ErrorBox error={create.error} />
        <div className="flex justify-end">
          <Button onClick={submit} loading={create.isPending} disabled={!name.trim()}>
            Create collection
          </Button>
        </div>
        <p className="text-right text-xs text-slate-400">The embedding model may download on first use; this can take a minute.</p>
      </div>
    </Card>
  );
}

export function PageHeader({ title, subtitle, action }: { title: string; subtitle?: string; action?: React.ReactNode }) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">{title}</h1>
        {subtitle && <p className="mt-1 max-w-3xl text-sm text-slate-500">{subtitle}</p>}
      </div>
      {action}
    </div>
  );
}
