import clsx from "clsx";
import { ClipboardList, Gauge, Plus, Sparkles, Trash2, Upload, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import {
  useCollections,
  useEvalDataset,
  useEvalDatasets,
  useEvalMutations,
  useEvalRun,
  useEvalRuns,
} from "../api/hooks";
import type { ComponentChoice, EvalConfig, EvalRunSummary, JobStatus } from "../api/types";
import { ComponentPicker } from "../components/ComponentPicker";
import { Leaderboard } from "../components/evaluation";
import { DEFAULT_OPTIONS } from "../components/QueryOptionsPanel";
import { Badge, Button, Card, Empty, ErrorBox, ProgressBar, Spinner } from "../components/ui";
import { parseDataset, SAMPLE_DATASET } from "../lib/datasetIO";
import { PageHeader } from "./CollectionsPage";

const INITIAL_CONFIGS: EvalConfig[] = [
  { label: "dense", retriever: { name: "dense", params: {} }, reranker: { name: "none", params: {} }, top_k: 20, top_n: 5 },
  { label: "bm25", retriever: { name: "bm25", params: {} }, reranker: { name: "none", params: {} }, top_k: 20, top_n: 5 },
  { label: "hybrid + mmr", retriever: { name: "hybrid", params: {} }, reranker: { name: "mmr", params: {} }, top_k: 20, top_n: 5 },
];

const DEFAULT_LLM: ComponentChoice = { name: "ollama", params: { model: "llama3.2:3b" } };

const STATUS_TONE: Record<JobStatus, "slate" | "indigo" | "green" | "red"> = {
  queued: "slate",
  running: "indigo",
  succeeded: "green",
  failed: "red",
};

export function EvaluatePage() {
  const [runId, setRunId] = useState<string | null>(null);
  return (
    <div className="space-y-6">
      <PageHeader
        title="Evaluate"
        subtitle="Benchmark pipelines against a QA dataset: retrieval recall, nDCG, MRR, reranker lift, answer quality and latency, side by side."
      />
      <div className="grid gap-6 xl:grid-cols-2">
        <DatasetsCard />
        <NewRunCard onStarted={setRunId} />
      </div>
      <RunsCard selected={runId} onSelect={setRunId} />
    </div>
  );
}

// ------------------------------------------------------------------ datasets

function DatasetsCard() {
  const datasets = useEvalDatasets();
  const { deleteDataset } = useEvalMutations();
  const [mode, setMode] = useState<"import" | "generate" | null>(null);
  const [previewId, setPreviewId] = useState<string | null>(null);

  return (
    <Card
      title="QA datasets"
      actions={
        <div className="flex gap-2">
          <Button variant={mode === "import" ? "primary" : "secondary"} className="px-2.5 py-1 text-xs" onClick={() => setMode(mode === "import" ? null : "import")}>
            <Upload className="h-3.5 w-3.5" /> Import
          </Button>
          <Button variant={mode === "generate" ? "primary" : "secondary"} className="px-2.5 py-1 text-xs" onClick={() => setMode(mode === "generate" ? null : "generate")}>
            <Sparkles className="h-3.5 w-3.5" /> Generate
          </Button>
        </div>
      }
    >
      <div className="space-y-4">
        {mode === "import" && <ImportForm onDone={() => setMode(null)} />}
        {mode === "generate" && <GenerateForm onDone={() => setMode(null)} />}

        {datasets.isLoading && <Spinner />}
        <ErrorBox error={datasets.error ?? deleteDataset.error} />
        {datasets.data?.length === 0 && !mode && (
          <Empty icon={<ClipboardList className="h-8 w-8" />} title="No datasets yet">
            Import questions with their expected answers or evidence, or let an LLM write them from a collection.
          </Empty>
        )}
        <ul className="divide-y divide-slate-100">
          {datasets.data?.map((d) => (
            <li key={d.id} className="py-2">
              <div className="flex items-center justify-between gap-3">
                <button className="min-w-0 text-left" onClick={() => setPreviewId(previewId === d.id ? null : d.id)}>
                  <p className="truncate text-sm font-medium text-slate-800">{d.name}</p>
                  <p className="truncate text-xs text-slate-500">
                    {d.case_count} questions{d.description ? ` · ${d.description}` : ""}
                  </p>
                </button>
                <Button
                  variant="ghost"
                  className="px-2 py-1"
                  title="Delete dataset and its runs"
                  onClick={() => confirm(`Delete "${d.name}" and all of its benchmark runs?`) && deleteDataset.mutate(d.id)}
                >
                  <Trash2 className="h-4 w-4" />
                </Button>
              </div>
              {previewId === d.id && <DatasetPreview id={d.id} />}
            </li>
          ))}
        </ul>
      </div>
    </Card>
  );
}

function DatasetPreview({ id }: { id: string }) {
  const { data, isLoading, error } = useEvalDataset(id);
  if (isLoading) return <Spinner />;
  if (error) return <ErrorBox error={error} />;
  return (
    <ol className="mt-2 max-h-56 space-y-1.5 overflow-auto rounded-md bg-slate-50 p-3 text-xs">
      {data?.cases.map((c, i) => (
        <li key={c.id ?? i}>
          <p className="text-slate-800">
            {i + 1}. {c.question}
          </p>
          <p className="text-slate-500">
            {c.reference_answer ? `Answer: ${c.reference_answer}` : ""}
            {c.evidence.length ? ` · Evidence: ${c.evidence.map((e) => `"${e}"`).join(", ")}` : ""}
          </p>
        </li>
      ))}
    </ol>
  );
}

function ImportForm({ onDone }: { onDone: () => void }) {
  const { createDataset } = useEvalMutations();
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [text, setText] = useState("");
  const [parseError, setParseError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const loadFile = async (file: File) => {
    setText(await file.text());
    if (!name) setName(file.name.replace(/\.[^.]+$/, ""));
  };

  const submit = () => {
    setParseError(null);
    try {
      const cases = parseDataset(text);
      createDataset.mutate({ name: name.trim(), description: description.trim(), cases }, { onSuccess: onDone });
    } catch (e) {
      setParseError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div className="space-y-3 rounded-lg border border-slate-200 bg-slate-50/60 p-4">
      <div className="grid gap-3 sm:grid-cols-2">
        <label>
          <span className="label">Name</span>
          <input className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder="invoice-qa" />
        </label>
        <label>
          <span className="label">Description</span>
          <input className="input" value={description} onChange={(e) => setDescription(e.target.value)} placeholder="optional" />
        </label>
      </div>
      <div>
        <div className="mb-1 flex items-center justify-between">
          <span className="label mb-0">CSV or JSON</span>
          <div className="flex gap-3 text-xs">
            <button className="text-indigo-600 hover:text-indigo-500" onClick={() => setText(SAMPLE_DATASET)}>Load sample</button>
            <button className="text-indigo-600 hover:text-indigo-500" onClick={() => fileRef.current?.click()}>Upload file</button>
            <input ref={fileRef} type="file" accept=".csv,.json,text/csv,application/json" className="hidden"
              onChange={(e) => e.target.files?.[0] && loadFile(e.target.files[0])} />
          </div>
        </div>
        <textarea
          className="input h-36 font-mono text-xs"
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder={"question,reference_answer,evidence\nWhat is the invoice number?,INV-1023,INV-1023"}
        />
        <p className="mt-1 text-xs text-slate-500">
          Columns: <code>question</code>, <code>reference_answer</code> and/or <code>evidence</code> (several spans separated by <code>|</code>).
          Evidence is text the right passage must contain, so scores stay comparable across parsers and chunk sizes.
        </p>
      </div>
      <ErrorBox error={parseError ?? createDataset.error} />
      <div className="flex justify-end gap-2">
        <Button variant="ghost" onClick={onDone}>Cancel</Button>
        <Button onClick={submit} loading={createDataset.isPending} disabled={!name.trim() || !text.trim()}>Save dataset</Button>
      </div>
    </div>
  );
}

function GenerateForm({ onDone }: { onDone: () => void }) {
  const collections = useCollections();
  const { generateDataset } = useEvalMutations();
  const [collectionId, setCollectionId] = useState("");
  const [name, setName] = useState("");
  const [count, setCount] = useState(10);
  const [llm, setLlm] = useState<ComponentChoice>(DEFAULT_OPTIONS.llm ?? DEFAULT_LLM);
  const usable = collections.data?.filter((c) => c.chunk_count > 0) ?? [];

  useEffect(() => {
    if (!collectionId && usable[0]) setCollectionId(usable[0].id);
  }, [collectionId, usable]);

  const selected = usable.find((c) => c.id === collectionId);
  return (
    <div className="space-y-3 rounded-lg border border-slate-200 bg-slate-50/60 p-4">
      <p className="text-xs text-slate-500">
        The LLM reads randomly sampled passages and writes one question per passage, with the answer copied from the text.
        The answer becomes the evidence span, so no hand labelling is needed. Review the questions before trusting the scores.
      </p>
      <div className="grid gap-3 sm:grid-cols-3">
        <label className="sm:col-span-2">
          <span className="label">Collection</span>
          <select className="input" value={collectionId} onChange={(e) => setCollectionId(e.target.value)}>
            {usable.length === 0 && <option value="">No indexed collections</option>}
            {usable.map((c) => (
              <option key={c.id} value={c.id}>{c.name} ({c.chunk_count} chunks)</option>
            ))}
          </select>
        </label>
        <label>
          <span className="label">Questions</span>
          <input className="input" type="number" min={1} max={25} value={count}
            onChange={(e) => setCount(Math.min(25, Math.max(1, Number(e.target.value) || 1)))} />
        </label>
      </div>
      <label className="block">
        <span className="label">Dataset name</span>
        <input className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder={selected ? `${selected.name}-generated` : ""} />
      </label>
      <ComponentPicker kind="llm" value={llm} onChange={setLlm} />
      <ErrorBox error={generateDataset.error} />
      <div className="flex justify-end gap-2">
        <Button variant="ghost" onClick={onDone}>Cancel</Button>
        <Button
          loading={generateDataset.isPending}
          disabled={!selected}
          onClick={() =>
            generateDataset.mutate(
              { collection_id: collectionId, name: name.trim() || `${selected!.name}-generated`, llm, num_questions: count },
              { onSuccess: onDone },
            )
          }
        >
          <Sparkles className="h-4 w-4" /> {generateDataset.isPending ? "Writing questions..." : "Generate"}
        </Button>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ new run

function NewRunCard({ onStarted }: { onStarted: (id: string) => void }) {
  const datasets = useEvalDatasets();
  const collections = useCollections();
  const { startRun } = useEvalMutations();
  const [datasetId, setDatasetId] = useState("");
  const [collectionIds, setCollectionIds] = useState<string[]>([]);
  const [configs, setConfigs] = useState<EvalConfig[]>(INITIAL_CONFIGS);
  const [kText, setKText] = useState("1, 3, 5, 10");
  const [withAnswers, setWithAnswers] = useState(false);
  const [llm, setLlm] = useState<ComponentChoice>(DEFAULT_OPTIONS.llm ?? DEFAULT_LLM);

  useEffect(() => {
    if (!datasetId && datasets.data?.[0]) setDatasetId(datasets.data[0].id);
  }, [datasetId, datasets.data]);

  const ready = collections.data?.filter((c) => c.chunk_count > 0) ?? [];
  const kValues = [...new Set(kText.split(/[\s,]+/).map(Number).filter((n) => Number.isInteger(n) && n >= 1 && n <= 200))].sort((a, b) => a - b);
  const badConfig = configs.find((c) => c.top_n > c.top_k);
  const cells = collectionIds.length * configs.length;

  const update = (i: number, patch: Partial<EvalConfig>) =>
    setConfigs((cs) => cs.map((c, j) => (j === i ? { ...c, ...patch } : c)));
  const toggle = (id: string) =>
    setCollectionIds((ids) => (ids.includes(id) ? ids.filter((x) => x !== id) : [...ids, id]));

  const start = () =>
    startRun.mutate(
      {
        dataset_id: datasetId,
        collection_ids: collectionIds,
        configs: configs.map((c) => ({ ...c, label: c.label.trim() || `${c.retriever.name} + ${c.reranker.name}` })),
        k_values: kValues,
        llm: withAnswers ? llm : null,
        match_threshold: 0.8,
      },
      { onSuccess: (run) => onStarted(run.id) },
    );

  return (
    <Card title="New benchmark">
      <div className="space-y-4">
        <label className="block">
          <span className="label">Dataset</span>
          <select className="input" value={datasetId} onChange={(e) => setDatasetId(e.target.value)}>
            {!datasets.data?.length && <option value="">Create a dataset first</option>}
            {datasets.data?.map((d) => (
              <option key={d.id} value={d.id}>{d.name} ({d.case_count} questions)</option>
            ))}
          </select>
        </label>

        <div>
          <span className="label">Collections (each is one ingestion pipeline)</span>
          {ready.length === 0 && <p className="text-xs text-slate-500">No collection has indexed chunks yet.</p>}
          <div className="flex flex-wrap gap-2">
            {ready.map((c) => (
              <button key={c.id} onClick={() => toggle(c.id)} title={`${c.config.parser.name} · ${c.config.chunker.name} · ${c.config.embedder.name} · ${c.config.vector_store.name}`}
                className={clsx("rounded-lg border px-3 py-1.5 text-left text-xs transition",
                  collectionIds.includes(c.id) ? "border-indigo-500 bg-indigo-50 text-indigo-800" : "border-slate-200 text-slate-600 hover:bg-slate-50")}>
                <span className="font-medium">{c.name}</span>
                <span className="block text-[11px] text-slate-500">{c.config.chunker.name} · {c.config.embedder.name}</span>
              </button>
            ))}
          </div>
        </div>

        <div>
          <span className="label">Query configs</span>
          <div className="space-y-2">
            {configs.map((cfg, i) => (
              <div key={i} className="rounded-lg border border-slate-200 bg-slate-50/60 p-3">
                <div className="mb-2 flex items-center gap-2">
                  <input className="input py-1 text-xs" value={cfg.label} placeholder="label" onChange={(e) => update(i, { label: e.target.value })} />
                  <Button variant="ghost" className="px-2 py-1" disabled={configs.length === 1} title="Remove config"
                    onClick={() => setConfigs((cs) => cs.filter((_, j) => j !== i))}>
                    <X className="h-4 w-4" />
                  </Button>
                </div>
                <div className="grid gap-3 sm:grid-cols-[1fr_1fr_5rem_5rem]">
                  <ComponentPicker compact kind="retriever" value={cfg.retriever} onChange={(retriever) => update(i, { retriever })} />
                  <ComponentPicker compact kind="reranker" value={cfg.reranker} onChange={(reranker) => update(i, { reranker })} />
                  <label>
                    <span className="label">top_k</span>
                    <input className="input" type="number" min={1} max={200} value={cfg.top_k} onChange={(e) => update(i, { top_k: Number(e.target.value) || 1 })} />
                  </label>
                  <label>
                    <span className="label">top_n</span>
                    <input className={clsx("input", cfg.top_n > cfg.top_k && "border-red-400")} type="number" min={1} max={50} value={cfg.top_n}
                      onChange={(e) => update(i, { top_n: Number(e.target.value) || 1 })} />
                  </label>
                </div>
              </div>
            ))}
          </div>
          <button className="mt-2 flex items-center gap-1 text-xs text-indigo-600 hover:text-indigo-500 disabled:opacity-40" disabled={configs.length >= 10}
            onClick={() => setConfigs((cs) => [...cs, { ...INITIAL_CONFIGS[0]!, label: "" }])}>
            <Plus className="h-3.5 w-3.5" /> Add config
          </button>
        </div>

        <div className="grid gap-3 sm:grid-cols-2">
          <label>
            <span className="label">Cut-offs k</span>
            <input className="input" value={kText} onChange={(e) => setKText(e.target.value)} />
          </label>
          <label className="flex items-end gap-2 pb-2 text-sm text-slate-700">
            <input type="checkbox" checked={withAnswers} onChange={(e) => setWithAnswers(e.target.checked)} />
            Also generate answers (scores F1 / exact match, slower)
          </label>
        </div>
        {withAnswers && <ComponentPicker kind="llm" value={llm} onChange={setLlm} />}

        {badConfig && <p className="text-xs text-red-600">"{badConfig.label || "a config"}": top_n cannot be larger than top_k.</p>}
        <ErrorBox error={startRun.error} />
        <div className="flex items-center justify-between gap-3">
          <p className="text-xs text-slate-500">
            {cells > 0 ? `${cells} pipeline${cells > 1 ? "s" : ""} × ${datasets.data?.find((d) => d.id === datasetId)?.case_count ?? 0} questions` : "Pick at least one collection"}
          </p>
          <Button onClick={start} loading={startRun.isPending}
            disabled={!datasetId || cells === 0 || kValues.length === 0 || !!badConfig || cells > 100}>
            <Gauge className="h-4 w-4" /> Run benchmark
          </Button>
        </div>
      </div>
    </Card>
  );
}

// ------------------------------------------------------------------ runs

function RunsCard({ selected, onSelect }: { selected: string | null; onSelect: (id: string | null) => void }) {
  const runs = useEvalRuns();
  const { deleteRun } = useEvalMutations();
  const current = selected ?? runs.data?.[0]?.id ?? null;

  return (
    <Card title="Benchmark runs">
      {runs.isLoading && <Spinner />}
      <ErrorBox error={runs.error ?? deleteRun.error} />
      {runs.data?.length === 0 && (
        <Empty icon={<Gauge className="h-8 w-8" />} title="No runs yet">
          Start a benchmark above. Results fill in pipeline by pipeline while it runs.
        </Empty>
      )}
      {!!runs.data?.length && (
        <div className="grid gap-6 lg:grid-cols-[16rem_1fr]">
          <ul className="space-y-1">
            {runs.data.map((r) => (
              <RunRow key={r.id} run={r} active={r.id === current} onClick={() => onSelect(r.id)}
                onDelete={() => {
                  if (!confirm("Delete this run?")) return;
                  deleteRun.mutate(r.id);
                  if (r.id === current) onSelect(null);
                }} />
            ))}
          </ul>
          <div className="min-w-0">{current && <RunDetail id={current} />}</div>
        </div>
      )}
    </Card>
  );
}

function RunRow({ run, active, onClick, onDelete }: { run: EvalRunSummary; active: boolean; onClick: () => void; onDelete: () => void }) {
  return (
    <li className={clsx("group flex items-start gap-2 rounded-lg px-3 py-2", active ? "bg-indigo-50" : "hover:bg-slate-50")}>
      <button className="min-w-0 flex-1 text-left" onClick={onClick}>
        <div className="flex items-center justify-between gap-2">
          <p className="truncate text-sm font-medium text-slate-800">{run.dataset_name}</p>
          <Badge tone={STATUS_TONE[run.status]}>{run.status}</Badge>
        </div>
        <p className="text-xs text-slate-500">{run.cells} pipelines · {new Date(run.created_at).toLocaleString()}</p>
        {(run.status === "running" || run.status === "queued") && (
          <div className="mt-1"><ProgressBar value={run.progress} /></div>
        )}
      </button>
      <button className="mt-0.5 text-slate-300 opacity-0 hover:text-red-500 group-hover:opacity-100" title="Delete run" onClick={onDelete}>
        <Trash2 className="h-3.5 w-3.5" />
      </button>
    </li>
  );
}

function RunDetail({ id }: { id: string }) {
  const { data: run, isLoading, error } = useEvalRun(id);
  if (isLoading) return <Spinner />;
  if (error) return <ErrorBox error={error} />;
  if (!run) return null;
  const busy = run.status === "queued" || run.status === "running";
  const { request } = run;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
        <Badge tone={STATUS_TONE[run.status]}>{run.status}</Badge>
        <span>{request.collection_ids.length} collections × {request.configs.length} configs</span>
        <span>· k = {request.k_values.join(", ")}</span>
        {request.llm && <span>· answers by {String(request.llm.params.model ?? request.llm.name)}</span>}
      </div>
      {busy && (
        <div className="space-y-1">
          <ProgressBar value={run.progress} />
          <p className="text-xs text-slate-500">{run.message}</p>
        </div>
      )}
      <ErrorBox error={run.error} />
      {run.results.length > 0 ? <Leaderboard run={run} /> : busy ? <Spinner label="Scoring the first pipeline..." /> : null}
    </div>
  );
}
