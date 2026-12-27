import { useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { ArrowLeft, CheckCircle2, FileUp, MessageSquare, Trash2, XCircle } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api/client";
import { keys, useCollection, useDocuments } from "../api/hooks";
import { watchJob } from "../api/sse";
import type { DocumentRecord, Job } from "../api/types";
import { KIND_LABELS } from "../components/ComponentPicker";
import { TimingBar } from "../components/results";
import { Badge, Button, Card, Empty, ErrorBox, ProgressBar, Spinner, formatBytes, plural } from "../components/ui";
import { PageHeader } from "./CollectionsPage";

export function CollectionDetailPage() {
  const { id = "" } = useParams();
  const { data: collection, error } = useCollection(id);
  const { data: documents } = useDocuments(id);
  const [jobs, setJobs] = useState<Record<string, Job>>({});
  const qc = useQueryClient();

  const refresh = useCallback(() => {
    qc.invalidateQueries({ queryKey: keys.documents(id) });
    qc.invalidateQueries({ queryKey: keys.collection(id) });
    qc.invalidateQueries({ queryKey: keys.collections });
  }, [qc, id]);

  // Track each uploaded document's job live over SSE; stop watching on leave
  const watchers = useRef<Array<() => void>>([]);
  useEffect(() => () => watchers.current.forEach((stop) => stop()), []);
  const track = useCallback((job: Job) => {
    setJobs((j) => ({ ...j, [job.document_id ?? job.id]: job }));
    watchers.current.push(
      watchJob(job.id, (update) => {
        setJobs((j) => ({ ...j, [update.document_id ?? update.id]: update }));
        if (update.status === "succeeded" || update.status === "failed") refresh();
      }),
    );
  }, [refresh]);

  if (error) return <ErrorBox error={error} />;
  if (!collection) return <Spinner />;

  return (
    <div className="space-y-6">
      <Link to="/" className="inline-flex items-center gap-1 text-sm text-slate-500 hover:text-slate-800">
        <ArrowLeft className="h-4 w-4" /> Collections
      </Link>
      <PageHeader
        title={collection.name}
        subtitle={collection.description || undefined}
        action={<Link to={`/playground?collection=${id}`}><Button><MessageSquare className="h-4 w-4" /> Ask questions</Button></Link>}
      />
      <div className="grid gap-6 lg:grid-cols-3">
        <div className="space-y-6 lg:col-span-2">
          <Uploader collectionId={id} onQueued={(queued) => { queued.forEach(track); refresh(); }} />
          <Card title={`Documents (${documents?.length ?? 0})`}>
            {!documents?.length ? (
              <Empty icon={<FileUp className="h-8 w-8" />} title="No documents yet">Upload PDFs or images above.</Empty>
            ) : (
              <ul className="divide-y divide-slate-100">
                {documents.map((d) => <DocumentRow key={d.id} doc={d} job={jobs[d.id]} collectionId={id} onDeleted={refresh} />)}
              </ul>
            )}
          </Card>
        </div>
        <Card title="Pipeline">
          <dl className="space-y-3 text-sm">
            {(["parser", "chunker", "embedder", "vector_store"] as const).map((k) => (
              <div key={k}>
                <dt className="label">{KIND_LABELS[k]}</dt>
                <dd className="font-medium text-slate-800">{collection.config[k].name}</dd>
                {Object.keys(collection.config[k].params).length > 0 && (
                  <dd className="mt-0.5 font-mono text-xs text-slate-500">{JSON.stringify(collection.config[k].params)}</dd>
                )}
              </div>
            ))}
            <div className="flex gap-2 border-t border-slate-100 pt-3">
              <Badge tone="indigo">{collection.dimension}-d vectors</Badge>
              <Badge>{plural(collection.chunk_count, "chunk")}</Badge>
            </div>
          </dl>
        </Card>
      </div>
    </div>
  );
}

function Uploader({ collectionId, onQueued }: { collectionId: string; onQueued: (jobs: Job[]) => void }) {
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const input = useRef<HTMLInputElement>(null);

  const upload = async (files: File[]) => {
    if (!files.length) return;
    setBusy(true);
    setError(null);
    try {
      onQueued(await api.uploadDocuments(collectionId, files));
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
      if (input.current) input.current.value = "";
    }
  };

  return (
    <div className="space-y-2">
      <div
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); upload(Array.from(e.dataTransfer.files)); }}
        onClick={() => input.current?.click()}
        className={clsx(
          "flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center transition",
          dragging ? "border-indigo-500 bg-indigo-50" : "border-slate-300 bg-white hover:border-indigo-400",
        )}
      >
        <FileUp className="mb-2 h-8 w-8 text-indigo-500" />
        <p className="font-medium text-slate-700">{busy ? "Uploading..." : "Drop files here or click to browse"}</p>
        <p className="mt-1 text-xs text-slate-400">PDF, PNG, JPG, TIFF, DOCX, TXT, MD · checked by file signature, not extension</p>
        <input ref={input} type="file" multiple className="hidden"
          accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff,.bmp,.docx,.txt,.md"
          onChange={(e) => upload(Array.from(e.target.files ?? []))} />
      </div>
      <ErrorBox error={error} />
    </div>
  );
}

function DocumentRow({ doc, job, collectionId, onDeleted }: {
  doc: DocumentRecord; job?: Job; collectionId: string; onDeleted: () => void;
}) {
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<unknown>(null);
  const active = job && (job.status === "queued" || job.status === "running");
  const failed = doc.status === "failed" || job?.status === "failed";

  // Re-poll while the row is unsettled but no live job covers it: the page was
  // opened mid-ingestion, or the job finished before the row turned ready
  const qc = useQueryClient();
  useEffect(() => {
    if (active || (doc.status !== "pending" && doc.status !== "processing")) return;
    const t = setInterval(() => qc.invalidateQueries({ queryKey: keys.documents(collectionId) }), 2000);
    return () => clearInterval(t);
  }, [doc.status, active, qc, collectionId]);

  return (
    <li className="py-3">
      <div className="flex items-center gap-3">
        {failed ? <XCircle className="h-5 w-5 text-red-500" /> : doc.status === "ready" ? <CheckCircle2 className="h-5 w-5 text-emerald-500" /> : <Spinner label="" />}
        <div className="min-w-0 flex-1">
          <p className="truncate text-sm font-medium text-slate-800">{doc.filename}</p>
          <p className="text-xs text-slate-500">
            {formatBytes(doc.size_bytes)}
            {doc.status === "ready" && ` · ${plural(doc.page_count, "page")} · ${plural(doc.chunk_count, "chunk")}`}
            {active && ` · ${job.stage ?? "queued"}: ${job.message}`}
          </p>
        </div>
        <button
          className="rounded p-1 text-slate-400 hover:bg-red-50 hover:text-red-600 disabled:opacity-40"
          disabled={deleting || Boolean(active)}
          title="Remove document"
          onClick={async () => {
            setDeleting(true);
            setDeleteError(null);
            try {
              await api.deleteDocument(collectionId, doc.id);
            } catch (e) {
              setDeleteError(e);
            } finally {
              setDeleting(false);
              onDeleted();
            }
          }}
        >
          <Trash2 className="h-4 w-4" />
        </button>
      </div>
      {active && <div className="mt-2 pl-8"><ProgressBar value={job.progress} /></div>}
      {job?.status === "succeeded" && Object.keys(job.timings_ms).length > 0 && (
        <div className="mt-2 pl-8"><TimingBar timings={job.timings_ms} /></div>
      )}
      {failed && <p className="mt-1 pl-8 text-xs text-red-600">{doc.error ?? job?.error}</p>}
      {Boolean(deleteError) && <div className="mt-2 pl-8"><ErrorBox error={deleteError} /></div>}
    </li>
  );
}
