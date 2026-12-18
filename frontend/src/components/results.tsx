import clsx from "clsx";
import { ArrowDown, ArrowUp, FileText, Minus } from "lucide-react";
import { useState } from "react";
import type { ScoredChunk } from "../api/types";
import { Badge, formatMs } from "./ui";

const STAGE_COLORS: Record<string, string> = {
  retrieve: "bg-sky-500",
  rerank: "bg-violet-500",
  generate: "bg-emerald-500",
  parse: "bg-sky-500",
  chunk: "bg-amber-500",
  embed: "bg-violet-500",
  index: "bg-emerald-500",
};

/** Horizontal stacked bar showing where the time went, stage by stage. */
export function TimingBar({ timings }: { timings: Record<string, number> }) {
  const stages = Object.entries(timings).filter(([k]) => STAGE_COLORS[k]);
  const total = timings.total ?? stages.reduce((s, [, v]) => s + v, 0);
  if (!total) return null;
  return (
    <div>
      <div className="flex h-2 w-full overflow-hidden rounded-full bg-slate-100">
        {stages.map(([name, ms]) => (
          <div key={name} className={STAGE_COLORS[name]} style={{ width: `${(ms / total) * 100}%` }} title={`${name}: ${formatMs(ms)}`} />
        ))}
      </div>
      <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-500">
        {stages.map(([name, ms]) => (
          <span key={name} className="flex items-center gap-1.5">
            <span className={clsx("h-2 w-2 rounded-full", STAGE_COLORS[name])} />
            {name} {formatMs(ms)}
          </span>
        ))}
        {timings.time_to_first_token !== undefined && <span>first token {formatMs(timings.time_to_first_token)}</span>}
        <span className="font-medium text-slate-700">total {formatMs(total)}</span>
      </div>
    </div>
  );
}

/** The retriever rank a chunk had before reranking (recorded by the backend). */
function retrieverRank(item: ScoredChunk): number | undefined {
  const key = Object.keys(item.scores).find(
    (k) => k.endsWith("_rank") && ["dense", "bm25", "hybrid", "mmr"].some((r) => k === `${r}_rank`),
  );
  return key ? item.scores[key] : undefined;
}

/** A retrieved chunk with its citation number, scores and rank movement. */
export function SourceCard({ item, position, showShift }: { item: ScoredChunk; position: number; showShift?: boolean }) {
  const [open, setOpen] = useState(false);
  const before = retrieverRank(item);
  const shift = before !== undefined ? before - position : undefined;
  const source = (item.chunk.metadata.source as string | undefined) ?? "document";
  const preview = item.chunk.text.length > 260 && !open ? `${item.chunk.text.slice(0, 260)}...` : item.chunk.text;

  return (
    <div id={`source-${position}`} className="rounded-lg border border-slate-200 bg-white p-3 text-sm">
      <div className="mb-1.5 flex flex-wrap items-center gap-2">
        <span className="flex h-5 min-w-5 items-center justify-center rounded bg-indigo-600 px-1 text-xs font-semibold text-white">{position}</span>
        <span className="flex min-w-0 items-center gap-1 truncate text-xs text-slate-600">
          <FileText className="h-3 w-3 shrink-0" /> <span className="truncate">{source}</span>
          {item.chunk.page != null && <span>· p.{item.chunk.page}</span>}
        </span>
        <span className="ml-auto flex items-center gap-1.5">
          {showShift && shift !== undefined && <RankShift shift={shift} before={before!} />}
          <Badge tone="indigo" title="Final score">{item.score.toFixed(3)}</Badge>
        </span>
      </div>
      <p className="whitespace-pre-wrap text-slate-700">{preview}</p>
      {item.chunk.text.length > 260 && (
        <button className="mt-1 text-xs text-indigo-600 hover:underline" onClick={() => setOpen((o) => !o)}>
          {open ? "Show less" : "Show more"}
        </button>
      )}
      {open && (
        <div className="mt-2 flex flex-wrap gap-1 border-t border-slate-100 pt-2">
          {Object.entries(item.scores).map(([k, v]) => (
            <code key={k} className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px] text-slate-600">
              {k}={Number.isInteger(v) ? v : v.toFixed(4)}
            </code>
          ))}
        </div>
      )}
    </div>
  );
}

function RankShift({ shift, before }: { shift: number; before: number }) {
  if (shift === 0) return <Badge title={`Retriever rank ${before}`}><Minus className="h-3 w-3" /> same</Badge>;
  return shift > 0 ? (
    <Badge tone="green" title={`Moved up from retriever rank ${before}`}><ArrowUp className="h-3 w-3" /> {shift}</Badge>
  ) : (
    <Badge tone="red" title={`Moved down from retriever rank ${before}`}><ArrowDown className="h-3 w-3" /> {-shift}</Badge>
  );
}
