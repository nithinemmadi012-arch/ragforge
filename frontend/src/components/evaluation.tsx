import clsx from "clsx";
import { ArrowDown, ArrowUp, ChevronDown, ChevronRight, Download, Trophy } from "lucide-react";
import { Fragment, useMemo, useState } from "react";
import type { CellResult, EvalRun } from "../api/types";
import { downloadText, toCsv } from "../lib/datasetIO";
import { Badge, formatMs } from "./ui";

type Direction = "higher" | "lower";

interface Column {
  key: string;
  label: string;
  title: string;
  better: Direction;
  value: (cell: CellResult) => number | undefined;
  format: (v: number) => string;
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const num = (v: number) => v.toFixed(3);
const signed = (v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(3)}`;

function columnsFor(k: number, withAnswers: boolean): Column[] {
  const cols: Column[] = [
    { key: `recall@${k}`, label: `Recall@${k}`, title: `Share of evidence spans found in the top ${k}`, better: "higher", value: (c) => c.metrics[`recall@${k}`], format: pct },
    { key: `ndcg@${k}`, label: `nDCG@${k}`, title: "Ranking quality: rewards relevant passages near the top", better: "higher", value: (c) => c.metrics[`ndcg@${k}`], format: num },
    { key: "mrr", label: "MRR", title: "Mean reciprocal rank of the first relevant passage", better: "higher", value: (c) => c.metrics.mrr, format: num },
    { key: "hit@1", label: "Hit@1", title: "Share of questions whose top passage is relevant", better: "higher", value: (c) => c.metrics["hit@1"], format: pct },
    {
      key: "lift", label: "Rerank lift", title: "MRR after reranking minus MRR of the raw retriever order", better: "higher",
      value: (c) => (c.metrics.mrr === undefined || c.metrics.mrr_before_rerank === undefined ? undefined : c.metrics.mrr - c.metrics.mrr_before_rerank),
      format: signed,
    },
  ];
  if (withAnswers) {
    cols.push({ key: "answer_f1", label: "Answer F1", title: "Token F1 of the generated answer vs. the reference", better: "higher", value: (c) => c.metrics.answer_f1, format: pct });
  }
  cols.push(
    { key: "p50", label: "p50", title: "Median end-to-end latency per question", better: "lower", value: (c) => c.latency_ms.total?.p50, format: (v) => formatMs(v) },
    { key: "p95", label: "p95", title: "95th percentile latency per question", better: "lower", value: (c) => c.latency_ms.total?.p95, format: (v) => formatMs(v) },
  );
  return cols;
}

export function Leaderboard({ run }: { run: EvalRun }) {
  const kValues = run.request.k_values;
  const [k, setK] = useState<number>(kValues.includes(5) ? 5 : kValues[kValues.length - 1] ?? 1);
  const withAnswers = run.results.some((c) => c.metrics.answer_f1 !== undefined);
  const columns = useMemo(() => columnsFor(k, withAnswers), [k, withAnswers]);
  const [sortKey, setSortKey] = useState<string>("recall");
  const [expanded, setExpanded] = useState<string | null>(null);

  const sortCol = columns.find((c) => c.key === sortKey || c.key.startsWith(`${sortKey}@`)) ?? columns[0]!;
  const ok = run.results.filter((c) => !c.error);
  const failed = run.results.filter((c) => c.error);
  const sorted = [...ok].sort((a, b) => {
    const va = sortCol.value(a) ?? -Infinity;
    const vb = sortCol.value(b) ?? -Infinity;
    return sortCol.better === "higher" ? vb - va : va - vb;
  });
  const best = Object.fromEntries(
    columns.map((col) => {
      const values = ok.map(col.value).filter((v): v is number => v !== undefined);
      return [col.key, values.length ? (col.better === "higher" ? Math.max(...values) : Math.min(...values)) : undefined];
    }),
  );
  const maxBar = Math.max(...ok.map((c) => Math.abs(sortCol.value(c) ?? 0)), 1e-9);
  const cellId = (c: CellResult) => `${c.collection_id}:${c.config.label}`;

  const exportCsv = () => {
    const header = ["collection", "parser", "chunker", "embedder", "vector_store", "config", "retriever", "reranker", "top_k", "top_n", ...columns.map((c) => c.label), "errors"];
    const rows = sorted.map((c) => [
      c.collection_name, c.pipeline.parser, c.pipeline.chunker, c.pipeline.embedder, c.pipeline.vector_store,
      c.config.label, c.config.retriever.name, c.config.reranker.name, c.config.top_k, c.config.top_n,
      ...columns.map((col) => {
        const v = col.value(c);
        return v === undefined ? "" : col.key === "p50" || col.key === "p95" ? v.toFixed(1) : v.toFixed(4);
      }),
      c.errors,
    ]);
    downloadText(`ragforge-eval-${run.dataset_name}-${run.id.slice(0, 8)}.csv`, toCsv(header, rows));
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-sm text-slate-600">
          <span className="label mb-0">k</span>
          {kValues.map((v) => (
            <button key={v} onClick={() => setK(v)}
              className={clsx("rounded-md border px-2 py-0.5 text-xs", v === k ? "border-indigo-500 bg-indigo-50 text-indigo-700" : "border-slate-200 hover:bg-slate-50")}>
              {v}
            </button>
          ))}
          <span className="text-xs text-slate-400">Click a column to rank by it · click a row for per-question detail</span>
        </div>
        <button onClick={exportCsv} disabled={!ok.length} className="flex items-center gap-1 text-xs text-indigo-600 hover:text-indigo-500 disabled:opacity-40">
          <Download className="h-3.5 w-3.5" /> Export CSV
        </button>
      </div>

      <div className="overflow-x-auto rounded-lg border border-slate-200">
        <table className="w-full text-sm">
          <thead className="bg-slate-50 text-left text-xs text-slate-500">
            <tr>
              <th className="px-3 py-2 font-medium">#</th>
              <th className="px-3 py-2 font-medium">Pipeline (collection)</th>
              <th className="px-3 py-2 font-medium">Query config</th>
              {columns.map((col) => (
                <th key={col.key} title={col.title} className="cursor-pointer select-none whitespace-nowrap px-3 py-2 text-right font-medium hover:text-slate-800"
                  onClick={() => setSortKey(col.key.replace(/@\d+$/, ""))}>
                  <span className="inline-flex items-center gap-1">
                    {col.label}
                    {sortCol.key === col.key && (col.better === "higher" ? <ArrowDown className="h-3 w-3" /> : <ArrowUp className="h-3 w-3" />)}
                  </span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {sorted.map((cell, i) => {
              const id = cellId(cell);
              const open = expanded === id;
              const barValue = sortCol.value(cell);
              return (
                <Fragment key={id}>
                  <tr className={clsx("cursor-pointer border-t border-slate-100 hover:bg-slate-50", open && "bg-indigo-50/40")}
                    onClick={() => setExpanded(open ? null : id)}>
                    <td className="px-3 py-2 text-slate-400">
                      <span className="inline-flex items-center gap-1">
                        {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                        {i === 0 ? <Trophy className="h-3.5 w-3.5 text-amber-500" /> : i + 1}
                      </span>
                    </td>
                    <td className="px-3 py-2">
                      <p className="font-medium text-slate-800">{cell.collection_name}</p>
                      <p className="text-xs text-slate-500">
                        {cell.pipeline.parser} · {cell.pipeline.chunker} · {cell.pipeline.embedder} · {cell.pipeline.vector_store}
                      </p>
                    </td>
                    <td className="px-3 py-2">
                      <p className="text-slate-800">{cell.config.label}</p>
                      <p className="text-xs text-slate-500">top_k {cell.config.top_k} → top_n {cell.config.top_n}{cell.errors ? ` · ${cell.errors} errors` : ""}</p>
                      {barValue !== undefined && (
                        <div className="mt-1 h-1 w-32 overflow-hidden rounded-full bg-slate-100">
                          <div className="h-full rounded-full bg-indigo-500" style={{ width: `${Math.max(2, (Math.abs(barValue) / maxBar) * 100)}%` }} />
                        </div>
                      )}
                    </td>
                    {columns.map((col) => {
                      const v = col.value(cell);
                      const isBest = v !== undefined && ok.length > 1 && v === best[col.key];
                      return (
                        <td key={col.key} className={clsx("whitespace-nowrap px-3 py-2 text-right tabular-nums", isBest ? "font-semibold text-emerald-700" : "text-slate-700")}>
                          {v === undefined ? "-" : col.format(v)}
                        </td>
                      );
                    })}
                  </tr>
                  {open && (
                    <tr>
                      <td colSpan={columns.length + 3} className="bg-slate-50/60 px-3 py-3">
                        <CaseTable cell={cell} k={k} />
                      </td>
                    </tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>

      {failed.map((c) => (
        <p key={cellId(c)} className="text-xs text-red-600">
          {c.collection_name} / {c.config.label}: could not run ({c.error})
        </p>
      ))}
    </div>
  );
}

export function CaseTable({ cell, k }: { cell: CellResult; k: number }) {
  return (
    <div className="max-h-96 overflow-auto rounded-md border border-slate-200 bg-white">
      <table className="w-full text-xs">
        <thead className="sticky top-0 bg-slate-50 text-left text-slate-500">
          <tr>
            <th className="px-3 py-1.5 font-medium">Question</th>
            <th className="px-3 py-1.5 font-medium">First relevant rank</th>
            <th className="px-3 py-1.5 text-right font-medium">Recall@{k}</th>
            <th className="px-3 py-1.5 font-medium">Answer / top passage</th>
            <th className="px-3 py-1.5 text-right font-medium">Latency</th>
          </tr>
        </thead>
        <tbody>
          {cell.cases.map((c) => {
            const first = c.relevant_ranks[0];
            const recall = c.metrics[`recall@${k}`];
            return (
              <tr key={c.case_id} className="border-t border-slate-100 align-top">
                <td className="max-w-xs px-3 py-1.5 text-slate-800">{c.question}</td>
                <td className="px-3 py-1.5">
                  {c.error ? <Badge tone="red">error</Badge>
                    : first === undefined ? <Badge tone="red">not found</Badge>
                    : <Badge tone={first === 1 ? "green" : first <= k ? "indigo" : "amber"}>#{first}</Badge>}
                </td>
                <td className="px-3 py-1.5 text-right tabular-nums">{recall === undefined ? "-" : pct(recall)}</td>
                <td className="max-w-md px-3 py-1.5 text-slate-600">
                  {c.error ? <span className="text-red-600">{c.error}</span>
                    : <span className="line-clamp-3">{c.answer ?? c.top_chunk ?? "-"}</span>}
                </td>
                <td className="px-3 py-1.5 text-right tabular-nums text-slate-500">{formatMs(c.timings_ms.total)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
