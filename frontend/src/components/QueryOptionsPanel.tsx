import { useEffect } from "react";
import { useCatalogue } from "../api/hooks";
import type { QueryOptions } from "../api/types";
import { ComponentPicker, defaultChoice, LLM_PREFERENCE } from "./ComponentPicker";

export const DEFAULT_OPTIONS: QueryOptions = {
  retriever: { name: "hybrid", params: {} },
  reranker: { name: "none", params: {} },
  llm: { name: "ollama", params: { model: "llama3.2:3b" } },
  top_k: 20,
  top_n: 5,
};

/** Query-time choices: retriever, reranker, LLM, top_k / top_n. */
export function QueryOptionsPanel({ value, onChange, disabled, compact }: {
  value: QueryOptions;
  onChange: (options: QueryOptions) => void;
  disabled?: boolean;
  compact?: boolean;
}) {
  const { data: catalogue } = useCatalogue();

  // Swap defaults for available components once the catalogue has loaded
  useEffect(() => {
    if (!catalogue) return;
    const ok = (kind: keyof typeof catalogue, name: string) =>
      catalogue[kind].some((c) => c.name === name && c.available);
    const next = { ...value };
    let changed = false;
    if (!ok("retriever", value.retriever.name)) {
      next.retriever = defaultChoice(["hybrid", "dense", "bm25"], catalogue.retriever);
      changed = true;
    }
    if (!ok("reranker", value.reranker.name)) {
      next.reranker = defaultChoice(["cross-encoder-minilm", "cohere-rerank", "jina-rerank", "flashrank", "none"], catalogue.reranker);
      changed = true;
    }
    if (value.llm && !ok("llm", value.llm.name)) {
      next.llm = defaultChoice(LLM_PREFERENCE, catalogue.llm);
      changed = true;
    }
    if (changed) onChange(next);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [catalogue]);

  return (
    <div className="space-y-3">
      <ComponentPicker kind="retriever" value={value.retriever} disabled={disabled} compact={compact}
        onChange={(retriever) => onChange({ ...value, retriever })} />
      <ComponentPicker kind="reranker" value={value.reranker} disabled={disabled} compact={compact}
        onChange={(reranker) => onChange({ ...value, reranker })} />
      <div className="grid grid-cols-2 gap-3">
        <label>
          <span className="label">Top k (retrieve)</span>
          <input className="input" type="number" min={1} max={200} value={value.top_k} disabled={disabled}
            onChange={(e) => onChange({ ...value, top_k: Number(e.target.value) || 1 })} />
        </label>
        <label>
          <span className="label">Top n (to LLM)</span>
          <input className="input" type="number" min={1} max={50} value={value.top_n} disabled={disabled}
            onChange={(e) => onChange({ ...value, top_n: Number(e.target.value) || 1 })} />
        </label>
      </div>
      <label className="flex items-center gap-2 text-sm text-slate-700">
        <input type="checkbox" className="h-4 w-4 rounded border-slate-300 text-indigo-600"
          checked={value.llm !== null} disabled={disabled}
          onChange={(e) => onChange({ ...value, llm: e.target.checked ? DEFAULT_OPTIONS.llm : null })} />
        Generate an answer with an LLM <span className="text-xs text-slate-400">(off = retrieval only)</span>
      </label>
      {value.llm && (
        <ComponentPicker kind="llm" value={value.llm} disabled={disabled} compact={compact}
          onChange={(llm) => onChange({ ...value, llm })} />
      )}
    </div>
  );
}
