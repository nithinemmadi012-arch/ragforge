import clsx from "clsx";
import { ChevronDown, Cpu, KeyRound, SlidersHorizontal } from "lucide-react";
import { useEffect, useState } from "react";
import { useCatalogue, useComponents, useOllamaModels } from "../api/hooks";
import type { ComponentChoice, ComponentKind } from "../api/types";
import { ParamsForm } from "./ParamsForm";
import { Badge } from "./ui";

export const KIND_LABELS: Record<ComponentKind, string> = {
  parser: "Parser",
  chunker: "Chunker",
  embedder: "Embedder",
  vector_store: "Vector database",
  retriever: "Retriever",
  reranker: "Reranker",
  llm: "LLM",
  classifier: "Classifier",
  extractor: "Extractor",
};

/**
 * Dropdown of every registered component of one kind, built from the backend
 * catalogue. Unavailable components stay visible (disabled) with the reason,
 * so users can see what installing a package or adding a key would unlock.
 */
export function ComponentPicker({ kind, value, onChange, disabled, compact }: {
  kind: ComponentKind;
  value: ComponentChoice;
  onChange: (choice: ComponentChoice) => void;
  disabled?: boolean;
  compact?: boolean;
}) {
  const components = useComponents(kind);
  const [showParams, setShowParams] = useState(false);
  const selected = components.find((c) => c.name === value.name);
  const hasParams = Object.keys(selected?.params_schema.properties ?? {}).length > 0;

  return (
    <div className={clsx("rounded-lg", !compact && "border border-slate-200 bg-slate-50/60 p-3")}>
      <div className="mb-1 flex items-center justify-between">
        <span className="label mb-0">{KIND_LABELS[kind]}</span>
        {hasParams && (
          <button
            type="button"
            className="flex items-center gap-1 text-xs text-indigo-600 hover:text-indigo-500"
            onClick={() => setShowParams((s) => !s)}
          >
            <SlidersHorizontal className="h-3 w-3" /> {showParams ? "Hide" : "Settings"}
          </button>
        )}
      </div>
      <div className="relative">
        <select
          className="input appearance-none pr-8"
          value={value.name}
          disabled={disabled}
          onChange={(e) => onChange({ name: e.target.value, params: {} })}
        >
          {components.map((c) => (
            <option key={c.name} value={c.name} disabled={!c.available}>
              {c.label}
              {c.available ? "" : " (unavailable)"}
            </option>
          ))}
        </select>
        <ChevronDown className="pointer-events-none absolute right-2.5 top-2.5 h-4 w-4 text-slate-400" />
      </div>
      {selected && !compact && (
        <div className="mt-2 space-y-1.5">
          <p className="text-xs text-slate-500">{selected.description}</p>
          <div className="flex flex-wrap gap-1">
            {selected.requires_api_key && <Badge tone="amber"><KeyRound className="h-3 w-3" /> API key</Badge>}
            {selected.gpu_recommended && <Badge tone="indigo"><Cpu className="h-3 w-3" /> GPU recommended</Badge>}
            {selected.tags.slice(0, 3).map((t) => <Badge key={t}>{t}</Badge>)}
          </div>
          {!selected.available && <p className="text-xs text-red-600">{selected.unavailable_reason}</p>}
        </div>
      )}
      {kind === "llm" && value.name === "ollama" && <OllamaModelHint value={value} onChange={onChange} />}
      {showParams && selected && (
        <div className="mt-3 border-t border-slate-200 pt-3">
          <ParamsForm
            schema={selected.params_schema}
            values={value.params}
            disabled={disabled}
            onChange={(params) => onChange({ ...value, params })}
          />
        </div>
      )}
    </div>
  );
}

/** Quick-pick of models actually pulled into the local Ollama server. */
function OllamaModelHint({ value, onChange }: { value: ComponentChoice; onChange: (c: ComponentChoice) => void }) {
  const { data } = useOllamaModels();
  const models = data?.models ?? [];
  const current = (value.params.model as string | undefined) ?? "llama3.2:3b";
  if (!models.length) {
    return <p className="mt-1.5 text-xs text-amber-600">Ollama not reachable or no models pulled. Run <code>ollama pull llama3.2:3b</code>.</p>;
  }
  return (
    <div className="mt-2 flex flex-wrap gap-1">
      {models.map((m) => (
        <button
          key={m}
          type="button"
          onClick={() => onChange({ ...value, params: { ...value.params, model: m } })}
          className={clsx(
            "rounded-full border px-2 py-0.5 text-xs",
            m === current ? "border-indigo-500 bg-indigo-50 text-indigo-700" : "border-slate-200 text-slate-600 hover:bg-slate-100",
          )}
        >
          {m}
        </button>
      ))}
    </div>
  );
}

/** Pick the first available component, preferring the given names in order. */
export function defaultChoice(names: string[], available: { name: string; available: boolean }[]): ComponentChoice {
  const ok = new Set(available.filter((c) => c.available).map((c) => c.name));
  const name = names.find((n) => ok.has(n)) ?? available.find((c) => c.available)?.name ?? names[0] ?? "";
  return { name, params: {} };
}

/** Local first; on the hosted demo (no Ollama) this falls through to Groq. */
export const LLM_PREFERENCE = ["ollama", "groq", "openai"];

/**
 * An LLM choice that stays usable: once the catalogue loads, an unavailable
 * default (Ollama on the hosted demo) is swapped for the first available LLM.
 */
export function useAvailableLlm(initial: ComponentChoice): [ComponentChoice, (choice: ComponentChoice) => void] {
  const { data: catalogue } = useCatalogue();
  const [llm, setLlm] = useState<ComponentChoice>(initial);
  useEffect(() => {
    if (!catalogue) return;
    if (!catalogue.llm.some((c) => c.name === llm.name && c.available)) {
      setLlm(defaultChoice(LLM_PREFERENCE, catalogue.llm));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [catalogue]);
  return [llm, setLlm];
}
