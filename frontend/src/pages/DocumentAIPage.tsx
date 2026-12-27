import clsx from "clsx";
import { AlertTriangle, CheckCircle2, Download, FileSearch, Plus, ScanText, Upload, X } from "lucide-react";
import { Fragment, useMemo, useRef, useState } from "react";
import { useIdpExtract, useIdpTemplates } from "../api/hooks";
import type { ComponentChoice, ExtractedField, FieldSpec, FieldType, IdpRequest, IdpResult } from "../api/types";
import { ComponentPicker, useAvailableLlm } from "../components/ComponentPicker";
import { Badge, Button, Card, Empty, ErrorBox, formatMs } from "../components/ui";
import { downloadText, toCsv } from "../lib/datasetIO";
import { PageHeader } from "./CollectionsPage";

const FIELD_TYPES: FieldType[] = ["string", "number", "money", "date", "email", "phone"];
const LLM_DEFAULT: ComponentChoice = { name: "ollama", params: { model: "llama3.2:3b" } };
const NEEDS_LLM = new Set(["llm", "llm-zero-shot"]);

export function DocumentAIPage() {
  const templates = useIdpTemplates();
  const extract = useIdpExtract();
  const [file, setFile] = useState<File | null>(null);
  const [parser, setParser] = useState<ComponentChoice>({ name: "auto", params: {} });
  const [useClassifier, setUseClassifier] = useState(true);
  const [classifier, setClassifier] = useState<ComponentChoice>({ name: "keyword", params: {} });
  const [extractor, setExtractor] = useState<ComponentChoice>({ name: "hybrid", params: {} });
  const [useLlm, setUseLlm] = useState(false);
  const [llm, setLlm] = useAvailableLlm(LLM_DEFAULT);
  const [mode, setMode] = useState<string>("auto"); // "auto" | template name | "custom"
  const [custom, setCustom] = useState<FieldSpec[]>([{ name: "", type: "string", aliases: [] }]);
  const [selected, setSelected] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  const llmRequired = NEEDS_LLM.has(extractor.name) || (useClassifier && NEEDS_LLM.has(classifier.name));
  const llmOn = useLlm || llmRequired;
  const customFields = custom.filter((f) => f.name.trim());
  const canRun = !!file && (mode !== "custom" || customFields.length > 0);

  const run = () => {
    if (!file) return;
    const options: IdpRequest = {
      parser,
      classifier: useClassifier ? classifier : null,
      extractor,
      llm: llmOn ? llm : null,
      template: mode === "custom" ? null : mode,
      fields: mode === "custom" ? customFields.map((f) => ({ ...f, name: f.name.trim() })) : [],
    };
    setSelected(null);
    extract.mutate({ file, options });
  };

  const startFromTemplate = (name: string) => {
    const t = templates.data?.find((x) => x.name === name);
    if (t) {
      setCustom(t.fields.map((f) => ({ ...f })));
      setMode("custom");
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Document AI"
        subtitle="Classify a document and pull out typed fields: invoices, receipts, resumes or your own schema. Every value comes with a confidence score and the text it was found in."
      />
      <div className="grid gap-6 xl:grid-cols-[24rem_1fr]">
        <Card title="Setup">
          <div className="space-y-4">
            <div
              onClick={() => input.current?.click()}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
              }}
              className="flex cursor-pointer flex-col items-center gap-1 rounded-lg border-2 border-dashed border-slate-300 px-4 py-6 text-center hover:border-indigo-400 hover:bg-indigo-50/40"
            >
              <Upload className="h-5 w-5 text-slate-400" />
              <p className="text-sm font-medium text-slate-700">{file ? file.name : "Drop a PDF, image or DOCX"}</p>
              <p className="text-xs text-slate-500">{file ? `${(file.size / 1024).toFixed(0)} KB · click to change` : "or click to choose"}</p>
              <input ref={input} type="file" className="hidden" accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff,.bmp,.docx,.txt,.md"
                onChange={(e) => e.target.files?.[0] && setFile(e.target.files[0])} />
            </div>

            <ComponentPicker kind="parser" value={parser} onChange={setParser} />

            <div className="space-y-2">
              <label className="flex items-center gap-2 text-sm text-slate-700">
                <input type="checkbox" checked={useClassifier} onChange={(e) => setUseClassifier(e.target.checked)} />
                Classify the document type
              </label>
              {useClassifier && <ComponentPicker kind="classifier" value={classifier} onChange={setClassifier} />}
            </div>

            <ComponentPicker kind="extractor" value={extractor} onChange={setExtractor} />

            <div className="space-y-2">
              <label className="flex items-center gap-2 text-sm text-slate-700">
                <input type="checkbox" checked={llmOn} disabled={llmRequired} onChange={(e) => setUseLlm(e.target.checked)} />
                Use an LLM {llmRequired ? "(required by your choices)" : extractor.name === "hybrid" ? "for fields the rules miss" : ""}
              </label>
              {llmOn && <ComponentPicker kind="llm" value={llm} onChange={setLlm} />}
            </div>

            <div>
              <span className="label">Fields</span>
              <select className="input" value={mode} onChange={(e) => setMode(e.target.value)}>
                <option value="auto">Auto: template for the detected type</option>
                {templates.data?.map((t) => (
                  <option key={t.name} value={t.name}>{t.label} ({t.fields.length} fields)</option>
                ))}
                <option value="custom">Custom fields</option>
              </select>
              {mode !== "custom" && mode !== "auto" && (
                <button className="mt-1 text-xs text-indigo-600 hover:text-indigo-500" onClick={() => startFromTemplate(mode)}>
                  Customise this template
                </button>
              )}
              {mode === "custom" && <FieldEditor fields={custom} onChange={setCustom} />}
            </div>

            <ErrorBox error={extract.error} />
            <Button className="w-full" onClick={run} loading={extract.isPending} disabled={!canRun}>
              <ScanText className="h-4 w-4" /> {extract.isPending ? "Reading document..." : "Extract"}
            </Button>
          </div>
        </Card>

        <div className="min-w-0 space-y-6">
          {extract.data ? (
            <Results result={extract.data} selected={selected} onSelect={setSelected} />
          ) : (
            <Empty icon={<FileSearch className="h-8 w-8" />} title="No document yet">
              Upload an invoice, receipt, resume or any other document and press Extract.
            </Empty>
          )}
        </div>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ field editor

function FieldEditor({ fields, onChange }: { fields: FieldSpec[]; onChange: (f: FieldSpec[]) => void }) {
  const update = (i: number, patch: Partial<FieldSpec>) => onChange(fields.map((f, j) => (j === i ? { ...f, ...patch } : f)));
  return (
    <div className="mt-2 space-y-2">
      {fields.map((f, i) => (
        <div key={i} className="rounded-md border border-slate-200 bg-slate-50/60 p-2">
          <div className="flex gap-2">
            <input className="input py-1 text-xs" placeholder="field_name" value={f.name} onChange={(e) => update(i, { name: e.target.value })} />
            <select className="input w-28 py-1 text-xs" value={f.type} onChange={(e) => update(i, { type: e.target.value as FieldType })}>
              {FIELD_TYPES.map((t) => <option key={t}>{t}</option>)}
            </select>
            <button className="text-slate-400 hover:text-red-500" title="Remove" onClick={() => onChange(fields.filter((_, j) => j !== i))}>
              <X className="h-4 w-4" />
            </button>
          </div>
          <input className="input mt-1 py-1 text-xs" placeholder="labels in the document, comma separated (optional)"
            value={(f.aliases ?? []).join(", ")}
            onChange={(e) => update(i, { aliases: e.target.value.split(",").map((a) => a.trim()).filter(Boolean) })} />
        </div>
      ))}
      <button className="flex items-center gap-1 text-xs text-indigo-600 hover:text-indigo-500 disabled:opacity-40" disabled={fields.length >= 40}
        onClick={() => onChange([...fields, { name: "", type: "string", aliases: [] }])}>
        <Plus className="h-3.5 w-3.5" /> Add field
      </button>
    </div>
  );
}

// ------------------------------------------------------------------ results

function formatValue(f: ExtractedField): string {
  if (f.value === null) return "-";
  if (f.type === "money" && typeof f.value === "number") {
    return (f.currency ? `${f.currency} ` : "") + f.value.toLocaleString(undefined, { maximumFractionDigits: 2 });
  }
  if (typeof f.value === "number") return f.value.toLocaleString();
  return f.value;
}

function confidenceTone(c: number) {
  return c >= 0.75 ? "bg-emerald-500" : c >= 0.5 ? "bg-amber-500" : "bg-red-500";
}

function Results({ result, selected, onSelect }: { result: IdpResult; selected: string | null; onSelect: (n: string | null) => void }) {
  const found = result.fields.filter((f) => f.value !== null).length;
  const active = result.fields.find((f) => f.name === selected) ?? null;

  const exportJson = () =>
    downloadText(
      `${result.filename}.fields.json`,
      JSON.stringify(Object.fromEntries(result.fields.map((f) => [f.name, f.value])), null, 2),
      "application/json",
    );
  const exportCsv = () =>
    downloadText(
      `${result.filename}.fields.csv`,
      toCsv(["field", "value", "currency", "confidence", "page", "issue"],
        result.fields.map((f) => [f.name, f.value, f.currency, f.confidence, f.page, f.issue])),
    );

  return (
    <>
      <Card
        title={
          <span className="flex flex-wrap items-center gap-2">
            {result.filename}
            {result.classification && <Badge tone="indigo">{result.classification.label}</Badge>}
            {result.template && <Badge>template: {result.template}</Badge>}
          </span>
        }
        actions={
          <div className="flex gap-3 text-xs">
            <button className="flex items-center gap-1 text-indigo-600 hover:text-indigo-500" onClick={exportJson}><Download className="h-3.5 w-3.5" /> JSON</button>
            <button className="flex items-center gap-1 text-indigo-600 hover:text-indigo-500" onClick={exportCsv}><Download className="h-3.5 w-3.5" /> CSV</button>
          </div>
        }
      >
        <div className="flex flex-wrap gap-x-6 gap-y-1 text-xs text-slate-500">
          <span>{result.page_count} page{result.page_count === 1 ? "" : "s"}{result.ocr_pages ? ` (${result.ocr_pages} OCR)` : ""}</span>
          <span>parser: {result.parser}</span>
          <span>extractor: {result.extractor}</span>
          <span>{found}/{result.fields.length} fields found</span>
          {Object.entries(result.timings_ms).map(([k, v]) => <span key={k}>{k}: {formatMs(v)}</span>)}
        </div>
        {result.warnings.map((w) => (
          <p key={w} className="mt-2 flex items-center gap-1 text-xs text-amber-700"><AlertTriangle className="h-3.5 w-3.5" /> {w}</p>
        ))}
        {result.classification && <ClassificationBars scores={result.classification.scores} classifier={result.classification.classifier} />}
      </Card>

      <Card title="Extracted fields">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-slate-500">
              <tr>
                <th className="py-1.5 pr-3 font-medium">Field</th>
                <th className="py-1.5 pr-3 font-medium">Value</th>
                <th className="py-1.5 pr-3 font-medium">Confidence</th>
                <th className="py-1.5 pr-3 font-medium">Source</th>
                <th className="py-1.5 font-medium">Evidence</th>
              </tr>
            </thead>
            <tbody>
              {result.fields.map((f) => (
                <tr key={f.name} onClick={() => onSelect(f.name === selected ? null : f.name)}
                  className={clsx("cursor-pointer border-t border-slate-100 align-top hover:bg-slate-50", f.name === selected && "bg-indigo-50/60")}>
                  <td className="py-2 pr-3">
                    <p className="font-medium text-slate-800">{f.name}</p>
                    <p className="text-xs text-slate-400">{f.type}</p>
                  </td>
                  <td className="py-2 pr-3">
                    <span className={clsx("inline-flex items-center gap-1", f.value === null ? "text-slate-400" : "text-slate-900")}>
                      {f.value !== null && (f.valid && !f.issue
                        ? <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-500" />
                        : <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-500" />)}
                      {formatValue(f)}
                    </span>
                    {f.issue && <p className="text-xs text-slate-500">{f.issue}</p>}
                  </td>
                  <td className="py-2 pr-3">
                    {f.value !== null && (
                      <div className="flex items-center gap-2">
                        <div className="h-1.5 w-16 overflow-hidden rounded-full bg-slate-100">
                          <div className={clsx("h-full rounded-full", confidenceTone(f.confidence))} style={{ width: `${f.confidence * 100}%` }} />
                        </div>
                        <span className="text-xs tabular-nums text-slate-500">{Math.round(f.confidence * 100)}%</span>
                      </div>
                    )}
                  </td>
                  <td className="py-2 pr-3 text-xs text-slate-500">{f.source ?? "-"}{f.page ? ` · p${f.page}` : ""}</td>
                  <td className="max-w-sm py-2 text-xs text-slate-600">
                    {f.evidence ? <Highlighted text={f.evidence} match={f.match_text} /> : "-"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card title="Document text">
        <p className="mb-2 text-xs text-slate-500">
          {active?.match_text ? `Showing where "${active.name}" was found.` : "Click a field above to highlight it here."}
        </p>
        <div className="max-h-[32rem] space-y-4 overflow-auto">
          {result.pages.map((p) => (
            <div key={p.number}>
              <p className="mb-1 text-xs font-medium text-slate-400">Page {p.number}{p.ocr ? " · OCR" : ""}</p>
              <pre className="whitespace-pre-wrap rounded-md bg-slate-50 p-3 font-mono text-xs text-slate-700">
                <Highlighted text={p.text} match={active && active.page === p.number ? active.match_text : null} />
              </pre>
            </div>
          ))}
        </div>
      </Card>
    </>
  );
}

function ClassificationBars({ scores, classifier }: { scores: Record<string, number>; classifier: string }) {
  const entries = Object.entries(scores);
  return (
    <div className="mt-4 space-y-1.5">
      <p className="label">Document type ({classifier})</p>
      {entries.map(([label, score], i) => (
        <div key={label} className="flex items-center gap-3 text-xs">
          <span className={clsx("w-36 truncate", i === 0 ? "font-semibold text-slate-800" : "text-slate-600")}>{label}</span>
          <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-100">
            <div className={clsx("h-full rounded-full", i === 0 ? "bg-indigo-500" : "bg-slate-300")} style={{ width: `${Math.max(1, score * 100)}%` }} />
          </div>
          <span className="w-12 text-right tabular-nums text-slate-500">{(score * 100).toFixed(1)}%</span>
        </div>
      ))}
    </div>
  );
}

/** Marks the first occurrence of ``match`` inside ``text``. */
function Highlighted({ text, match }: { text: string; match: string | null | undefined }) {
  const parts = useMemo(() => {
    if (!match) return null;
    const at = text.indexOf(match);
    return at === -1 ? null : [text.slice(0, at), text.slice(at, at + match.length), text.slice(at + match.length)];
  }, [text, match]);
  if (!parts) return <>{text}</>;
  return (
    <Fragment>
      {parts[0]}
      <mark className="rounded bg-amber-200 px-0.5 text-slate-900">{parts[1]}</mark>
      {parts[2]}
    </Fragment>
  );
}
