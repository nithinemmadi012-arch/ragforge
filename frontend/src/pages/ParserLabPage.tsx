import clsx from "clsx";
import { CheckCircle2, FlaskConical, Upload, XCircle } from "lucide-react";
import { useRef, useState } from "react";
import { api } from "../api/client";
import { useComponents } from "../api/hooks";
import type { ParseComparison, ParserResult } from "../api/types";
import { Badge, Button, Card, Empty, ErrorBox, formatMs } from "../components/ui";
import { PageHeader } from "./CollectionsPage";

/** Upload one file, run it through several parsers, compare text + speed. */
export function ParserLabPage() {
  const parsers = useComponents("parser");
  const [file, setFile] = useState<File | null>(null);
  const [selected, setSelected] = useState<string[]>(["pymupdf"]);
  const [result, setResult] = useState<ParseComparison | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const toggle = (name: string) =>
    setSelected((s) => (s.includes(name) ? s.filter((n) => n !== name) : [...s, name]));

  const run = async () => {
    if (!file || !selected.length) return;
    setBusy(true);
    setError(null);
    try {
      setResult(await api.parse(file, selected));
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };

  const fastest = result?.results.filter((r) => r.ok).sort((x, y) => x.elapsed_ms - y.elapsed_ms)[0]?.parser;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Parser Lab"
        subtitle="Run the same document through several parsers and compare extracted text, OCR usage, tables and speed."
      />
      <Card>
        <div className="flex flex-wrap items-center gap-3">
          <Button variant="secondary" onClick={() => input.current?.click()}>
            <Upload className="h-4 w-4" /> {file ? file.name : "Choose file"}
          </Button>
          <input
            ref={input}
            type="file"
            className="hidden"
            accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff,.bmp,.docx,.txt,.md"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
          <Button onClick={run} loading={busy} disabled={!file || !selected.length}>
            <FlaskConical className="h-4 w-4" /> Parse with {selected.length} parser{selected.length === 1 ? "" : "s"}
          </Button>
        </div>
        <div className="mt-4 flex flex-wrap gap-2">
          {parsers.map((p) => (
            <button
              key={p.name}
              type="button"
              disabled={!p.available}
              title={p.available ? p.description : p.unavailable_reason ?? ""}
              onClick={() => toggle(p.name)}
              className={clsx(
                "rounded-full border px-3 py-1 text-sm transition",
                !p.available && "cursor-not-allowed border-dashed text-slate-400",
                p.available && selected.includes(p.name)
                  ? "border-indigo-500 bg-indigo-50 text-indigo-700"
                  : p.available && "border-slate-300 text-slate-600 hover:bg-slate-50",
              )}
            >
              {p.label}
            </button>
          ))}
        </div>
        <p className="mt-2 text-xs text-slate-400">Greyed-out parsers need a package, API key or binary; hover to see which.</p>
      </Card>
      <ErrorBox error={error} />
      {!result && !busy && (
        <Empty icon={<FlaskConical className="h-8 w-8" />} title="Pick a file and some parsers">
          Results appear side by side, with timing and what each parser extracted per page.
        </Empty>
      )}
      {result && (
        <div className="grid gap-4" style={{ gridTemplateColumns: `repeat(${Math.min(result.results.length, 3)}, minmax(0, 1fr))` }}>
          {result.results.map((r) => <ParserColumn key={r.parser} result={r} fastest={r.parser === fastest} />)}
        </div>
      )}
    </div>
  );
}

function ParserColumn({ result, fastest }: { result: ParserResult; fastest: boolean }) {
  const [page, setPage] = useState(0);
  const pages = result.pages ?? [];
  const current = pages[page];
  return (
    <Card
      title={
        <span className="flex items-center gap-2">
          {result.ok ? <CheckCircle2 className="h-4 w-4 text-emerald-500" /> : <XCircle className="h-4 w-4 text-red-500" />}
          {result.parser}
        </span>
      }
      actions={<Badge tone={fastest ? "green" : "slate"}>{formatMs(result.elapsed_ms)}{fastest ? " · fastest" : ""}</Badge>}
    >
      {!result.ok ? (
        <ErrorBox error={result.error} />
      ) : (
        <div className="space-y-3">
          <div className="flex flex-wrap gap-1.5">
            <Badge>{result.page_count} pages</Badge>
            <Badge>{result.char_count?.toLocaleString()} chars</Badge>
            {Boolean(result.ocr_pages) && <Badge tone="amber">{result.ocr_pages} OCR pages</Badge>}
            {Boolean(result.tables?.length) && <Badge tone="indigo">{result.tables?.length} tables</Badge>}
          </div>
          {pages.length > 1 && (
            <div className="flex flex-wrap gap-1">
              {pages.map((p, i) => (
                <button
                  key={p.number}
                  onClick={() => setPage(i)}
                  className={clsx(
                    "rounded px-2 py-0.5 text-xs",
                    i === page ? "bg-indigo-600 text-white" : "bg-slate-100 text-slate-600 hover:bg-slate-200",
                  )}
                >
                  p.{p.number}
                </button>
              ))}
            </div>
          )}
          <pre className="max-h-[480px] overflow-auto whitespace-pre-wrap rounded-lg bg-slate-50 p-3 font-mono text-xs leading-relaxed text-slate-700">
            {current?.text || "(no text extracted)"}
          </pre>
        </div>
      )}
    </Card>
  );
}
