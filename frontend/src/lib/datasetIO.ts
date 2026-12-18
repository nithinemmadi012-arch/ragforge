import type { EvalCase } from "../api/types";

/**
 * RFC 4180 CSV parser (a small state machine): handles quoted fields, escaped
 * quotes ("") and commas/newlines inside quotes. Returns rows of cells.
 */
export function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          cell += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  if (cell !== "" || row.length) {
    row.push(cell);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => c.trim() !== ""));
}

const splitEvidence = (value: unknown): string[] =>
  Array.isArray(value)
    ? value.map(String).map((s) => s.trim()).filter(Boolean)
    : typeof value === "string"
      ? value.split("|").map((s) => s.trim()).filter(Boolean)
      : [];

function toCase(raw: Record<string, unknown>, where: string): EvalCase {
  const question = String(raw.question ?? "").trim();
  const reference = raw.reference_answer ?? raw.answer;
  const reference_answer = reference == null || String(reference).trim() === "" ? null : String(reference).trim();
  const evidence = splitEvidence(raw.evidence);
  if (!question) throw new Error(`${where}: "question" is empty`);
  if (!evidence.length && !reference_answer) {
    throw new Error(`${where}: needs "evidence" or "reference_answer" to judge against`);
  }
  return { question, reference_answer, evidence };
}

/**
 * Parse a dataset from JSON (an array of cases, or {"cases": [...]}) or CSV with
 * a header row: question, reference_answer (or answer), evidence ("|"-separated).
 */
export function parseDataset(text: string): EvalCase[] {
  const trimmed = text.trim();
  if (!trimmed) throw new Error("Nothing to import");
  if (trimmed.startsWith("[") || trimmed.startsWith("{")) {
    let data: unknown;
    try {
      data = JSON.parse(trimmed);
    } catch (e) {
      throw new Error(`Invalid JSON: ${(e as Error).message}`);
    }
    const list = Array.isArray(data) ? data : (data as { cases?: unknown }).cases;
    if (!Array.isArray(list) || !list.length) throw new Error('JSON must be a non-empty array of cases or {"cases": [...]}');
    return list.map((item, i) => toCase(item as Record<string, unknown>, `Case ${i + 1}`));
  }
  const [header, ...rows] = parseCsv(trimmed);
  if (!header || !rows.length) throw new Error("CSV needs a header row and at least one case");
  const cols = header.map((h) => h.trim().toLowerCase());
  if (!cols.includes("question")) throw new Error('CSV header must include a "question" column');
  return rows.map((cells, i) =>
    toCase(Object.fromEntries(cols.map((c, j) => [c, cells[j] ?? ""])), `Row ${i + 2}`),
  );
}

const csvCell = (value: unknown) => {
  const s = value == null ? "" : String(value);
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};

export function toCsv(header: string[], rows: unknown[][]): string {
  return [header, ...rows].map((r) => r.map(csvCell).join(",")).join("\n");
}

export function downloadText(filename: string, text: string, type = "text/csv") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export const SAMPLE_DATASET = `question,reference_answer,evidence
What is the invoice number?,INV-1023,INV-1023
Which company issued the invoice?,TechNova Solutions,
What is the total amount?,"₹75,000","Total Amount ₹75,000"`;
