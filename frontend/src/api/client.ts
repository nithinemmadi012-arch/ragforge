import type {
  IdpRequest,
  IdpResult,
  IdpTemplate,
  Answer,
  ApiErrorBody,
  Catalogue,
  Collection,
  CollectionConfig,
  ComponentChoice,
  DocumentRecord,
  EvalCase,
  EvalDataset,
  EvalDatasetSummary,
  EvalRun,
  EvalRunRequest,
  EvalRunSummary,
  Health,
  Job,
  ParseComparison,
  QueryOptions,
} from "./types";

export const API_BASE = `${(import.meta.env.VITE_API_URL ?? "").replace(/\/$/, "")}/api/v1`;

/** Error carrying the backend's structured error body. */
export class ApiError extends Error {
  constructor(
    public status: number,
    public body: ApiErrorBody,
  ) {
    super(body.message);
  }

  /** Human-readable message including validation details when present. */
  get detail(): string {
    const errors = this.body.details?.errors;
    if (Array.isArray(errors) && errors.length) {
      const first = errors[0] as { loc?: unknown[]; msg?: string };
      return `${this.body.message}: ${first.loc?.slice(-1).join(".") ?? ""} ${first.msg ?? ""}`.trim();
    }
    return this.body.message;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch {
    throw new ApiError(0, {
      error: "NetworkError",
      message: "Cannot reach the RAGForge API. Is the backend running on port 8000?",
    });
  }
  if (!response.ok) {
    let body: ApiErrorBody;
    try {
      body = await response.json();
    } catch {
      body = { error: "HttpError", message: `${response.status} ${response.statusText}` };
    }
    throw new ApiError(response.status, body);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const UPLOAD_BATCH = 5;

export const api = {
  health: () => request<Health>("/health"),
  components: () => request<Catalogue>("/components"),
  ollamaModels: () => request<{ models: string[] }>("/components/llm/ollama/models"),

  collections: () => request<Collection[]>("/collections"),
  collection: (id: string) => request<Collection>(`/collections/${id}`),
  createCollection: (body: { name: string; description: string; config: CollectionConfig }) =>
    request<Collection>("/collections", json(body)),
  deleteCollection: (id: string) => request<void>(`/collections/${id}`, { method: "DELETE" }),

  documents: (collectionId: string) => request<DocumentRecord[]>(`/collections/${collectionId}/documents`),
  /** Uploads in batches of UPLOAD_BATCH files: the server holds a request's files in memory. */
  uploadDocuments: async (collectionId: string, files: File[]) => {
    const jobs: Job[] = [];
    for (let i = 0; i < files.length; i += UPLOAD_BATCH) {
      const form = new FormData();
      files.slice(i, i + UPLOAD_BATCH).forEach((f) => form.append("files", f));
      jobs.push(...(await request<Job[]>(`/collections/${collectionId}/documents`, { method: "POST", body: form })));
    }
    return jobs;
  },
  deleteDocument: (collectionId: string, documentId: string) =>
    request<void>(`/collections/${collectionId}/documents/${documentId}`, { method: "DELETE" }),

  job: (id: string) => request<Job>(`/jobs/${id}`),

  query: (collectionId: string, question: string, options: QueryOptions) =>
    request<Answer>(`/collections/${collectionId}/query`, json({ question, ...options })),

  evalDatasets: () => request<EvalDatasetSummary[]>("/eval/datasets"),
  evalDataset: (id: string) => request<EvalDataset>(`/eval/datasets/${id}`),
  createEvalDataset: (body: { name: string; description: string; cases: EvalCase[] }) =>
    request<EvalDataset>("/eval/datasets", json(body)),
  generateEvalDataset: (body: {
    collection_id: string;
    name: string;
    llm: ComponentChoice;
    num_questions: number;
  }) => request<EvalDataset>("/eval/datasets/generate", json(body)),
  deleteEvalDataset: (id: string) => request<void>(`/eval/datasets/${id}`, { method: "DELETE" }),

  evalRuns: () => request<EvalRunSummary[]>("/eval/runs"),
  evalRun: (id: string) => request<EvalRun>(`/eval/runs/${id}`),
  startEvalRun: (body: EvalRunRequest) => request<EvalRun>("/eval/runs", json(body)),
  deleteEvalRun: (id: string) => request<void>(`/eval/runs/${id}`, { method: "DELETE" }),

  parse: (file: File, parsers: string[], params: Record<string, unknown> = {}) => {
    const form = new FormData();
    form.append("file", file);
    form.append("parsers", parsers.join(","));
    form.append("params", JSON.stringify(params));
    return request<ParseComparison>("/parse", { method: "POST", body: form });
  },

  // document AI
  idpTemplates: () => request<IdpTemplate[]>("/idp/templates"),
  idpExtract: ({ file, options }: { file: File; options: IdpRequest }) => {
    const form = new FormData();
    form.append("file", file);
    form.append("options", JSON.stringify(options));
    return request<IdpResult>("/idp/extract", { method: "POST", body: form });
  },
};
