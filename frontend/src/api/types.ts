// Mirrors backend/app/domain/models.py and the /api/v1 responses.

export type ComponentKind =
  | "parser"
  | "chunker"
  | "embedder"
  | "vector_store"
  | "retriever"
  | "reranker"
  | "llm"
  | "classifier"
  | "extractor";

export interface JsonSchemaProperty {
  type?: string;
  title?: string;
  description?: string;
  default?: unknown;
  minimum?: number;
  maximum?: number;
  enum?: unknown[];
  items?: { type?: string };
  anyOf?: JsonSchemaProperty[];
  prefixItems?: JsonSchemaProperty[];
}

export interface ParamsSchema {
  properties?: Record<string, JsonSchemaProperty>;
  required?: string[];
}

export interface ComponentInfo {
  name: string;
  kind: ComponentKind;
  label: string;
  description: string;
  available: boolean;
  unavailable_reason: string | null;
  requires: string[];
  requires_api_key: boolean;
  gpu_recommended: boolean;
  demo_safe: boolean;
  tags: string[];
  params_schema: ParamsSchema;
}

export type Catalogue = Record<ComponentKind, ComponentInfo[]>;

export interface ComponentChoice {
  name: string;
  params: Record<string, unknown>;
}

export interface CollectionConfig {
  parser: ComponentChoice;
  chunker: ComponentChoice;
  embedder: ComponentChoice;
  vector_store: ComponentChoice;
}

export interface Collection {
  id: string;
  name: string;
  description: string;
  config: CollectionConfig;
  dimension: number;
  document_count: number;
  chunk_count: number;
  created_at: string;
}

export type DocumentStatus = "pending" | "processing" | "ready" | "failed";

export interface DocumentRecord {
  id: string;
  collection_id: string;
  filename: string;
  content_type: string;
  size_bytes: number;
  status: DocumentStatus;
  page_count: number;
  chunk_count: number;
  error: string | null;
  created_at: string;
}

export type JobStatus = "queued" | "running" | "succeeded" | "failed";

export interface Job {
  id: string;
  collection_id: string;
  document_id: string | null;
  status: JobStatus;
  stage: string | null;
  progress: number;
  message: string;
  timings_ms: Record<string, number>;
  error: string | null;
}

export interface Chunk {
  id: string;
  document_id: string;
  text: string;
  index: number;
  page: number | null;
  metadata: Record<string, unknown>;
}

export interface ScoredChunk {
  chunk: Chunk;
  score: number;
  scores: Record<string, number>;
}

export interface QueryOptions {
  retriever: ComponentChoice;
  reranker: ComponentChoice;
  llm: ComponentChoice | null;
  top_k: number;
  top_n: number;
}

export interface Answer {
  question: string;
  answer: string | null;
  contexts: ScoredChunk[];
  retrieved: ScoredChunk[];
  timings_ms: Record<string, number>;
  options: QueryOptions;
}

export interface ParserResult {
  parser: string;
  ok: boolean;
  elapsed_ms: number;
  error?: string;
  page_count?: number;
  char_count?: number;
  ocr_pages?: number;
  tables?: string[];
  metadata?: Record<string, unknown>;
  pages?: { number: number; text: string; ocr: boolean; blocks: number }[];
}

export interface ParseComparison {
  filename: string;
  content_type: string;
  results: ParserResult[];
}

export interface Health {
  status: string;
  app: string;
  version: string;
  profile: string;
  components: Record<string, number>;
}

// ---------------------------------------------------------------- evaluation
// Mirrors backend/app/domain/evaluation.py

export interface EvalCase {
  id?: string;
  question: string;
  reference_answer?: string | null;
  evidence: string[];
  metadata?: Record<string, unknown>;
}

export interface EvalDataset {
  id: string;
  name: string;
  description: string;
  cases: EvalCase[];
  created_at: string;
}

export interface EvalDatasetSummary {
  id: string;
  name: string;
  description: string;
  case_count: number;
  created_at: string;
}

export interface EvalConfig {
  label: string;
  retriever: ComponentChoice;
  reranker: ComponentChoice;
  top_k: number;
  top_n: number;
}

export interface EvalRunRequest {
  dataset_id: string;
  collection_ids: string[];
  configs: EvalConfig[];
  k_values: number[];
  llm: ComponentChoice | null;
  match_threshold: number;
}

export interface CaseResult {
  case_id: string;
  question: string;
  relevant_ranks: number[];
  evidence_found: Record<string, number>;
  metrics: Record<string, number>;
  timings_ms: Record<string, number>;
  answer: string | null;
  top_chunk: string | null;
  error: string | null;
}

export interface LatencyStats {
  mean: number;
  p50: number;
  p95: number;
}

export interface CellResult {
  collection_id: string;
  collection_name: string;
  pipeline: Record<string, string>;
  config: EvalConfig;
  metrics: Record<string, number>;
  latency_ms: Record<string, LatencyStats>;
  cases: CaseResult[];
  errors: number;
  error: string | null;
}

export interface EvalRun {
  id: string;
  dataset_id: string;
  dataset_name: string;
  request: EvalRunRequest;
  status: JobStatus;
  progress: number;
  message: string;
  error: string | null;
  results: CellResult[];
  created_at: string;
  updated_at: string;
}

export interface EvalRunSummary {
  id: string;
  dataset_id: string;
  dataset_name: string;
  status: JobStatus;
  progress: number;
  message: string;
  error: string | null;
  cells: number;
  created_at: string;
  updated_at: string;
}

// ---------------------------------------------------------------- document AI
// Mirrors backend/app/domain/idp.py

export type FieldType = "string" | "number" | "money" | "date" | "email" | "phone";

export interface FieldSpec {
  name: string;
  type: FieldType;
  description?: string;
  aliases?: string[];
  pattern?: string | null;
  required?: boolean;
}

export interface IdpTemplate {
  name: string;
  label: string;
  description: string;
  matches: string[];
  fields: FieldSpec[];
}

export interface Classification {
  label: string;
  confidence: number;
  scores: Record<string, number>;
  classifier: string;
  elapsed_ms: number;
}

export interface ExtractedField {
  name: string;
  type: FieldType;
  value: string | number | null;
  raw: string | null;
  currency: string | null;
  confidence: number;
  valid: boolean;
  issue: string | null;
  source: string | null;
  page: number | null;
  match_text: string | null;
  evidence: string | null;
}

export interface IdpRequest {
  parser: ComponentChoice;
  classifier: ComponentChoice | null;
  extractor: ComponentChoice;
  llm: ComponentChoice | null;
  template: string | null;
  fields: FieldSpec[];
}

export interface IdpResult {
  id: string;
  filename: string;
  content_type: string;
  parser: string;
  page_count: number;
  ocr_pages: number;
  classification: Classification | null;
  template: string | null;
  extractor: string;
  fields: ExtractedField[];
  pages: { number: number; text: string; ocr: boolean }[];
  timings_ms: Record<string, number>;
  warnings: string[];
}

export interface ApiErrorBody {
  error: string;
  message: string;
  details?: Record<string, unknown>;
  request_id?: string;
}
