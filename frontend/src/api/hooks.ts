import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "./client";
import type { CollectionConfig, ComponentKind, ComponentInfo } from "./types";

export const keys = {
  health: ["health"] as const,
  components: ["components"] as const,
  ollamaModels: ["ollama-models"] as const,
  collections: ["collections"] as const,
  collection: (id: string) => ["collections", id] as const,
  documents: (id: string) => ["collections", id, "documents"] as const,
  evalDatasets: ["eval", "datasets"] as const,
  evalDataset: (id: string) => ["eval", "datasets", id] as const,
  evalRuns: ["eval", "runs"] as const,
  evalRun: (id: string) => ["eval", "runs", id] as const,
};

const isActive = (status?: string) => status === "queued" || status === "running";

export const useEvalDatasets = () => useQuery({ queryKey: keys.evalDatasets, queryFn: api.evalDatasets });

export const useEvalDataset = (id: string | null) =>
  useQuery({ queryKey: keys.evalDataset(id ?? ""), queryFn: () => api.evalDataset(id!), enabled: !!id });

/** Polls while any run is still going, then stops. */
export const useEvalRuns = () =>
  useQuery({
    queryKey: keys.evalRuns,
    queryFn: api.evalRuns,
    refetchInterval: (q) => (q.state.data?.some((r) => isActive(r.status)) ? 1500 : false),
  });

/** Polls one run until it finishes; results appear cell by cell. */
export const useEvalRun = (id: string | null) =>
  useQuery({
    queryKey: keys.evalRun(id ?? ""),
    queryFn: () => api.evalRun(id!),
    enabled: !!id,
    refetchInterval: (q) => (isActive(q.state.data?.status) ? 1000 : false),
  });

export function useEvalMutations() {
  const qc = useQueryClient();
  const refreshDatasets = () => qc.invalidateQueries({ queryKey: keys.evalDatasets });
  const refreshRuns = () => qc.invalidateQueries({ queryKey: keys.evalRuns });
  return {
    createDataset: useMutation({ mutationFn: api.createEvalDataset, onSuccess: refreshDatasets }),
    generateDataset: useMutation({ mutationFn: api.generateEvalDataset, onSuccess: refreshDatasets }),
    deleteDataset: useMutation({
      mutationFn: api.deleteEvalDataset,
      onSuccess: () => Promise.all([refreshDatasets(), refreshRuns()]),
    }),
    startRun: useMutation({ mutationFn: api.startEvalRun, onSuccess: refreshRuns }),
    deleteRun: useMutation({ mutationFn: api.deleteEvalRun, onSuccess: refreshRuns }),
  };
}

export const useIdpTemplates = () =>
  useQuery({ queryKey: ["idp", "templates"], queryFn: api.idpTemplates, staleTime: Infinity });

export const useIdpExtract = () => useMutation({ mutationFn: api.idpExtract });

// Keep retrying while a sleeping free-tier host wakes up (about a minute)
export const useHealth = () =>
  useQuery({ queryKey: keys.health, queryFn: api.health, refetchInterval: 30_000, retry: 20, retryDelay: 3000 });

/** The component catalogue rarely changes, so cache it for the session. */
export const useCatalogue = () =>
  useQuery({ queryKey: keys.components, queryFn: api.components, staleTime: Infinity });

export function useComponents(kind: ComponentKind): ComponentInfo[] {
  return useCatalogue().data?.[kind] ?? [];
}

export const useOllamaModels = () =>
  useQuery({ queryKey: keys.ollamaModels, queryFn: api.ollamaModels, staleTime: 60_000 });

export const useCollections = () => useQuery({ queryKey: keys.collections, queryFn: api.collections });

export const useCollection = (id: string) =>
  useQuery({ queryKey: keys.collection(id), queryFn: () => api.collection(id) });

export const useDocuments = (id: string) =>
  useQuery({ queryKey: keys.documents(id), queryFn: () => api.documents(id) });

export function useCreateCollection() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: { name: string; description: string; config: CollectionConfig }) =>
      api.createCollection(body),
    onSuccess: () => qc.invalidateQueries({ queryKey: keys.collections }),
  });
}

export function useDeleteCollection() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.deleteCollection(id),
    onSuccess: () => qc.invalidateQueries({ queryKey: keys.collections }),
  });
}
