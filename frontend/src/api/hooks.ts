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
};

export const useHealth = () => useQuery({ queryKey: keys.health, queryFn: api.health, refetchInterval: 30_000 });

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
