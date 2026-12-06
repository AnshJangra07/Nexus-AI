export interface User {
  id: string; email: string; full_name: string; role: string; department: string; clearance: number;
}
export interface Citation {
  n: number; kind: string; title: string; version: number; version_status: string;
  page: number | null; snippet: string;
}
export interface TraceStep { node: string; ms: number; detail: string }
export interface Answer {
  query_id: string; status: string; answer: string; mode: string; cache_hit: string | null;
  citations: Citation[]; trace: TraceStep[]; latency_ms: number; grounding: number;
  degraded: string[]; conflicts: string[];
}
export interface DocVersion {
  id: string; version: number; status: string; filename: string; chunk_count: number;
  reused_embeddings: number; flagged_chunks: number; error: string | null;
}
export interface Doc {
  id: string; title: string; department: string; document_type: string; classification: string;
  allowed_principals: string[]; versions: DocVersion[];
}

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

let token: string | null = sessionStorage.getItem("nexus_token");
export const setToken = (value: string | null) => {
  token = value;
  value ? sessionStorage.setItem("nexus_token", value) : sessionStorage.removeItem("nexus_token");
};
export const hasToken = () => token !== null;

export async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (init.body && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");
  const response = await fetch(`/api/v1${path}`, { ...init, headers });
  if (response.status === 204) return undefined as T;
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 401) setToken(null);
    throw new ApiError(response.status, body?.error?.message ?? body?.detail ?? response.statusText);
  }
  return body as T;
}

export const post = <T,>(path: string, data: unknown) =>
  request<T>(path, { method: "POST", body: JSON.stringify(data) });
