import { useCallback, useEffect, useState } from "react";
import { Answer, ApiError, Doc, User, hasToken, post, request, setToken } from "./api";

type Tab = "ask" | "documents" | "approvals" | "admin";

export function App() {
  const [user, setUser] = useState<User | null>(null);
  const [tab, setTab] = useState<Tab>("ask");
  const [booting, setBooting] = useState(hasToken());

  useEffect(() => {
    if (!hasToken()) return;
    request<User>("/auth/me").then(setUser).catch(() => setToken(null)).finally(() => setBooting(false));
  }, []);

  if (booting) return <p className="center muted">Loading…</p>;
  if (!user) return <Login onLogin={setUser} />;
  const isStaff = user.role === "admin" || user.role === "auditor";
  const tabs: [Tab, string][] = [["ask", "Ask"], ["documents", "Documents"], ["approvals", "Approvals"]];
  if (isStaff) tabs.push(["admin", "Admin"]);

  return (
    <div className="shell">
      <header>
        <strong className="brand">NEXUS AI</strong>
        <nav>
          {tabs.map(([id, label]) => (
            <button key={id} className={tab === id ? "tab active" : "tab"} onClick={() => setTab(id)}>{label}</button>
          ))}
        </nav>
        <span className="muted who">{user.full_name} · {user.role} · {user.department}</span>
        <button className="ghost" onClick={() => { setToken(null); setUser(null); }}>Sign out</button>
      </header>
      <main>
        {tab === "ask" && <Ask />}
        {tab === "documents" && <Documents user={user} />}
        {tab === "approvals" && <Approvals />}
        {tab === "admin" && <Admin />}
      </main>
    </div>
  );
}

function useAction() {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const run = useCallback(async <T,>(fn: () => Promise<T>): Promise<T | undefined> => {
    setBusy(true); setError("");
    try { return await fn(); }
    catch (e) { setError(e instanceof ApiError ? e.message : "Request failed"); }
    finally { setBusy(false); }
  }, []);
  return { error, busy, run };
}

function Login({ onLogin }: { onLogin: (u: User) => void }) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [form, setForm] = useState({ email: "", password: "", full_name: "", organization: "" });
  const { error, busy, run } = useAction();
  const set = (key: string) => (e: React.ChangeEvent<HTMLInputElement>) => setForm({ ...form, [key]: e.target.value });

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    run(async () => {
      const res = await post<{ access_token: string; user: User }>(
        mode === "login" ? "/auth/login" : "/auth/register",
        mode === "login" ? { email: form.email, password: form.password } : form);
      setToken(res.access_token);
      onLogin(res.user);
    });
  };

  return (
    <form className="card login" onSubmit={submit}>
      <h1>NEXUS AI</h1>
      <p className="muted">Enterprise knowledge intelligence</p>
      {mode === "register" && <>
        <label>Organization<input value={form.organization} onChange={set("organization")} required minLength={2} /></label>
        <label>Your name<input value={form.full_name} onChange={set("full_name")} required minLength={2} /></label>
      </>}
      <label>Email<input type="email" value={form.email} onChange={set("email")} required autoComplete="username" /></label>
      <label>Password<input type="password" value={form.password} onChange={set("password")} required
        minLength={mode === "register" ? 10 : 1} autoComplete={mode === "login" ? "current-password" : "new-password"} /></label>
      {error && <p className="error" role="alert">{error}</p>}
      <button disabled={busy}>{mode === "login" ? "Sign in" : "Create organization"}</button>
      <button type="button" className="ghost" onClick={() => setMode(mode === "login" ? "register" : "login")}>
        {mode === "login" ? "Create a new organization" : "I already have an account"}
      </button>
    </form>
  );
}

const STATUS_LABEL: Record<string, string> = {
  answered: "Answered", abstained: "Not found", blocked: "Blocked", pending_approval: "Awaiting approval",
  timeout: "Timed out", error: "Error",
};

function Ask() {
  const [question, setQuestion] = useState("");
  const [history, setHistory] = useState<{ q: string; a: Answer }[]>([]);
  const { error, busy, run } = useAction();

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    const q = question.trim();
    if (q.length < 2) return;
    run(async () => {
      const a = await post<Answer>("/query", { question: q });
      setHistory((h) => [{ q, a }, ...h]);
      setQuestion("");
    });
  };

  return (
    <section>
      <form className="ask" onSubmit={submit}>
        <input value={question} onChange={(e) => setQuestion(e.target.value)} maxLength={2000}
          placeholder="Ask about company policies, e.g. “Compare the 2025 and 2026 leave policies”" aria-label="Question" />
        <button disabled={busy}>{busy ? "Thinking…" : "Ask"}</button>
      </form>
      {error && <p className="error" role="alert">{error}</p>}
      {history.map(({ q, a }) => <AnswerCard key={a.query_id} question={q} a={a} />)}
      {!history.length && <p className="muted">Answers cite the exact document, version and page. Only documents you are authorized to read are searched.</p>}
    </section>
  );
}

function AnswerCard({ question, a }: { question: string; a: Answer }) {
  const [showTrace, setShowTrace] = useState(false);
  return (
    <article className="card">
      <h3>{question}</h3>
      <div className="badges">
        <span className={`badge ${a.status}`}>{STATUS_LABEL[a.status] ?? a.status}</span>
        <span className="badge">{a.mode === "llm" ? "LLM synthesis" : a.mode === "extractive" ? "Extractive (no LLM)" : a.mode}</span>
        {a.cache_hit && <span className="badge">cache: {a.cache_hit}</span>}
        <span className="badge">grounding {Math.round(a.grounding * 100)}%</span>
        <span className="badge">{a.latency_ms} ms</span>
        {a.degraded.map((d) => <span key={d} className="badge warn">degraded: {d}</span>)}
      </div>
      <p className="answer">{a.answer}</p>
      {a.citations.length > 0 && (
        <ol className="citations">
          {a.citations.map((c) => (
            <li key={c.n}>
              <strong>[{c.n}] {c.title}</strong> <span className="muted">v{c.version} · {c.version_status}{c.page ? ` · p.${c.page}` : ""}</span>
              <blockquote>{c.snippet}</blockquote>
            </li>
          ))}
        </ol>
      )}
      <button className="ghost" onClick={() => setShowTrace(!showTrace)}>{showTrace ? "Hide" : "Show"} agent trace</button>
      {showTrace && (
        <table className="trace"><tbody>
          {a.trace.map((t, i) => <tr key={i}><td>{t.node}</td><td>{t.ms} ms</td><td className="muted">{t.detail}</td></tr>)}
        </tbody></table>
      )}
    </article>
  );
}

function Documents({ user }: { user: User }) {
  const [docs, setDocs] = useState<Doc[]>([]);
  const [file, setFile] = useState<File | null>(null);
  const [meta, setMeta] = useState({ title: "", department: user.department, classification: "internal", allowed: "org" });
  const { error, busy, run } = useAction();
  const canWrite = user.role === "admin" || user.role === "manager";
  const load = useCallback(() => { run(async () => setDocs(await request<Doc[]>("/documents"))); }, [run]);

  useEffect(() => { load(); }, [load]);
  useEffect(() => {  // poll while any version is still being processed
    if (!docs.some((d) => d.versions.some((v) => v.status === "queued" || v.status === "processing"))) return;
    const id = setInterval(load, 2000);
    return () => clearInterval(id);
  }, [docs, load]);

  const upload = (e: React.FormEvent, documentId?: string) => {
    e.preventDefault();
    if (!file) return;
    const body = new FormData();
    body.set("file", file);
    body.set("title", meta.title);
    body.set("department", meta.department);
    body.set("classification", meta.classification);
    body.set("allowed_principals", meta.allowed);
    if (documentId) body.set("document_id", documentId);
    run(async () => { await request("/documents", { method: "POST", body }); setFile(null); load(); });
  };

  return (
    <section>
      {canWrite && (
        <form className="card grid" onSubmit={upload}>
          <h3>Upload a document</h3>
          <input type="file" accept=".pdf,.docx,.txt,.md,.csv,.html" onChange={(e) => setFile(e.target.files?.[0] ?? null)} required />
          <input placeholder="Title" value={meta.title} onChange={(e) => setMeta({ ...meta, title: e.target.value })} />
          <input placeholder="Department" value={meta.department} onChange={(e) => setMeta({ ...meta, department: e.target.value })} />
          <select value={meta.classification} onChange={(e) => setMeta({ ...meta, classification: e.target.value })}>
            {["public", "internal", "confidential", "restricted"].map((c) => <option key={c}>{c}</option>)}
          </select>
          <input placeholder="Audience, e.g. org or dept:hr,role:manager" value={meta.allowed} onChange={(e) => setMeta({ ...meta, allowed: e.target.value })} />
          <button disabled={busy || !file}>Upload</button>
        </form>
      )}
      {error && <p className="error" role="alert">{error}</p>}
      {docs.map((d) => (
        <article className="card" key={d.id}>
          <h3>{d.title} <span className="badge">{d.classification}</span> <span className="badge">{d.department}</span></h3>
          <p className="muted">Audience: {d.allowed_principals.join(", ")}</p>
          <table className="trace"><tbody>
            {d.versions.map((v) => (
              <tr key={v.id}>
                <td>v{v.version}</td><td><span className={`badge ${v.status}`}>{v.status}</span></td>
                <td>{v.filename}</td><td>{v.chunk_count} chunks ({v.reused_embeddings} reused)</td>
                <td>{v.flagged_chunks > 0 && <span className="badge warn">{v.flagged_chunks} suspicious</span>}{v.error && <span className="error">{v.error}</span>}</td>
                <td>{canWrite && (v.status === "archived" || v.status === "indexed") &&
                  <button className="ghost" onClick={() => run(async () => { await post(`/documents/${d.id}/versions/${v.id}/activate`, {}); load(); })}>Activate</button>}</td>
              </tr>
            ))}
          </tbody></table>
          {canWrite && <div className="row">
            <button className="ghost" disabled={!file} onClick={(e) => upload(e, d.id)}>Upload selected file as new version</button>
            <button className="ghost danger" onClick={() => { if (confirm(`Delete “${d.title}” and all versions?`)) run(async () => { await request(`/documents/${d.id}`, { method: "DELETE" }); load(); }); }}>Delete</button>
          </div>}
        </article>
      ))}
      {!docs.length && <p className="muted">No documents visible to you yet.</p>}
    </section>
  );
}

interface Approval { id: string; tool: string; status: string; requester_id: string; arguments: Record<string, unknown>; result: unknown }

function Approvals() {
  const [items, setItems] = useState<Approval[]>([]);
  const { error, run } = useAction();
  const load = useCallback(() => { run(async () => setItems(await request<Approval[]>("/approvals"))); }, [run]);
  useEffect(() => { load(); }, [load]);
  const decide = (id: string, approve: boolean) => run(async () => { await post(`/approvals/${id}/decide`, { approve }); load(); });
  return (
    <section>
      <p className="muted">Write actions proposed by the assistant wait here for a different person to approve.</p>
      {error && <p className="error" role="alert">{error}</p>}
      {items.map((a) => (
        <article className="card" key={a.id}>
          <h3>{a.tool} <span className={`badge ${a.status}`}>{a.status}</span></h3>
          <pre>{JSON.stringify(a.arguments, null, 2)}</pre>
          {a.status === "pending" && <div className="row">
            <button onClick={() => decide(a.id, true)}>Approve</button>
            <button className="ghost danger" onClick={() => decide(a.id, false)}>Reject</button>
          </div>}
        </article>
      ))}
      {!items.length && <p className="muted">Nothing to review.</p>}
    </section>
  );
}

function Admin() {
  const [audit, setAudit] = useState<{ id: number; time: string; action: string; outcome: string; resource: string }[]>([]);
  const [chain, setChain] = useState<{ valid: boolean; checked: number } | null>(null);
  const [usage, setUsage] = useState<{ provider: string; model: string; status: string; calls: number; prompt_tokens: number; completion_tokens: number; cost_usd: number }[]>([]);
  const { error, run } = useAction();
  useEffect(() => {
    run(async () => {
      setAudit(await request("/admin/audit?limit=50"));
      setChain(await request("/admin/audit/verify"));
      setUsage(await request("/admin/usage"));
    });
  }, [run]);
  return (
    <section>
      {error && <p className="error" role="alert">{error}</p>}
      {chain && <p className={chain.valid ? "ok" : "error"}>Audit chain: {chain.valid ? "intact" : "TAMPERING DETECTED"} ({chain.checked} events verified)</p>}
      <h3>LLM usage</h3>
      <table className="trace"><tbody>
        {usage.map((u, i) => <tr key={i}><td>{u.provider}</td><td>{u.model}</td><td>{u.status}</td><td>{u.calls} calls</td><td>{u.prompt_tokens + u.completion_tokens} tokens</td><td>${u.cost_usd}</td></tr>)}
        {!usage.length && <tr><td className="muted">No LLM calls recorded.</td></tr>}
      </tbody></table>
      <h3>Audit log</h3>
      <table className="trace"><tbody>
        {audit.map((e) => <tr key={e.id}><td>{new Date(e.time).toLocaleString()}</td><td>{e.action}</td><td>{e.outcome}</td><td className="muted">{e.resource.slice(0, 18)}</td></tr>)}
      </tbody></table>
    </section>
  );
}
