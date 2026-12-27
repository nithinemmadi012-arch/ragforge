import clsx from "clsx";
import { Database, FlaskConical, Gauge, GitCompare, Github, Loader2, MessageSquare, ScanText } from "lucide-react";
import { useEffect, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { NavLink, Route, Routes } from "react-router-dom";
import { useHealth } from "./api/hooks";
import { CollectionDetailPage } from "./pages/CollectionDetailPage";
import { CollectionsPage } from "./pages/CollectionsPage";
import { ComparePage } from "./pages/ComparePage";
import { DocumentAIPage } from "./pages/DocumentAIPage";
import { EvaluatePage } from "./pages/EvaluatePage";
import { ParserLabPage } from "./pages/ParserLabPage";
import { PlaygroundPage } from "./pages/PlaygroundPage";

const NAV = [
  { to: "/", label: "Collections", icon: Database, end: true },
  { to: "/playground", label: "Playground", icon: MessageSquare },
  { to: "/compare", label: "Compare", icon: GitCompare },
  { to: "/evaluate", label: "Evaluate", icon: Gauge },
  { to: "/document-ai", label: "Document AI", icon: ScanText },
  { to: "/parser-lab", label: "Parser Lab", icon: FlaskConical },
];

export default function App() {
  return (
    <div className="flex min-h-screen">
      <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col border-r border-slate-200 bg-white md:flex">
        <div className="flex items-center gap-2 px-5 py-5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-sm font-bold text-white">R</div>
          <div>
            <p className="font-semibold leading-tight text-slate-900">RAGForge</p>
            <p className="text-xs text-slate-500">RAG pipeline workbench</p>
          </div>
        </div>
        <nav className="flex-1 space-y-1 px-3">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                clsx(
                  "flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition",
                  isActive ? "bg-indigo-50 text-indigo-700" : "text-slate-600 hover:bg-slate-100 hover:text-slate-900",
                )
              }
            >
              <Icon className="h-4 w-4" /> {label}
            </NavLink>
          ))}
        </nav>
        <HealthBadge />
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        {/* Mobile top bar */}
        <header className="flex items-center gap-1 overflow-x-auto border-b border-slate-200 bg-white px-3 py-2 md:hidden">
          {NAV.map(({ to, label, end }) => (
            <NavLink key={to} to={to} end={end}
              className={({ isActive }) => clsx("whitespace-nowrap rounded-md px-3 py-1.5 text-sm", isActive ? "bg-indigo-50 text-indigo-700" : "text-slate-600")}>
              {label}
            </NavLink>
          ))}
        </header>
        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-8 md:px-8">
          <WakeBanner />
          <Routes>
            <Route path="/" element={<CollectionsPage />} />
            <Route path="/collections/:id" element={<CollectionDetailPage />} />
            <Route path="/playground" element={<PlaygroundPage />} />
            <Route path="/compare" element={<ComparePage />} />
            <Route path="/evaluate" element={<EvaluatePage />} />
            <Route path="/document-ai" element={<DocumentAIPage />} />
            <Route path="/parser-lab" element={<ParserLabPage />} />
            <Route path="*" element={<p className="text-slate-500">Page not found.</p>} />
          </Routes>
        </main>
      </div>
    </div>
  );
}

function HealthBadge() {
  const { data, isError } = useHealth();
  const ok = data?.status === "ok" && !isError;
  return (
    <div className="space-y-2 border-t border-slate-200 px-5 py-4 text-xs">
      <div className="flex items-center gap-2">
        <span className={clsx("h-2 w-2 rounded-full", ok ? "bg-emerald-500" : "bg-red-500")} />
        <span className="text-slate-600">{ok ? `API v${data.version} · ${data.profile}` : "API offline"}</span>
      </div>
      {ok && (
        <p className="text-slate-400">
          {Object.values(data.components).reduce((a, b) => a + b, 0)} components available
        </p>
      )}
      <a href="https://github.com/nithinemmadi012-arch/ragforge" target="_blank" rel="noreferrer" className="flex items-center gap-1 text-slate-400 hover:text-slate-700">
        <Github className="h-3.5 w-3.5" /> Source on GitHub
      </a>
    </div>
  );
}

/** The free API host sleeps when idle; the first request wakes it in about a minute. */
function WakeBanner() {
  const { data, isError } = useHealth();
  const [slow, setSlow] = useState(false);
  const queryClient = useQueryClient();
  useEffect(() => {
    if (data) {
      // Requests made while the server slept may have failed: fetch them again
      if (slow) void queryClient.invalidateQueries();
      return;
    }
    const timer = setTimeout(() => setSlow(true), 3000);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data]);
  if (data || !slow) return null;
  return (
    <div className="mb-6 flex items-start gap-3 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
      <Loader2 className="mt-0.5 h-4 w-4 shrink-0 animate-spin" />
      <p>
        {isError ? "Still waking up the API server..." : "Waking up the API server..."} The free host
        sleeps after 15 idle minutes and takes up to a minute to start. This page connects by itself
        when it is ready.
      </p>
    </div>
  );
}
