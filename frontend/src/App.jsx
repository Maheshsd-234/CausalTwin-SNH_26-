import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Cpu,
  Flame,
  GitBranch,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Upload,
  Zap,
} from "lucide-react";

import {
  connectTelemetrySocket,
  fetchState,
  injectFault,
  switchDomain,
} from "./api/client";
import BenchmarkModal from "./components/BenchmarkModal";
import CausalAuditPanel from "./components/CausalAuditPanel";
import CausalGraphCanvas from "./components/CausalGraphCanvas";
import CsvUploadModal from "./components/CsvUploadModal";
import GuidedWalkthroughBar from "./components/GuidedWalkthroughBar";
import RecommendationCard from "./components/RecommendationCard";
import TelemetryChart from "./components/TelemetryChart";
import WhatIfSimulator from "./components/WhatIfSimulator";

const ROLE_BADGE = {
  ROOT_CAUSE: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
  INTERMEDIATE_MEDIATOR: "border-sky-500/40 bg-sky-500/15 text-sky-300",
  SPURIOUS_CORRELATION: "border-amber-500/40 bg-amber-500/15 text-amber-300",
  TARGET_OUTCOME: "border-rose-500/40 bg-rose-500/15 text-rose-300",
  NON_CAUSAL: "border-slate-700 bg-slate-800/70 text-slate-400",
};

function MetricCard({ title, value, subtitle, accent = "text-slate-100", badge }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-md">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
          {title}
        </span>
        {badge}
      </div>
      <div className={`mt-2 font-mono text-2xl font-bold ${accent}`}>{value}</div>
      {subtitle && <div className="mt-1 text-xs text-slate-400">{subtitle}</div>}
    </div>
  );
}

export default function App() {
  const [twinState, setTwinState] = useState(null);
  const [wsStatus, setWsStatus] = useState("connecting");
  const [busyAction, setBusyAction] = useState("");
  const [errorMsg, setErrorMsg] = useState("");
  const [csvModalOpen, setCsvModalOpen] = useState(false);
  const [benchmarkOpen, setBenchmarkOpen] = useState(false);
  const [walkthroughStep, setWalkthroughStep] = useState(0);

  useEffect(() => {
    let active = true;
    fetchState()
      .then((data) => {
        if (active) setTwinState(data);
      })
      .catch((err) => {
        if (active) setErrorMsg(err.message);
      });

    const disconnect = connectTelemetrySocket({
      onStatusChange: (status) => {
        if (active) setWsStatus(status);
      },
      onMessage: (payload) => {
        if (active && payload?.latest_telemetry) {
          setTwinState(payload);
        }
      },
    });

    return () => {
      active = false;
      disconnect();
    };
  }, []);

  const runAction = async (label, fn) => {
    setBusyAction(label);
    setErrorMsg("");
    try {
      const updated = await fn();
      if (updated) setTwinState(updated);
    } catch (err) {
      setErrorMsg(err.message || "Operation failed");
    } finally {
      setBusyAction("");
    }
  };

  const latest = twinState?.latest_telemetry || {};
  const outcomeVar = twinState?.outcome_var || "failure_probability";
  const failureProb = Number(latest[outcomeVar] ?? 0);
  const failurePct = failureProb <= 1.05 ? failureProb * 100 : failureProb;
  const isCritical = failurePct >= 65.0;
  const isDecoyIgnored = twinState?.mode === "decoy_spike" && !isCritical;

  const rootLever = twinState?.root_lever || "cache_hit_rate";
  const decoyVar = twinState?.decoy_var || "cpu_utilization";
  const dagNodes = twinState?.dag?.nodes || [];
  const recommendation = twinState?.recommendation;
  const refutation = twinState?.refutation;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Command Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          {/* Brand + Live Status Pill */}
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/10 text-cyan-300">
                <GitBranch className="h-5 w-5" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-base font-bold tracking-tight text-white">
                    CausalTwin
                  </span>
                  <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                    SNH &apos;26
                  </span>
                </div>
                <p className="text-[11px] text-slate-400">
                  DirectLiNGAM · DoWhy · Pearl do-Calculus
                </p>
              </div>
            </div>

            {isCritical ? (
              <span
                data-testid="system-status-pill"
                className="inline-flex animate-pulse items-center gap-1.5 rounded-full border border-red-500/70 bg-red-500/20 px-3 py-1 font-mono text-xs font-bold tracking-wide text-red-300 shadow-[0_0_16px_rgba(239,68,68,0.35)]"
              >
                <AlertTriangle className="h-3.5 w-3.5" />
                CRITICAL CASCADE
              </span>
            ) : (
              <span
                data-testid="system-status-pill"
                className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/50 bg-emerald-500/15 px-3 py-1 font-mono text-xs font-bold tracking-wide text-emerald-300"
              >
                <ShieldCheck className="h-3.5 w-3.5" />
                HEALTHY
              </span>
            )}

            {isDecoyIgnored && (
              <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/50 bg-amber-500/15 px-2.5 py-1 font-mono text-[11px] font-semibold text-amber-300">
                <Cpu className="h-3.5 w-3.5" />
                DECOY SPIKE ISOLATED
              </span>
            )}
          </div>

          {/* Domain Switcher + Chaos Fault Injector + CSV Upload */}
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex rounded-lg border border-slate-800 bg-slate-900 p-0.5">
              <button
                type="button"
                disabled={Boolean(busyAction)}
                onClick={() => runAction("switch_cloud", () => switchDomain("cloud_microservices"))}
                className={`rounded-md px-2.5 py-1.5 text-xs font-medium transition ${
                  twinState?.domain === "cloud_microservices"
                    ? "bg-cyan-500/20 text-cyan-200 shadow-sm"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Cloud Microservices
              </button>
              <button
                type="button"
                disabled={Boolean(busyAction)}
                onClick={() => runAction("switch_turbofan", () => switchDomain("nasa_turbofan"))}
                className={`rounded-md px-2.5 py-1.5 text-xs font-medium transition ${
                  twinState?.domain === "nasa_turbofan"
                    ? "bg-cyan-500/20 text-cyan-200 shadow-sm"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                NASA Turbofan
              </button>
            </div>

            <div className="h-5 w-px bg-slate-800" />

            <button
              type="button"
              disabled={Boolean(busyAction)}
              onClick={() => runAction("root_cause", () => injectFault("root_cause"))}
              className="inline-flex items-center gap-1.5 rounded-lg border border-red-500/50 bg-red-500/15 px-3 py-1.5 text-xs font-semibold text-red-200 transition hover:bg-red-500/25 disabled:opacity-50"
            >
              <Flame className="h-3.5 w-3.5" />
              Inject Root-Cause Fault
            </button>

            <button
              type="button"
              disabled={Boolean(busyAction)}
              onClick={() => runAction("decoy_spike", () => injectFault("decoy_spike"))}
              className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/50 bg-amber-500/15 px-3 py-1.5 text-xs font-semibold text-amber-200 transition hover:bg-amber-500/25 disabled:opacity-50"
            >
              <Zap className="h-3.5 w-3.5" />
              Inject Correlated Decoy
            </button>

            <button
              type="button"
              disabled={Boolean(busyAction)}
              onClick={() => runAction("reset", () => injectFault("reset"))}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-200 transition hover:bg-slate-800 disabled:opacity-50"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset
            </button>

            <button
              type="button"
              disabled={Boolean(busyAction)}
              onClick={() => setCsvModalOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/20 disabled:opacity-50"
            >
              <Upload className="h-3.5 w-3.5" />
              Upload CSV
            </button>

            <button
              type="button"
              onClick={() => setBenchmarkOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-500/50 bg-indigo-500/15 px-3 py-1.5 text-xs font-semibold text-indigo-200 transition hover:bg-indigo-500/25"
            >
              <BarChart3 className="h-3.5 w-3.5" />
              Benchmark (50 Trials)
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1440px] space-y-5 px-4 py-5 sm:px-6">
        {errorMsg && (
          <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-2.5 text-xs text-red-200">
            API Error: {errorMsg}
          </div>
        )}

        {twinState?.dataset_source && twinState.dataset_source !== "simulator" && (
          <div className="flex items-center justify-between rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-4 py-2 text-xs text-cyan-200">
            <span>
              Inspecting uploaded dataset: <strong className="font-mono">{twinState.dataset_source}</strong>
            </span>
            <button
              type="button"
              onClick={() => runAction("reset_domain", () => switchDomain("cloud_microservices"))}
              className="underline hover:text-white"
            >
              Return to Live Simulator
            </button>
          </div>
        )}

        {/* Guided Judge Walkthrough */}
        <GuidedWalkthroughBar
          activeStep={walkthroughStep}
          busy={Boolean(busyAction)}
          decoyVar={decoyVar}
          rootLever={rootLever}
          onRunStep={(stepId, faultType) => {
            setWalkthroughStep(stepId);
            runAction(`walkthrough_${stepId}`, () => injectFault(faultType));
          }}
          onReset={() => {
            setWalkthroughStep(0);
            runAction("walkthrough_reset", () => injectFault("reset"));
          }}
        />

        {/* Top KPI Strip */}
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            title="Failure Probability"
            value={`${failurePct.toFixed(1)}%`}
            subtitle={isCritical ? "Exceeds 65% critical threshold" : "Within safe operating envelope"}
            accent={isCritical ? "text-red-400" : "text-emerald-400"}
            badge={<Activity className={`h-4 w-4 ${isCritical ? "text-red-400" : "text-emerald-400"}`} />}
          />
          <MetricCard
            title={`Root Lever · ${rootLever}`}
            value={latest[rootLever] !== undefined ? `${Number(latest[rootLever]).toFixed(1)}%` : "--"}
            subtitle="Discovered upstream actionable cause"
            accent="text-cyan-300"
            badge={
              <span className="rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                ROOT_CAUSE
              </span>
            }
          />
          <MetricCard
            title={`Decoy Sensor · ${decoyVar}`}
            value={latest[decoyVar] !== undefined ? `${Number(latest[decoyVar]).toFixed(1)}%` : "--"}
            subtitle="Correlated symptom with zero causal path"
            accent="text-amber-300"
            badge={
              <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] text-amber-300">
                SPURIOUS
              </span>
            }
          />
          <MetricCard
            title="DoWhy Causal Confidence"
            value={
              refutation?.causal_confidence_score !== undefined
                ? `${Number(refutation.causal_confidence_score).toFixed(1)}%`
                : "--"
            }
            subtitle={
              refutation
                ? `Placebo p=${refutation.placebo_p_value} · RCC p=${refutation.random_common_cause_p_value}`
                : "Running causal refutation..."
            }
            accent="text-indigo-300"
            badge={<Sparkles className="h-4 w-4 text-indigo-300" />}
          />
        </div>

        {/* Interactive Causal DAG Canvas */}
        <CausalGraphCanvas
          dag={twinState?.dag}
          domain={twinState?.domain || "cloud_microservices"}
          outcomeVar={outcomeVar}
          isFaultCascade={isCritical || twinState?.mode === "root_cause_fault"}
        />

        {/* Main Workspace Grid */}
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="space-y-5 lg:col-span-8">
            <TelemetryChart
              telemetryWindow={twinState?.telemetry_window || []}
              domain={twinState?.domain || "cloud_microservices"}
              outcomeVar={outcomeVar}
              columns={twinState?.columns || []}
              wsStatus={wsStatus}
              tick={twinState?.tick || 0}
            />

            <WhatIfSimulator
              key={`${twinState?.domain || "cloud_microservices"}-${outcomeVar}`}
              latestTelemetry={latest}
              dagNodes={dagNodes}
              outcomeVar={outcomeVar}
            />
          </div>

          {/* Right AI Optimal Fix & Causal Diagnostics */}
          <aside className="space-y-5 lg:col-span-4">
            <RecommendationCard
              recommendation={recommendation}
              dagNodes={dagNodes}
              onApplyFix={() => runAction("apply_fix", () => injectFault("apply_fix"))}
              busy={Boolean(busyAction)}
              isCritical={isCritical || twinState?.mode === "root_cause_fault"}
            />

            <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
                  Discovered Causal Roles
                </h2>
                <span className="font-mono text-[11px] text-slate-400">
                  {twinState?.dag?.edges?.length ?? 0} DAG edges
                </span>
              </div>

              <div className="space-y-2">
                {dagNodes.map((node) => (
                  <div
                    key={node.id}
                    className="flex items-center justify-between rounded-lg border border-slate-800/80 bg-slate-950/70 px-3 py-2"
                  >
                    <div className="min-w-0">
                      <div className="truncate font-mono text-xs font-semibold text-slate-200">
                        {node.id}
                      </div>
                      <div className="mt-0.5 flex gap-3 font-mono text-[10px] text-slate-400">
                        <span>r={Number(node.pearson_corr_with_failure).toFixed(2)}</span>
                        <span>causal={Number(node.causal_path_strength).toFixed(2)}</span>
                      </div>
                    </div>
                    <span
                      className={`shrink-0 rounded border px-2 py-0.5 font-mono text-[10px] font-semibold ${
                        ROLE_BADGE[node.node_role] || ROLE_BADGE.NON_CAUSAL
                      }`}
                    >
                      {node.node_role}
                    </span>
                  </div>
                ))}
              </div>
            </section>
          </aside>
        </div>

        {/* Statistical Explainability & DoWhy Audit Panel */}
        <CausalAuditPanel
          dag={twinState?.dag}
          refutation={refutation}
          recommendation={recommendation}
          sensitivityAnalysis={twinState?.sensitivity_analysis || []}
          outcomeVar={outcomeVar}
        />
      </main>

      <CsvUploadModal
        open={csvModalOpen}
        onClose={() => setCsvModalOpen(false)}
        onUploaded={(updated) => setTwinState(updated)}
      />

      {benchmarkOpen && (
        <BenchmarkModal onClose={() => setBenchmarkOpen(false)} />
      )}
    </div>
  );
}
