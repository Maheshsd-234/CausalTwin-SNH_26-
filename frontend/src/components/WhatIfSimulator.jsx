import { useMemo, useRef, useState } from "react";
import { RotateCcw, Sliders } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { simulateWhatIf } from "../api/client";

const KNOWN_BOUNDS = {
  traffic_rps: { min: 40, max: 250, step: 1, unit: "rps" },
  cache_hit_rate: { min: 20, max: 99, step: 0.5, unit: "%" },
  db_lock_wait_ms: { min: 5, max: 350, step: 1, unit: "ms" },
  cpu_utilization: { min: 5, max: 99, step: 0.5, unit: "%" },
  memory_pressure: { min: 5, max: 99, step: 0.5, unit: "%" },
  api_latency_ms: { min: 20, max: 650, step: 2, unit: "ms" },
  ambient_load: { min: 40, max: 240, step: 1, unit: "" },
  coolant_flow: { min: 20, max: 99, step: 0.5, unit: "%" },
  core_temp: { min: 250, max: 850, step: 2, unit: "K" },
  vibration_decoy: { min: 5, max: 99, step: 0.5, unit: "%" },
  compressor_pressure: { min: 20, max: 250, step: 1, unit: "psi" },
  exhaust_temp: { min: 350, max: 1100, step: 2, unit: "K" },
};

const ROLE_PILL = {
  ROOT_CAUSE: "border-amber-400/50 bg-amber-500/15 text-amber-300",
  INTERMEDIATE_MEDIATOR: "border-sky-500/40 bg-sky-500/15 text-sky-300",
  SPURIOUS_CORRELATION: "border-slate-600 bg-slate-800 text-slate-300",
  NON_CAUSAL: "border-slate-700 bg-slate-800/70 text-slate-400",
};

function getBounds(name, currentVal) {
  if (KNOWN_BOUNDS[name]) return KNOWN_BOUNDS[name];
  const val = Number(currentVal ?? 50);
  const min = val >= 0 ? 0 : Math.floor(val * 2);
  const max = Math.max(100, Math.ceil(Math.abs(val) * 2));
  const step = Number(((max - min) / 100).toFixed(2)) || 1;
  return { min, max, step, unit: "" };
}

export default function WhatIfSimulator({
  latestTelemetry = {},
  dagNodes = [],
  outcomeVar = "failure_probability",
}) {
  const sliderNodes = useMemo(
    () => dagNodes.filter((n) => n.id !== outcomeVar),
    [dagNodes, outcomeVar]
  );

  const [sliderValues, setSliderValues] = useState({});
  const [activeInterventions, setActiveInterventions] = useState({});
  const [whatIfResult, setWhatIfResult] = useState(null);
  const [latencyMs, setLatencyMs] = useState(null);
  const [error, setError] = useState("");
  const reqSeqRef = useRef(0);

  const displayedValues = useMemo(() => {
    const merged = {};
    for (const node of sliderNodes) {
      merged[node.id] =
        node.id in sliderValues
          ? sliderValues[node.id]
          : Number(latestTelemetry[node.id] ?? node.value ?? 0);
    }
    return merged;
  }, [sliderNodes, sliderValues, latestTelemetry]);

  const runWhatIf = async (nextInterventions, baselineSnapshot) => {
    const entries = Object.entries(nextInterventions);
    if (entries.length === 0) {
      setWhatIfResult(null);
      return;
    }

    const seq = ++reqSeqRef.current;
    const t0 = performance.now();
    try {
      const res = await simulateWhatIf(nextInterventions, baselineSnapshot);
      if (seq !== reqSeqRef.current) return;
      setLatencyMs(Math.round(performance.now() - t0));
      setWhatIfResult(res);
      setError("");
    } catch (err) {
      if (seq === reqSeqRef.current) {
        setError(err.message || "Counterfactual query failed");
      }
    }
  };

  const handleSliderChange = (varName, rawVal) => {
    const nextVal = Number(rawVal);
    const nextSliders = { ...sliderValues, [varName]: nextVal };
    const nextInterventions = { ...activeInterventions, [varName]: nextVal };
    setSliderValues(nextSliders);
    setActiveInterventions(nextInterventions);
    runWhatIf(nextInterventions, latestTelemetry);
  };

  const handleReset = () => {
    reqSeqRef.current += 1;
    setSliderValues({});
    setActiveInterventions({});
    setWhatIfResult(null);
    setLatencyMs(null);
    setError("");
  };

  const currentFailure = Number(latestTelemetry[outcomeVar] ?? 0);
  const currentRiskPct = currentFailure <= 1.05 ? currentFailure * 100 : currentFailure;

  const cfFailure = whatIfResult
    ? Number(whatIfResult.counterfactual_failure_prob ?? currentFailure)
    : currentFailure;
  const cfRiskPct = cfFailure <= 1.05 ? cfFailure * 100 : cfFailure;
  const deltaPct = cfRiskPct - currentRiskPct;

  const comparisonBars = [
    {
      name: "Current Risk",
      risk: Number(currentRiskPct.toFixed(1)),
      fill: currentRiskPct >= 65 ? "#ef4444" : "#38bdf8",
    },
    {
      name: "Counterfactual do(X)",
      risk: Number(cfRiskPct.toFixed(1)),
      fill: cfRiskPct >= 65 ? "#ef4444" : "#10b981",
    },
  ];

  const downstreamShifts = whatIfResult
    ? Object.entries(whatIfResult.deltas || {}).filter(
        ([k, v]) => k !== outcomeVar && !(k in activeInterventions) && Math.abs(v) > 0.01
      )
    : [];

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <Sliders className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
              Interactive do(X = x) What-If Simulator
            </h2>
          </div>
          <p className="mt-0.5 text-xs text-slate-400">
            Drag any variable to sever incoming edges and propagate Pearl counterfactual shifts
          </p>
        </div>

        <div className="flex items-center gap-2">
          {latencyMs !== null && (
            <span
              data-testid="whatif-latency-badge"
              className="rounded border border-cyan-500/40 bg-cyan-500/10 px-2 py-1 font-mono text-[11px] text-cyan-300"
            >
              {latencyMs} ms
            </span>
          )}
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs font-medium text-slate-300 transition hover:bg-slate-800"
          >
            <RotateCcw className="h-3 w-3" />
            Reset Sliders
          </button>
        </div>
      </div>

      {error && (
        <div className="mb-3 rounded border border-red-500/40 bg-red-500/10 px-3 py-1.5 text-xs text-red-200">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Counterfactual Variable Intervention Sliders */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:col-span-7">
          {sliderNodes.map((node) => {
            const val = displayedValues[node.id] ?? 0;
            const bounds = getBounds(node.id, val);
            const isIntervened = node.id in activeInterventions;

            return (
              <div
                key={node.id}
                className={`rounded-lg border p-3 transition ${
                  isIntervened
                    ? "border-cyan-500/60 bg-cyan-950/20"
                    : "border-slate-800 bg-slate-950/70"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate font-mono text-xs font-semibold text-slate-200">
                    {node.id}
                  </span>
                  <span
                    className={`rounded border px-1.5 py-0.5 font-mono text-[9px] font-semibold ${
                      ROLE_PILL[node.node_role] || ROLE_PILL.NON_CAUSAL
                    }`}
                  >
                    {node.node_role === "SPURIOUS_CORRELATION"
                      ? "SPURIOUS"
                      : node.node_role === "INTERMEDIATE_MEDIATOR"
                      ? "MEDIATOR"
                      : node.node_role}
                  </span>
                </div>

                <div className="mt-2 flex items-center gap-3">
                  <input
                    type="range"
                    aria-label={node.id}
                    min={bounds.min}
                    max={bounds.max}
                    step={bounds.step}
                    value={Math.min(bounds.max, Math.max(bounds.min, val))}
                    onChange={(e) => handleSliderChange(node.id, e.target.value)}
                    className="h-1.5 w-full cursor-pointer accent-cyan-400"
                  />
                  <span className="w-20 shrink-0 text-right font-mono text-xs font-bold text-white">
                    {val.toFixed(1)}
                    {bounds.unit ? ` ${bounds.unit}` : ""}
                  </span>
                </div>
              </div>
            );
          })}
        </div>

        {/* Baseline vs. Counterfactual Risk Comparison */}
        <div className="flex flex-col justify-between rounded-lg border border-slate-800 bg-slate-950/80 p-4 lg:col-span-5">
          <div>
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Current vs. Counterfactual Risk
              </span>
              <span
                data-testid="whatif-delta-pill"
                className={`rounded px-2 py-0.5 font-mono text-xs font-bold ${
                  deltaPct < -1
                    ? "bg-emerald-500/20 text-emerald-300"
                    : deltaPct > 1
                    ? "bg-rose-500/20 text-rose-300"
                    : "bg-slate-800 text-slate-300"
                }`}
              >
                {deltaPct >= 0 ? "+" : ""}
                {deltaPct.toFixed(1)}%
              </span>
            </div>

            <div className="mt-3 h-44 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={comparisonBars} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                  <YAxis
                    domain={[0, 100]}
                    tick={{ fill: "#94a3b8", fontSize: 11 }}
                    tickFormatter={(v) => `${v}%`}
                  />
                  <Tooltip
                    formatter={(val) => [`${val}%`, "Failure Risk"]}
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      borderColor: "#334155",
                      borderRadius: "8px",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="risk" radius={[6, 6, 0, 0]} isAnimationActive={false}>
                    {comparisonBars.map((entry) => (
                      <Cell key={entry.name} fill={entry.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="mt-3 space-y-2 border-t border-slate-800 pt-3">
            <div className="text-xs leading-relaxed text-slate-300">
              {whatIfResult
                ? whatIfResult.explanation
                : "Adjust any slider to run a live do(X = x) counterfactual query."}
            </div>

            {downstreamShifts.length > 0 && (
              <div className="flex flex-wrap gap-1.5 pt-1">
                {downstreamShifts.map(([k, v]) => (
                  <span
                    key={k}
                    className="rounded border border-slate-800 bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-slate-300"
                  >
                    {k}:{" "}
                    <strong className={v < 0 ? "text-emerald-300" : "text-amber-300"}>
                      {v >= 0 ? "+" : ""}
                      {Number(v).toFixed(1)}
                    </strong>
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
