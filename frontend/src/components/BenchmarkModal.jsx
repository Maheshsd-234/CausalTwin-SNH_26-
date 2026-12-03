import { useEffect, useState } from "react";
import { BarChart3, RefreshCw, Trophy, X } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { fetchBenchmark } from "../api/client";

export default function BenchmarkModal({ onClose }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const runSuite = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await fetchBenchmark();
      setData(res);
    } catch (err) {
      setError(err.message || "Benchmark run failed.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let active = true;
    fetchBenchmark()
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (active) setError(err.message || "Benchmark run failed.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const rf = data?.baseline_rf_correlation;
  const ct = data?.causaltwin;
  const totalTrials = data?.total_trials || 50;
  const faultTrials = data?.fault_trials || 25;

  const rfWastedCount = rf
    ? rf.false_alarms + (faultTrials - rf.prevented_failures)
    : 0;
  const ctWastedCount = ct
    ? ct.false_alarms + (faultTrials - ct.prevented_failures)
    : 0;
  const rfWastedPct = Number(((rfWastedCount / totalTrials) * 100).toFixed(1));
  const ctWastedPct = Number(((ctWastedCount / totalTrials) * 100).toFixed(1));

  const chartData =
    rf && ct
      ? [
          {
            metric: "False Alarm Rate (%)",
            "RF + Correlation": rf.false_root_cause_alarm_rate_pct,
            "CausalTwin (do-Calc)": ct.false_root_cause_alarm_rate_pct,
          },
          {
            metric: "Wasted Intervention (%)",
            "RF + Correlation": rfWastedPct,
            "CausalTwin (do-Calc)": ctWastedPct,
          },
          {
            metric: "Outage Prevention (%)",
            "RF + Correlation": rf.failure_prevention_success_rate_pct,
            "CausalTwin (do-Calc)": ct.failure_prevention_success_rate_pct,
          },
        ]
      : [];

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label="50-Trial Causal Benchmark"
    >
      <div className="w-full max-w-3xl rounded-2xl border border-slate-700 bg-slate-900 p-6 shadow-2xl">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <BarChart3 className="h-5 w-5 text-cyan-400" />
            <div>
              <h2 className="text-base font-bold text-white">
                50-Trial Empirical Benchmark: Correlation/RF vs. CausalTwin
              </h2>
              <p className="text-xs text-slate-400">
                25 decoy-spike trials + 25 active root-cause fault trials ({data?.domain || "active domain"})
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={loading}
              onClick={runSuite}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs font-semibold text-slate-200 transition hover:bg-slate-800 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              {loading ? "Running 50 Trials..." : "Re-run Benchmark"}
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close benchmark modal"
              className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {error && (
          <div className="mt-4 rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-xs text-red-200">
            {error}
          </div>
        )}

        {loading && !data && (
          <div className="mt-6 rounded-xl border border-slate-800 bg-slate-950/70 p-8 text-center text-sm text-slate-300">
            Executing 50 stochastic simulation trials (Random Forest + Pearson Correlation vs. DirectLiNGAM + DoWhy)...
          </div>
        )}

        {rf && ct && (
          <div className="mt-5 space-y-5">
            <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950/75">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                    <th className="px-4 py-3">Evaluation Metric</th>
                    <th className="px-4 py-3 text-amber-300">Correlation / Random Forest ML</th>
                    <th className="px-4 py-3 text-emerald-300">
                      <span className="inline-flex items-center gap-1">
                        <Trophy className="h-3.5 w-3.5" />
                        CausalTwin (do-calculus)
                      </span>
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80 font-mono">
                  <tr>
                    <td className="px-4 py-3 font-sans font-medium text-slate-200">
                      False Root-Cause Alarm Rate (Decoy Spikes)
                    </td>
                    <td className="px-4 py-3 font-bold text-rose-300">
                      {rf.false_root_cause_alarm_rate_pct}% ({rf.false_alarms}/{data.decoy_trials})
                    </td>
                    <td className="px-4 py-3 font-bold text-emerald-300">
                      {ct.false_root_cause_alarm_rate_pct}% ({ct.false_alarms}/{data.decoy_trials})
                    </td>
                  </tr>
                  <tr>
                    <td className="px-4 py-3 font-sans font-medium text-slate-200">
                      Wasted Intervention Cost (Non-Causal Actions)
                    </td>
                    <td className="px-4 py-3 font-bold text-amber-300">
                      {rfWastedPct}% ({rfWastedCount}/{totalTrials} ops)
                    </td>
                    <td className="px-4 py-3 font-bold text-emerald-300">
                      {ctWastedPct}% ({ctWastedCount}/{totalTrials} ops)
                    </td>
                  </tr>
                  <tr>
                    <td className="px-4 py-3 font-sans font-medium text-slate-200">
                      Outage Prevention Rate (&lt; 15% Risk SLA)
                    </td>
                    <td className="px-4 py-3 font-bold text-rose-300">
                      {rf.failure_prevention_success_rate_pct}% ({rf.prevented_failures}/{faultTrials})
                    </td>
                    <td className="px-4 py-3 font-bold text-emerald-300">
                      {ct.failure_prevention_success_rate_pct}% ({ct.prevented_failures}/{faultTrials})
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>

            <div className="h-60 w-full rounded-xl border border-slate-800 bg-slate-950/75 p-3">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 10, right: 16, left: 0, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="metric" tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                  <YAxis
                    domain={[0, 100]}
                    tick={{ fill: "#94a3b8", fontSize: 11 }}
                    tickFormatter={(v) => `${v}%`}
                  />
                  <Tooltip
                    formatter={(val) => `${val}%`}
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      borderColor: "#334155",
                      borderRadius: "8px",
                      fontSize: "12px",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <Bar dataKey="RF + Correlation" fill="#f59e0b" radius={[5, 5, 0, 0]} />
                  <Bar dataKey="CausalTwin (do-Calc)" fill="#10b981" radius={[5, 5, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
