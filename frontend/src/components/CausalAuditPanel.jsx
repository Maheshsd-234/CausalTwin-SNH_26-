import { CheckCircle2, FileSearch, ShieldAlert, ShieldCheck, XCircle } from "lucide-react";

export default function CausalAuditPanel({
  dag,
  refutation,
  recommendation,
  sensitivityAnalysis = [],
  outcomeVar = "failure_probability",
}) {
  const nodes = dag?.nodes || [];
  const edges = dag?.edges || [];
  const causalOrder = dag?.causal_order || [];
  const rootNodes = nodes.filter((n) => n.node_role === "ROOT_CAUSE");
  const spuriousNodes = nodes.filter((n) => n.node_role === "SPURIOUS_CORRELATION");
  const confidence = Number(refutation?.causal_confidence_score ?? 0);

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <FileSearch className="h-4 w-4 text-indigo-400" />
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
              Statistical Explainability &amp; DoWhy Audit
            </h2>
            <p className="text-xs text-slate-400">
              Step-by-step causal trace, refutation p-values, and learned DAG edge stability
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2 font-mono text-[11px]">
          <span className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-300">
            WINDOW: {dag?.window_rows ?? 0} ROWS
          </span>
          <span className="rounded border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-1 text-emerald-300">
            {dag?.is_dag ? "VERIFIED DAG" : "CYCLE CHECK"}
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* 3-Step Causal Explanation Trace */}
        <div className="space-y-3 rounded-lg border border-slate-800 bg-slate-950/75 p-4 lg:col-span-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Causal Explanation Trace
          </h3>

          <ol className="space-y-2.5 text-xs text-slate-300">
            <li className="rounded-md border border-slate-800 bg-slate-900/70 p-2.5">
              <div className="font-mono text-[10px] font-bold text-cyan-300">
                STEP 1 · TOPOLOGICAL DISCOVERY
              </div>
              <p className="mt-1 font-mono text-[11px] leading-relaxed text-slate-200">
                {causalOrder.join(" → ") || "Discovering topological ordering..."}
              </p>
            </li>

            <li className="rounded-md border border-slate-800 bg-slate-900/70 p-2.5">
              <div className="font-mono text-[10px] font-bold text-amber-300">
                STEP 2 · ROOT CAUSE VS. DECOY SEPARATION
              </div>
              <p className="mt-1 leading-relaxed text-slate-300">
                Root lever{" "}
                <strong className="font-mono text-white">
                  {rootNodes.map((n) => n.id).join(", ") || "N/A"}
                </strong>{" "}
                carries a directed causal path to{" "}
                <span className="font-mono text-rose-300">{outcomeVar}</span>, while{" "}
                <strong className="font-mono text-amber-300">
                  {spuriousNodes.map((n) => n.id).join(", ") || "none"}
                </strong>{" "}
                is isolated as non-causal despite high observational correlation.
              </p>
            </li>

            <li className="rounded-md border border-slate-800 bg-slate-900/70 p-2.5">
              <div className="font-mono text-[10px] font-bold text-emerald-300">
                STEP 3 · COUNTERFACTUAL VERDICT
              </div>
              <p className="mt-1 leading-relaxed text-slate-300">
                {recommendation?.counterfactual_result?.explanation ||
                  recommendation?.comparison_summary ||
                  "Awaiting optimization summary..."}
              </p>
            </li>
          </ol>
        </div>

        {/* DoWhy Empirical Refutation Suite */}
        <div className="space-y-3 rounded-lg border border-slate-800 bg-slate-950/75 p-4 lg:col-span-4">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              DoWhy Refutation Suite
            </h3>
            <span className="font-mono text-sm font-bold text-indigo-300">
              {confidence.toFixed(1)}% Confidence
            </span>
          </div>

          <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className={`h-full transition-all duration-300 ${
                confidence >= 75
                  ? "bg-emerald-400"
                  : confidence >= 50
                  ? "bg-amber-400"
                  : "bg-rose-500"
              }`}
              style={{ width: `${Math.min(100, Math.max(0, confidence))}%` }}
            />
          </div>

          <div className="space-y-2 pt-1 text-xs">
            <div className="flex items-center justify-between rounded-md border border-slate-800 bg-slate-900/70 px-3 py-2">
              <div>
                <div className="font-semibold text-slate-200">Estimated Backdoor ATE</div>
                <div className="font-mono text-[11px] text-slate-400">
                  Treatment: {refutation?.treatment || "--"}
                </div>
              </div>
              <span className="font-mono text-xs font-bold text-cyan-300">
                {refutation?.estimated_effect !== undefined
                  ? Number(refutation.estimated_effect).toFixed(5)
                  : "--"}
              </span>
            </div>

            <div className="flex items-center justify-between rounded-md border border-slate-800 bg-slate-900/70 px-3 py-2">
              <div>
                <div className="font-semibold text-slate-200">Placebo Treatment Refuter</div>
                <div className="font-mono text-[11px] text-slate-400">
                  p = {refutation?.placebo_p_value ?? "--"} · new ={" "}
                  {refutation?.placebo_new_effect !== undefined
                    ? Number(refutation.placebo_new_effect).toFixed(5)
                    : "--"}
                </div>
              </div>
              {refutation?.placebo_passed ? (
                <span className="inline-flex items-center gap-1 rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-bold text-emerald-300">
                  <CheckCircle2 className="h-3 w-3" />
                  PASS
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded border border-rose-500/40 bg-rose-500/15 px-2 py-0.5 font-mono text-[10px] font-bold text-rose-300">
                  <XCircle className="h-3 w-3" />
                  CHECK
                </span>
              )}
            </div>

            <div className="flex items-center justify-between rounded-md border border-slate-800 bg-slate-900/70 px-3 py-2">
              <div>
                <div className="font-semibold text-slate-200">Random Common Cause</div>
                <div className="font-mono text-[11px] text-slate-400">
                  p = {refutation?.random_common_cause_p_value ?? "--"} · new ={" "}
                  {refutation?.random_common_cause_new_effect !== undefined
                    ? Number(refutation.random_common_cause_new_effect).toFixed(5)
                    : "--"}
                </div>
              </div>
              {refutation?.random_common_cause_passed ? (
                <span className="inline-flex items-center gap-1 rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-bold text-emerald-300">
                  <ShieldCheck className="h-3 w-3" />
                  PASS
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded border border-rose-500/40 bg-rose-500/15 px-2 py-0.5 font-mono text-[10px] font-bold text-rose-300">
                  <ShieldAlert className="h-3 w-3" />
                  CHECK
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Pruned DAG Edge Weights */}
        <div className="space-y-3 rounded-lg border border-slate-800 bg-slate-950/75 p-4 lg:col-span-4">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Edge Stability (&tau; &ge; {dag?.edge_threshold ?? 0.12})
            </h3>
            <span className="font-mono text-[11px] text-slate-400">{edges.length} edges</span>
          </div>

          <div className="max-h-56 space-y-2 overflow-y-auto pr-1">
            {edges.map((edge) => {
              const absW = Number(edge.abs_weight ?? Math.abs(edge.weight ?? 0));
              const pct = Math.min(100, (absW / 1.0) * 100);
              return (
                <div
                  key={`${edge.source}->${edge.target}`}
                  className="rounded-md border border-slate-800 bg-slate-900/70 px-3 py-2"
                >
                  <div className="flex items-center justify-between font-mono text-[11px]">
                    <span className="truncate text-slate-200">
                      {edge.source} &rarr; {edge.target}
                    </span>
                    <span
                      className={`ml-2 shrink-0 font-bold ${
                        edge.weight >= 0 ? "text-cyan-300" : "text-amber-300"
                      }`}
                    >
                      &beta;={edge.weight >= 0 ? "+" : ""}
                      {Number(edge.weight).toFixed(2)}
                    </span>
                  </div>
                  <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full bg-cyan-400"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Custom CSV Counterfactual Sensitivity Breakdown */}
      {sensitivityAnalysis.length > 0 && (
        <div className="mt-5 rounded-lg border border-cyan-500/30 bg-slate-950/80 p-4">
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-cyan-300">
            Uploaded CSV Counterfactual Sensitivity (+25% Intervention Probe)
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] text-slate-400">
                  <th className="py-2 pr-3">Variable</th>
                  <th className="py-2 pr-3">Role</th>
                  <th className="py-2 pr-3">Pearson r</th>
                  <th className="py-2 pr-3">Causal Strength</th>
                  <th className="py-2 pr-3">Outcome Delta (+25%)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {sensitivityAnalysis.map((item) => (
                  <tr key={item.variable} className="text-slate-200">
                    <td className="py-2 pr-3 font-semibold">{item.variable}</td>
                    <td className="py-2 pr-3 text-[11px] text-slate-400">{item.node_role}</td>
                    <td className="py-2 pr-3">{Number(item.pearson_corr_with_failure).toFixed(3)}</td>
                    <td className="py-2 pr-3 text-cyan-300">
                      {Number(item.causal_path_strength).toFixed(3)}
                    </td>
                    <td
                      className={`py-2 pr-3 font-bold ${
                        Math.abs(item.delta_on_25pct_increase) > 0.01
                          ? "text-emerald-300"
                          : "text-slate-500"
                      }`}
                    >
                      {item.delta_on_25pct_increase >= 0 ? "+" : ""}
                      {Number(item.delta_on_25pct_increase).toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
