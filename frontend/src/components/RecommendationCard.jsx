import { AlertCircle, ArrowRight, CheckCircle2, Sparkles, Wrench } from "lucide-react";

function formatLabel(name) {
  if (!name) return "";
  return name
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

export default function RecommendationCard({
  recommendation,
  dagNodes = [],
  onApplyFix,
  busy = false,
  isCritical = false,
}) {
  if (!recommendation) return null;

  const lever = recommendation.primary_lever || "root_lever";
  const leverLabel = formatLabel(lever);
  const delta = Number(recommendation.primary_lever_delta ?? 0);
  const changePct = Number(recommendation.primary_lever_change_pct ?? 0);
  const baseRisk = Number(recommendation.baseline_failure_prob ?? 0) * 100;
  const targetRisk = Number(recommendation.counterfactual_failure_prob ?? 0) * 100;
  const targetLeverVal = Number(recommendation.primary_lever_target ?? 0);

  const spurious = recommendation.spurious_comparison;
  const spuriousVar = spurious?.variable;
  const spuriousLabel = formatLabel(spuriousVar);
  const spuriousNode = dagNodes.find((n) => n.id === spuriousVar);
  const spuriousCorrPct = Math.abs(
    Number(spuriousNode?.pearson_corr_with_failure ?? 0) * 100
  );
  const spuriousImpactPct = Number(spurious?.failure_change_pct ?? 0);

  const actionVerb = delta >= 0 ? "Increase" : "Decrease";
  const sign = changePct >= 0 ? "+" : "";

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/75 p-4 shadow-lg">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Sparkles className="h-4 w-4 text-emerald-400" />
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-100">
            AI Optimal Fix
          </h2>
        </div>
        <span
          className={`rounded border px-2 py-0.5 font-mono text-[10px] font-semibold ${
            isCritical
              ? "border-rose-500/50 bg-rose-500/15 text-rose-300"
              : "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
          }`}
        >
          {isCritical ? "INTERVENTION READY" : "OPTIMAL ENVELOPE"}
        </span>
      </div>

      {/* Prescriptive Minimum Intervention Summary */}
      <div className="mt-3 rounded-lg border border-emerald-500/30 bg-emerald-950/25 p-3">
        <div className="text-xs font-semibold text-emerald-200">
          {Math.abs(delta) < 0.05 ? (
            <span className="inline-flex items-center gap-1.5">
              <CheckCircle2 className="h-4 w-4 text-emerald-400" />
              System is within safe risk target (&le;15%). Maintain {leverLabel} at{" "}
              {targetLeverVal.toFixed(1)}%.
            </span>
          ) : (
            <span className="flex flex-wrap items-center gap-1.5 leading-relaxed">
              <span>
                {actionVerb} <strong className="text-white">{leverLabel}</strong> by{" "}
                <strong className="font-mono text-emerald-300">
                  {sign}
                  {changePct.toFixed(1)}%
                </strong>{" "}
                (&rarr; {targetLeverVal.toFixed(1)}%)
              </span>
              <ArrowRight className="inline h-3.5 w-3.5 text-emerald-400" />
              <span>
                Drops Failure Risk from{" "}
                <strong className="font-mono text-rose-300">{baseRisk.toFixed(1)}%</strong> to{" "}
                <strong className="font-mono text-emerald-300">{targetRisk.toFixed(1)}%</strong>
              </span>
            </span>
          )}
        </div>
      </div>

      {/* Non-Causal Decoy Warning Contrast */}
      {spuriousVar && (
        <div className="mt-3 rounded-lg border border-amber-500/35 bg-amber-950/20 p-3">
          <div className="flex items-start gap-2">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
            <div className="text-xs leading-relaxed text-amber-100">
              <div className="font-semibold text-amber-300">
                Why Not Intervene on {spuriousLabel}?
              </div>
              <p className="mt-1 text-slate-300">
                {spuriousLabel} is{" "}
                <strong className="font-mono text-amber-300">
                  {spuriousCorrPct.toFixed(0)}%
                </strong>{" "}
                correlated with failure, but intervening on {spuriousLabel} (+25%) changes
                failure risk by only{" "}
                <strong className="font-mono text-slate-100">
                  {spuriousImpactPct.toFixed(1)}%
                </strong>{" "}
                <span className="text-slate-400">(Non-Causal Symptom)</span>.
              </p>
            </div>
          </div>
        </div>
      )}

      <p className="mt-2.5 font-mono text-[11px] leading-relaxed text-slate-400">
        {recommendation.comparison_summary}
      </p>

      <button
        type="button"
        disabled={busy}
        onClick={onApplyFix}
        data-testid="apply-optimal-fix-btn"
        className="mt-3 inline-flex w-full items-center justify-center gap-2 rounded-lg border border-emerald-400/60 bg-emerald-500/20 px-4 py-2.5 text-xs font-bold uppercase tracking-wide text-emerald-100 shadow-[0_0_16px_rgba(16,185,129,0.2)] transition hover:bg-emerald-500/30 disabled:opacity-50"
      >
        <Wrench className="h-3.5 w-3.5" />
        {busy ? "Applying do-Intervention..." : "Apply Optimal Intervention"}
      </button>
    </section>
  );
}
