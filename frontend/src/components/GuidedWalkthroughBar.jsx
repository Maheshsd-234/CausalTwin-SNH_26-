import { CheckCircle2, Compass, Flame, RotateCcw, Sparkles, Zap } from "lucide-react";

const STEPS = [
  {
    id: 1,
    faultType: "decoy_spike",
    label: "Step 1: Test Spurious Decoy",
    icon: Zap,
    accent: "border-amber-500/50 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25",
    activeRing: "ring-2 ring-amber-400/70",
    observation: (decoyVar) =>
      `Observe: ${decoyVar} spikes >92% while Failure Probability stays <25% (HEALTHY · DECOY SPIKE ISOLATED). DirectLiNGAM isolates it with a dashed border ("Correlated Only") and zero causal edges to failure.`,
  },
  {
    id: 2,
    faultType: "root_cause",
    label: "Step 2: Trigger Root-Cause Outage",
    icon: Flame,
    accent: "border-rose-500/50 bg-rose-500/15 text-rose-200 hover:bg-rose-500/25",
    activeRing: "ring-2 ring-rose-400/70",
    observation: (decoyVar, rootLever) =>
      `Observe: Degrading ${rootLever} pushes Failure Probability >75% (CRITICAL CASCADE). The active fault path illuminates in orange/red from ${rootLever} through downstream mediators while ${decoyVar} remains isolated.`,
  },
  {
    id: 3,
    faultType: "apply_fix",
    label: "Step 3: Simulate & Apply Minimum Fix",
    icon: Sparkles,
    accent: "border-emerald-500/50 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25",
    activeRing: "ring-2 ring-emerald-400/70",
    observation: (_decoyVar, rootLever) =>
      `Observe: scipy.optimize + Pearl do-calculus applies the smallest lever intervention on ${rootLever}, dropping Failure Probability below the 15% SLA and restoring HEALTHY status.`,
  },
];

export default function GuidedWalkthroughBar({
  activeStep,
  onRunStep,
  onReset,
  busy = false,
  decoyVar = "cpu_utilization",
  rootLever = "cache_hit_rate",
}) {
  const current = STEPS.find((s) => s.id === activeStep);

  return (
    <section
      aria-label="Guided Judge Walkthrough"
      className="rounded-xl border border-cyan-500/30 bg-gradient-to-r from-slate-900/95 via-slate-900/80 to-indigo-950/50 px-4 py-3 shadow-lg"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Compass className="h-4 w-4 text-cyan-400" />
          <span className="text-xs font-bold uppercase tracking-wider text-cyan-200">
            Guided Judge Walkthrough
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {STEPS.map((step) => {
            const Icon = step.icon;
            const isCurrent = activeStep === step.id;
            const isDone = activeStep > step.id;
            return (
              <button
                key={step.id}
                type="button"
                disabled={busy}
                onClick={() => onRunStep(step.id, step.faultType)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition disabled:opacity-50 ${
                  step.accent
                } ${isCurrent ? step.activeRing : ""}`}
              >
                {isDone ? (
                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald-300" />
                ) : (
                  <Icon className="h-3.5 w-3.5" />
                )}
                {step.label}
              </button>
            );
          })}

          {activeStep > 0 && (
            <button
              type="button"
              disabled={busy}
              onClick={onReset}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs font-medium text-slate-300 transition hover:bg-slate-800 disabled:opacity-50"
            >
              <RotateCcw className="h-3 w-3" />
              Reset Tour
            </button>
          )}
        </div>
      </div>

      {current && (
        <p className="mt-2.5 rounded-lg border border-slate-800 bg-slate-950/75 px-3 py-2 text-xs leading-relaxed text-slate-200">
          {current.observation(decoyVar, rootLever)}
        </p>
      )}
    </section>
  );
}
