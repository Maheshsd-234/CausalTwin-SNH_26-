import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const DOMAIN_SERIES = {
  cloud_microservices: [
    { key: "failure_pct", name: "Failure Prob (%)", color: "#ef4444", axis: "pct", width: 3 },
    { key: "cache_hit_rate", name: "Cache Hit Rate (%)", color: "#10b981", axis: "pct", width: 2 },
    { key: "cpu_utilization", name: "CPU Utilization [Decoy] (%)", color: "#f59e0b", axis: "pct", width: 2 },
    { key: "api_latency_ms", name: "API Latency (ms)", color: "#38bdf8", axis: "raw", width: 2 },
    { key: "db_lock_wait_ms", name: "DB Lock Wait (ms)", color: "#a78bfa", axis: "raw", width: 1.75 },
  ],
  nasa_turbofan: [
    { key: "failure_pct", name: "Failure Prob (%)", color: "#ef4444", axis: "pct", width: 3 },
    { key: "coolant_flow", name: "Coolant Flow (%)", color: "#10b981", axis: "pct", width: 2 },
    { key: "vibration_decoy", name: "Vibration [Decoy] (%)", color: "#f59e0b", axis: "pct", width: 2 },
    { key: "core_temp", name: "Core Temp (K)", color: "#38bdf8", axis: "raw", width: 2 },
    { key: "exhaust_temp", name: "Exhaust Temp (K)", color: "#a78bfa", axis: "raw", width: 1.75 },
  ],
};

const FALLBACK_COLORS = ["#10b981", "#f59e0b", "#38bdf8", "#a78bfa"];

function CustomTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-slate-700 bg-slate-900/95 px-3 py-2 text-xs shadow-xl backdrop-blur">
      <div className="mb-1.5 font-mono text-slate-400">{label}</div>
      <div className="space-y-1">
        {payload.map((entry) => (
          <div key={entry.dataKey} className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-1.5 text-slate-200">
              <span
                className="inline-block h-2 w-2 rounded-full"
                style={{ backgroundColor: entry.color }}
              />
              {entry.name}
            </span>
            <span className="font-mono font-semibold text-white">
              {typeof entry.value === "number" ? entry.value.toFixed(2) : entry.value}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function TelemetryChart({
  telemetryWindow = [],
  domain = "cloud_microservices",
  outcomeVar = "failure_probability",
  columns = [],
  wsStatus = "connecting",
  tick = 0,
}) {
  const series = DOMAIN_SERIES[domain] || [
    { key: "failure_pct", name: `${outcomeVar} (%)`, color: "#ef4444", axis: "pct", width: 3 },
    ...columns
      .filter((col) => col !== outcomeVar)
      .slice(0, 4)
      .map((col, idx) => ({
        key: col,
        name: col,
        color: FALLBACK_COLORS[idx % FALLBACK_COLORS.length],
        axis: "raw",
        width: 2,
      })),
  ];

  const baseIdx = Math.max(0, tick - telemetryWindow.length + 1);
  const chartData = telemetryWindow.map((row, idx) => {
    const rawOutcome = Number(row[outcomeVar] ?? 0);
    const failurePct = rawOutcome <= 1.05 ? rawOutcome * 100 : rawOutcome;
    return {
      ...row,
      stepLabel: `t-${telemetryWindow.length - 1 - idx}` === "t-0" ? `T${baseIdx + idx}` : `t-${telemetryWindow.length - 1 - idx}`,
      failure_pct: Number(failurePct.toFixed(2)),
    };
  });

  const wsBadge =
    wsStatus === "connected"
      ? { label: "LIVE STREAM · 1Hz", cls: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300" }
      : { label: "RECONNECTING WS", cls: "border-amber-500/40 bg-amber-500/10 text-amber-300" };

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            Live Telemetry Stream
          </h2>
          <p className="text-xs text-slate-400">
            Real-time sensor dynamics vs. structural failure probability (last {chartData.length} ticks)
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span className="rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-xs text-slate-300">
            TICK #{tick}
          </span>
          <span className={`rounded-md border px-2.5 py-1 font-mono text-xs font-medium ${wsBadge.cls}`}>
            {wsBadge.label}
          </span>
        </div>
      </div>

      <div className="h-[340px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={{ top: 10, right: 16, left: 0, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis
              dataKey="stepLabel"
              stroke="#64748b"
              tick={{ fill: "#94a3b8", fontSize: 11 }}
              minTickGap={24}
            />
            <YAxis
              yAxisId="pct"
              domain={[0, 100]}
              stroke="#94a3b8"
              tick={{ fill: "#94a3b8", fontSize: 11 }}
              tickFormatter={(v) => `${v}%`}
            />
            <YAxis
              yAxisId="raw"
              orientation="right"
              stroke="#64748b"
              tick={{ fill: "#64748b", fontSize: 11 }}
            />
            <Tooltip content={<CustomTooltip />} />
            <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
            <ReferenceLine
              yAxisId="pct"
              y={65}
              stroke="#ef4444"
              strokeDasharray="6 4"
              strokeWidth={2}
              label={{
                value: "65% CRITICAL THRESHOLD",
                position: "insideTopRight",
                fill: "#f87171",
                fontSize: 11,
                fontWeight: 600,
              }}
            />
            {series.map((s) => (
              <Line
                key={s.key}
                yAxisId={s.axis}
                type="monotone"
                dataKey={s.key}
                name={s.name}
                stroke={s.color}
                strokeWidth={s.width}
                dot={false}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}
