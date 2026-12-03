import { useEffect, useMemo } from "react";
import dagre from "dagre";
import ReactFlow, {
  Background,
  Controls,
  Handle,
  MarkerType,
  MiniMap,
  Position,
  ReactFlowProvider,
  useReactFlow,
} from "reactflow";
import "reactflow/dist/style.css";

const NODE_WIDTH = 252;
const NODE_HEIGHT = 122;

function formatNodeValue(id, value) {
  const num = Number(value ?? 0);
  if (id === "failure_probability") {
    const pct = num <= 1.05 ? num * 100 : num;
    return `${pct.toFixed(1)}%`;
  }
  if (
    id.includes("rate") ||
    id.includes("utilization") ||
    id.includes("pressure") ||
    id.includes("flow") ||
    id.includes("decoy")
  ) {
    return `${num.toFixed(1)}%`;
  }
  if (id.endsWith("_ms")) return `${num.toFixed(1)} ms`;
  if (id.endsWith("_rps")) return `${num.toFixed(0)} rps`;
  if (id.includes("temp")) return `${num.toFixed(1)} K`;
  return num.toFixed(2);
}

function findRootCausePathEdges(nodes, edges, outcomeVar) {
  const rootIds = new Set(
    nodes.filter((n) => n.node_role === "ROOT_CAUSE").map((n) => n.id)
  );
  if (rootIds.size === 0) return new Set();

  const forward = new Map();
  const reverse = new Map();
  for (const e of edges) {
    if (!forward.has(e.source)) forward.set(e.source, []);
    forward.get(e.source).push(e.target);
    if (!reverse.has(e.target)) reverse.set(e.target, []);
    reverse.get(e.target).push(e.source);
  }

  const fromRoots = new Set(rootIds);
  const q1 = [...rootIds];
  while (q1.length > 0) {
    const cur = q1.shift();
    for (const nxt of forward.get(cur) || []) {
      if (!fromRoots.has(nxt)) {
        fromRoots.add(nxt);
        q1.push(nxt);
      }
    }
  }

  const toOutcome = new Set([outcomeVar]);
  const q2 = [outcomeVar];
  while (q2.length > 0) {
    const cur = q2.shift();
    for (const prev of reverse.get(cur) || []) {
      if (!toOutcome.has(prev)) {
        toOutcome.add(prev);
        q2.push(prev);
      }
    }
  }

  const activeEdges = new Set();
  for (const e of edges) {
    if (fromRoots.has(e.source) && toOutcome.has(e.target)) {
      activeEdges.add(`${e.source}->${e.target}`);
    }
  }
  return activeEdges;
}

function layoutWithDagre(nodes, edges) {
  const graph = new dagre.graphlib.Graph();
  graph.setDefaultEdgeLabel(() => ({}));
  graph.setGraph({
    rankdir: "LR",
    nodesep: 56,
    ranksep: 135,
    marginx: 24,
    marginy: 24,
  });

  for (const n of nodes) {
    graph.setNode(n.id, { width: NODE_WIDTH, height: NODE_HEIGHT });
  }
  for (const e of edges) {
    graph.setEdge(e.source, e.target);
  }

  dagre.layout(graph);

  const positions = {};
  for (const n of nodes) {
    const pos = graph.node(n.id);
    positions[n.id] = {
      x: (pos?.x ?? 0) - NODE_WIDTH / 2,
      y: (pos?.y ?? 0) - NODE_HEIGHT / 2,
    };
  }
  return positions;
}

function CausalNode({ data }) {
  const {
    id,
    value,
    node_role: role,
    pearson_corr_with_failure: pearson,
    causal_path_strength: causalStrength,
    isFaultCascade,
  } = data;

  const isRoot = role === "ROOT_CAUSE";
  const isSpurious = role === "SPURIOUS_CORRELATION";
  const isMediator = role === "INTERMEDIATE_MEDIATOR";
  const isOutcome = role === "TARGET_OUTCOME";

  let cardStyle = "border-slate-700 bg-slate-900/90";
  let badge = (
    <span className="rounded border border-slate-700 bg-slate-800 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-slate-400">
      NON-CAUSAL
    </span>
  );

  if (isRoot) {
    cardStyle = isFaultCascade
      ? "border-2 border-rose-500 bg-gradient-to-br from-rose-950/90 to-slate-900 shadow-[0_0_24px_rgba(244,63,94,0.45)]"
      : "border-2 border-amber-400/90 bg-gradient-to-br from-amber-950/50 to-slate-900 shadow-[0_0_18px_rgba(245,158,11,0.35)]";
    badge = (
      <span
        className={`rounded border px-1.5 py-0.5 font-mono text-[9px] font-bold ${
          isFaultCascade
            ? "border-rose-400/70 bg-rose-500/25 text-rose-200"
            : "border-amber-400/60 bg-amber-500/20 text-amber-200"
        }`}
      >
        ROOT CAUSE
      </span>
    );
  } else if (isSpurious) {
    cardStyle = "border-2 border-dashed border-slate-500 bg-slate-900/75";
    badge = (
      <span className="rounded border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-amber-300">
        Correlated Only (Non-Causal)
      </span>
    );
  } else if (isMediator) {
    cardStyle =
      "border-2 border-sky-500/70 bg-slate-900/90 shadow-[0_0_14px_rgba(14,165,233,0.2)]";
    badge = (
      <span className="rounded border border-sky-500/50 bg-sky-500/15 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-sky-300">
        MEDIATOR
      </span>
    );
  } else if (isOutcome) {
    const raw = Number(value ?? 0);
    const pct = raw <= 1.05 ? raw * 100 : raw;
    cardStyle =
      pct >= 65
        ? "border-2 border-red-500 bg-rose-950/85 shadow-[0_0_24px_rgba(239,68,68,0.45)]"
        : "border-2 border-emerald-500/70 bg-slate-900/95 shadow-[0_0_16px_rgba(16,185,129,0.2)]";
    badge = (
      <span
        className={`rounded border px-1.5 py-0.5 font-mono text-[9px] font-bold ${
          pct >= 65
            ? "border-red-400/70 bg-red-500/25 text-red-200"
            : "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
        }`}
      >
        TARGET OUTCOME
      </span>
    );
  }

  const riskPct = isOutcome
    ? Math.min(100, Math.max(0, Number(value ?? 0) <= 1.05 ? Number(value ?? 0) * 100 : Number(value ?? 0)))
    : 0;
  const gaugeColor =
    riskPct >= 65 ? "bg-red-500" : riskPct >= 30 ? "bg-amber-400" : "bg-emerald-400";

  return (
    <div className={`w-[252px] rounded-xl px-3.5 py-2.5 text-left transition ${cardStyle}`}>
      <Handle
        type="target"
        position={Position.Left}
        className="!h-2.5 !w-2.5 !border-slate-950 !bg-cyan-400"
      />

      <div className="flex items-start justify-between gap-1.5">
        <span className="truncate font-mono text-xs font-bold text-white" title={id}>
          {id}
        </span>
        {badge}
      </div>

      <div className="mt-1.5 flex items-baseline justify-between">
        <span className="font-mono text-lg font-extrabold text-slate-100">
          {formatNodeValue(id, value)}
        </span>
        <span className="font-mono text-[10px] text-slate-400">live</span>
      </div>

      {isOutcome ? (
        <div className="mt-2">
          <div className="mb-1 flex justify-between font-mono text-[10px] text-slate-300">
            <span>Failure Risk Gauge</span>
            <span>{riskPct.toFixed(1)}%</span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className={`h-full transition-all duration-300 ${gaugeColor}`}
              style={{ width: `${riskPct}%` }}
            />
          </div>
        </div>
      ) : (
        <div className="mt-2 grid grid-cols-2 gap-1.5 rounded-md border border-slate-800 bg-slate-950/75 px-2 py-1 font-mono text-[10px]">
          <div>
            <span className="text-slate-500">Pearson r</span>
            <div className="font-semibold text-slate-200">
              {Number(pearson ?? 0) >= 0 ? "+" : ""}
              {Number(pearson ?? 0).toFixed(2)}
            </div>
          </div>
          <div>
            <span className="text-slate-500">Causal Eff</span>
            <div
              className={`font-semibold ${
                Number(causalStrength ?? 0) > 0 ? "text-cyan-300" : "text-slate-500"
              }`}
            >
              {Number(causalStrength ?? 0).toFixed(2)}
            </div>
          </div>
        </div>
      )}

      <Handle
        type="source"
        position={Position.Right}
        className="!h-2.5 !w-2.5 !border-slate-950 !bg-cyan-400"
      />
    </div>
  );
}

const NODE_TYPES = { causalNode: CausalNode };
const EMPTY_LIST = [];

function CausalGraphInner({ dag, domain, outcomeVar, isFaultCascade }) {
  const { fitView } = useReactFlow();
  const rawNodes = dag?.nodes ?? EMPTY_LIST;
  const rawEdges = dag?.edges ?? EMPTY_LIST;

  const topologyKey = useMemo(() => {
    const nKey = rawNodes.map((n) => n.id).sort().join(",");
    const eKey = rawEdges
      .map((e) => `${e.source}->${e.target}`)
      .sort()
      .join(",");
    return `${domain}|${nKey}|${eKey}`;
  }, [domain, rawNodes, rawEdges]);

  const positions = useMemo(() => {
    if (rawNodes.length === 0) return {};
    return layoutWithDagre(rawNodes, rawEdges);
    // Recompute Dagre coordinates only when DAG topology or domain changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [topologyKey]);

  const activePathEdges = useMemo(
    () => findRootCausePathEdges(rawNodes, rawEdges, outcomeVar),
    [rawNodes, rawEdges, outcomeVar]
  );

  const flowNodes = useMemo(
    () =>
      rawNodes.map((node) => ({
        id: node.id,
        type: "causalNode",
        position: positions[node.id] || { x: 0, y: 0 },
        data: {
          ...node,
          isFaultCascade,
        },
      })),
    [rawNodes, positions, isFaultCascade]
  );

  const flowEdges = useMemo(
    () =>
      rawEdges.map((edge) => {
        const edgeId = `${edge.source}->${edge.target}`;
        const onFaultPath = isFaultCascade && activePathEdges.has(edgeId);
        const stroke = onFaultPath ? "#f97316" : "#38bdf8";
        const weight = Number(edge.weight ?? 0);
        const sign = weight >= 0 ? "+" : "";

        return {
          id: edgeId,
          source: edge.source,
          target: edge.target,
          animated: true,
          label: `β = ${sign}${weight.toFixed(2)}`,
          style: {
            stroke,
            strokeWidth: onFaultPath ? 3.2 : 2,
          },
          labelStyle: {
            fill: onFaultPath ? "#fed7aa" : "#e2e8f0",
            fontSize: 11,
            fontFamily: "ui-monospace, SFMono-Regular, monospace",
            fontWeight: 600,
          },
          labelBgStyle: {
            fill: onFaultPath ? "#431407" : "#0f172a",
            fillOpacity: 0.92,
            stroke: onFaultPath ? "#f97316" : "#334155",
            strokeWidth: 1,
          },
          labelBgPadding: [6, 3],
          labelBgBorderRadius: 6,
          markerEnd: {
            type: MarkerType.ArrowClosed,
            color: stroke,
            width: 18,
            height: 18,
          },
        };
      }),
    [rawEdges, isFaultCascade, activePathEdges]
  );

  useEffect(() => {
    if (flowNodes.length > 0) {
      const timer = window.setTimeout(() => {
        fitView({ padding: 0.16, duration: 300 });
      }, 40);
      return () => window.clearTimeout(timer);
    }
    return undefined;
  }, [topologyKey, fitView, flowNodes.length]);

  return (
    <div className="h-[460px] w-full overflow-hidden rounded-lg border border-slate-800 bg-slate-950/90">
      <ReactFlow
        nodes={flowNodes}
        edges={flowEdges}
        nodeTypes={NODE_TYPES}
        fitView
        fitViewOptions={{ padding: 0.16 }}
        minZoom={0.4}
        maxZoom={1.6}
        proOptions={{ hideAttribution: true }}
      >
        <Background color="#1e293b" gap={20} size={1} />
        <Controls className="!border-slate-700 !bg-slate-900 !text-slate-200 [&>button]:!border-slate-700 [&>button]:!bg-slate-900 [&>button]:!fill-slate-200 hover:[&>button]:!bg-slate-800" />
        <MiniMap
          pannable
          zoomable
          nodeColor={(n) => {
            const role = n?.data?.node_role;
            if (role === "ROOT_CAUSE") return "#f59e0b";
            if (role === "SPURIOUS_CORRELATION") return "#64748b";
            if (role === "TARGET_OUTCOME") return isFaultCascade ? "#ef4444" : "#10b981";
            return "#38bdf8";
          }}
          maskColor="rgba(2, 6, 23, 0.75)"
          className="!border !border-slate-800 !bg-slate-900/90"
        />
      </ReactFlow>
    </div>
  );
}

export default function CausalGraphCanvas({
  dag,
  domain = "cloud_microservices",
  outcomeVar = "failure_probability",
  isFaultCascade = false,
}) {
  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            Discovered Structural Causal DAG (DirectLiNGAM + Dagre)
          </h2>
          <p className="text-xs text-slate-400">
            Animated directed edges show standardized causal weights (β) — spurious correlations are isolated with zero outgoing paths
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[10px]">
          <span className="inline-flex items-center gap-1 rounded border border-amber-400/50 bg-amber-500/10 px-2 py-0.5 text-amber-200">
            <span className="h-2 w-2 rounded-full bg-amber-400" />
            ROOT_CAUSE
          </span>
          <span className="inline-flex items-center gap-1 rounded border border-sky-500/50 bg-sky-500/10 px-2 py-0.5 text-sky-200">
            <span className="h-2 w-2 rounded-full bg-sky-400" />
            MEDIATOR
          </span>
          <span className="inline-flex items-center gap-1 rounded border border-dashed border-slate-500 bg-slate-800/70 px-2 py-0.5 text-slate-300">
            Correlated Only (Non-Causal)
          </span>
          {isFaultCascade && (
            <span className="inline-flex items-center gap-1 rounded border border-rose-500/60 bg-rose-500/20 px-2 py-0.5 text-rose-200">
              <span className="h-2 w-2 animate-pulse rounded-full bg-rose-400" />
              ACTIVE FAULT PATH
            </span>
          )}
        </div>
      </div>

      <ReactFlowProvider>
        <CausalGraphInner
          dag={dag}
          domain={domain}
          outcomeVar={outcomeVar}
          isFaultCascade={isFaultCascade}
        />
      </ReactFlowProvider>
    </section>
  );
}
