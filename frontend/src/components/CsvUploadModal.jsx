import { useRef, useState } from "react";
import { CheckCircle2, FileSpreadsheet, Upload, X } from "lucide-react";

import { uploadCsv } from "../api/client";

export default function CsvUploadModal({ open, onClose, onUploaded }) {
  const [dragging, setDragging] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const inputRef = useRef(null);

  if (!open) return null;

  const handleFile = async (file) => {
    if (!file) return;
    setSelectedFile(file);
    setError("");
    setResult(null);
    setLoading(true);
    try {
      const updated = await uploadCsv(file);
      setResult(updated);
      onUploaded?.(updated);
    } catch (err) {
      setError(err.message || "Failed to analyze uploaded CSV.");
    } finally {
      setLoading(false);
    }
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label="Upload Custom Telemetry CSV"
    >
      <div className="w-full max-w-xl rounded-2xl border border-slate-700 bg-slate-900 p-6 shadow-2xl">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <FileSpreadsheet className="h-5 w-5 text-cyan-400" />
            <div>
              <h2 className="text-base font-bold text-white">
                Upload Custom Telemetry CSV
              </h2>
              <p className="text-xs text-slate-400">
                Runs DirectLiNGAM causal discovery, counterfactual sensitivity &amp; DoWhy audit
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close CSV upload modal"
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* CSV Drag-and-Drop Upload Zone */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          className={`mt-5 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition ${
            dragging
              ? "border-cyan-400 bg-cyan-500/10"
              : "border-slate-700 bg-slate-950/60 hover:border-slate-500"
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".csv"
            data-testid="csv-modal-file-input"
            onChange={(e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              if (f) handleFile(f);
            }}
            className="hidden"
          />
          <Upload className="h-8 w-8 text-cyan-400" />
          <p className="mt-3 text-sm font-semibold text-slate-200">
            Drop a time-series <code className="font-mono text-cyan-300">.csv</code> file here, or click to browse
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Requires &ge; 20 numeric rows and &ge; 3 numeric columns (e.g.{" "}
            <span className="font-mono text-slate-300">sample_turbofan_telemetry.csv</span>)
          </p>
        </div>

        {loading && (
          <div className="mt-4 rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-4 py-3 text-xs text-cyan-200">
            Analyzing <strong>{selectedFile?.name}</strong> with DirectLiNGAM &amp; DoWhy...
          </div>
        )}

        {error && (
          <div className="mt-4 rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-xs text-red-200">
            {error}
          </div>
        )}

        {result && !loading && (
          <div className="mt-4 space-y-3 rounded-xl border border-emerald-500/40 bg-emerald-950/25 p-4 text-xs">
            <div className="flex items-center gap-2 font-semibold text-emerald-300">
              <CheckCircle2 className="h-4 w-4" />
              Dataset Loaded: {result.dataset_source}
            </div>
            <div className="grid grid-cols-3 gap-2 font-mono text-[11px]">
              <div className="rounded bg-slate-950/70 p-2">
                <div className="text-slate-400">Nodes</div>
                <div className="font-bold text-white">{result.dag?.nodes?.length ?? 0}</div>
              </div>
              <div className="rounded bg-slate-950/70 p-2">
                <div className="text-slate-400">Causal Edges</div>
                <div className="font-bold text-cyan-300">{result.dag?.edges?.length ?? 0}</div>
              </div>
              <div className="rounded bg-slate-950/70 p-2">
                <div className="text-slate-400">Root Lever</div>
                <div className="truncate font-bold text-amber-300">
                  {result.root_lever || "--"}
                </div>
              </div>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="w-full rounded-lg bg-emerald-500/25 py-2 font-semibold text-emerald-100 transition hover:bg-emerald-500/35"
            >
              Inspect Discovered DAG on Dashboard
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
