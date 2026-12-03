const API_BASE = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/+$/, "");

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const err = await response.json();
      if (err?.detail) {
        message = typeof err.detail === "string" ? err.detail : JSON.stringify(err.detail);
      }
    } catch {
      // Ignore non-JSON error payloads
    }
    throw new Error(message);
  }
  return response.json();
}

export function fetchHealth() {
  return request("/health");
}

export function fetchState() {
  return request("/api/state");
}

export function switchDomain(domain) {
  return request("/api/switch-domain", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ domain }),
  });
}

export function injectFault(faultType) {
  return request("/api/inject-fault", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ fault_type: faultType }),
  });
}

export function simulateWhatIf(interventions, baselineRow = null) {
  return request("/api/what-if", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ interventions, baseline_row: baselineRow }),
  });
}

export function uploadCsv(file) {
  const formData = new FormData();
  formData.append("file", file);
  return request("/api/upload-csv", {
    method: "POST",
    body: formData,
  });
}

export function fetchBenchmark() {
  return request("/api/benchmark");
}

export function connectTelemetrySocket({ onMessage, onStatusChange }) {
  const wsBase = API_BASE.replace(/^http/, "ws");
  let ws = null;
  let reconnectTimer = null;
  let attempt = 0;
  let closedByCaller = false;

  const connect = () => {
    if (closedByCaller) return;
    onStatusChange?.("connecting");
    ws = new WebSocket(`${wsBase}/ws/telemetry`);

    ws.onopen = () => {
      attempt = 0;
      onStatusChange?.("connected");
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        onMessage?.(data);
      } catch {
        // Ignore malformed telemetry frames
      }
    };

    ws.onerror = () => {
      onStatusChange?.("reconnecting");
    };

    ws.onclose = () => {
      if (closedByCaller) {
        onStatusChange?.("disconnected");
        return;
      }
      onStatusChange?.("reconnecting");
      const delay = Math.min(1000 * 1.5 ** attempt, 5000);
      attempt += 1;
      reconnectTimer = window.setTimeout(connect, delay);
    };
  };

  connect();

  return () => {
    closedByCaller = true;
    if (reconnectTimer !== null) {
      window.clearTimeout(reconnectTimer);
    }
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      ws.close();
    }
  };
}
