/**
 * HTTP client for the federated learning FastAPI backend.
 */

const API_BASE =
  (typeof process !== "undefined" &&
    process.env.REACT_APP_API_BASE &&
    String(process.env.REACT_APP_API_BASE).trim()) ||
  "http://127.0.0.1:8000";

async function parseError(response) {
  let text = "";
  try {
    text = await response.text();
    const data = text ? JSON.parse(text) : {};
    if (data.detail !== undefined) {
      return typeof data.detail === "string"
        ? data.detail
        : JSON.stringify(data.detail);
    }
    if (data.message) {
      return data.message;
    }
    return text || response.statusText || "Request failed";
  } catch {
    return text || response.statusText || "Request failed";
  }
}

async function requestJson(url, options = {}) {
  const { method = "GET", body, headers: hdr = {} } = options;
  const headers = { ...hdr };
  const init = { method, headers };
  if (body !== undefined && body !== null) {
    headers["Content-Type"] = "application/json";
    init.body = body;
  }
  let response;
  try {
    response = await fetch(url, init);
  } catch (err) {
    const msg =
      err && err.message
        ? err.message
        : "Network error — is the API running?";
    throw new Error(msg);
  }
  if (!response.ok) {
    throw new Error(await parseError(response));
  }
  const text = await response.text();
  return text ? JSON.parse(text) : {};
}

/**
 * Run federated training (one or more rounds on the server).
 * @param {{
 *   epochs?: number,
 *   lr?: number,
 *   federated_rounds?: number,
 *   delay_ms?: number,
 * }} params
 */
export async function startTraining(params = {}) {
  const body = {
    epochs: params.epochs ?? 80,
    lr: params.lr ?? 0.45,
    federated_rounds: params.federated_rounds ?? params.rounds ?? 10,
    delay_ms: params.delay_ms ?? 0,
  };
  return requestJson(`${API_BASE}/train`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}

/** Reset server training state and metrics history. */
export async function resetTraining() {
  return requestJson(`${API_BASE}/reset`, {
    method: "POST",
  });
}

/**
 * Metrics history from the server.
 * @returns {Promise<{ accuracy: number[], loss: number[], rounds: number }>}
 */
export async function fetchMetrics() {
  return requestJson(`${API_BASE}/metrics`, { method: "GET" });
}

export { API_BASE };
