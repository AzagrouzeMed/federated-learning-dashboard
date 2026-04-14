/**
 * HTTP client for the federated learning FastAPI backend.
 */
import axios from "axios";

const API_BASE = "http://127.0.0.1:8000";
const apiClient = axios.create({
  baseURL: API_BASE,
  timeout: 30000,
});

function getAxiosErrorMessage(error) {
  if (axios.isAxiosError(error)) {
    if (error.response?.data?.detail) {
      return typeof error.response.data.detail === "string"
        ? error.response.data.detail
        : JSON.stringify(error.response.data.detail);
    }
    if (error.response?.data?.message) {
      return error.response.data.message;
    }
    if (error.code === "ECONNABORTED") {
      return "Request timed out. Backend may be busy; please try again.";
    }
    if (!error.response) {
      return "Cannot reach backend at http://127.0.0.1:8000. Make sure FastAPI is running.";
    }
    return `Request failed (${error.response.status}).`;
  }
  return "Unexpected error while contacting backend.";
}

async function requestJson({ method, url, data }) {
  try {
    const response = await apiClient.request({
      method,
      url,
      data,
    });
    return response.data;
  } catch (error) {
    throw new Error(getAxiosErrorMessage(error));
  }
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
  return requestJson({
    method: "POST",
    url: "/train",
    data: body,
  });
}

/** Reset server training state and metrics history. */
export async function resetTraining() {
  return requestJson({
    method: "POST",
    url: "/reset",
  });
}

/**
 * Metrics history from the server.
 * @returns {Promise<{ accuracy: number[], loss: number[], rounds: number }>}
 */
export async function fetchMetrics() {
  return requestJson({
    method: "GET",
    url: "/metrics",
  });
}

export { API_BASE };
