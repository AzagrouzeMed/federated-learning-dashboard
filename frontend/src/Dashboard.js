import React, { useCallback, useEffect, useRef, useState } from "react";
import { API_BASE, fetchMetrics, resetTraining, startTraining } from "./api";
import LoadingSpinner from "./components/LoadingSpinner";
import MetricLineChart from "./components/MetricLineChart";
import MetricCard from "./components/MetricCard";
import { historyToChartRows, latestKpis } from "./utils/metrics";
import "./Dashboard.css";

function formatAccuracyPercent(value) {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  return `${(value * 100).toFixed(1)}%`;
}

function formatLoss(value) {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  return value.toFixed(4);
}

const mainCardClass = "mainCard";

const titleBlock = { marginBottom: "0.35rem" };

const title = {
  margin: 0,
  fontSize: "clamp(1.35rem, 3vw, 1.75rem)",
  fontWeight: 700,
  letterSpacing: "-0.02em",
  color: "#f8fafc",
};

const subtitle = {
  margin: "0.5rem 0 0",
  fontSize: "0.9rem",
  lineHeight: 1.55,
  color: "#94a3b8",
  maxWidth: 620,
};

const code = {
  fontSize: "0.8rem",
  color: "#e2e8f0",
  background: "rgba(15, 23, 42, 0.6)",
  padding: "0.12rem 0.4rem",
  borderRadius: 6,
  border: "1px solid rgba(71, 85, 105, 0.5)",
};

const cardSurface = {
  background:
    "linear-gradient(165deg, rgba(30, 41, 59, 0.92) 0%, rgba(15, 23, 42, 0.96) 100%)",
  border: "1px solid rgba(148, 163, 184, 0.14)",
  borderRadius: 20,
  padding: "clamp(1.25rem, 3vw, 2rem)",
  boxShadow:
    "0 4px 6px rgba(0, 0, 0, 0.08), 0 24px 48px rgba(15, 23, 42, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.04)",
  color: "#f1f5f9",
  fontFamily: '"Inter", system-ui, -apple-system, "Segoe UI", sans-serif',
};

function Dashboard() {
  const [accuracyHist, setAccuracyHist] = useState([]);
  const [lossHist, setLossHist] = useState([]);
  const [roundsTotal, setRoundsTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const [loadingMessage, setLoadingMessage] = useState("Working…");
  const [error, setError] = useState(null);

  const [federatedRounds, setFederatedRounds] = useState(10);
  const [serverDelayMs, setServerDelayMs] = useState(0);
  const [autoDelayMs, setAutoDelayMs] = useState(600);
  const [autoRunning, setAutoRunning] = useState(false);
  const stopAutoRef = useRef(false);

  const applyMetricsPayload = useCallback((m) => {
    const acc = Array.isArray(m.accuracy) ? m.accuracy : [];
    const loss = Array.isArray(m.loss) ? m.loss : [];
    setAccuracyHist(acc);
    setLossHist(loss);
    setRoundsTotal(typeof m.rounds === "number" ? m.rounds : acc.length);
  }, []);

  const loadMetrics = useCallback(async () => {
    const m = await fetchMetrics();
    applyMetricsPayload(m);
    setError(null);
  }, [applyMetricsPayload]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        await loadMetrics();
      } catch (e) {
        if (!cancelled) {
          setError(
            e.message || "Could not load metrics. Is the backend on port 8000?"
          );
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [loadMetrics]);

  const chartRows = historyToChartRows(accuracyHist, lossHist);
  const kpis = latestKpis(accuracyHist, lossHist, roundsTotal);

  const runTrainRequest = async (params) => {
    setLoading(true);
    setLoadingMessage("Training federated rounds…");
    setError(null);
    try {
      await startTraining(params);
      await loadMetrics();
    } catch (e) {
      setError(e.message || "Training failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleStartTraining = () => {
    const rounds = Math.min(500, Math.max(1, Number(federatedRounds) || 10));
    const delay = Math.max(0, Number(serverDelayMs) || 0);
    runTrainRequest({
      federated_rounds: rounds,
      delay_ms: delay,
    });
  };

  const handleReset = async () => {
    stopAutoRef.current = true;
    setLoading(true);
    setLoadingMessage("Resetting…");
    setError(null);
    try {
      await resetTraining();
      await loadMetrics();
    } catch (e) {
      setError(e.message || "Reset failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleAutoToggle = async () => {
    if (autoRunning) {
      stopAutoRef.current = true;
      setAutoRunning(false);
      setLoading(false);
      return;
    }
    stopAutoRef.current = false;
    setAutoRunning(true);
    setError(null);

    const delay = Math.max(100, Number(autoDelayMs) || 600);
    setLoading(true);
    setLoadingMessage("Auto training…");

    try {
      let iterations = 0;
      const maxIter = 40;
      while (!stopAutoRef.current && iterations < maxIter) {
        setLoadingMessage(`Auto: round ${iterations + 1}…`);
        await startTraining({ federated_rounds: 1, delay_ms: 0 });
        await loadMetrics();
        iterations += 1;
        if (stopAutoRef.current) {
          break;
        }
        await new Promise((r) => setTimeout(r, delay));
      }
    } catch (e) {
      setError(e.message || "Auto training failed.");
    } finally {
      setAutoRunning(false);
      setLoading(false);
    }
  };

  const busy = loading || autoRunning;
  const lossMax =
    lossHist.length > 0 ? Math.max(...lossHist) * 1.15 : 1;

  return (
    <div className="dashboardPage">
      <div className={mainCardClass} style={cardSurface}>
        {busy ? (
          <div className="cardOverlay">
            <LoadingSpinner
              label={loadingMessage}
              size={44}
            />
          </div>
        ) : null}

        <header className="dashboardHeader" style={titleBlock}>
          <h1 style={title}>Federated learning dashboard</h1>
          <p style={subtitle}>
            Professional view of FedAvg on Iris. API{" "}
            <code style={code}>{API_BASE}</code> — metrics history syncs after
            each run.
          </p>
        </header>

        <div className="metricsGrid">
          <MetricCard
            label="Current accuracy"
            value={formatAccuracyPercent(kpis.accuracy)}
            hint="Latest global model · test set"
          />
          <MetricCard
            label="Training rounds"
            value={kpis.rounds}
            hint="Completed federated rounds (history length)"
          />
          <MetricCard
            label="Loss"
            value={formatLoss(kpis.loss)}
            hint="Cross-entropy on test set"
          />
        </div>

        <div className="chartsGrid">
          <section className="chartCard" aria-label="Accuracy chart">
            <div className="chartCardTitle">Accuracy over rounds</div>
            <MetricLineChart
              data={chartRows}
              dataKey="accuracy"
              valueLabel="Accuracy"
              emptyMessage="Train or reset to populate accuracy history."
              stroke="#38bdf8"
              yDomain={[0, 1]}
              formatYTick={(v) => `${Math.round(v * 100)}%`}
              formatTooltip={(v) => `${(v * 100).toFixed(2)}%`}
            />
          </section>
          <section className="chartCard" aria-label="Loss chart">
            <div className="chartCardTitle">Loss over rounds</div>
            <MetricLineChart
              data={chartRows}
              dataKey="loss"
              valueLabel="Loss"
              emptyMessage="Loss appears after the first training round."
              stroke="#a78bfa"
              yDomain={[0, Math.max(0.5, lossMax)]}
              formatYTick={(v) => v.toFixed(2)}
              formatTooltip={(v) => v.toFixed(4)}
            />
          </section>
        </div>

        <div className="controlsPanel">
          <div className="controlsRow">
            <div className="controlField">
              <label htmlFor="fed-rounds">Federated rounds (per run)</label>
              <input
                id="fed-rounds"
                type="number"
                min={1}
                max={500}
                value={federatedRounds}
                onChange={(e) => setFederatedRounds(Number(e.target.value))}
                disabled={busy}
              />
            </div>
            <div className="controlField">
              <label htmlFor="srv-delay">Server delay (ms)</label>
              <input
                id="srv-delay"
                type="number"
                min={0}
                max={60000}
                step={50}
                value={serverDelayMs}
                onChange={(e) => setServerDelayMs(Number(e.target.value))}
                disabled={busy}
              />
            </div>
            <div className="controlField">
              <label htmlFor="auto-delay">Auto loop delay (ms)</label>
              <input
                id="auto-delay"
                type="number"
                min={100}
                max={10000}
                step={100}
                value={autoDelayMs}
                onChange={(e) => setAutoDelayMs(Number(e.target.value))}
                disabled={busy}
              />
            </div>
          </div>

          <div className="actionsRow">
            <button
              type="button"
              className="trainButton"
              onClick={handleStartTraining}
              disabled={busy}
            >
              Start training
            </button>
            <button
              type="button"
              className="resetButton"
              onClick={handleReset}
              disabled={busy}
            >
              Reset
            </button>
            <button
              type="button"
              className={`autoButton ${autoRunning ? "stop" : ""}`}
              onClick={handleAutoToggle}
              disabled={loading && !autoRunning}
            >
              {autoRunning ? "Stop auto" : "Auto training"}
            </button>
            <p className="hintText">
              <strong>Start training</strong> runs FedAvg for the chosen rounds.
              <strong> Auto</strong> repeatedly runs 1 round with a pause (max
              40 iterations). <strong>Reset</strong> clears the server model and
              history.
            </p>
          </div>
        </div>

        {error ? <div className="errorBanner">{error}</div> : null}
      </div>
    </div>
  );
}

export default Dashboard;
