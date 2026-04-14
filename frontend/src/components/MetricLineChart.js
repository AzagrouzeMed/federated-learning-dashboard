import React from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const shell = {
  width: "100%",
  height: 260,
  minHeight: 220,
};

const emptyWrap = {
  ...shell,
  display: "flex",
  alignItems: "center",
  justifyContent: "center",
  borderRadius: 12,
  border: "1px dashed rgba(148, 163, 184, 0.25)",
  color: "#64748b",
  fontSize: "0.88rem",
  textAlign: "center",
  padding: "1rem",
  boxSizing: "border-box",
};

function makeTooltip(valueLabel, formatValue) {
  return function ChartTooltip({ active, payload, label }) {
    if (!active || !payload || !payload.length) {
      return null;
    }
    const v = payload[0].value;
    return (
      <div
        style={{
          background: "rgba(15, 23, 42, 0.95)",
          border: "1px solid rgba(56, 189, 248, 0.35)",
          borderRadius: 10,
          padding: "0.65rem 0.85rem",
          boxShadow: "0 8px 30px rgba(0, 0, 0, 0.35)",
          fontSize: "0.85rem",
          color: "#e2e8f0",
        }}
      >
        <div style={{ color: "#94a3b8", marginBottom: 4 }}>Round {label}</div>
        <div style={{ fontWeight: 600, color: "#38bdf8" }}>
          {valueLabel}: {formatValue(v)}
        </div>
      </div>
    );
  };
}

/**
 * @param {{
 *   data: Array<{ round: number } & Record<string, number>>,
 *   dataKey: string,
 *   valueLabel: string,
 *   emptyMessage: string,
 *   stroke: string,
 *   yDomain?: [number, number] | [string, string],
 *   formatYTick?: (v: number) => string,
 *   formatTooltip?: (v: number) => string,
 * }} props
 */
function MetricLineChart({
  data,
  dataKey,
  valueLabel,
  emptyMessage,
  stroke,
  yDomain,
  formatYTick = (v) => String(v),
  formatTooltip = (v) => String(v),
}) {
  const hasData = Array.isArray(data) && data.length > 0;
  const TooltipContent = makeTooltip(valueLabel, formatTooltip);

  if (!hasData) {
    return <div style={emptyWrap}>{emptyMessage}</div>;
  }

  return (
    <div style={shell}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 12, right: 12, left: 4, bottom: 8 }}>
          <CartesianGrid
            strokeDasharray="3 3"
            stroke="rgba(51, 65, 85, 0.6)"
            vertical={false}
          />
          <XAxis
            dataKey="round"
            tick={{ fill: "#94a3b8", fontSize: 12 }}
            tickLine={false}
            axisLine={{ stroke: "#475569" }}
            allowDecimals={false}
          />
          <YAxis
            domain={yDomain || ["auto", "auto"]}
            tickFormatter={formatYTick}
            tick={{ fill: "#94a3b8", fontSize: 12 }}
            tickLine={false}
            axisLine={{ stroke: "#475569" }}
            width={48}
          />
          <Tooltip content={TooltipContent} />
          <Line
            type="monotone"
            dataKey={dataKey}
            name={valueLabel}
            stroke={stroke}
            strokeWidth={2.5}
            dot={{
              r: 4,
              fill: stroke,
              stroke: "#e0f2fe",
              strokeWidth: 1,
            }}
            activeDot={{ r: 7, strokeWidth: 2 }}
            isAnimationActive
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export default MetricLineChart;
