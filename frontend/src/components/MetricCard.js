import React from "react";

const card = {
  background: "rgba(15, 23, 42, 0.65)",
  border: "1px solid rgba(148, 163, 184, 0.12)",
  borderRadius: 14,
  padding: "1.15rem 1.25rem",
  boxShadow: "0 4px 24px rgba(0, 0, 0, 0.2)",
  backdropFilter: "blur(8px)",
  minHeight: 96,
  display: "flex",
  flexDirection: "column",
  justifyContent: "center",
};

const labelStyle = {
  fontSize: "0.72rem",
  fontWeight: 600,
  letterSpacing: "0.1em",
  textTransform: "uppercase",
  color: "#94a3b8",
  marginBottom: "0.5rem",
};

const valueStyle = {
  fontSize: "clamp(1.5rem, 4vw, 1.85rem)",
  fontWeight: 700,
  color: "#f8fafc",
  margin: 0,
  lineHeight: 1.15,
  fontFeatureSettings: '"tnum"',
};

const hintStyle = {
  marginTop: "0.35rem",
  fontSize: "0.75rem",
  color: "#64748b",
};

/**
 * @param {{ label: string, value: React.ReactNode, hint?: string }} props
 */
function MetricCard({ label, value, hint }) {
  return (
    <div style={card}>
      <div style={labelStyle}>{label}</div>
      <p style={valueStyle}>{value}</p>
      {hint ? <div style={hintStyle}>{hint}</div> : null}
    </div>
  );
}

export default MetricCard;
