import React from "react";
import Dashboard from "./Dashboard";

const pageStyle = {
  minHeight: "100vh",
  margin: 0,
  padding: "clamp(0.75rem, 2vw, 1.5rem)",
  boxSizing: "border-box",
  width: "100%",
  background: "radial-gradient(120% 80% at 50% -10%, rgba(56, 189, 248, 0.12), transparent 55%), linear-gradient(165deg, #020617 0%, #0f172a 42%, #111827 100%)",
  display: "flex",
  justifyContent: "center",
  alignItems: "flex-start",
};

function App() {
  return (
    <div style={pageStyle}>
      <Dashboard />
    </div>
  );
}

export default App;
