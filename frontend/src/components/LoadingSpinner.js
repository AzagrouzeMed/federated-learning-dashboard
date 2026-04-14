import React from "react";

/**
 * @param {{ label?: string, size?: number }} props
 */
function LoadingSpinner({ label = "Loading", size = 40 }) {
  return (
    <div
      className="loadingSpinnerWrap"
      role="status"
      aria-live="polite"
      aria-busy="true"
    >
      <div
        className="loadingSpinner"
        style={{ width: size, height: size }}
        aria-hidden
      />
      {label ? <span className="loadingSpinnerLabel">{label}</span> : null}
    </div>
  );
}

export default LoadingSpinner;
