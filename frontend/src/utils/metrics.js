/**
 * Build Recharts-friendly rows from parallel accuracy / loss arrays.
 * @param {number[]|undefined} accuracy
 * @param {number[]|undefined} loss
 * @returns {Array<{ round: number, accuracy: number, loss: number }>}
 */
export function historyToChartRows(accuracy, loss) {
  if (!Array.isArray(accuracy) || !Array.isArray(loss)) {
    return [];
  }
  const n = Math.min(accuracy.length, loss.length);
  return Array.from({ length: n }, (_, i) => ({
    round: i + 1,
    accuracy: accuracy[i],
    loss: loss[i],
  }));
}

/**
 * Latest KPI values from history arrays.
 */
export function latestKpis(accuracy, loss, rounds) {
  const accArr = Array.isArray(accuracy) ? accuracy : [];
  const lossArr = Array.isArray(loss) ? loss : [];
  const lastAcc = accArr.length ? accArr[accArr.length - 1] : null;
  const lastLoss = lossArr.length ? lossArr[lossArr.length - 1] : null;
  const r =
    typeof rounds === "number"
      ? rounds
      : Math.min(accArr.length, lossArr.length);
  return {
    accuracy: lastAcc,
    loss: lastLoss,
    rounds: r,
  };
}
