// Display helpers for finite [wavelengthNm, value] pairs in strictly increasing
// wavelength order. Inspect the source for nearest readings. An envelope
// retains exact y bounds only for the same viewport that produced it.
(function () {
  "use strict";

  function lowerBound(points, nm) {
    let lo = 0,
      hi = points.length;
    while (lo < hi) {
      const mid = lo + Math.floor((hi - lo) / 2);
      if (points[mid][0] < nm) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  function nearest(points, nm) {
    if (
      !points.length ||
      !Number.isFinite(nm) ||
      nm < points[0][0] ||
      nm > points[points.length - 1][0]
    )
      return -1;
    const i = lowerBound(points, nm);
    if (i === 0 || points[i][0] === nm) return i;
    // Comparing two rounded distances can break a midpoint tie (400.1 nm
    // between 400 and 400.2, for example). Compare to the midpoint directly.
    const left = points[i - 1][0];
    return nm <= left + (points[i][0] - left) / 2 ? i - 1 : i;
  }

  function validRange(xMin, xMax) {
    return Number.isFinite(xMin) && Number.isFinite(xMax) && xMin <= xMax;
  }

  // Include both endpoints. Never let a clipping neighbor set the y scale.
  function bounds(points, xMin, xMax) {
    if (!validRange(xMin, xMax)) return null;
    let low = Infinity,
      high = -Infinity;
    for (let i = lowerBound(points, xMin); i < points.length && points[i][0] <= xMax; i++) {
      const y = points[i][1];
      if (y < low) low = y;
      if (y > high) high = y;
    }
    return low === Infinity ? null : [low, high];
  }

  // At most four vertices per occupied pixel column and two neighbors.
  // Clip the returned polyline to the viewport when drawing.
  function envelope(points, xMin, xMax, widthPx) {
    if (
      !points.length ||
      !validRange(xMin, xMax) ||
      !Number.isFinite(widthPx) ||
      widthPx <= 0 ||
      xMax < points[0][0] ||
      xMin > points[points.length - 1][0]
    )
      return [];

    const width = Math.max(1, Math.floor(widthPx));
    const span = xMax - xMin;
    function column(x) {
      if (span === 0) return 0;
      return Math.min(width - 1, Math.floor(((x - xMin) * width) / span));
    }

    const result = [];
    function append(i) {
      result.push([points[i][0], points[i][1]]);
    }

    let i = lowerBound(points, xMin);
    if (i > 0) append(i - 1);
    while (i < points.length && points[i][0] <= xMax) {
      const first = i;
      const pixel = column(points[i][0]);
      let low = i,
        high = i;
      i++;
      while (i < points.length && points[i][0] <= xMax && column(points[i][0]) === pixel) {
        if (points[i][1] < points[low][1]) low = i;
        if (points[i][1] > points[high][1]) high = i;
        i++;
      }
      // The peak can precede the trough. Order indices, then emit each once.
      const a = Math.min(low, high),
        b = Math.max(low, high);
      append(first);
      if (a !== first) append(a);
      if (b !== a) append(b);
      if (i - 1 !== b) append(i - 1);
    }
    // A window entirely between samples still needs its crossing segment.
    if (i < points.length) append(i);
    return result;
  }

  const api = { envelope, nearest, bounds };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else globalThis.RoverPlotMath = api;
})();
