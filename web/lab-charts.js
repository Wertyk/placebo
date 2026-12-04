import { finite, number, percent, signed } from "./ui.js";

export function waterfallRanges(steps) {
  const [naive, withDead, realistic] = steps.map(step => step.mean_fraction_of_notional);
  return [[0, naive], [naive, withDead], [withDead, realistic], [0, realistic]].flatMap(([start, end], index) =>
    finite(start) && finite(end) ? [[index, start * 100, end * 100, (end - start) * 100]] : []);
}

function stripedFill(color, ground) {
  const tile = document.createElement("canvas");
  tile.width = tile.height = 12;
  const context = tile.getContext("2d");
  context.fillStyle = ground;
  context.fillRect(0, 0, 12, 12);
  context.strokeStyle = color;
  context.lineWidth = 5;
  context.beginPath();
  context.moveTo(-2, 8);
  context.lineTo(8, -2);
  context.moveTo(2, 16);
  context.lineTo(16, 2);
  context.stroke();
  return { image: tile, imageWidth: tile.width, imageHeight: tile.height, repeat: "repeat" };
}

function waterfallOption(steps, palette, compact) {
  const names = ["Survivors", "Add dead pools", "Real execution", "Realistic"];
  const data = waterfallRanges(steps);
  const stripes = Object.fromEntries([palette.ice, palette.signal, palette.muted].map(color =>
    [color, stripedFill(color, palette.ground)]));
  return {
    grid: { top: 36, right: 12, bottom: 42, left: compact ? 44 : 60 },
    graphic: emptyLabel(data, "No uncensored attempts", palette),
    tooltip: { renderMode: "richText", formatter: ({ data: [index, , , delta] }) =>
      `${names[index]}  ${signed(delta)} ${index === 0 || index === 3 ? "%" : "percentage points"}` },
    xAxis: {
      type: "category", data: compact ? ["Survivors", "Dead pools", "Execution", "Realistic"] : names,
      axisLabel: { color: palette.muted, interval: 0, fontSize: compact ? 10 : 12 }, axisLine: { onZero: false },
    },
    yAxis: { type: "value", axisLabel: { color: palette.muted, formatter: value => `${value}%` },
      splitLine: { lineStyle: { color: palette.line } } },
    series: [{
      type: "custom", encode: { x: 0, y: [1, 2] }, data,
      renderItem: (_params, item) => {
        const [index, start, end, delta] = [0, 1, 2, 3].map(dimension => item.value(dimension));
        const [center, y0] = item.coord([index, start]);
        const y1 = item.coord([index, end])[1];
        const width = item.size([1, 0])[0] * 0.79;
        const change = index === 1 || index === 2;
        const fill = delta < 0 ? palette.signal : delta > 0 ? palette.ice : palette.muted;
        const bottom = delta < 0;
        const label = change ? percent(delta / 100, true).replace("%", " pts") : percent(delta / 100, true);
        return {
          type: "group",
          children: [
            { type: "rect", shape: { x: center - width / 2, y: Math.min(y0, y1), width,
              height: Math.max(2, Math.abs(y0 - y1)), r: 5 }, style: {
              fill: change ? stripes[fill] : fill,
            } },
            { type: "text", style: { x: center, y: bottom ? Math.max(y0, y1) + 5 : Math.min(y0, y1) - 5,
              text: label, align: "center", verticalAlign: bottom ? "top" : "bottom", fill,
              font: `700 ${compact ? 12 : 18}px Space Grotesk, sans-serif` } },
          ],
        };
      },
    }, {
      type: "line", data: [], silent: true, markLine: {
        symbol: "none", label: { show: false }, data: [{ yAxis: 0 }],
        lineStyle: { type: "dashed", color: palette.muted },
      },
    }],
  };
}

function emptyLabel(data, text, palette) {
  return data.length ? [] : [{ type: "text", left: "center", top: "middle", style: { text, fill: palette.text } }];
}

export function histogramOption(placebo, palette, unit = "SOL / attempt") {
  const { counts, bin_edges: edges } = placebo.histogram;
  const observed = placebo.t_obs;
  const marker = finite(observed);
  const data = counts.flatMap((count, index) =>
    finite(edges[index]) && finite(edges[index + 1]) ? [[edges[index], edges[index + 1], count]] : []);
  const lastEdge = edges.at(-1);
  const observedBin = marker ? data.findIndex(([left, right], index) =>
    observed >= left && (observed < right || (observed === right && right === lastEdge && index === data.length - 1))) : -1;
  return {
    grid: { top: 32, right: 22, bottom: 49, left: 48 },
    graphic: emptyLabel(data, "No placebo sample", palette),
    tooltip: { renderMode: "richText", formatter: ({ data: row }) => `${number(row[0])} to ${number(row[1])} SOL · ${row[2]} replays` },
    xAxis: {
      type: "value", name: `Mean ${unit}`, nameLocation: "center", nameGap: 32, scale: true,
      axisLabel: { color: palette.muted, formatter: number, hideOverlap: true, showMaxLabel: false },
      splitLine: { show: false },
    },
    yAxis: { type: "value", minInterval: 1, axisLabel: { color: palette.muted }, splitLine: { lineStyle: { color: palette.line } } },
    series: [{
      type: "custom", encode: { x: [0, 1], y: 2 }, data,
      renderItem: ({ dataIndex }, item) => {
        const [left, top] = item.coord([item.value(0), item.value(2)]);
        const [right, bottom] = item.coord([item.value(1), 0]);
        return {
          type: "rect", shape: { x: left, y: top, width: Math.max(1, right - left - 2), height: bottom - top, r: [3, 3, 0, 0] },
          style: { fill: dataIndex === observedBin ? palette.signal : palette.histogram },
        };
      },
    }, {
      type: "scatter", data: marker ? [[observed, 0]] : [], symbolSize: 0, tooltip: { show: false },
      markLine: {
        // ECharts otherwise rounds the marker to two decimals, which can move it to a different bin.
        precision: -1, symbol: "none", lineStyle: { color: palette.signal, width: 2, type: "solid" },
        label: { show: false }, tooltip: { show: false }, data: marker ? [{ xAxis: observed }] : [],
      },
    }],
  };
}

const charts = new WeakMap();

function paletteFromPage() {
  const css = getComputedStyle(document.documentElement);
  const tokens = { ground: "--ground", ice: "--ice", signal: "--signal", line: "--hairline",
    text: "--text", muted: "--muted", histogram: "--histogram" };
  return Object.fromEntries(Object.entries(tokens).map(([name, token]) => [name, css.getPropertyValue(token).trim()]));
}

function drawChart(id, optionForWidth, palette) {
  const canvas = document.getElementById(id);
  const wrapper = canvas?.parentElement;
  if (!wrapper || !globalThis.echarts) return;
  let state = charts.get(wrapper);
  if (!state) {
    // Reuse a single canvas so chart sizing stays within the page's style policy.
    const chart = echarts.init(canvas, null, {
      renderer: "canvas", width: wrapper.clientWidth, height: wrapper.clientHeight,
    });
    state = { chart, update: null };
    new ResizeObserver(() => state.update()).observe(wrapper);
    charts.set(wrapper, state);
  }
  state.update = () => {
    const { clientWidth: width, clientHeight: height } = wrapper;
    state.chart.resize({ width, height });
    state.chart.setOption({ ...optionForWidth(width), animation: false,
      textStyle: { color: palette.muted, fontFamily: "JetBrains Mono, monospace" } }, { notMerge: true });
  };
  state.update();
}

export function drawLabCharts(result) {
  const palette = paletteFromPage();
  drawChart("ladder-chart", width => waterfallOption(result.ladder.steps, palette, width < 500), palette);
  drawChart("placebo-chart", () => histogramOption(result.placebo, palette), palette);
}

export function drawWalletHistogram(evidence) {
  const palette = paletteFromPage();
  drawChart("wallet-placebo-chart", () => histogramOption(evidence, palette, "SOL / round"), palette);
}
