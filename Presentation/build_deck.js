// Builds NIFTY_Premarket_Terminal.pptx from the real evaluation artifacts.
//   cd Presentation && npm install && node build_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(process.env.PPTX_SKILL_DIR + "/scripts/apply_theme.js");

const ROOT = path.resolve(__dirname, "..");
const EV = JSON.parse(fs.readFileSync(path.join(ROOT, "models/evaluation.json"), "utf8"));
const AB = JSON.parse(fs.readFileSync(path.join(ROOT, "models/ablation.json"), "utf8"));
const FIG = path.join(ROOT, "Report_V2/figures");
const SCR = path.join(__dirname, "screens"); // current UI screenshots
const OUT = path.join(__dirname, "NIFTY_Premarket_Terminal.pptx");
const M = EV.metrics;
const pc = (x, d = 1) => (x * 100).toFixed(d) + "%";

const THEME = {
  name: "Trading Terminal",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0B1220", lt1: "FFFFFF", dk2: "1B2A41", lt2: "F1F4F8",
    accent1: "1F8A5B", accent2: "D68910", accent3: "2F5FB3", accent4: "C0392B", accent5: "6B7A8C", accent6: "14A3A3",
    hlink: "2F5FB3", folHlink: "6B7A8C",
  },
};
const HEX = { ink: "0B1220", navy: "1B2A41", green: "1F8A5B", amber: "D68910", blue: "2F5FB3", red: "C0392B", grey: "6B7A8C", tint: "F1F4F8", line: "D5DBE4" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "NIFTY 50 Pre-Market Terminal";
pres.author = "Anish Grandhe, Karthik Peetela";
const C = pres.SchemeColor;
const W = 13.33, H = 7.5, MX = 0.6;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "CONTENT", background: { color: "FFFFFF" },
  objects: [
    { text: { text: "NIFTY 50 Pre-Market Terminal", options: { x: MX, y: 7.0, w: 6, h: 0.3, fontSize: 11, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 12.0, y: 7.0, w: 0.7, h: 0.3, fontSize: 11, color: C.accent5, align: "right" },
});
pres.defineSlideMaster({
  title: "DARK", background: { color: HEX.ink },
});

// ---------- helpers ----------
const shadow = () => ({ type: "outer", color: "000000", blur: 8, offset: 2, angle: 90, opacity: 0.12 });
async function icon(Comp, color = "FFFFFF", size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}
function card(s, x, y, w, h, name, fill = C.background2) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: name });
}
function badge(s, img, x, y, d, fillHex, name) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fillHex }, line: { color: fillHex, width: 0 }, objectName: name + " circle" });
  const p = d * 0.28;
  s.addImage({ data: img, x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, objectName: name + " icon" });
}
function text(s, t, o) { s.addText(t, Object.assign({ isTextBox: true, margin: 0, fontSize: 16, color: C.text1, valign: "top" }, o)); }
function bullets(s, items, o) {
  const runs = items.map((t, i) => ({ text: t, options: { bullet: { indent: 18 }, breakLine: i < items.length - 1, paraSpaceAfter: 8 } }));
  s.addText(runs, Object.assign({ isTextBox: true, margin: 0, fontSize: 16, color: C.text1, valign: "top" }, o));
}
function stat(s, x, y, w, big, label, sub, color = C.accent1) {
  card(s, x, y, w, 1.9, "stat card " + label);
  text(s, big, { x: x + 0.25, y: y + 0.18, w: w - 0.5, h: 0.8, fontSize: 40, bold: true, color, fontFace: THEME.headFontFace });
  text(s, label, { x: x + 0.25, y: y + 0.98, w: w - 0.5, h: 0.4, fontSize: 16, bold: true });
  text(s, sub, { x: x + 0.25, y: y + 1.35, w: w - 0.5, h: 0.45, fontSize: 14, color: C.accent5 });
}
const axisCommon = (extra = {}) => Object.assign({
  catAxisLabelColor: HEX.grey, valAxisLabelColor: HEX.grey, catAxisLabelFontSize: 12, valAxisLabelFontSize: 12,
  catAxisLabelFontFace: "Calibri", valAxisLabelFontFace: "Calibri",
  valGridLine: { color: HEX.line, size: 0.5 }, catGridLine: { style: "none" },
  showLegend: false, dataLabelFontFace: "Calibri", dataLabelFontSize: 12, dataLabelColor: HEX.ink,
}, extra);

function newSlide(layout, section, title, notes) {
  const s = pres.addSlide({ masterName: layout, sectionTitle: section });
  if (title) s.addText(title, { isTextBox: true, objectName: "Title", x: MX, y: 0.4, w: 12.1, h: 0.9, fontSize: 34, bold: true, fontFace: THEME.headFontFace, color: C.text1, valign: "middle", margin: 0 });
  if (notes) s.addNotes(notes);
  return s;
}

(async () => {
  const I = {
    chart: await icon(fa.FaChartLine), bolt: await icon(fa.FaBolt), arrows: await icon(fa.FaArrowsAltV), shield: await icon(fa.FaShieldAlt),
    scale: await icon(fa.FaBalanceScale), db: await icon(fa.FaDatabase), clock: await icon(fa.FaClock), news: await icon(fa.FaRegNewspaper),
    check: await icon(fa.FaCheck), globe: await icon(fa.FaGlobeAsia), flask: await icon(fa.FaFlask), tools: await icon(fa.FaTools),
  };
  ["Introduction", "Method", "Results", "System and wrap-up"].forEach((t) => pres.addSection({ title: t }));

  // 1 ── Title
  {
    const s = newSlide("DARK", "Introduction", null,
      "Introduce the project: a pre-market forecasting terminal for NIFTY 50. It predicts the open, the day's direction and the day's range, and it is honest about how well each part works. Team: Anish Grandhe and Karthik Peetela, guided by Ms. Soume Sanyal.");
    text(s, "FINAL YEAR PROJECT  |  INFORMATION TECHNOLOGY", { x: MX, y: 0.7, w: 8, h: 0.3, fontSize: 13, color: C.accent6, bold: true, charSpacing: 3 });
    text(s, "NIFTY 50\nPre-Market Terminal", { x: MX, y: 1.4, w: 7.2, h: 2.2, fontSize: 50, bold: true, color: C.background1, fontFace: THEME.headFontFace });
    text(s, "Probabilistic forecasts of the opening gap, day direction and range, validated against baselines before they reach a trader", { x: MX, y: 3.8, w: 6.6, h: 1.2, fontSize: 20, color: "C9D3E0" });
    text(s, [
      { text: "Anish Grandhe  (1602-22-737-133)", options: { breakLine: true } },
      { text: "Karthik Peetela  (1602-22-737-317)", options: { breakLine: true } },
      { text: "Guide: Ms. Soume Sanyal, Assistant Professor", options: { breakLine: true } },
      { text: "Vasavi College of Engineering (Autonomous), 2026" },
    ], { x: MX, y: 5.5, w: 7.2, h: 1.5, fontSize: 15, color: "9FB0C5", paraSpaceAfter: 4 });
    // sample-output card (motif)
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.3, y: 1.3, w: 4.4, h: 4.9, rectRadius: 0.15, fill: { color: HEX.navy }, line: { color: "2E4160", width: 1 }, objectName: "sample card" });
    text(s, "SAMPLE FORECAST  |  THU 29 OCT 2026", { x: 8.6, y: 1.55, w: 3.9, h: 0.3, fontSize: 11, color: "9FB0C5", bold: true });
    text(s, "Predicted open", { x: 8.6, y: 2.0, w: 3.9, h: 0.3, fontSize: 14, color: "9FB0C5" });
    text(s, "22,758", { x: 8.6, y: 2.3, w: 3.9, h: 0.8, fontSize: 44, bold: true, color: C.background1, fontFace: THEME.headFontFace });
    text(s, "+52 pts  (+0.23%)   Gap-up", { x: 8.6, y: 3.15, w: 3.9, h: 0.35, fontSize: 16, color: "34D399", bold: true });
    text(s, "80% interval  22,673 to 22,825", { x: 8.6, y: 3.55, w: 3.9, h: 0.3, fontSize: 14, color: "9FB0C5" });
    text(s, "Day direction", { x: 8.6, y: 4.15, w: 3.9, h: 0.3, fontSize: 14, color: "9FB0C5" });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.6, y: 4.5, w: 3.8, h: 0.22, rectRadius: 0.1, fill: { color: "7F2A2A" }, line: { color: "7F2A2A", width: 0 }, objectName: "prob track" });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.6, y: 4.5, w: 3.8 * 0.55, h: 0.22, rectRadius: 0.1, fill: { color: "26C281" }, line: { color: "26C281", width: 0 }, objectName: "prob fill" });
    text(s, "Bullish  55% up", { x: 8.6, y: 4.8, w: 3.9, h: 0.3, fontSize: 14, color: C.background1 });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.6, y: 5.35, w: 3.8, h: 0.6, rectRadius: 0.08, fill: { color: "2E4160" }, line: { color: "2E4160", width: 0 }, objectName: "plan chip" });
    text(s, "Plan: NO TRADE  (confidence below 56%)", { x: 8.6, y: 5.35, w: 3.8, h: 0.6, fontSize: 14, bold: true, color: "F5B041", align: "center", valign: "middle" });
  }

  // 2 ── Problem
  {
    const s = newSlide("CONTENT", "Introduction", "Traders need the open before it happens",
      "NIFTY often opens away from the previous close because of what happened overnight in the US and Asia. Roughly two thirds of gaps in our data are positive, so a naive 'always gap-up' guess is already right 66% of the time. Any model has to beat that, which is why we report baselines everywhere.");
    stat(s, MX, 1.6, 3.9, "66%", "of sessions gap up", "so 'always up' is a strong naive baseline");
    stat(s, MX + 4.1, 1.6, 3.9, "39 bps", "average absolute gap", "roughly 90 NIFTY points on a 23,000 index");
    stat(s, MX + 8.2, 1.6, 3.93, "3,366", "out-of-sample test days", "2013 to 2026, refit quarterly", C.accent3);
    text(s, "Where typical prediction projects fall short", { x: MX, y: 3.85, w: 6, h: 0.4, fontSize: 20, bold: true });
    bullets(s, [
      "Output a single price, with no uncertainty or probability",
      "Features leak future information (look-ahead bias)",
      "No comparison with trivial baselines such as 'always up'",
      "Accuracy quoted on a few months of data",
    ], { x: MX, y: 4.35, w: 5.8, h: 2.4 });
    text(s, "What a trader actually needs", { x: 6.9, y: 3.85, w: 6, h: 0.4, fontSize: 20, bold: true });
    bullets(s, [
      "A predicted open and gap with an honest interval",
      "A probability, with its real historical hit-rate",
      "Expected range and key levels for risk",
      "A clear 'no trade' when there is no edge",
    ], { x: 6.9, y: 4.35, w: 5.8, h: 2.4 });
  }

  // 3 ── Four questions
  {
    const s = newSlide("CONTENT", "Introduction", "Four questions answered before 09:15",
      "These are the four outputs of the system. Each one maps to a model head and a section of the dashboard.");
    const q = [
      [I.arrows, "Where will it open?", "Predicted open and gap in points and percent, with an 80% interval and P(gap-up).", HEX.green],
      [I.chart, "Which way will it close?", "Calibrated probability that the close ends above the previous close.", HEX.blue],
      [I.bolt, "How far will it move?", "Expected day range, likely high and low, pivots and market regime.", HEX.amber],
      [I.shield, "Is there a trade?", "A gated plan with entry, stop, targets and position size, or NO TRADE.", HEX.red],
    ];
    q.forEach(([img, h, d, col], i) => {
      const x = MX + i * 3.08, w = 2.9;
      card(s, x, 1.7, w, 4.2, "question card " + (i + 1));
      badge(s, img, x + 0.3, 2.0, 0.8, col, "question " + (i + 1));
      text(s, h, { x: x + 0.3, y: 3.05, w: w - 0.6, h: 0.9, fontSize: 22, bold: true, fontFace: THEME.headFontFace });
      text(s, d, { x: x + 0.3, y: 4.0, w: w - 0.6, h: 1.8, fontSize: 17, color: C.accent5 });
    });
    text(s, "At 09:15 the trader can also enter the real opening price to update the intraday call.", { x: MX, y: 6.2, w: 12, h: 0.4, fontSize: 16, color: C.text1, bold: true });
  }

  // 4 ── Evolution
  {
    const s = newSlide("CONTENT", "Introduction", "From an impressive model to a defensible one",
      "Our first version was a large multimodal deep network. When we audited it we found the evidence was thin: about 100 test days, no baseline, and the shipped metrics file was from US stocks. We rebuilt the pipeline around validation first. This is the story of what changed and why.");
    card(s, MX, 1.6, 5.9, 4.9, "v1 card");
    text(s, "Version 1: multimodal deep network", { x: MX + 0.3, y: 1.8, w: 5.3, h: 0.45, fontSize: 20, bold: true, color: C.accent4 });
    bullets(s, [
      "Large network with TCN, graph and fusion branches",
      "About 100 test days, so 64% direction accuracy cannot be separated from luck",
      "No comparison with simple baselines",
      "Outputs clamped and confidence derived by formula",
      "Manual overwrite endpoint for stored predictions",
    ], { x: MX + 0.3, y: 2.45, w: 5.3, h: 3.9, fontSize: 18 });
    card(s, 6.83, 1.6, 5.9, 4.9, "v2 card");
    text(s, "Version 2: validate first", { x: 7.13, y: 1.8, w: 5.3, h: 0.45, fontSize: 20, bold: true, color: C.accent1 });
    bullets(s, [
      "Small regularised models on leakage-safe features",
      "3,366 walk-forward test days, 19 years of data",
      "Every result shown next to baselines",
      "Raw outputs, real probabilities, calibration checked",
      "Every forecast logged, then scored after the session",
    ], { x: 7.13, y: 2.45, w: 5.3, h: 3.9, fontSize: 18 });
  }

  // 5 ── Architecture
  {
    const s = newSlide("CONTENT", "Method", "System architecture",
      "Left to right: data comes in, is aligned so nothing from the future leaks, becomes features, and feeds five model heads. Trade logic turns the outputs into a plan. The evaluation module produces the performance evidence. A SQLite log keeps the track record. FastAPI serves everything to the Next.js terminal.");
    const flow = [["Market data", "14 series, Yahoo Finance, 2008 to today", HEX.grey], ["Alignment", "inputs for day t end before the open", HEX.blue], ["Features", "39 inputs in 4 families", HEX.blue], ["Forecaster", "5 model heads", HEX.green], ["Trade logic", "levels, regime, gated plan", HEX.amber]];
    flow.forEach(([h, d, col], i) => {
      const x = MX + i * 2.45, w = 2.15;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w, h: 1.35, rectRadius: 0.1, fill: { color: col }, line: { color: col, width: 0 }, shadow: shadow(), objectName: "flow " + h });
      text(s, h, { x: x + 0.12, y: 1.7, w: w - 0.24, h: 0.4, fontSize: 18, bold: true, color: C.background1, align: "center" });
      text(s, d, { x: x + 0.12, y: 2.15, w: w - 0.24, h: 0.7, fontSize: 13, color: C.background1, align: "center" });
      if (i < flow.length - 1) text(s, ">", { x: x + w, y: 2.0, w: 0.3, h: 0.5, fontSize: 24, bold: true, color: C.accent5, align: "center" });
    });
    const heads = ["Gap", "Interval", "Direction", "Post-open", "Range"];
    text(s, "Forecaster heads", { x: MX, y: 3.3, w: 4, h: 0.35, fontSize: 16, bold: true, color: C.accent5 });
    heads.forEach((h, i) => {
      const x = MX + i * 2.45;
      card(s, x, 3.7, 2.15, 0.7, "head " + h, "E3F3EB");
      text(s, h, { x, y: 3.7, w: 2.15, h: 0.7, fontSize: 16, bold: true, color: C.accent1, align: "center", valign: "middle" });
    });
    const out = [["Evaluation", "walk-forward, baselines, ablation, backtest"], ["Track record", "SQLite log, scored after each session"], ["FastAPI", "forecast, post-open, evaluation endpoints"], ["Next.js terminal", "briefing, chart, performance, methodology"]];
    out.forEach(([h, d], i) => {
      const x = MX + i * 3.08, w = 2.9;
      card(s, x, 4.9, w, 1.65, "out " + h);
      text(s, h, { x: x + 0.2, y: 5.05, w: w - 0.4, h: 0.4, fontSize: 18, bold: true });
      text(s, d, { x: x + 0.2, y: 5.5, w: w - 0.4, h: 0.9, fontSize: 14, color: C.accent5 });
    });
  }

  // 6 ── Data + timeline
  {
    const s = newSlide("CONTENT", "Method", "Data and leakage-safe alignment",
      "The single most important design rule: the inputs for trading day t must be knowable before the open on day t. Domestic inputs end at the previous close. Global inputs use the latest bar dated strictly before t. A unit test shocks all future data and checks that the features for day t do not change.");
    const ev = [[0.9, "NIFTY close", "day t-1, 15:30", HEX.blue], [3.7, "US close", "~01:30 IST", HEX.green], [6.5, "Asia open", "~05:30 IST", HEX.grey], [9.3, "Forecast run", "pre-open", HEX.amber], [12.1, "NIFTY open", "day t, 09:15", HEX.red]];
    s.addShape(pres.shapes.LINE, { x: 1.2, y: 2.55, w: 11.2, h: 0, line: { color: HEX.navy, width: 2 }, objectName: "timeline" });
    ev.forEach(([x, h, d, col]) => {
      s.addShape(pres.shapes.OVAL, { x: x + 0.22, y: 2.38, w: 0.34, h: 0.34, fill: { color: col }, line: { color: "FFFFFF", width: 2 }, objectName: "dot " + h });
      text(s, h, { x: x - 0.45, y: 1.6, w: 1.8, h: 0.35, fontSize: 15, bold: true, align: "center" });
      text(s, d, { x: x - 0.45, y: 1.95, w: 1.8, h: 0.35, fontSize: 13, color: C.accent5, align: "center" });
    });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 1.2, y: 3.05, w: 8.4, h: 0.5, rectRadius: 0.1, fill: { color: "E3F3EB" }, line: { color: "E3F3EB", width: 0 }, objectName: "input window" });
    text(s, "All inputs for day t come from this window", { x: 1.2, y: 3.05, w: 8.4, h: 0.5, fontSize: 15, bold: true, color: C.accent1, align: "center", valign: "middle" });
    text(s, "Target: open(t) / close(t-1) - 1", { x: 9.8, y: 3.05, w: 3.0, h: 0.5, fontSize: 15, bold: true, color: C.accent4, valign: "middle" });
    const groups = [["Domestic", "NIFTY 50, Bank Nifty, India VIX", HEX.blue], ["US markets", "S&P 500, Nasdaq, US VIX, ES futures", HEX.green], ["Macro", "Dollar index, US 10Y, USD/INR, Brent, Gold", HEX.amber], ["Asia", "Nikkei 225, Hang Seng", HEX.grey]];
    groups.forEach(([h, d, col], i) => {
      const x = MX + i * 3.08, w = 2.9;
      card(s, x, 4.0, w, 1.75, "data " + h);
      s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: 4.22, w: 0.22, h: 0.22, fill: { color: col }, line: { color: col, width: 0 }, objectName: "key " + h });
      text(s, h, { x: x + 0.6, y: 4.15, w: w - 0.8, h: 0.4, fontSize: 18, bold: true });
      text(s, d, { x: x + 0.25, y: 4.7, w: w - 0.5, h: 0.95, fontSize: 14, color: C.accent5 });
    });
    text(s, "4,617 sessions, 2008 to 2026. Verified by an automated look-ahead test in the repository.", { x: MX, y: 6.15, w: 12, h: 0.4, fontSize: 16, bold: true });
  }

  // 7 ── Features
  {
    const s = newSlide("CONTENT", "Method", "39 features in four families",
      "The features are deliberately plain and standard. Domestic ones describe trend, momentum and volatility. The US group is the overnight signal. Other global covers Asia, FX and commodities. Calendar captures day-of-week and month-end effects.");
    const fam = [
      ["23", "Domestic", "Returns, RSI, MACD, Bollinger, ATR, moving-average distance, realised vs India VIX, Bank Nifty strength, yesterday's gap and range", HEX.blue],
      ["5", "US markets", "S&P 500 and Nasdaq return, 5-day momentum, ES futures, US VIX change", HEX.green],
      ["7", "Other global", "Dollar index, US 10Y yield, USD/INR, Brent, gold, Nikkei, Hang Seng", HEX.amber],
      ["4", "Calendar", "Day of week, Monday, month-end, month", HEX.grey],
    ];
    fam.forEach(([n, h, d, col], i) => {
      const x = MX + i * 3.08, w = 2.9;
      card(s, x, 1.7, w, 4.3, "family " + h);
      text(s, n, { x: x + 0.3, y: 1.9, w: w - 0.6, h: 1.0, fontSize: 54, bold: true, color: col, fontFace: THEME.headFontFace });
      text(s, h, { x: x + 0.3, y: 3.0, w: w - 0.6, h: 0.45, fontSize: 20, bold: true });
      text(s, d, { x: x + 0.3, y: 3.55, w: w - 0.6, h: 2.6, fontSize: 14, color: C.accent5 });
    });
    text(s, "Standardised with training-window statistics only, then winsorised at 5 standard deviations.", { x: MX, y: 6.2, w: 12, h: 0.35, fontSize: 14, color: C.accent5 });
  }

  // 8 ── Models table
  {
    const s = newSlide("CONTENT", "Method", "Five heads, deliberately small",
      "With about 4,600 daily samples and very low signal to noise, large networks overfit. Regularised linear models and shallow boosted trees are the right tool. The post-open head is special: it also sees the real opening gap, which a trader knows at 09:15.");
    const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.navy }, fontSize: 15 } });
    const row = (a, b, c) => [{ text: a, options: { bold: true, fontSize: 14 } }, { text: b, options: { fontSize: 14 } }, { text: c, options: { fontSize: 14 } }];
    s.addTable([
      [hdr("Head"), hdr("Method"), hdr("Output")],
      row("Gap", "Ridge + gradient boosting, averaged", "Expected opening gap"),
      row("Interval", "Quantile gradient boosting (10% and 90%)", "80% prediction interval for gap and close"),
      row("Direction", "Logistic regression + boosting blend", "P(close up), P(intraday up)"),
      row("Post-open", "Same blend, plus the real opening gap as input", "Updated intraday probability at 09:15"),
      row("Range", "HAR-style ridge on log high-low range", "Expected day range, likely high and low"),
    ], { x: MX, y: 1.7, w: 12.1, colW: [2.2, 5.5, 4.4], rowH: 0.62, border: { type: "solid", color: HEX.line, pt: 0.75 }, valign: "middle", color: HEX.ink, fill: { color: "FFFFFF" }, margin: [0, 0.12, 0, 0.12] });
    card(s, MX, 5.75, 12.1, 0.95, "design note");
    text(s, "Design choice: heavy regularisation and shallow trees. About 4,600 samples with low signal-to-noise punish large models.", { x: MX + 0.3, y: 5.75, w: 11.5, h: 0.95, fontSize: 16, valign: "middle" });
  }

  // 9 ── Walk-forward protocol
  {
    const s = newSlide("CONTENT", "Method", "Walk-forward evaluation",
      "Instead of one train/test split, the model is refitted every quarter on only the past and tested on the next quarter. That gives 54 folds and 3,366 out-of-sample days. Baselines are scored on exactly the same days, so comparisons are fair.");
    const rows = [["Fold 1", 1.6], ["Fold 2", 2.3], ["Fold 3", 3.0], ["Fold 54", 5.2]];
    rows.forEach(([lab, tr], i) => {
      const y = 1.8 + i * 1.05, x0 = MX + 1.2;
      text(s, lab, { x: MX, y, w: 1.1, h: 0.55, fontSize: 14, bold: true, valign: "middle" });
      s.addShape(pres.shapes.RECTANGLE, { x: x0, y, w: tr, h: 0.55, fill: { color: HEX.green }, line: { color: HEX.green, width: 0 }, objectName: "train " + lab });
      text(s, "train (past only)", { x: x0, y, w: tr, h: 0.55, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle" });
      s.addShape(pres.shapes.RECTANGLE, { x: x0 + tr, y, w: 0.9, h: 0.55, fill: { color: HEX.amber }, line: { color: HEX.amber, width: 0 }, objectName: "test " + lab });
      text(s, "test", { x: x0 + tr, y, w: 0.9, h: 0.55, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle" });
    });
    text(s, "Expanding window, refit every 63 trading days, first test day 14 Feb 2013", { x: MX, y: 6.05, w: 7.6, h: 0.6, fontSize: 15, color: C.accent5 });
    card(s, 8.8, 1.7, 3.93, 4.95, "measures card");
    text(s, "What we measure", { x: 9.1, y: 1.9, w: 3.4, h: 0.4, fontSize: 20, bold: true });
    bullets(s, ["Error vs zero-gap and US-futures baselines", "Direction vs always-gap-up", "Probability calibration", "Interval coverage", "Backtest after trading costs", "Feature-group ablation"], { x: 9.1, y: 2.5, w: 3.45, h: 4.0, fontSize: 15 });
  }

  // 10 ── Headline results
  {
    const gap = M.gap.find((g) => g.model.startsWith("Ensemble")), up = M.gap.find((g) => g.model.startsWith("Always")), zero = M.gap[0];
    const s = newSlide("CONTENT", "Results", "Headline results",
      "Be precise here. Gap direction is 73.2%, but always-up is already 66.0%, so the honest edge is about seven points. On large gaps above 30 basis points the model is right 81% of the time versus 69% for always-up. Day direction is 67% when confidence is at least 60%, which happens on 39% of days.");
    stat(s, MX, 1.6, 5.95, pc(gap.directional_acc), "Gap direction accuracy", `Always gap-up baseline: ${pc(up.directional_acc)}`);
    stat(s, MX + 6.15, 1.6, 5.98, `${gap.mae_bps.toFixed(1)} bps`, "Gap error (MAE)", `Zero-gap guess: ${zero.mae_bps.toFixed(1)} bps`, C.accent3);
    stat(s, MX, 3.75, 5.95, pc(M.gap_big_moves.model_dir_acc), "Direction on gaps over 30 bps", `Always-up: ${pc(M.gap_big_moves.always_up_acc)}  (${M.gap_big_moves.n} days)`);
    stat(s, MX + 6.15, 3.75, 5.98, pc(M.cc_direction["acc_when_conf_0.6"]), "Day direction at 60%+ confidence", `on ${pc(M.cc_direction["share_of_days_conf_0.6"], 0)} of days; overall ${pc(M.cc_direction.accuracy)}`, C.accent2);
    text(s, "All figures are out-of-sample walk-forward results.", { x: MX, y: 5.95, w: 12, h: 0.4, fontSize: 15, color: C.accent5 });
  }

  // 11 ── Gap vs baselines chart
  {
    const s = newSlide("CONTENT", "Results", "Opening-gap model vs baselines",
      "All the sensible models cluster around 73%. The honest reading is that the overnight US move carries almost all of the signal, and the model adds a small but real improvement in error and correlation over the simple US-futures baseline.");
    const rows = M.gap.slice(1);
    const labels = rows.map((r) => r.model.replace(" (production)", "").replace(" baseline", ""));
    s.addChart(pres.charts.BAR, [{ name: "Direction accuracy (%)", labels, values: rows.map((r) => +(r.directional_acc * 100 || 0).toFixed(1)) }], axisCommon({
      x: MX, y: 1.6, w: 7.6, h: 4.9, barDir: "col", chartColors: [HEX.grey, HEX.blue, HEX.blue, HEX.green, HEX.green],
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 50, valAxisMaxVal: 80, valAxisLabelFormatCode: "0",
      showTitle: true, title: "Gap direction accuracy (%)", titleColor: HEX.ink, titleFontSize: 16, titleFontFace: "Calibri", barGapWidthPct: 60,
    }));
    card(s, 8.6, 1.6, 4.13, 4.9, "findings card");
    text(s, "Reading the chart", { x: 8.9, y: 1.8, w: 3.6, h: 0.4, fontSize: 20, bold: true });
    bullets(s, [
      "Zero-gap has no direction, so it is left out of the bars",
      `Always-up already scores ${pc(M.gap.find((g) => g.model.startsWith("Always")).directional_acc)}`,
      "Ridge, boosting and the ensemble are within 1 point of the US-futures baseline",
      `Ensemble correlation ${M.gap.find((g) => g.model.startsWith("Ensemble")).corr.toFixed(2)} vs ${M.gap.find((g) => g.model.startsWith("US")).corr.toFixed(2)} for the baseline`,
    ], { x: 8.9, y: 2.35, w: 3.6, h: 4.0, fontSize: 14 });
  }

  // 12 ── Ablation
  {
    const s = newSlide("CONTENT", "Results", "Ablation: where the signal comes from",
      "Same walk-forward protocol, linear model, different feature groups. Domestic features alone have essentially zero correlation with the gap. The US overnight move alone gets almost the whole benefit. Adding everything does not improve on US plus other global, which is a useful lesson about adding features.");
    const keys = Object.keys(AB);
    const short = { "Domestic only (price, trend, volatility)": "Domestic only", "Calendar only": "Calendar only", "US markets only": "US only", "Other global only (Asia, FX, commodities)": "Other global only", "Domestic + US markets": "Domestic + US", "All global (no domestic)": "All global", "All features": "All features" };
    s.addChart(pres.charts.BAR, [{ name: "Correlation with actual gap", labels: keys.map((k) => short[k] || k), values: keys.map((k) => +AB[k].gap_corr.toFixed(3)) }], axisCommon({
      x: MX, y: 1.6, w: 7.6, h: 4.9, barDir: "bar", chartColors: [HEX.grey, HEX.grey, HEX.green, HEX.grey, HEX.green, HEX.green, HEX.green],
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 0.6, valAxisLabelFormatCode: "0.0",
      showTitle: true, title: "Correlation between predicted and actual gap", titleColor: HEX.ink, titleFontSize: 16, titleFontFace: "Calibri", barGapWidthPct: 50, catAxisOrientation: "maxMin",
    }));
    card(s, 8.6, 1.6, 4.13, 4.9, "ablation takeaways");
    text(s, "Takeaways", { x: 8.9, y: 1.8, w: 3.6, h: 0.4, fontSize: 20, bold: true });
    bullets(s, [
      "Domestic-only is no better than always-up (65.8% direction, correlation 0.01)",
      "US markets alone reach 73.0%",
      "Asia, FX and commodities add little",
      "More features did not help: 0.46 with all vs 0.47 for global-only",
    ], { x: 8.9, y: 2.35, w: 3.6, h: 4.0, fontSize: 14 });
  }

  // 13 ── Calibration + by year
  {
    const s = newSlide("CONTENT", "Results", "Calibration and stability",
      "Left: when the model says 66% the market went up about 66% of the time, so the probabilities are trustworthy. Right: accuracy by year. It is stable around 70-80% for the gap through 2023, then softens in 2024-2026, consistent with global cues being priced in earlier, for example through GIFT Nifty.");
    const cal = M.calibration_cc;
    s.addChart(pres.charts.BAR, [
      { name: "Predicted P(up)", labels: cal.map((c) => c.bin.replace("(0.0,", "(0,")), values: cal.map((c) => +(c.predicted * 100).toFixed(1)) },
      { name: "Realised frequency", labels: cal.map((c) => c.bin.replace("(0.0,", "(0,")), values: cal.map((c) => +(c.realised * 100).toFixed(1)) },
    ], axisCommon({ x: MX, y: 1.6, w: 5.9, h: 4.3, barDir: "col", chartColors: [HEX.grey, HEX.green], showLegend: true, legendPos: "b", legendFontSize: 12, legendColor: HEX.grey, legendFontFace: "Calibri",
      showTitle: true, title: "Day-direction probability calibration (%)", titleColor: HEX.ink, titleFontSize: 15, titleFontFace: "Calibri", valAxisMinVal: 0, valAxisMaxVal: 80, barGapWidthPct: 50 }));
    s.addChart(pres.charts.LINE, [
      { name: "Gap direction", labels: M.by_year.map((y) => String(y.year)), values: M.by_year.map((y) => +(y.gap_dir_acc * 100).toFixed(1)) },
      { name: "Day direction", labels: M.by_year.map((y) => String(y.year)), values: M.by_year.map((y) => +(y.cc_dir_acc * 100).toFixed(1)) },
    ], axisCommon({ x: 6.83, y: 1.6, w: 5.9, h: 4.3, chartColors: [HEX.green, HEX.blue], lineSize: 3, lineDataSymbolSize: 6, showLegend: true, legendPos: "b", legendFontSize: 12, legendColor: HEX.grey, legendFontFace: "Calibri",
      showTitle: true, title: "Directional accuracy by year (%)", titleColor: HEX.ink, titleFontSize: 15, titleFontFace: "Calibri", valAxisMinVal: 40, valAxisMaxVal: 90 }));
    text(s, "Bins agree with realised frequency. Accuracy has softened since 2024: watch the live track record.", { x: MX, y: 6.15, w: 12, h: 0.45, fontSize: 16, bold: true });
  }

  // 14 ── Honest limits
  {
    const bt = EV.backtest;
    const s = newSlide("CONTENT", "Results", "What the model cannot do",
      "Be upfront. Intraday direction after the open is a coin flip, so the app refuses to trade unless confidence clears a validated threshold. The best backtest has a Sharpe of 0.39 before realistic slippage. GIFT Nifty has no free feed, so US futures act as the overnight proxy.");
    card(s, MX, 1.6, 5.9, 4.95, "evidence card");
    text(s, "Trading evidence", { x: MX + 0.3, y: 1.8, w: 5.3, h: 0.4, fontSize: 20, bold: true });
    text(s, pc(M.intraday_direction_postopen.accuracy), { x: MX + 0.3, y: 2.35, w: 2.6, h: 0.8, fontSize: 40, bold: true, color: C.accent2, fontFace: THEME.headFontFace });
    text(s, `Intraday accuracy after the open (base rate ${pc(M.intraday_direction_postopen.base_rate_up)})`, { x: MX + 3.0, y: 2.45, w: 2.6, h: 0.9, fontSize: 14, color: C.accent5 });
    text(s, bt.pre_open_model.sharpe.toFixed(2), { x: MX + 0.3, y: 3.6, w: 2.6, h: 0.8, fontSize: 40, bold: true, color: C.accent2, fontFace: THEME.headFontFace });
    text(s, `Best backtest Sharpe, ${bt.pre_open_model.trades} trades, 4 bps cost`, { x: MX + 3.0, y: 3.7, w: 2.6, h: 0.9, fontSize: 14, color: C.accent5 });
    text(s, "So the plan says NO TRADE unless confidence is at least 56%.", { x: MX + 0.3, y: 4.9, w: 5.3, h: 1.2, fontSize: 16, bold: true });
    card(s, 6.83, 1.6, 5.9, 4.95, "limits card");
    text(s, "Known limitations", { x: 7.13, y: 1.8, w: 5.3, h: 0.4, fontSize: 20, bold: true });
    bullets(s, [
      "No free GIFT Nifty feed: US futures are the overnight proxy",
      "Yahoo index open prices can differ from the official first tick",
      "Daily bars cannot model the intraday path",
      "News sentiment is context only, not a model input",
      "Accuracy has softened since 2024",
    ], { x: 7.13, y: 2.4, w: 5.35, h: 4.0, fontSize: 17 });
  }

  // 15 ── Simple view
  {
    const s = newSlide("CONTENT", "System and wrap-up", "Simple view: four plain questions",
      "The app opens in Simple view. One sentence gives the answer, then four cards answer the questions anyone would ask: where will it open, which way will it close, how much will it move, and should I trade. Below that it shows how the answer was reached and how reliable it is.");
    s.addImage({ path: path.join(SCR, "simple_briefing.png"), x: MX, y: 1.5, w: 8.4, h: 8.4 * 1300 / 2880, shadow: shadow(), objectName: "simple view screenshot" });
    bullets(s, [
      "One-sentence answer at the top",
      "Where will NIFTY open?",
      "Which way will it close?",
      "How much will it move?",
      "Should I trade, or wait?",
      "Switch to Detailed for the full trader view",
    ], { x: 9.3, y: 1.6, w: 3.5, h: 4.8, fontSize: 16 });
  }

  // 16 ── Accuracy grids
  {
    const s = newSlide("CONTENT", "System and wrap-up", "Accuracy anyone can read",
      "Each square is one day out of 100 in the walk-forward test. Green: the opening direction was right on 73 of 100 days, versus 66 for always guessing up. Amber: when confident, the day direction was right on 67 of 100. Red: after 09:15 it is a coin flip, so the app never relies on it.");
    s.addImage({ path: path.join(SCR, "simple_performance.png"), x: MX, y: 1.5, w: 7.9, h: 7.9 * 1800 / 2880, shadow: shadow(), objectName: "performance screenshot" });
    bullets(s, [
      "Each square = one day out of 100",
      "Opening gap: 73 of 100 right (guessing up: 66)",
      "Day direction: 67 of 100 when confident",
      "After 09:15: a coin flip, so never used alone",
    ], { x: 8.9, y: 1.6, w: 3.9, h: 4.8, fontSize: 16 });
  }

  // 17 ── Detailed view + hover card
  {
    const s = newSlide("CONTENT", "System and wrap-up", "Detailed view with hover explanations",
      "The Detailed view is for active traders: key levels, the full trade plan with entry, stop, targets and a position-size calculator, and the 09:15 update. Every term has a hover card that explains it in plain words and shows what today's value means.");
    s.addImage({ path: path.join(SCR, "detailed_briefing.png"), x: MX, y: 1.5, w: 7.6, h: 7.6 * 1800 / 2880, shadow: shadow(), objectName: "detailed view screenshot" });
    s.addImage({ path: path.join(SCR, "hover_card.png"), x: 8.55, y: 1.5, w: 4.2, h: 4.2 * 840 / 1120, shadow: shadow(), objectName: "hover card screenshot" });
    text(s, "Hover any term: what it means, and what today’s value means", { x: 8.55, y: 4.8, w: 4.2, h: 0.8, fontSize: 15, bold: true });
    text(s, "Key levels, trade plan with stop and targets, position sizing and the 09:15 update", { x: 8.55, y: 5.55, w: 4.2, h: 0.8, fontSize: 14, color: C.accent5 });
  }

  // 18 ── Chart UI
  {
    const s = newSlide("CONTENT", "System and wrap-up", "Chart with forecast levels",
      "The chart overlays the predicted open, the likely high and low, the pivots, and the stop and targets on the daily candles. Each layer can be switched on or off, and the side panel explains every line.");
    s.addImage({ path: path.join(SCR, "chart.png"), x: MX, y: 1.5, w: 8.4, h: 8.4 * 1720 / 2880, shadow: shadow(), objectName: "chart screenshot" });
    bullets(s, [
      "Predicted open and likely range as price lines",
      "Pivots R1 to S3 from the prior session",
      "Stop and targets when a plan is issued",
      "Layers toggle on and off",
    ], { x: 9.3, y: 1.6, w: 3.5, h: 4.8, fontSize: 16 });
  }

  // 19 ── Conclusion
  {
    const s = newSlide("CONTENT", "System and wrap-up", "Conclusion and future work",
      "Summarise: a defensible, honest system. The overnight move predicts the gap, the model beats naive baselines by a modest margin, probabilities are calibrated, and the app refuses to trade without an edge. Future work: a real GIFT Nifty feed, a proper news model with point-in-time headlines, and a longer live track record.");
    const cols = [
      [I.check, "What we delivered", HEX.green, ["Leakage-safe pipeline, 19 years of data", "Gap, direction and range forecasts with intervals", "Walk-forward validation against baselines", "Terminal UI with a live track record"]],
      [I.flask, "What we learned", HEX.blue, ["Overnight US move drives the gap", "Intraday direction is near a coin flip", "Baselines change how results read", "Simple models suffice on noisy data"]],
      [I.globe, "Next steps", HEX.amber, ["Real GIFT Nifty feed", "News model on point-in-time headlines", "Longer live track record", "Position-level risk simulation"]],
    ];
    cols.forEach(([img, h, col, items], i) => {
      const x = MX + i * 4.1, w = 3.9;
      card(s, x, 1.6, w, 4.5, "closing " + h);
      badge(s, img, x + 0.3, 1.85, 0.7, col, "closing " + h);
      text(s, h, { x: x + 1.15, y: 1.9, w: w - 1.4, h: 0.6, fontSize: 20, bold: true, valign: "middle" });
      bullets(s, items, { x: x + 0.3, y: 2.85, w: w - 0.6, h: 3.1, fontSize: 17 });
    });
  }

  // 20 ── Q&A
  {
    const s = newSlide("DARK", "System and wrap-up", null, "Thank the panel and open for questions. Offer a live demo of the dashboard.");
    text(s, "Thank you", { x: MX, y: 2.2, w: 12, h: 1.2, fontSize: 60, bold: true, color: C.background1, fontFace: THEME.headFontFace });
    text(s, "Questions?", { x: MX, y: 3.5, w: 12, h: 0.8, fontSize: 32, color: C.accent6 });
    text(s, "Anish Grandhe  |  Karthik Peetela     Guide: Ms. Soume Sanyal\nDepartment of Information Technology, Vasavi College of Engineering", { x: MX, y: 5.3, w: 12, h: 0.9, fontSize: 16, color: "9FB0C5" });
    text(s, "Research project. Not investment advice.", { x: MX, y: 6.7, w: 8, h: 0.35, fontSize: 12, color: "6B7A8C" });
  }

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
