const mockData = {
  price: 14923.75,
  change: 75.65,
  changePct: 0.51,
  open: 14850.2,
  high: 14950.8,
  low: 14820.15,
  prev: 14848.1,
  signal: 78,
  updated: "10:04",
};

const fmt = (num) => num.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

const priceEl = document.getElementById("price");
const changeEl = document.getElementById("change");
const openEl = document.getElementById("open");
const highEl = document.getElementById("high");
const lowEl = document.getElementById("low");
const prevEl = document.getElementById("prev");
const needleEl = document.getElementById("needle");
const signalEl = document.getElementById("signal");
const timestampEl = document.getElementById("timestamp");

priceEl.textContent = fmt(mockData.price);
changeEl.textContent = `${mockData.change >= 0 ? "?" : "?"} ${mockData.change >= 0 ? "+" : ""}${fmt(
  mockData.change
)} (${mockData.changePct >= 0 ? "+" : ""}${mockData.changePct.toFixed(2)}%)`;
openEl.textContent = fmt(mockData.open);
highEl.textContent = fmt(mockData.high);
lowEl.textContent = fmt(mockData.low);
prevEl.textContent = fmt(mockData.prev);

const angle = -90 + (mockData.signal / 100) * 180;
needleEl.style.transform = `translateX(-50%) rotate(${angle}deg)`;

let label = "Neutral";
if (mockData.signal >= 65) label = "Bullish";
if (mockData.signal <= 35) label = "Bearish";

signalEl.textContent = label;
if (label === "Bullish") signalEl.style.color = "#1f7a3a";
if (label === "Bearish") signalEl.style.color = "#d4504a";

if (timestampEl) timestampEl.textContent = `Last updated: ${mockData.updated}`;
