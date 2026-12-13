const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const js = fs.readFileSync("frontend/app.js", "utf8");

function render(technical_reports) {
  const box = {};
  const context = {
    document: { getElementById: () => box },
    esc: s => String(s ?? "").replaceAll("<", "&lt;"),
    fmtPrice: () => "--",
  };
  vm.runInNewContext(js.slice(js.indexOf("function technicalInputLabel("), js.indexOf("/* ---- Forms Hydration")), context);
  context.renderSessionDetail({
    chosen_symbol: "ETHUSDT", technical_reports, chart_paths: {ETHUSDT: "/eth.png"},
    models_used: {technical_vision: "deepseek/deepseek-flash"},
  });
  return box.innerHTML;
}

test("a failed report never displays the old neutral placeholder as a real verdict", () => {
  const html = render({ETHUSDT: {parse_error: true, tech_score: 50, bias: "NEUTRAL", validation_error: "输出被截断"}});
  assert.match(html, /输出被截断/);
  assert.doesNotMatch(html, /NEUTRAL|评分 50|Gemini|已发送 K 线图/);
});

test("only confirmed image submissions are labeled and a recovered score of zero is retained", () => {
  const html = render({ETHUSDT: {image_sent: true, tech_score: 0, retry_reason: "模型返回空白"}});
  assert.match(html, /已发送 K 线图/);
  assert.match(html, /deepseek\/deepseek-flash/);
  assert.match(html, /重试校验通过/);
  assert.match(html, /评分 0/);
});

test("a different symbol's failed report remains visible", () => {
  const html = render({ETHUSDT: {image_sent: false}, BNBUSDT: {degraded: true, validation_error: "JSON 格式错误"}});
  assert.match(html, /仅发送指标/);
  assert.match(html, /BNBUSDT 无有效报告/);
  assert.doesNotMatch(html, /已发送 K 线图/);
});
