// node --test tests/emergency_ui.test.js
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

const app = fs.readFileSync(path.resolve(__dirname, "../frontend/app.js"), "utf8");
const begin = app.indexOf('document.getElementById("btn-emergency-close").addEventListener');
const end = app.indexOf('document.getElementById("btn-clear-halt").addEventListener', begin);
assert.ok(begin >= 0 && end > begin);

for (const [label, response, expected] of [
  ["failed close returned inside HTTP 200", {ok:false, errors:[{symbol:"ALTUSDT",error:"unknown"}]}, /ALTUSDT/],
  ["malformed response", {}, /未确认/],
  ["exchange confirmed flat", {ok:true, errors:[], confirmed:1, cancelled:2}, /全平完成/],
  ["timeout", null, /结果未知/],
]) {
  test(label, async () => {
    let handler, toast;
    const status = {};
    const button = {addEventListener: (_, fn) => { handler = fn; }};
    const document = {getElementById: id => id === "close-status" ? status : button};
    vm.runInNewContext(app.slice(begin, end), {
      document, confirm:()=>true, showToast: msg=>{toast=msg;},
      refreshDashboard:async()=>{},loadHistory:async()=>{},
      api:async()=>{if(!response) throw new Error("timeout"); return response;},
    });
    await handler();
    assert.match(toast, expected);
    assert.equal(button.disabled,false);
    assert.equal(status.hidden, response?.ok === true);
  });
}
