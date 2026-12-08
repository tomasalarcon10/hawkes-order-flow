// The dashboard's JavaScript must reproduce src/hawkes.py: intensity and residuals of the real two-minute slice,
// the kernel of every hourly fit, and the seeded simulator paths.
const {chromium} = require("playwright"); const fs = require("fs"), path = require("path");
const root = path.resolve(__dirname, ".."); const M = JSON.parse(fs.readFileSync(path.join(root, "outputs/metrics.json")));
(async () => {
  let html = fs.readFileSync(path.join(root, "dashboard.html"), "utf8");
  if (fs.existsSync("/tmp/plotly.min.js")) html = html.replace(/<script src="https:\/\/cdn\.plot\.ly[^"]+"><\/script>/, () => "<script>" + fs.readFileSync("/tmp/plotly.min.js", "utf8") + "</script>");
  const tmp = path.join(require("os").tmpdir(), "hof_dash.html"); fs.writeFileSync(tmp, html);
  const b = await chromium.launch({executablePath: process.env.BP}); const p = await b.newPage({viewport: {width: 1500, height: 1000}});
  const errs = []; p.on("pageerror", e => errs.push(String(e))); await p.goto("file://" + tmp); await p.waitForTimeout(800);
  const S = M.showcase;
  const R = await p.evaluate(({S, sims, W, lags}) => { const A = window.__api;
    return {lam: A.intensityGrid(S.t, S.state0, S.mu, S.a, S.betas, S.grid), tau: A.residualsSlice(S.t, S.state0, S.mu, S.a, S.betas),
            sims: sims.map(s => A.simulate(s.mu, s.n, 1 / s.tau, s.T, s.seed)),
            kern: W.map(w => lags.map(x => A.kernel(w.multi.a, w.multi.betas, x)))}; },
    {S, sims: M.sims, W: M.windows, lags: M.meta.lags});
  let n = 0, bad = 0, worst = 0;
  const eq = (js, py, w, tol = 1e-9) => { n++; const g = Math.abs(js - py) / Math.max(1e-300, Math.abs(py)); if (Number.isFinite(g)) worst = Math.max(worst, g);
    if (!(g < tol)) { bad++; if (bad < 20) console.log("MISMATCH", w, js, py); } };
  S.lambda.forEach((v, i) => eq(R.lam[i], v, `lambda ${i}`));
  S.tau.forEach((v, i) => eq(R.tau[i], v, `tau ${i}`));
  M.sims.forEach((s, k) => { eq(R.sims[k].length, s.t.length, `sim ${k} count`, 1e-12); s.t.forEach((v, i) => eq(R.sims[k][i], v, `sim ${k} event ${i}`)); });
  M.windows.forEach((w, k) => w.kernel.forEach((v, i) => eq(R.kern[k][i], v, `kernel ${k} ${i}`, 1e-9)));
  await p.screenshot({path: path.join(root, "outputs/dashboard_screenshot.png"), fullPage: true});
  if (errs.length) { bad += errs.length; console.log(errs); }
  console.log(`dashboard: checked ${n} values, mismatches ${bad}, worst relative gap ${worst.toExponential(1)}`); await b.close(); process.exit(bad ? 1 : 0);
})();
