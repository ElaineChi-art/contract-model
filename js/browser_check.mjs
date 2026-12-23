// 用無頭 Chromium 開 browser.html，確認 transformers.js（WASM）在真的瀏覽器裡能跑、輸出與 Python 一致。
import fs from 'node:fs';
import { chromium } from 'playwright';
const [url, outPath] = process.argv.slice(2);
const browser = await chromium.launch();
const page = await browser.newPage();
page.on('console', m => console.log('[browser]', m.text()));
await page.goto(url);
await page.waitForFunction(() => window.RESULT, null, { timeout: 300000 });
const res = await page.evaluate(() => window.RESULT);
await browser.close();
console.log(JSON.stringify(res, null, 1));
fs.writeFileSync(outPath, JSON.stringify(res, null, 1));
if (!res.ok || res.max_abs_prob_diff > 0.02 || res.top1_agree < res.samples) process.exit(1);
