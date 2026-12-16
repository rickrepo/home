// End-to-end smoke test: import a room photo → select the ottoman → Move → drag → new look → 3D view.
// Usage: node tests/e2e/run.mjs   (starts its own Vite server; real models are downloaded from huggingface.co)
import { createRequire } from 'node:module';
import { execSync, spawn } from 'node:child_process';
import path from 'node:path';
import fs from 'node:fs';
const require = createRequire(import.meta.url);
let chromium;
try { ({ chromium } = require('playwright')); } catch { ({ chromium } = require(path.join(execSync('npm root -g').toString().trim(), 'playwright'))); }

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '../..');
const OUT = process.env.E2E_OUT || path.join(root, 'test-results');
fs.mkdirSync(OUT, { recursive: true });
const PORT = 5320;
const server = spawn(process.execPath, [path.join(root, 'node_modules/vite/bin/vite.js'), '--port', String(PORT), '--strictPort'], { cwd: root, stdio: 'pipe' });
await new Promise((res, rej) => { server.stdout.on('data', (d) => String(d).includes('Local') && res()); server.on('exit', () => rej(new Error('vite exited'))); setTimeout(res, 15000); });

const proxy = process.env.HTTPS_PROXY || process.env.https_proxy;
const browser = await chromium.launch({ proxy: proxy ? { server: proxy, bypass: 'localhost,127.0.0.1' } : undefined });
const page = await browser.newPage({ viewport: { width: 900, height: 780 }, deviceScaleFactor: 1 });
const errors = [];
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
page.on('pageerror', (e) => errors.push(String(e)));
const shot = (n) => page.screenshot({ path: path.join(OUT, `${n}.png`) });
const idle = async (t = 600000) => { await page.waitForTimeout(300); await page.waitForSelector('.busy', { state: 'detached', timeout: t }); };
let failed = false;
const check = (name, ok, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${extra}`); if (!ok) failed = true; };

try {
  await page.goto(`http://localhost:${PORT}/`);
  await page.waitForSelector('.home');
  await shot('01-home');
  await page.setInputFiles('[data-testid=scene-file]', path.join(root, 'tests/fixtures/room1.jpg'));
  await page.waitForSelector('.editor', { timeout: 600000 });
  await idle();
  await page.waitForTimeout(500);
  await shot('02-scene');
  const box = await page.locator('.stage-frame canvas').boundingBox();
  check('scene opens with a canvas', !!box && box.width > 200);
  const at = (fx, fy) => [box.x + box.width * fx, box.y + box.height * fy];

  // select the ottoman
  await page.click('button[title=Select]');
  await page.waitForFunction(() => document.querySelector('.panel-title strong')?.textContent?.includes('Tap an object'), null, { timeout: 600000 });
  await page.mouse.click(...at(0.6, 0.71));
  await page.waitForFunction(() => document.querySelector('.panel-title strong')?.textContent === 'Selected', null, { timeout: 120000 });
  await shot('03-selected');
  await page.click('button[title^="Lift it out"]');
  await idle();
  await page.waitForTimeout(600);
  await shot('04-lifted-in-place');
  const title = await page.locator('.panel-title').first().innerText();
  check('object lifted and measured', /W ×/.test(title), JSON.stringify(title));

  // drag it to the right / further back
  const [x0, y0] = at(0.6, 0.72), [x1, y1] = at(0.74, 0.92);
  await page.mouse.move(x0, y0); await page.mouse.down();
  for (let i = 1; i <= 12; i++) await page.mouse.move(x0 + ((x1 - x0) * i) / 12, y0 + ((y1 - y0) * i) / 12);
  await page.mouse.up();
  await page.waitForTimeout(400);
  await shot('05-dragged-near');
  const [x2, y2] = at(0.66, 0.70);
  await page.mouse.move(x1, y1); await page.mouse.down();
  for (let i = 1; i <= 12; i++) await page.mouse.move(x1 + ((x2 - x1) * i) / 12, y1 + ((y2 - y1) * i) / 12);
  await page.mouse.up();
  await page.waitForTimeout(400);
  await shot('06-dragged-far');

  // new look, then remove the armchair in it
  await page.click('.chip.add');
  await page.waitForTimeout(500);
  check('second look exists', (await page.locator('.variants .chip').count()) === 3);
  await page.click('button[title=Select]');
  await page.waitForFunction(() => document.querySelector('.panel-title strong')?.textContent?.includes('Tap an object'), null, { timeout: 600000 });
  await page.mouse.click(...at(0.56, 0.6));
  await page.waitForFunction(() => document.querySelector('.panel-title strong')?.textContent === 'Selected', null, { timeout: 120000 });
  await shot('07-chair-selected');
  await page.click('button[title=Remove]');
  await idle();
  await page.waitForTimeout(600);
  await shot('08-chair-removed');
  await page.locator('.variants .chip').nth(0).click();
  await page.waitForTimeout(600);
  await shot('09-back-to-look1');

  // 3D peek
  await page.click('.seg button:has-text("3D")');
  await page.waitForTimeout(800);
  const [cx, cy] = at(0.5, 0.5);
  await page.mouse.move(cx, cy); await page.mouse.down(); await page.mouse.move(cx + 160, cy + 60, { steps: 8 }); await page.mouse.up();
  await page.waitForTimeout(500);
  await shot('10-orbit');

  // persistence
  await page.reload();
  await page.waitForSelector('.scene-card', { timeout: 20000 });
  check('scene persisted across reload', (await page.locator('.scene-card').count()) === 1);
  await page.click('.tabs button:nth-child(2)');
  await page.waitForTimeout(400);
  await shot('11-library');
  check('library has the lifted object', (await page.locator('.art-card').count()) >= 1);

  // store flow: lift a piece from another photo, then drop it into the scene
  await page.setInputFiles('[data-testid=item-file]', path.join(root, 'tests/fixtures/room2.jpg'));
  await page.waitForSelector('.pick-box', { timeout: 600000 });
  await idle();
  await page.waitForFunction(() => document.querySelector('.panel-title strong')?.textContent === 'Tap the furniture', null, { timeout: 600000 });
  const pb = await page.locator('.pick-box').boundingBox();
  await page.mouse.click(pb.x + pb.width * 0.87, pb.y + pb.height * 0.8);
  await page.waitForFunction(() => document.querySelector('.panel-title strong')?.textContent === 'Selected', null, { timeout: 120000 });
  await shot('12-store-selected');
  await page.click('button:has-text("Lift it out")');
  await idle();
  await page.waitForSelector('.cut-preview');
  await page.waitForTimeout(400);
  await shot('13-store-cutout');
  await page.click('button:has-text("Save to library")');
  await page.waitForSelector('.art-card');
  check('store item saved', (await page.locator('.art-card').count()) === 2);
  await page.click('.tabs button:nth-child(1)');
  await page.click('.scene-card');
  await page.waitForSelector('.editor');
  await idle();
  await page.click('button[title=Add]');
  await page.locator('.sheet .art-card').first().click();
  await page.waitForTimeout(1200);
  await shot('14-store-item-placed');
  check('placed item is selected with dimensions', /W ×/.test(await page.locator('.panel-title').first().innerText()));
} catch (e) {
  failed = true;
  console.log('FAIL  exception', e.message);
  await shot('99-failure').catch(() => {});
} finally {
  if (errors.length) console.log('console errors:\n' + [...new Set(errors)].slice(0, 12).join('\n'));
  await browser.close();
  server.kill();
}
process.exit(failed ? 1 : 0);
