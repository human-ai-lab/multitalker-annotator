// The real page in Chromium, driven like a person would. tests/test_browser.py starts a server on made-up recordings and runs
//   node tests/browser.js <scenario> <address of the page> [argument]
// A scenario ends with exit code 0, or says what is wrong and ends with 1.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function open(browser, url, { noFieldSizing = false } = {}) {
  const page = await (await browser.newContext({ viewport: { width: 1440, height: 900 } })).newPage();
  page.setDefaultTimeout(8000);
  page.errors = [];
  page.on("pageerror", (e) => page.errors.push(e.message));
  if (noFieldSizing) {   // as in a browser that does not have it: the page then measures its text boxes itself
    await page.addInitScript(() => { const has = CSS.supports.bind(CSS); CSS.supports = (...a) => a[0] !== "field-sizing" && has(...a); });
    await page.route("**/annotate.css", async (r) => { const a = await r.fetch(); await r.fulfill({ response: a, body: (await a.text()).replace("field-sizing: content;", "") }); });
  }
  if (url) { await page.goto(url); await page.waitForSelector(".an-row, .an-empty"); }
  return page;
}
const saved = (page) => page.waitForFunction(() => document.getElementById("saveState").textContent === "Saved");
const says = (page, id, text) => page.waitForFunction(([id, text]) => document.getElementById(id).textContent.includes(text), [id, text]);
const box = (page, n, field = "text") => page.locator(".an-row").nth(n).locator(`textarea[data-f=${field}]`);
async function plays(page) {   // from a standstill: Space, and whether the clock moves
  await page.evaluate(() => document.activeElement.blur());
  assert.equal(await page.locator("#play").innerText(), "▶");
  const from = await page.locator("#clock").innerText();
  await page.keyboard.press("Space");
  const moved = await page.waitForFunction((from) => document.getElementById("clock").textContent !== from, from, { timeout: 4000 }).then(() => true, () => false);
  if (moved) await page.keyboard.press("Space");
  return moved;
}
const pickRow = (page, n) => page.locator(".an-row").nth(n).locator(".an-time").click();

// Everything the list shows, row by row. A row is kept and reused, so it could go on showing something its segment no longer says.
const shown = (page) => page.evaluate(async () => {
  const out = [];
  for (const row of document.querySelectorAll(".an-row")) {
    row.scrollIntoView({ block: "center" });   // the pitch line is built when the row comes near the view
    await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 10)));
    const one = (q) => row.querySelector(q);
    out.push({ id: row.dataset.id, time: one(".an-time").textContent, emotion: one(".an-emo").value, colour: one(".an-emo").style.getPropertyValue("--e"),
      ...Object.fromEntries([...row.querySelectorAll("textarea")].map((t) => [t.dataset.f, t.value])),
      cut: [...row.querySelectorAll("textarea")].some((t) => t.scrollHeight > t.clientHeight + 2),
      pitch: [...row.querySelectorAll(".an-mora")].map((m) => m.dataset.p).join(""), warn: [...row.querySelectorAll(".an-field.warn")].map((f) => f.dataset.f).join(),
      marks: [...row.querySelectorAll(".an-flag, .an-aff, [data-act=asr]")].map((e) => (e.hidden ? "" : e.textContent)).join("|") });
  }
  return out;
});
async function sameAsFresh(page, url) {
  const before = await shown(page);
  const stored = (await page.evaluate((u) => fetch(u).then((r) => r.json()), new URL(url).pathname.replace("/annotate", "/api/annotate/s/") + new URL(url).searchParams.get("s"))).transcript.segments;
  const what = ({ id, text, kana, romaji, emotion }) => ({ id, text, kana, romaji, emotion });
  assert.deepEqual(before.map(what), stored.map(what), "the page and the server differ");
  await page.reload();
  await page.waitForSelector(".an-row, .an-empty");
  assert.deepEqual(before, await shown(page), "a row did not show what its segment says");
  assert.ok(!before.some((r) => r.cut), "a text is cut off");
}

const scenarios = {
  async edit(browser, url) {
    const page = await open(browser, url), n = await page.locator(".an-row").count();
    await box(page, 0).fill("今日は東京へ行きます。");
    await box(page, 0, "kana").fill("きょうわ とうきょうえ");
    await box(page, 0, "kana").press("Tab");
    await page.keyboard.type("LHHH");                                   // on the pitch line, one mark per mora
    await pickRow(page, 1);
    await page.keyboard.press("3");
    await page.locator(".an-scale[data-k=engagement] button").nth(6).click();
    await pickRow(page, 3);
    await page.keyboard.press("Delete");
    assert.equal(await page.locator(".an-row").count(), n - 1);
    await page.keyboard.press("Control+z");
    assert.equal(await page.locator(".an-row").count(), n);
    assert.equal(await page.locator(".an-row.sel").getAttribute("data-id"), "g3");      // what came back is selected
    await page.keyboard.press("m");                                     // merged with the next one of the same speaker
    assert.equal(await page.locator(".an-row").count(), n - 1);
    await page.keyboard.press("Control+s");                             // nothing to save by hand, and no "save web page" either
    await saved(page);
    const rows = await shown(page);
    assert.ok(rows[0].pitch.startsWith("LHHH") && /E7/.test(rows[1].marks) && rows[1].emotion !== "neutral", JSON.stringify(rows.slice(0, 2)));
    await sameAsFresh(page, url);
    // the folder is gone for a while (a disk that was unplugged): said in words that fit a laptop, and saved once it is back
    await page.route("**/transcript", (r) => r.fulfill({ status: 404, contentType: "application/json", body: '{"detail":"Not Found"}' }));
    await box(page, 2).fill("戻ってくる");
    await says(page, "banner", "folder is not there any more");
    assert.ok(!/admin|not yours/.test(await page.locator("#banner").innerText()));
    await page.unroute("**/transcript");
    await page.evaluate(() => dispatchEvent(new Event("focus")));
    await saved(page);
    assert.ok(await page.locator("#banner").isHidden());
    await sameAsFresh(page, url);
    // a second window saves: this one stops, says so, and offers what is on it
    const other = await open(browser, url);
    await box(other, 2).fill("別の窓");
    await saved(other);
    await box(page, 4).fill("この窓");
    await says(page, "banner", "changed in another window");
    const [file] = await Promise.all([page.waitForEvent("download"), page.locator("#banner button").click()]);
    const text = require("node:fs").readFileSync(await file.path(), "utf8");
    assert.ok(text.startsWith("speaker\tdevice\tstart_s") && text.includes("この窓") && !text.includes("別の窓"));
    assert.deepEqual([...page.errors, ...other.errors], []);
  },

  async again(browser, url) {
    const page = await open(browser, url), rows = page.locator(".an-row"), asked = [];
    page.on("dialog", (d) => { asked.push(d.message()); d.accept(); });
    await says(page, "banner", "markers.tsv");                          // a damaged file next to the tracks: named, and the page works
    const who = () => page.locator(".an-who").allTextContents();        // (innerText is empty until a new row was drawn once)
    await page.click("#draftBtn");
    await page.waitForSelector(".an-row");
    assert.deepEqual([await who(), asked], [["spk1", "spk2"], []]);
    await pickRow(page, 1);
    await page.keyboard.press("Delete");                                // one speaker without segments: only that one is drafted
    await page.click("#draftBtn");
    await page.waitForFunction(() => document.querySelectorAll(".an-row").length === 2);
    assert.deepEqual([await who(), asked], [["spk1", "spk2"], []]);
    await box(page, 0).fill("消える");
    await page.click("#draftBtn");                                      // everybody has some: all of it is made again, after asking
    await page.waitForFunction(() => document.querySelector(".an-row textarea").value === "");
    assert.deepEqual(await who(), ["spk1", "spk2"]);
    assert.ok(asked.length === 1 && asked[0].startsWith("Replace all 2 segments"), asked.join());
    await saved(page);
    await page.goto(new URL("/annotate", url).href);                    // the list also has the recording whose session.json is broken
    await page.waitForSelector(".an-sess");
    assert.match(await page.locator(".an-sess", { hasText: "S2" }).innerText(), /session\.json unreadable/);
    assert.deepEqual(page.errors, []);
  },

  async walk(browser, url, seed) {
    let x = +seed * 7919 + 17;
    const rnd = (n) => { x = (x * 1103515245 + 12345) & 0x7fffffff; return (x >> 8) % n; };
    const page = await open(browser, url, { noFieldSizing: +seed % 2 === 0 }), rows = page.locator(".an-row");
    const any = async () => rnd(await rows.count()), blur = () => page.evaluate(() => document.activeElement.blur());
    const steps = {
      type: async () => box(page, await any(), (await page.locator("#scripts3").isChecked()) ? ["text", "kana", "romaji"][rnd(3)] : "text").fill(["今日は", "きょうわ", "kyoo wa", "", "abc 漢字", "が＊っこう", "長い".repeat(90)][rnd(7)]),
      emotion: async () => { await pickRow(page, await any()); await page.keyboard.press(String(1 + rnd(8))); },
      rate: async () => { await pickRow(page, await any()); await page.locator(".an-scale").nth(rnd(4)).locator("button").nth(rnd(9)).click(); },
      remove: async () => { await pickRow(page, await any()); await page.keyboard.press("Delete"); },
      split: async () => { const n = await any(); await pickRow(page, n); await rows.nth(n).locator(".an-rowplay").click(); await sleep(120); await page.keyboard.press("Space"); await page.keyboard.press("s"); },
      merge: async () => { await pickRow(page, await any()); await page.keyboard.press("m"); },
      undo: async () => { await blur(); for (let i = rnd(4); i >= 0; i--) await page.keyboard.press("Control+z"); },
      speaker: async () => { const c = page.locator("#filter button"); await c.nth(rnd(await c.count())).click(); },
      lines: () => page.locator("#scripts3").click(),
    };
    const names = Object.keys(steps);
    for (let i = 0; i < 45; i++) {
      if (!(await rows.count())) await page.locator("#filter button").first().click();
      if (await rows.count()) await steps[names[rnd(names.length)]]();
    }
    await page.locator("#filter button").first().click();
    if (!(await page.locator("#scripts3").isChecked())) await page.locator("#scripts3").click();
    await blur();
    await saved(page);
    await sameAsFresh(page, url);
    assert.deepEqual(page.errors, []);
  },

  async signedout(browser, url, account) {
    const [email, password] = account.split("/"), at = new URL(url).origin;
    const signIn = async (p) => { await p.fill("#email", email); await p.fill("#password", password); await p.click("#fLogin button"); };
    const page = await open(browser);
    await page.goto(url);
    await signIn(page);
    await page.waitForSelector(".an-empty");
    await page.click("#draftBtn");
    await page.waitForSelector(".an-row");
    await saved(page);
    assert.ok(await plays(page));
    await page.context().clearCookies();                                // the session is over: 12 hours, or the server was started again
    await page.locator("#gutter > *").last().click();                   // another speaker's track: refused
    await says(page, "msgs", "you are signed out");
    await box(page, 0).fill("失われてはいけない");
    assert.notEqual(await page.locator("#saveState").innerText(), "Saved");
    await says(page, "saveState", "Not saved");
    await says(page, "banner", "You are signed out");
    const [tab] = await Promise.all([page.waitForEvent("popup"), page.locator("#banner a").click()]);
    await signIn(tab);
    await tab.waitForSelector(".an-sess");
    await tab.close();
    await page.evaluate(() => dispatchEvent(new Event("focus")));       // back on this page
    await saved(page);
    assert.ok(await page.locator("#banner").isHidden());
    const doc = await page.evaluate((u) => fetch(u).then((r) => r.json()), `${at}/api/annotate/s/${new URL(url).searchParams.get("s")}`);
    assert.equal(doc.transcript.segments[0].text, "失われてはいけない");
    assert.ok(await plays(page), "the track is still silent after signing in again");
    assert.deepEqual(page.errors, []);
  },

  async pilot(browser, url) {
    const page = await open(browser);
    await page.clock.install();
    await page.goto(url);
    await page.waitForSelector("#editor:not([hidden])");
    await page.click("#pStart");
    await page.clock.fastForward("01:00");                              // a tab in the background ticks once a minute
    await page.clock.fastForward("42:00");                              // the lid is closed for a while: not working time
    await page.clock.fastForward("00:31");
    assert.match(await page.locator("#pClock").innerText(), /^1:3\d$/);
    while (await page.locator(".an-row").count()) { await pickRow(page, 0); await page.keyboard.press("r"); }
    await says(page, "list", "Nothing left to review");
    await page.locator("#pTasks button").nth(1).click();                // the next task: the first one's time is logged
    await says(page, "pLogged", "of Segmentation review");
    const text = box(page, 0), tag = (t) => page.locator("#pTools button", { hasText: t }).click();
    const select = (a, b) => text.evaluate((e, [a, b]) => { e.focus(); e.setSelectionRange(a, b); }, [a, b]);
    await text.fill("あのー今日は");
    await select(0, 3);
    await tag("(F …)");
    assert.equal(await text.inputValue(), "(F あのー)今日は");
    await select(5, 5);
    await tag("(LAUGH)");
    assert.equal(await text.inputValue(), "(F あのー)(LAUGH)今日は");
    await page.keyboard.press("Control+z");                             // the browser's own Undo knows the tag
    assert.equal(await text.inputValue(), "(F あのー)今日は");
    await page.clock.runFor(3000);
    await saved(page);
    assert.deepEqual(page.errors, []);
  },
};

(async () => {
  const [name, url, arg] = process.argv.slice(2), browser = await chromium.launch();
  try {
    await scenarios[name](browser, url, arg);
  } catch (e) {
    console.error(e.stack);
    process.exitCode = 1;
  } finally {
    await browser.close();
  }
})();
