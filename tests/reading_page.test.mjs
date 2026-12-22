// The reading page in a real browser, with a stand-in for a site that hosts it and stores the answers.
// Run it with: node --test tests/reading_page.test.mjs
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { after, before, describe, test } from "node:test";

const { chromium } = createRequire(import.meta.url)("playwright");
const HTML = await readFile(new URL("../reading_page/index.html", import.meta.url), "utf8");
const json = async (name) => JSON.parse(await readFile(new URL(name, import.meta.url), "utf8"));
const EXPECTED = await json("answers_from_the_page.json");
const QUOTES = await json("numbers_in_quotes.json"); // test_record.py uses these too
const CUT = await json("cut_quotes.json"); // and test_store.py uses these

// Made-up articles. The first has the same id and quotes as the one in test_reading.py.
const STORY = {
  id: "3eaea8abd01c",
  url: "https://example.com/news/1",
  title: "An update on Fab 1",
  language: "en",
  published: "2020-01-27",
  text: [
    "An update on Fab 1",
    "A quake stopped Fab 1 on 10 January 2020.",
    "Everyone is safe. Production restarted after 6 days, and the plant was fully back on January 26.",
    "Before that, the company had expected to need at least 3 weeks. <b>Bold</b> <img src=x onerror=boom()>",
    "A very long line ".repeat(40),
  ].join("\n"),
  translation: null,
};
const JAPANESE = {
  id: "0123456789ab",
  url: "https://example.org/copied/1",
  title: "架空半導体、生産を再開",
  language: "ja",
  published: "2020-01-20",
  text: "架空半導体は本日、地震の影響をお知らせします。\n\n１月16日に生産を再開しました。装置は無事です。",
  translation: "Fictional Semiconductor reports on the quake.\nProduction restarted on 16 January. The tools are safe.",
};
const STOPPED = "Days until anything restarted";
const FULL = "Days until everything was back";

let browser;
before(async () => (browser = await chromium.launch(process.env.CI ? { channel: "chrome" } : {})));
after(() => browser.close());

/** Open the page as a new visitor. `saved` is what the site's store holds, and it outlives a reload.
    `host` is the site: "stores answers", "has no store", or "none" for the page opened on its own. */
async function open(t, options = {}) {
  const { saved = new Map(), save, host = "stores answers", slow, width = 1280, clock } = options;
  const { articles = [STORY, JAPANESE] } = options;
  const context = await browser.newContext({ viewport: { width, height: 800 } });
  t.after(() => context.close());
  context.setDefaultTimeout(3000);
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  const page = await context.newPage();
  page.errors = [];
  page.on("pageerror", (error) => page.errors.push(error.message));
  if (clock) await page.clock.install({ time: new Date(clock) });
  await page.route("https://reading.test/**", (route) => {
    const file = new URL(route.request().url()).pathname;
    if (file !== "/articles.json") return route.fulfill({ contentType: "text/html", body: HTML });
    return articles ? route.fulfill({ json: articles }) : route.fulfill({ status: 404 });
  });
  await page.route("https://fonts.googleapis.com/**", (route) => route.fulfill({ body: "" }));
  await page.exposeFunction("storeRead", () => [...saved.values()]);
  await page.exposeFunction("storeSave", save ?? ((id, answer) => void saved.set(id, answer)));
  await page.addInitScript(({ host, slow }) => {
    if (host === "none") return;
    const store = {
      save: (id, answer) => window.storeSave(id, answer),
      watch(show) {
        window.answerNow = async () => show(await window.storeRead());
        if (!slow) window.answerNow();
      },
    };
    window.host = { store: async () => (host === "stores answers" ? store : null) };
  }, { host, slow });
  await page.goto("https://reading.test/");
  if (articles) await page.locator("#yes").waitFor();
  return page;
}

/** A store whose saves wait until they're let go. */
function slowStore() {
  const saved = new Map(), held = [];
  const store = { saved, held, stuck: true };
  store.save = (id, answer) => {
    const land = () => void saved.set(id, answer);
    if (!store.stuck) return land();
    return new Promise((resolve) => held.push(() => resolve(land())));
  };
  return store;
}

const group = (page, name) => page.getByRole("group", { name, exact: true });
const say = (page, answer) => page.getByRole("radio", { name: answer, exact: true }).check();
const isSaved = (page) => page.getByText("Saved", { exact: true }).waitFor();
const quote = (area) => area.getByLabel("Quote", { exact: true });

async function fillInTheStart(page) {
  await say(page, "Yes");
  await page.getByLabel("Plant", { exact: true }).fill("Fab 1");
  await page.getByLabel("Company", { exact: true }).fill("Example Chips");
  await page.getByLabel("Country", { exact: true }).fill("Taiwan");
  await page.getByLabel("Cause", { exact: true }).selectOption("earthquake");
  await page.getByLabel("Day it stopped").fill("2020-01-10");
  await page.getByLabel("Quote for the plant").fill("A quake stopped Fab 1 on 10 January 2020.");
}

async function giveDays(area, days, words) {
  await area.getByLabel("How the article gives it").selectOption("days");
  await area.getByLabel("Days", { exact: true }).fill(days);
  await quote(area).fill(words);
}

describe("the reading page", { concurrency: 4 }, () => {
  test("a saved answer is there on another computer", async (t) => {
    const saved = new Map();
    const page = await open(t, { saved });
    await say(page, "Yes");
    await page.getByLabel("Plant", { exact: true }).fill("Fab 1");
    await isSaved(page);
    const other = await open(t, { saved });
    assert.equal(await other.getByLabel("Plant", { exact: true }).inputValue(), "Fab 1");
  });

  test("half-typed text is there after a reload, even if the store never answered", async (t) => {
    const page = await open(t, { save: () => new Promise(() => {}) });
    await say(page, "Yes");
    await page.getByLabel("Plant", { exact: true }).pressSequentially("Fa");
    await page.reload();
    assert.equal(await page.getByLabel("Plant", { exact: true }).inputValue(), "Fa");
  });

  test("nothing can be answered until the store has said what it holds", async (t) => {
    const saved = new Map();
    const first = await open(t, { saved });
    await say(first, "No");
    await isSaved(first);
    const page = await open(t, { saved, slow: true });
    const { x, y } = await page.locator("#yes").boundingBox();
    await page.mouse.click(x + 9, y + 9);
    await page.waitForTimeout(700); // long enough for a click that counted to be saved
    await page.evaluate(() => window.answerNow());
    await isSaved(page);
    assert.ok(await page.getByRole("radio", { name: "No", exact: true }).isChecked());
    assert.equal([...saved.values()][0].reports_shutdown, "no");
  });

  test("the newest copy wins", async (t) => {
    const saved = new Map();
    const page = await open(t, { saved });
    await say(page, "Yes");
    await page.getByLabel("Plant", { exact: true }).fill("Old name");
    await isSaved(page);
    const [id, body] = [...saved][0];
    body.shutdowns[0].plant = "Newer name";
    saved.set(id, { ...body, saved_at: "2099-01-01T00:00:00.000Z" });
    await page.reload();
    await page.getByLabel("Plant", { exact: true }).waitFor();
    assert.equal(await page.getByLabel("Plant", { exact: true }).inputValue(), "Newer name");
  });

  test("typing that was never saved beats an older saved answer", async (t) => {
    const saved = new Map();
    let stuck = false;
    const save = (id, answer) => (stuck ? new Promise(() => {}) : void saved.set(id, answer));
    const page = await open(t, { saved, save });
    const plant = page.getByLabel("Plant", { exact: true });
    await say(page, "Yes");
    await plant.fill("Old name");
    await isSaved(page);
    stuck = true;
    await plant.fill("Newer name");
    await page.reload();
    await page.getByText("Saving…").waitFor(); // it isn't saved yet, so the page doesn't say so
    assert.equal(await plant.inputValue(), "Newer name");
    stuck = false;
    await page.reload();
    await isSaved(page);
    assert.equal([...saved.values()][0].shutdowns[0].plant, "Newer name");
  });

  test("without the site's store it says so and offers a copy", async (t) => {
    const page = await open(t, { host: "has no store" });
    await page.getByText("Not saved").waitFor();
    await say(page, "Yes");
    await page.getByLabel("Plant", { exact: true }).fill("Fab 1");
    assert.equal(await page.getByText("Saved", { exact: true }).count(), 0);
    await page.getByRole("button", { name: "Copy all answers" }).first().click();
    await page.getByText("Copied").waitFor();
    const [copied] = JSON.parse(await page.evaluate(() => navigator.clipboard.readText()));
    assert.equal(copied.shutdowns[0].plant, "Fab 1");
  });

  test("opened on its own, it keeps answers in this browser and gives them as a file", async (t) => {
    const page = await open(t, { host: "none" });
    await say(page, "Yes");
    await page.getByLabel("Plant", { exact: true }).fill("Fab 1");
    await page.getByText("Kept in this browser only").waitFor();
    assert.equal(await page.getByText("Saved", { exact: true }).count(), 0);
    await page.reload();
    assert.equal(await page.getByLabel("Plant", { exact: true }).inputValue(), "Fab 1");
    const download = page.waitForEvent("download");
    await page.getByRole("button", { name: "Save them as a file" }).click();
    const file = await download;
    assert.equal(file.suggestedFilename(), "answers.json");
    const [answer] = JSON.parse(await readFile(await file.path(), "utf8"));
    assert.equal(answer.shutdowns[0].plant, "Fab 1");
  });

  test("a browser that keeps nothing is never called safe", async (t) => {
    const page = await open(t, { host: "none" });
    await page.evaluate(() => {
      Storage.prototype.setItem = () => { throw new Error("full"); };
    });
    await say(page, "No");
    await page.getByText("Not saved").waitFor();
  });

  test("a save that fails is never called saved, and the next one tries again", async (t) => {
    const saved = new Map();
    let full = true;
    const save = (id, answer) => {
      if (full) throw new Error("the store is full");
      saved.set(id, answer);
    };
    const page = await open(t, { save });
    await say(page, "No");
    await page.getByText("Not saved").waitFor();
    full = false;
    await say(page, "Can't tell");
    await isSaved(page);
    assert.equal([...saved.values()][0].reports_shutdown, "can't tell");
  });

  test("a save that gets no answer isn't called saved, and the next one tries again", async (t) => {
    const store = slowStore();
    const page = await open(t, { ...store, clock: "2027-01-25T03:00:00Z" });
    await say(page, "No");
    await page.clock.runFor(2_000);
    await page.getByText("Saving…").waitFor();
    await page.clock.runFor(60_000);
    await page.getByText("Not saved").waitFor();
    await page.getByRole("button", { name: "Copy all answers" }).first().waitFor();
    store.stuck = false;
    await say(page, "Can't tell");
    await page.clock.runFor(2_000);
    await isSaved(page);
    assert.equal([...store.saved.values()][0].reports_shutdown, "can't tell");
  });

  test("when the connection comes back, it saves without being asked", async (t) => {
    let connected = false, tries = 0;
    const save = () => { tries += 1; if (!connected) throw new Error("no connection"); };
    const page = await open(t, { save });
    await page.context().setOffline(true);
    await say(page, "No");
    await page.getByText("Not saved").waitFor();
    connected = true;
    await page.context().setOffline(false);
    await isSaved(page);
    assert.equal(tries, 2);
  });

  test("a save that's answered late counts, unless something changed since", async (t) => {
    const store = slowStore();
    const page = await open(t, { ...store, clock: "2027-01-25T03:00:00Z" });
    await say(page, "No");
    await page.clock.runFor(60_000);
    await page.getByText("Not saved").waitFor();
    store.held.shift()();
    await isSaved(page);
    await say(page, "Can't tell");
    await page.clock.runFor(2_000);
    await say(page, "Not an article");
    store.held.shift()(); // the store now has "can't tell", which is out of date
    await page.waitForTimeout(100);
    await page.getByText("Saving…").waitFor();
    await page.clock.runFor(2_000);
    store.held.shift()();
    await isSaved(page);
    assert.equal([...store.saved.values()][0].reports_shutdown, "not an article");
  });

  test("an old save that lands late is saved over", async (t) => {
    const store = slowStore();
    const page = await open(t, { ...store, clock: "2027-01-25T03:00:00Z" });
    await say(page, "No");
    await page.clock.runFor(60_000);
    store.stuck = false;
    await say(page, "Can't tell");
    await page.clock.runFor(2_000);
    await isSaved(page);
    store.held.shift()(); // the first save lands now, on top of the newer one
    assert.equal([...store.saved.values()][0].reports_shutdown, "no");
    await page.evaluate(() => window.answerNow()); // the store says what it holds
    await page.clock.runFor(2_000);
    await isSaved(page);
    assert.equal([...store.saved.values()][0].reports_shutdown, "can't tell");
  });

  test("if the store is slow to open, it says so", async (t) => {
    const page = await open(t, { slow: true, clock: "2027-01-25T03:00:00Z" });
    await page.getByText("Loading your answers…").waitFor();
    await page.clock.runFor(11_000);
    await page.getByText("Still loading your answers").waitFor();
  });

  test("if the articles don't load, it says what to do", async (t) => {
    const page = await open(t, { articles: null });
    await page.getByRole("heading", { name: "The articles didn't load" }).waitFor();
    await page.getByText("articles.json").waitFor();
    assert.equal(await page.getByText("Loading").count(), 0);
    assert.deepEqual(page.errors, []);
  });

  test("after the last article it only says they're saved if they are", async (t) => {
    const finish = async (page) => {
      for (const title of [STORY.title, JAPANESE.title]) {
        await page.getByRole("heading", { name: title }).waitFor();
        await say(page, "No");
        await page.getByRole("button", { name: "Done" }).click();
      }
    };
    const stored = await open(t);
    await finish(stored);
    await stored.getByText("All 2 done. They're saved here, so there's nothing to send.").waitFor();
    const alone = await open(t, { host: "none" });
    await finish(alone);
    await alone.getByText("All 2 done. They're only in this browser, so copy them now.").waitFor();
    let full = true;
    const failing = await open(t, { save: () => { if (full) throw new Error("full"); } });
    await finish(failing);
    await failing.getByText("All 2 done, but they aren't saved.").waitFor();
    assert.equal(await failing.getByText("They're saved here").count(), 0);
    full = false;
    await failing.getByRole("button", { name: "Previous article" }).click();
    await say(failing, "Can't tell");
    await failing.getByRole("button", { name: "Done" }).click();
    await failing.getByText("All 2 done. They're saved here").waitFor();
  });

  test("a date is written out in words too, because 09/10 can mean two days", async (t) => {
    const page = await open(t);
    await page.getByText("27 January 2020", { exact: true }).waitFor(); // when it was published
    await say(page, "Yes");
    await page.getByLabel("Day it stopped").fill("2020-10-09");
    await page.getByText("9 October 2020", { exact: true }).waitFor();
    const full = group(page, FULL);
    await full.getByLabel("How the article gives it").selectOption("date");
    await full.getByLabel("Date").fill("2020-10-12");
    await full.getByText("12 October 2020", { exact: true }).waitFor();
    await page.getByLabel("Day it stopped").fill("");
    await page.getByText("9 October 2020").waitFor({ state: "detached" });
  });

  test("a quote has to be in the article word for word", async (t) => {
    const page = await open(t);
    await say(page, "Yes");
    const box = page.getByLabel("Quote for the plant");
    const warning = page.getByText("This isn't in the article word for word");
    await box.fill("A quake halted Fab 1");
    await warning.waitFor();
    await box.fill("A  quake stopped\nFab １"); // spaces and wide characters don't matter
    await warning.waitFor({ state: "hidden" });
  });

  test("a quote can't start or end inside a number", async (t) => {
    const page = await open(t, { articles: [{ ...STORY, text: CUT.text }] });
    await say(page, "Yes");
    const box = page.getByLabel("Quote for the plant"), warning = page.getByText("This cuts a number in half");
    const strange = page.getByText("This isn't in the article");
    for (const words of CUT["cut in half"]) {
      await box.fill(words);
      await warning.waitFor();
    }
    for (const words of CUT.whole) {
      await box.fill(words);
      await warning.waitFor({ state: "hidden" });
      assert.equal(await strange.count(), 0, words);
    }
  });

  test("a click on a sentence takes it as the quote", async (t) => {
    const page = await open(t);
    await say(page, "Yes");
    const stopped = group(page, STOPPED);
    await stopped.getByLabel("How the article gives it").selectOption("days");
    await stopped.getByRole("button", { name: "Pick from the article" }).click();
    await page.getByText("Production restarted after 6 days, and").click();
    assert.equal(
      await quote(stopped).inputValue(),
      "Production restarted after 6 days, and the plant was fully back on January 26.",
    );
    await page.getByText("Everyone is safe.").click(); // picking is over, so this changes nothing
    assert.match(await quote(stopped).inputValue(), /^Production restarted/);
  });

  test("a translation is beside its original, and only the original can be quoted", async (t) => {
    const page = await open(t);
    await page.getByRole("button", { name: "Next article", exact: true }).click();
    await page.getByText("AI translation").waitFor();
    const [left, right] = await Promise.all(
      ["Production restarted on 16 January.", "１月16日に生産を再開しました。"].map((words) =>
        page.getByText(words).boundingBox(),
      ),
    );
    assert.ok(Math.abs(left.y - right.y) < 12, "the two aren't on one line");
    await say(page, "Yes");
    await page.getByRole("button", { name: "Pick from the article" }).first().click();
    await page.getByText("Production restarted on 16 January.").click();
    assert.equal(await page.getByLabel("Quote for the plant").inputValue(), "");
    await page.getByText("１月16日に生産を再開しました。").click();
    assert.equal(
      await page.getByLabel("Quote for the plant").inputValue(),
      "１月16日に生産を再開しました。",
    );
  });

  test("the page saves what test_reading.py expects", async (t) => {
    const saved = new Map();
    const page = await open(t, { saved });
    await fillInTheStart(page);
    await giveDays(group(page, STOPPED), "6", "restarted after 6 days");
    const full = group(page, FULL);
    await full.getByLabel("How the article gives it").selectOption("date");
    await full.getByLabel("Date").fill("2020-01-26");
    await full.getByText("16 days after it stopped").waitFor();
    await quote(full).fill("fully back on January 26");
    await page.getByRole("button", { name: "Add a forecast" }).click();
    const forecast = group(page, "Forecast 1");
    await forecast.getByLabel("What they expected").selectOption(FULL);
    await forecast.getByLabel("Who expected it").selectOption("company");
    await forecast.getByLabel("How the article gives it").selectOption("at least");
    await forecast.getByLabel("Days", { exact: true }).fill("21");
    await quote(forecast).fill("expected to need at least 3 weeks");
    await page.getByLabel("Published").fill("2020-01-28");
    await page.getByLabel("Was anything confusing?").fill("It gives two dates");
    await page.getByRole("button", { name: "Done" }).click();
    await page.getByText("1 of 2 done").waitFor();
    await isSaved(page);
    const [answer] = [...saved.values()].filter((answer) => answer.article_id === STORY.id);
    assert.match(answer.saved_at, /^\d{4}-\d\d-\d\dT[\d:.]+Z$/);
    assert.ok(Number.isInteger(answer.seconds));
    const fixed = { saved_at: EXPECTED[0].saved_at, seconds: EXPECTED[0].seconds };
    assert.deepEqual([{ ...answer, ...fixed }], EXPECTED);
  });

  test("done moves on to the next article, and a later change takes it back", async (t) => {
    const page = await open(t);
    await say(page, "No");
    await page.getByRole("button", { name: "Done" }).click();
    await page.getByRole("heading", { name: JAPANESE.title }).waitFor();
    await page.getByText("1 of 2 done").waitFor();
    await page.getByRole("button", { name: "Previous article" }).click();
    await say(page, "Can't tell");
    await page.getByText("0 of 2 done").waitFor();
  });

  test("an answer with holes in it isn't done", async (t) => {
    const page = await open(t);
    await page.getByRole("button", { name: "Done" }).click();
    await page.getByText("Choose an answer").waitFor();
    await fillInTheStart(page);
    await page.getByLabel("Plant", { exact: true }).fill("");
    const stopped = group(page, STOPPED);
    await stopped.getByLabel("How the article gives it").selectOption("between");
    await stopped.getByLabel("From").fill("9");
    await stopped.getByLabel("To", { exact: true }).fill("6");
    await page.getByRole("button", { name: "Done" }).click();
    const missing = page.getByRole("alert");
    await missing.getByText("Plant is empty").waitFor();
    await missing.getByText(`${STOPPED}: the first number is bigger than the second`).waitFor();
    await missing.getByText(`${STOPPED}: add a quote`).waitFor();
    await page.getByText("0 of 2 done").waitFor();
  });

  test("a forecast can't pass as what happened", async (t) => {
    const page = await open(t);
    await fillInTheStart(page);
    await giveDays(group(page, STOPPED), "90", "at least 3 weeks");
    await page.getByRole("button", { name: "Done" }).click();
    await page.getByRole("alert").getByText("If someone expected it, add a forecast").waitFor();
  });

  test("what the project's code would refuse isn't done", async (t) => {
    const page = await open(t);
    const refused = async (reason) => {
      await page.getByRole("button", { name: "Done" }).click();
      await page.getByRole("alert").getByText(reason).first().waitFor();
    };
    const start = page.getByLabel("Day it stopped"), stopped = group(page, STOPPED), full = group(page, FULL);
    await fillInTheStart(page);
    await start.fill("1989-10-17");
    await refused("We only record shutdowns from 1995 on");
    await start.fill("2021-01-10");
    await refused("after the article came out");
    await start.fill("2020-01-10");
    await giveDays(stopped, "6", "Everyone is safe.");
    await refused(`${STOPPED}: the quote has no number or date in it`);
    await giveDays(stopped, "-3", "restarted after 6 days");
    await refused(`${STOPPED}: a number of days can't be below 0`);
    await giveDays(stopped, "6", "restarted after 6 days");
    await full.getByLabel("How the article gives it").selectOption("between"); // it came out on day 17
    await full.getByLabel("From").fill("3");
    await full.getByLabel("To", { exact: true }).fill("40");
    await quote(full).fill("fully back on January 26");
    await refused(`${FULL}: the article came out before that day`);
    await full.getByLabel("How the article gives it").selectOption("days");
    await full.getByLabel("Days", { exact: true }).fill("4");
    await refused(`${FULL}: that's sooner than “${STOPPED}”`);
    await full.getByLabel("Days", { exact: true }).fill("16");
    await page.getByRole("button", { name: "Done" }).click();
    await page.getByText("1 of 2 done").waitFor();
  });

  test("the page and the project's code agree on what counts as a number", async (t) => {
    const text = Object.values(QUOTES).flat().map(([words]) => words).join("\n");
    const page = await open(t, { articles: [{ ...STORY, text }] });
    await say(page, "Yes");
    const stopped = group(page, STOPPED);
    const counts = async (how, words) => {
      await stopped.getByLabel("How the article gives it").selectOption(how);
      await quote(stopped).fill(words);
      await page.getByRole("button", { name: "Done" }).click();
      const alert = await page.getByRole("alert").innerText(); // the plant is always empty here
      assert.match(alert, /Plant is empty/);
      return !alert.includes("the quote has no number or date in it");
    };
    for (const [words] of QUOTES.numbers) assert.ok(await counts("days", words), words);
    for (const [words] of QUOTES["not numbers"]) assert.ok(!(await counts("date", words)), words);
    for (const [words] of QUOTES["days of the week"]) {
      assert.ok(await counts("date", words), words); // the date says which Saturday it was
      assert.ok(!(await counts("days", words)), words);
    }
  });

  test("a shutdown or forecast that's removed can be brought back", async (t) => {
    const page = await open(t);
    const undo = page.getByRole("button", { name: "Undo" }), plant = page.getByLabel("Plant", { exact: true });
    await fillInTheStart(page);
    await giveDays(group(page, STOPPED), "6", "restarted after 6 days");
    await page.getByRole("button", { name: "Add a forecast" }).click();
    await group(page, "Forecast 1").getByLabel("Who expected it").selectOption("analyst");
    await page.getByRole("button", { name: "Remove this forecast" }).click();
    await page.getByRole("button", { name: "Remove this shutdown" }).click();
    assert.equal(await plant.inputValue(), "");
    await undo.click();
    assert.equal(await plant.inputValue(), "Fab 1");
    assert.equal(await group(page, STOPPED).getByLabel("Days", { exact: true }).inputValue(), "6");
    assert.equal(await group(page, "Forecast 1").count(), 0);
    await undo.click();
    assert.equal(await group(page, "Forecast 1").getByLabel("Who expected it").inputValue(), "analyst");
    assert.equal(await undo.count(), 0);
  });

  test("undo doesn't lose what was typed after it", async (t) => {
    const page = await open(t);
    await fillInTheStart(page);
    await page.getByRole("button", { name: "Remove this shutdown" }).click();
    await page.getByLabel("Plant", { exact: true }).fill("Fab 2");
    await page.getByRole("button", { name: "Undo" }).click();
    const names = page.getByLabel("Plant", { exact: true });
    assert.deepEqual([await names.nth(0).inputValue(), await names.nth(1).inputValue()], ["Fab 1", "Fab 2"]);
  });

  test("a break isn't counted as reading", async (t) => {
    const saved = new Map();
    const page = await open(t, { saved, clock: "2027-01-25T03:00:00Z" });
    for (let minute = 0; minute < 3; minute++) {
      await page.mouse.move(100 + minute, 100);
      await page.clock.runFor(60_000);
    }
    await page.clock.runFor(30 * 60_000); // half an hour away
    await say(page, "No");
    await page.clock.runFor(2_000);
    await isSaved(page);
    const { seconds } = [...saved.values()][0];
    assert.ok(seconds >= 170 && seconds <= 5 * 60, `${seconds} seconds`);
  });

  test("an article's words are never run as code", async (t) => {
    const page = await open(t);
    await page.getByText("<b>Bold</b> <img src=x onerror=boom()>").waitFor();
    assert.deepEqual(page.errors, []);
  });

  for (const width of [400, 360]) {
    test(`nothing scrolls sideways at ${width} pixels`, async (t) => {
      const page = await open(t, { width });
      const tooWide = () =>
        page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      await fillInTheStart(page);
      for (const how of ["days", "between", "at least", "date"]) {
        await group(page, STOPPED).getByLabel("How the article gives it").selectOption(how);
        assert.equal(await tooWide(), 0, how);
      }
      await page.getByRole("button", { name: "Add a forecast" }).click();
      await page.getByRole("button", { name: "Done" }).click();
      assert.equal(await tooWide(), 0);
      await page.getByRole("button", { name: "Next article", exact: true }).click();
      assert.equal(await tooWide(), 0);
    });
  }
});
