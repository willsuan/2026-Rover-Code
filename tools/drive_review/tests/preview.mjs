import { launch, load, snapshot } from "./browser.mjs";
const browser = await launch();
try {
  const { page, errors } = await load(browser);
  console.log("3D", await page.locator("#views").isVisible());
  for (const [name, x, y] of [
    ["desk", 1440, 900],
    ["laptop", 1280, 800],
    ["phone", 390, 844],
  ]) {
    await page.setViewportSize({ width: x, height: y });
    await page.waitForTimeout(260);
    console.log(
      name,
      await page.evaluate(() => [
        document.body.scrollWidth,
        document.body.scrollHeight,
        document.getElementById("side").scrollHeight -
          document.getElementById("side").clientHeight,
      ]),
    );
    await snapshot(page, name);
  }
  await page.setViewportSize({ width: 1376, height: 830 });
  await page.locator("#compare").click();
  await page.locator("#jumps button").last().click();
  await page.waitForTimeout(220);
  await snapshot(page, "comparison");
  await page.locator("#compare").click();
  for (let i = 1; i < 4; i++) {
    await page.locator("#tabs button").nth(i).click();
    await page.waitForTimeout(280);
    await snapshot(page, "case" + (i + 1));
  }
  await page.locator("#inspect").click();
  await snapshot(page, "evidence");
  console.log(errors);
} finally {
  await browser.close();
}
