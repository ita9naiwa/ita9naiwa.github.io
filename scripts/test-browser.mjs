// Run after npm run build. Uses an isolated browser profile and only the local build.
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFile, stat, mkdir } from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import { chromium } from 'playwright';
import { getPosts } from '../src/lib/content.ts';

const root = path.resolve(import.meta.dirname, '../dist');
const screenshots = path.join(os.tmpdir(), 'astro-migration-preview');
await mkdir(screenshots, { recursive: true });
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.json': 'application/json', '.xml': 'application/xml', '.png': 'image/png', '.gif': 'image/gif', '.woff2': 'font/woff2' };
const server = createServer(async (request, response) => {
  try {
    let file = path.resolve(root, '.' + decodeURIComponent(new URL(request.url, 'http://localhost').pathname));
    if (!file.startsWith(root + path.sep)) { if (file !== root) throw new Error('Outside public build'); }
    if ((await stat(file)).isDirectory()) file = path.join(file, 'index.html');
    response.writeHead(200, { 'Content-Type': types[path.extname(file)] || 'application/octet-stream' });
    response.end(await readFile(file));
  } catch { response.writeHead(404); response.end('Not found'); }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const origin = `http://127.0.0.1:${server.address().port}`;
let browser;
try {
  browser = await chromium.launch({ channel: process.env.PLAYWRIGHT_CHANNEL || (process.platform === 'darwin' ? 'chrome' : 'chromium'), headless: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, locale: 'en-US', colorScheme: 'light' });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  // Comments/CDNs are third-party services, outside this local UI test.
  await page.route('**/*', route => route.request().url().startsWith(origin) ? route.continue() : route.abort());
  async function expectTheme(theme) {
    await page.waitForFunction(value => document.documentElement.dataset.theme === value, theme);
    assert.equal(await page.evaluate(() => localStorage.getItem('theme')), theme, 'Explicit theme preference persists');
  }
  async function toggleTheme(theme) {
    const button = page.locator('#theme-btn');
    assert(await button.getAttribute('aria-label'), 'Theme toggle needs an accessible name');
    await button.focus();
    await button.press('Enter');
    await expectTheme(theme);
  }
  async function noOverflow(label) {
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), `${label} overflows mobile viewport`);
  }
  async function checkTextContrast(label, selectors) {
    const result = await page.evaluate(selectors => {
      const canvas = document.createElement('canvas'); canvas.width = canvas.height = 1;
      const context = canvas.getContext('2d', { willReadFrequently: true });
      const rgba = color => {
        context.clearRect(0, 0, 1, 1); context.fillStyle = color; context.fillRect(0, 0, 1, 1);
        return [...context.getImageData(0, 0, 1, 1).data].map((value, i) => i === 3 ? value / 255 : value);
      };
      const over = (front, back) => front.slice(0, 3).map((value, i) => value * front[3] + back[i] * (1 - front[3]));
      const luminance = rgb => rgb.map(value => value / 255).map(value => value <= .04045 ? value / 12.92 : ((value + .055) / 1.055) ** 2.4).reduce((sum, value, i) => sum + value * [.2126, .7152, .0722][i], 0);
      const failures = [], checked = {};
      for (const [kind, selector] of Object.entries(selectors)) {
        const elements = [...document.querySelectorAll(selector)].filter(element => element.getClientRects().length && element.textContent.trim());
        checked[kind] = 0;
        for (const element of elements.slice(0, 30)) {
          const chain = []; for (let current = element; current; current = current.parentElement) chain.unshift(current);
          let background = [255, 255, 255], opacity = 1;
          for (const ancestor of chain) {
            const style = getComputedStyle(ancestor);
            background = over(rgba(style.backgroundColor), background);
            opacity *= Number(style.opacity);
          }
          const style = getComputedStyle(element), foreground = rgba(style.color);
          foreground[3] *= opacity;
          const a = luminance(over(foreground, background)), b = luminance(background);
          const ratio = (Math.max(a, b) + .05) / (Math.min(a, b) + .05);
          const large = parseFloat(style.fontSize) >= 24 || (parseFloat(style.fontSize) >= 18.66 && Number(style.fontWeight) >= 700);
          const minimum = large ? 3 : 4.5;
          checked[kind]++;
          if (ratio + .02 < minimum) failures.push({ kind, ratio: ratio.toFixed(2), minimum, color: style.color, background, text: element.textContent.trim().slice(0, 70) });
        }
      }
      return { checked, failures };
    }, selectors);
    assert.deepEqual(result.failures, [], `Text contrast failure: ${label} (${await page.locator('html').getAttribute('data-theme')})`);
    return result.checked;
  }
  async function selectLanguage(language) {
    if (!(await page.locator('#site-language').isVisible())) await page.locator('#menu-btn').click();
    await page.locator('#site-language').selectOption(language);
    await page.waitForFunction(value => localStorage.getItem('blog.language') === value && document.querySelector('#site-language')?.value === value, language);
  }
  async function expectLanguage(language) {
    // After pagination the new page initially shows the server-rendered default.
    await page.waitForFunction(value => document.documentElement.dataset.blogLanguage === value
      && document.querySelector('#site-language')?.value === value, language, { timeout: 5000 });
    assert.equal((await page.locator('label[for="site-language"]').innerText()).trim(), 'Language', 'Language label stays readable in every locale');
    assert.equal(await page.locator('#site-language').getAttribute('aria-label'), 'Language');
    assert.equal(await page.locator('#site-language').inputValue(), language, 'Global language selector reflects persisted choice');
    assert.equal(await page.evaluate(() => localStorage.getItem('blog.language')), language, 'Global language preference persists');
  }
  await page.goto(origin);
  await page.waitForFunction(() => document.documentElement.dataset.theme === 'light');
  assert.equal(await page.locator('.post-card').count(), 6);
  await page.screenshot({ path: path.join(screenshots, 'home.png'), fullPage: true });
  const lightBackground = await page.locator('body').evaluate(element => getComputedStyle(element).backgroundColor);
  await toggleTheme('dark');
  const darkBackground = await page.locator('body').evaluate(element => getComputedStyle(element).backgroundColor);
  assert.notEqual(lightBackground, darkBackground, 'Theme changes the rendered background');
  await page.screenshot({ path: path.join(screenshots, 'home-dark.png'), fullPage: true });
  await page.reload();
  await expectTheme('dark');
  await page.locator('a[rel="next"]').click();
  assert(page.url().endsWith('/page2.html'));
  await expectTheme('dark');
  await toggleTheme('light');
  assert.equal(await page.locator('.post-card').count(), 6);
  assert.equal((await page.goto(origin + '/page2/')).status(), 200);
  for (const url of ['/_draft/secret.md', '/_drafts/be-not-disclosed.md', '/1.md', '/scripts/translate-post', '/_posts/2026/2026-09-29-sad.md']) {
    assert.equal((await page.request.get(origin + url)).status(), 404, `Private path visible: ${url}`);
  }
  const posts = await getPosts();
  const proseSelectors = {
    strong: '.app-prose strong', links: '.app-prose a', headings: '.app-prose h1, .app-prose h2, .app-prose h3, .app-prose h4',
    inlineCode: '.app-prose :not(pre) > code', blockquote: '.app-prose blockquote p', table: '.app-prose th, .app-prose td', math: '.app-prose .katex-html .mord',
  };
  const contrastPosts = [...new Set([/<strong[ >]/, /<a[ >]/, /<h[1-4][ >]/, /<code>/, /<blockquote[ >]/, /<table[ >]/, /class="katex/].map(pattern => posts.find(post => pattern.test(post.html))).filter(Boolean))];
  const contrastCoverage = {};
  for (const theme of ['light', 'dark']) {
    await page.goto(origin);
    if (await page.locator('html').getAttribute('data-theme') !== theme) await toggleTheme(theme);
    await checkTextContrast('Home', { titles: '.post-card h2', excerpts: '.post-card .excerpt', dates: '.post-card time', intro: '#hero p' });
    await page.goto(origin + '/archive.html');
    await checkTextContrast('Archive', { titles: '.archive-list a', dates: '.archive-list time', controls: '.archive-controls label' });
    for (const post of contrastPosts) {
      await page.goto(origin + post.url);
      if (post.languages.length > 1) await selectLanguage(post.defaultLang);
      const checked = await checkTextContrast(post.url, proseSelectors);
      for (const [kind, count] of Object.entries(checked)) contrastCoverage[kind] = (contrastCoverage[kind] || 0) + count;
    }
  }
  for (const kind of Object.keys(proseSelectors)) assert(contrastCoverage[kind] > 0, `No visible real content exercised contrast for ${kind}`);
  await toggleTheme('light');
  const sad = posts.find(post => post.id.endsWith('/2026-09-29-sad.md'));
  await page.goto(origin);
  await selectLanguage('en');
  assert.equal(await page.locator('[data-gpu-book]').getAttribute('href'), '/gpu-bible/');
  await selectLanguage('ko');
  assert.equal(await page.locator('[data-gpu-book]').getAttribute('href'), '/gpu-bible-ko/');
  await selectLanguage('en');
  const englishArchive = await page.locator('#menu-items a[href="/archive.html"]').textContent();
  const englishIntro = await page.locator('#hero p').first().textContent();
  await selectLanguage('ja');
  const sadCard = page.locator('.post-card').filter({ has: page.locator(`a[href="${sad.url}"]`) });
  assert.equal(await sadCard.locator('h2').textContent(), sad.titles.ja, 'Home card uses translated title');
  assert.equal(await sadCard.locator('.excerpt').textContent(), sad.excerpts.ja, 'Home card uses translated excerpt');
  assert.notEqual(await page.locator('#menu-items a[href="/archive.html"]').textContent(), englishArchive, 'Header labels translate');
  assert.notEqual(await page.locator('#hero p').first().textContent(), englishIntro, 'Home introduction translates');
  await page.reload();
  await expectLanguage('ja');
  assert.equal(await sadCard.locator('h2').textContent(), sad.titles.ja);
  await page.locator('a[rel="next"]').click();
  await expectLanguage('ja');
  assert.notEqual(await page.locator('#menu-items a[href="/archive.html"]').textContent(), englishArchive, 'Pagination preserves translated header');
  const monolingual = posts.find(post => post.languages.length <= 1);
  assert(monolingual, 'Need a source-only article to verify locale fallback');
  await page.goto(origin + monolingual.url);
  await expectLanguage('ja');
  assert.equal(await page.locator('.main__title h1').textContent(), monolingual.title, 'Missing translation preserves original article title');
  await page.goto(origin + sad.url);
  await expectLanguage('ja');
  assert.equal(await page.locator('.post-translation:visible').getAttribute('data-lang'), 'ja');
  const sadIndex = posts.findIndex(post => post.url === sad.url);
  for (const neighbor of [posts[sadIndex - 1], posts[sadIndex + 1]].filter(Boolean)) {
    assert((await page.locator(`.article-neighbors a[href="${neighbor.url}"]`).textContent()).includes(neighbor.titles.ja || neighbor.title), 'Adjacent post title follows global locale');
  }
  await selectLanguage('ko');
  await expectLanguage('ko');
  await page.goto(origin);
  await expectLanguage('ko');
  assert.equal(await sadCard.locator('h2').textContent(), sad.titles.ko || sad.title, 'Global choice on an article carries back to home');
  assert.equal(await sadCard.locator('.excerpt').textContent(), sad.excerpts.ko || sad.excerpt);
  await page.goto(origin + '/archive.html');
  await selectLanguage('ja');
  const firstDate = await page.locator('.archive-list time').first().evaluateHandle(time => time.firstChild);
  await page.locator('#post-search').fill(sad.titles.ja);
  assert(await firstDate.evaluate(node => node.isConnected), 'Filtering does not rerender every localized date');
  await firstDate.dispose();
  assert.equal(await page.locator('.archive-list li:visible').count(), 1, 'Archive searches translated titles');
  assert.equal(await page.locator('.archive-list li:visible a').textContent(), sad.titles.ja);
  assert.equal(await page.locator('#post-count').textContent(), '1件の記事');
  await selectLanguage('en');
  assert.equal(await page.locator('#post-count').textContent(), '1 post');
  assert.equal(await page.locator('.archive-list li:visible a').getAttribute('href'), sad.url, 'Language switch keeps translated search results');
  await selectLanguage('ja');
  for (const post of posts.filter(post => post.languages.length > 1)) {
    await page.goto(origin + post.url);
    assert.equal(await page.locator('article [data-language], article .language-switcher').count(), 0, 'Article must use only the global header language selector');
    for (const language of [...post.languages, post.defaultLang]) {
      await selectLanguage(language);
      await expectLanguage(language);
      assert.equal(await page.locator('.main__title h1').textContent(), post.titles[language] || post.title);
      assert.equal(await page.title(), (post.titles[language] || post.title) + " - Hyunsung Lee's Blog");
      assert.equal(await page.locator('.post-translation:visible').count(), 1);
      assert.equal(await page.locator('.post-translation:visible').getAttribute('data-lang'), language);
      assert(await page.evaluate(() => {
        const active = document.querySelector('.post-translation:not([hidden])');
        const headings = new Set([...active.querySelectorAll('h1[id], h2[id], h3[id], h4[id], h5[id], h6[id]')].map(heading => heading.id));
        return [...document.querySelectorAll('.js-page-aside li')].every(item => {
          const link = item.querySelector('a[href^="#"]');
          return !link || item.hidden === !headings.has(decodeURIComponent(link.getAttribute('href').slice(1)));
        });
      }), `Contents must follow global locale: ${post.url} (${language})`);
    }
  }
  const codePost = posts.find(post => /<pre class="shiki[^]*?<span style="color:/.test(post.html));
  assert(codePost, 'A published code article is required for theme verification');
  await page.goto(origin + codePost.url);
  const codeColors = () => page.locator('pre.shiki:has(span[style])').first().evaluate(element => ({
    background: getComputedStyle(element).backgroundColor,
    token: getComputedStyle(element.querySelector('span[style]')).color,
  }));
  const lightCode = await codeColors();
  await toggleTheme('dark');
  const darkCode = await codeColors();
  assert.notEqual(lightCode.background, darkCode.background, 'Code block background adapts to dark mode');
  assert.notEqual(lightCode.token, darkCode.token, 'Syntax highlighting adapts to dark mode');
  await page.screenshot({ path: path.join(screenshots, 'code-dark.png'), fullPage: true });
  await toggleTheme('light');
  await page.goto(origin + sad.url);
  await selectLanguage('ko');
  await page.reload();
  assert.equal(await page.locator('.main__title h1').textContent(), sad.title, 'Language persists after refresh');
  await page.screenshot({ path: path.join(screenshots, 'article.png'), fullPage: true });
  await page.setViewportSize({ width: 320, height: 750 });
  for (const article of ['neuralsort', 'on-cogswell-reg']) {
    const post = posts.find(post => post.id.endsWith(`-${article}.md`));
    assert(post, `Missing long inline math fixture: ${article}`);
    await page.goto(origin + post.url);
    await page.evaluate(() => document.fonts.ready);
    await noOverflow(article);
  }
  await page.goto(origin + '/archive.html');
  await page.locator('#menu-btn').click();
  await page.locator('#menu-items a[href$="#tags"]').click();
  assert.equal(new URL(page.url()).hash, '#tags');
  assert.equal(await page.locator('#menu-btn').getAttribute('aria-expanded'), 'false', 'Same-page navigation closes mobile menu');
  for (const width of [320, 640, 768]) {
    await page.setViewportSize({ width, height: 750 });
    for (const language of ['ko', 'ja', 'zh', 'en']) {
      await selectLanguage(language);
      await page.evaluate(() => document.fonts.ready);
      const aligned = await page.evaluate(() => {
        const title = document.querySelector('.site-title').getBoundingClientRect();
        const actions = document.querySelector('.header-actions').getBoundingClientRect();
        return actions.top < title.bottom && actions.bottom > title.top;
      });
      assert(aligned, `Header actions wrap at ${width}px in ${language}`);
    }
  }
  await page.setViewportSize({ width: 390, height: 844 });
  for (const [url, label] of [['/', 'Home'], [sad.url, 'Article'], ['/archive.html', 'Archive']]) {
    await page.goto(origin + url);
    for (const language of ['ko', 'ja', 'zh', 'en']) {
      await selectLanguage(language);
      await noOverflow(`${label} in ${language}`);
      if (await page.locator('#menu-btn').getAttribute('aria-expanded') === 'true') await page.locator('#menu-btn').press('Escape');
      await noOverflow(`${label} in ${language} with closed menu`);
    }
    const menu = page.locator('#menu-btn');
    assert(await menu.isVisible(), 'Mobile menu toggle should be visible');
    assert.equal(await menu.getAttribute('aria-controls'), 'menu-items');
    assert.equal(await menu.getAttribute('aria-expanded'), 'false');
    assert(!(await page.locator('#menu-items').isVisible()), 'Mobile navigation starts collapsed');
    await menu.focus();
    await menu.press('Enter');
    assert.equal(await menu.getAttribute('aria-expanded'), 'true');
    assert(await page.locator('#menu-items').isVisible(), 'Keyboard opens mobile navigation');
    await noOverflow(`${label} with open menu`);
    await menu.press('Escape');
    assert.equal(await menu.getAttribute('aria-expanded'), 'false');
    assert(!(await page.locator('#menu-items').isVisible()), 'Escape closes mobile navigation');
    await page.screenshot({ path: path.join(screenshots, `${label.toLowerCase()}-mobile.png`), fullPage: true });
  }
  await page.locator('#menu-btn').click();
  await page.locator('#menu-items a[href="/about.html"]').click();
  assert(page.url().endsWith('/about.html'), 'Mobile navigation reaches its destination');
  assert.equal(await page.locator('#menu-btn').getAttribute('aria-expanded'), 'false', 'Navigation resets mobile menu');
  await page.goto(origin + sad.url);
  await page.screenshot({ path: path.join(screenshots, 'mobile.png'), fullPage: true });
  await page.goto(origin + '/archive.html?tag=Thoughts');
  assert((await page.locator('.archive-list li:visible').count()) > 0);
  await page.locator('#post-search').fill('NO-SUCH-POST-183771');
  assert.equal(await page.locator('.archive-list li:visible').count(), 0);
  assert(await page.locator('#empty-results').isVisible());
  await page.locator('#post-search').fill('');
  await page.locator('[data-tag=""]').click();
  assert.equal(await page.locator('.archive-list li:visible').count(), posts.length);
  await page.goto(origin + '/temp.html');
  assert.equal(await page.locator('#method-picker').count(), 1);

  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto(origin + '/gpu-bible/chapters/ch03.html');
  const diagram = page.locator('figure#ch02-fig01');
  await diagram.scrollIntoViewIfNeeded();
  const expectFrame = index => diagram.locator('.diagram-controls span span')
    .filter({ hasText: index + ' / 3' }).waitFor({ state: 'visible', timeout: 5000 });
  await expectFrame(1);
  await diagram.getByRole('button', { name: 'Previous frame' }).click();
  await expectFrame(3);
  await diagram.getByRole('button', { name: 'Next frame' }).click();
  await expectFrame(1);
  await diagram.getByRole('button', { name: 'Play', exact: true }).click();
  await expectFrame(2);
  await diagram.getByRole('button', { name: 'Pause' }).click();
  await diagram.getByRole('button', { name: 'Zoom in' }).click();
  assert(await diagram.locator('.diagram').evaluate(el => el.scrollWidth > el.clientWidth));
  await diagram.getByRole('button', { name: 'Fit width' }).click();
  assert(await diagram.locator('.diagram').evaluate(el => el.scrollWidth === el.clientWidth));
  await diagram.screenshot({ path: path.join(screenshots, 'book-mobile.png') });
  await page.goto(origin + '/gpu-bible/visuals.html');
  const search = page.getByRole('searchbox', { name: 'Search examples' });
  await search.fill('larger score');
  await page.getByRole('combobox', { name: 'Chapter' }).selectOption('11');
  const result = page.locator('.visual-card:visible');
  assert.equal(await result.count(), 1);
  await result.click();
  await page.waitForURL('**/chapters/ch11.html#c11-rescale');
  const example = page.locator('#c11-rescale.ready');
  await example.getByRole('button', { name: /Divide/ }).click();
  assert.match(await example.locator('svg').textContent(), /0\.49894/);
  const score = example.getByRole('slider');
  await score.press('Home');
  assert.equal(await score.inputValue(), '1');
  await example.getByRole('button', { name: 'Zoom in' }).click();
  await example.getByRole('button', { name: 'Reset' }).click();
  assert.equal(await score.inputValue(), '5');
  assert.equal(await example.locator('.visual-large').count(), 0);
  const reference = page.locator('.visual-reference').filter({ has: page.locator('#ch09-fig02') });
  await reference.locator('summary').click();
  assert(await reference.locator('.diagram').isVisible());
  await page.goto(origin + '/gpu-bible-ko/chapters/ch02.html#ch05:complement');
  assert.equal(await page.locator('html').getAttribute('lang'), 'ko');
  assert.match(await page.locator('[id="ch05:complement"] h2').innerText(), /Complement와 tile/);
  assert.match(await page.locator('[id="ch05:divide"] h2').innerText(), /Logical divide와 logical product/);
  await page.goto(origin + '/gpu-bible-ko/visuals.html');
  await page.getByRole('searchbox', { name: '예제 검색' }).fill('더 큰 score');
  await page.getByRole('combobox', { name: '장 선택' }).selectOption('11');
  await page.locator('.visual-card:visible[href$="#c11-rescale"]').click();
  await page.waitForURL('**/gpu-bible-ko/chapters/ch11.html#c11-rescale');
  await example.getByRole('button', { name: '나누기' }).click();
  assert.match(await example.locator('svg').textContent(), /0\.49894/);
  assert.deepEqual(errors, [], 'Browser runtime errors');
  console.log(`Browser verified: ${posts.filter(post => post.languages.length > 1).length} multilingual articles, title/body/persistence, global locale + translated cards/archive/search + source fallback, pagination, archive, light/dark persistence + code colors + prose contrast, keyboard mobile menu + overflow, private-path 404s, book playback and zoom. Screenshots: ${screenshots}`);
} finally {
  await browser?.close();
  await new Promise(resolve => server.close(resolve));
}
