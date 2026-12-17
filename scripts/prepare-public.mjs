import { bookPages, bookMetadata, editions } from './gpu-book.mjs';
import { cp, mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const root = fileURLToPath(new URL('../', import.meta.url));
const output = path.join(root, '.astro-public');

export async function preparePublic(production, site) {
  // Copy only public assets, never the repository root or draft/source folders.
  await rm(output, { recursive: true, force: true });
  await mkdir(output, { recursive: true });
  for (const entry of ['assets', 'toy-examples', 'favicon.ico', 'googleeb4726a2bd6cb6e7.html']) {
    await cp(path.join(root, entry), path.join(output, entry), {
      recursive: true,
      filter: source => !path.relative(root, source).split(path.sep).some(part => /^_?drafts?$/i.test(part) || part.startsWith('.')),
    });
  }
  for (const app of ['itascanner', 'itaview', ...Object.values(editions)]) {
    await cp(path.join(root, 'public', app), path.join(output, app), {
      recursive: true,
      filter: source => !path.basename(source).startsWith('.'),
    });
  }
  if (production) {
    const analytics = await readFile(new URL('../src/layouts/analytics.html', import.meta.url), 'utf8');
    for (const [lang, directory] of Object.entries(editions)) {
      const pages = await bookPages(lang);
      const book = path.join(output, directory);
      for (const name of await readdir(book, { recursive: true })) {
        if (!name.endsWith('.html')) continue;
        const file = path.join(book, name);
        let html = await readFile(file, 'utf8');
        if (/<meta\s+http-equiv="refresh"/i.test(html)) continue;
        if (pages.has(name)) {
          const metadata = bookMetadata(name, html, pages.get(name), site, lang);
          html = html.replace('</title>', () => '</title>\n' + metadata);
        }
        const bookScripts = analytics + '<script defer src="/gpu-bible/analytics.js"></script>';
        const tagged = html.replace(/<\/head>|<body\b/i, match => bookScripts + match);
        await writeFile(file, tagged);
      }
    }
  }
  await writeFile(path.join(output, '.nojekyll'), '');
  await writeFile(path.join(output, 'robots.txt'), 'User-agent: *\nAllow: /\nDisallow: /404.html\n\nSitemap: https://ita9naiwa.github.io/sitemap.xml\n');
}
