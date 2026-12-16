import { readFile } from 'node:fs/promises';
import { parse, renderSync } from 'ultrahtml';
import { querySelector, querySelectorAll } from 'ultrahtml/selector';
import { decodeHTML, escapeAttribute } from 'entities';

const bookName = 'Modern GPU Programming';
const base = '/gpu-bible/';

function plain(html) {
  return decodeHTML(html.replace(/<[^>]+>/g, '')).replace(/\s+/g, ' ').trim();
}

// Use the current contents, since syncs also retain old redirects and embedded labs.
export async function bookPages() {
  const index = parse(await readFile('public/gpu-bible/index.html', 'utf8'));
  const pages = new Map([
    ['index.html', 'Learn GPU programming with CuTe Python on NVIDIA Blackwell B300. Write and profile kernels, optimize GEMM, and explore FlashAttention with interactive examples.'],
    ['visuals.html', 'Explore GPU memory access, CuTe layouts, Tensor Cores and attention with interactive diagrams and simulators linked to the relevant chapters.'],
  ]);
  for (const [row, link, summary] of [
    ['.part-block', '.part-block-title', '.part-block-lead'],
    ['.map-chapter', '.map-ch-link', '.map-ch-summary'],
  ]) {
    for (const entry of querySelectorAll(index, row)) {
      const file = querySelector(entry, link)?.attributes.href;
      if (!file) continue; // The appendices have a heading without a part page.
      pages.set(file, plain(renderSync(querySelector(entry, summary))));
    }
  }
  return pages;
}

export function bookPath(file) {
  return file === 'index.html' ? base : base + file;
}

export function bookMetadata(file, html, summary, site) {
  const url = new URL(bookPath(file), site).href;
  const title = plain(html.match(/<title>(.*?)<\/title>/s)[1]);
  const chapter = file.startsWith('chapters/');
  const subtitle = chapter && html.match(/<\/h1>\s*<p><em>(.*?)<\/em>/s)?.[1];
  const description = subtitle ? plain(subtitle).replace(/([^.!?])$/, '$1.') + ' ' + summary : summary;
  const book = { '@type': 'Book', name: bookName, url: new URL(base, site).href };
  const data = {
    '@context': 'https://schema.org',
    ...(file === 'index.html' ? book : {
      '@type': chapter ? 'Chapter' : 'WebPage',
      name: title.split(' | ')[0], url, isPartOf: book,
    }),
    inLanguage: 'en', description,
  };
  return `<link rel="canonical" href="${url}">
<meta name="description" content="${escapeAttribute(description)}">
<meta property="og:title" content="${escapeAttribute(title)}">
<meta property="og:description" content="${escapeAttribute(description)}">
<meta property="og:url" content="${url}">
<meta property="og:type" content="${chapter ? 'article' : 'website'}">
<script type="application/ld+json">${JSON.stringify(data).replaceAll('<', '\\u003c')}</script>
`;
}
