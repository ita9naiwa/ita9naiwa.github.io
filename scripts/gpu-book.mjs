import { readFile } from 'node:fs/promises';
import { parse, renderSync } from 'ultrahtml';
import { querySelector, querySelectorAll } from 'ultrahtml/selector';
import { decodeHTML, escapeAttribute } from 'entities';

const bookName = 'Modern GPU Programming';
export const editions = { en: 'gpu-bible', ko: 'gpu-bible-ko' };

function plain(html) {
  return decodeHTML(html.replace(/<[^>]+>/g, '')).replace(/\s+/g, ' ').trim();
}

// Use the current contents, since syncs also retain old redirects and embedded labs.
export async function bookPages(lang = 'en') {
  const index = parse(await readFile(`public/${editions[lang]}/index.html`, 'utf8'));
  const pages = new Map([
    ['index.html', lang === 'ko'
      ? 'NVIDIA Blackwell B300에서 CuTe Python으로 GPU kernel을 작성하고 측정한다. GEMM 최적화와 FlashAttention을 인터랙티브 예제로 익힌다.'
      : 'Learn GPU programming with CuTe Python on NVIDIA Blackwell B300. Write and profile kernels, optimize GEMM, and explore FlashAttention with interactive examples.'],
    ['visuals.html', lang === 'ko'
      ? 'GPU 메모리 접근, CuTe layout, Tensor Core, attention의 원리를 그림과 시뮬레이터로 확인하고 해당 장의 설명으로 이동한다.'
      : 'Explore GPU memory access, CuTe layouts, Tensor Cores and attention with interactive diagrams and simulators linked to the relevant chapters.'],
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

export function bookPath(file, lang = 'en') {
  const base = `/${editions[lang]}/`;
  return file === 'index.html' ? base : base + file;
}

export function bookMetadata(file, html, summary, site, lang = 'en') {
  const url = new URL(bookPath(file, lang), site).href;
  const title = plain(html.match(/<title>(.*?)<\/title>/s)[1]);
  const chapter = file.startsWith('chapters/');
  const subtitle = chapter && html.match(/<\/h1>\s*<p><em>(.*?)<\/em>/s)?.[1];
  const description = subtitle ? plain(subtitle).replace(/([^.!?])$/, '$1.') + ' ' + summary : summary;
  const book = { '@type': 'Book', name: bookName, url: new URL(bookPath('index.html', lang), site).href };
  const data = {
    '@context': 'https://schema.org',
    ...(file === 'index.html' ? book : {
      '@type': chapter ? 'Chapter' : 'WebPage',
      name: title.split(' | ')[0], url, isPartOf: book,
    }),
    inLanguage: lang, description,
  };
  const alternates = Object.keys(editions).map(language =>
    `<link rel="alternate" hreflang="${language}" href="${new URL(bookPath(file, language), site).href}">`
  ).join('\n');
  return `<link rel="canonical" href="${url}">
${alternates}
<meta name="description" content="${escapeAttribute(description)}">
<meta property="og:title" content="${escapeAttribute(title)}">
<meta property="og:description" content="${escapeAttribute(description)}">
<meta property="og:url" content="${url}">
<meta property="og:type" content="${chapter ? 'article' : 'website'}">
<script type="application/ld+json">${JSON.stringify(data).replaceAll('<', '\\u003c')}</script>
`;
}
