const fs = require('node:fs');
const path = require('node:path');
const MarkdownIt = require('markdown-it');
const katex = require('katex');
const texmath = require('markdown-it-texmath');

const root = path.resolve(__dirname, '..');
const origin = 'https://lomuspg.github.io';
const english = {
  url: '/blog/',
  output: 'blog/index.html',
  source: 'blog/en/reinforcement-learning-fundamentals.md',
  description: 'How reinforcement learning agents learn state values, action values, and policies.',
  language: 'en',
  legacyAnchors: [1, 6, 13, 19, 21],
};
const chinese = {
  url: '/reinforcement-learning.html',
  output: 'reinforcement-learning.html',
  source: 'reinforcement-learning-fundamentals.md',
  description: '价值函数、动作价值与策略的训练方法。',
  language: 'zh-CN',
};
const readingHeadings = [
  ['reading', 'Original Text'],
  ['vocabulary', 'Vocabulary'],
  ['connected-speech', 'Connected Speech'],
  ['read-aloud', 'Reading-marked Version'],
];
const readings = [1, 2, 3, 4, 7, 8, 10].map(day => {
  const folder = `blog/day${day}/`;
  return {
    url: `/${folder}`,
    output: `${folder}index.html`,
    source: `${folder}README.md`,
    language: 'en',
    firstSection: /^## Original Text\b/im,
    preserveUnderlines: true,
    headings: readingHeadings,
  };
});
const collections = [
  { title: 'Fundamentals', articles: [{ editions: [english, chinese] }] },
  { title: 'Daily English Reading', articles: readings.map(reading => ({ editions: [reading] })) },
];
const languageNames = { en: 'English', 'zh-CN': '中文' };

const md = new MarkdownIt().use(texmath, {
  engine: katex,
  delimiters: 'dollars',
  katexOptions: { throwOnError: true, strict: 'ignore' },
});
const escape = md.utils.escapeHtml;
const renderDisplayMath = md.renderer.rules.math_block;
md.renderer.rules.math_block = (...args) => `<div class="math-block">${renderDisplayMath(...args)}</div>\n`;
md.renderer.rules.table_open = () => '<div class="table-scroll"><table>\n';
md.renderer.rules.table_close = () => '</table></div>\n';

function prepare(post) {
  const source = fs.readFileSync(path.join(root, post.source), 'utf8').replace(/\r\n/g, '\n');
  const heading = /^# ([^\n]+)\n/.exec(source);
  if (!heading) throw new Error(`Missing article title: ${post.source}`);
  post.title = heading[1];

  const start = post.firstSection ? source.search(post.firstSection) : heading[0].length;
  if (start < 0) throw new Error(`Missing section ${post.firstSection} in ${post.source}`);
  const body = source.slice(start)
    .replace(/^```math\n([\s\S]+?)^```$/gm, (_, equation) => `$$\n${equation}$$`)
    .replace(/\$`([^`\n]+)`\$/g, (_, equation) => `$${equation}$`);
  const tokens = md.parse(body, {});
  const chapters = [];
  const ids = new Set();
  let count = 0;
  let chapter;
  let childCount = 0;
  for (const [index, token] of tokens.entries()) {
    if (token.type !== 'heading_open' || !['h2', 'h3'].includes(token.tag)) continue;
    if (post.headings && token.tag !== 'h2') continue;
    const content = tokens[index + 1];
    const headingText = content.content;
    const custom = token.tag === 'h2' ? post.headings?.[chapters.length] : undefined;
    const title = custom?.[1] ?? headingText;
    if (custom) {
      content.content = title;
      content.children = md.parseInline(title, {})[0].children;
    }

    // Keep published section anchors while letting the English subsections grow independently.
    let id = custom?.[0] ?? `section-${count + 1}`;
    if (post.legacyAnchors) {
      id = token.tag === 'h2'
        ? `section-${post.legacyAnchors[chapters.length]}`
        : `${chapter.id}-${++childCount}`;
    }
    if (ids.has(id) || id.includes('undefined')) throw new Error(`Invalid section ID ${id} in ${post.source}`);
    ids.add(id);
    token.attrSet('id', id);
    const entry = { id, title, children: [] };
    if (token.tag === 'h2') {
      chapters.push(entry);
      chapter = entry;
      childCount = 0;
    } else {
      chapter.children.push(entry);
    }
    count++;
  }

  if (post.headings && chapters.length !== post.headings.length) {
    throw new Error(`Expected ${post.headings.length} sections in ${post.source}, found ${chapters.length}`);
  }
  post.chapters = chapters;
  post.body = md.renderer.render(tokens, md.options, {});
  if (post.preserveUnderlines) {
    post.body = post.body.replace(/&lt;(\/?u)&gt;/g, '<$1>');
  }
  if (/katex-error|texerror|<pre><code class="language-math"/.test(post.body)) {
    throw new Error(`A formula did not render in ${post.source}`);
  }
}

function collectionNavigation(current) {
  return `<nav class="collection-nav" aria-label="Collections"><ul class="collection-list">${collections.map(collection => `
      <li><h2 class="collection-name">${escape(collection.title)}</h2>
        <ul>${collection.articles.map(({ editions }) => {
          const active = editions.includes(current);
          const [first] = editions;
          return `
          <li><a href="${active ? current.url : first.url}" lang="${first.language}"${active ? ' aria-current="page"' : ''}>${escape(first.title)}</a></li>`;
        }).join('')}
        </ul>
      </li>`).join('')}
    </ul></nav>`;
}

function editionNavigation(editions, current) {
  if (editions.length < 2) return '';
  const label = current.language === 'zh-CN' ? '文章语言' : 'Article language';
  return `        <nav class="article-languages" aria-label="${label}">${editions.map(edition =>
    `<a href="${edition.url}" lang="${edition.language}" hreflang="${edition.language}"${edition === current ? ' aria-current="page"' : ''}>${languageNames[edition.language]}</a>`).join('')}</nav>\n`;
}

function chapterNavigation(chapters, label) {
  const render = entries => `<ul>${entries.map(({ id, title, children }) =>
    `<li><a href="#${escape(id)}">${escape(title)}</a>${children.length ? render(children) : ''}</li>`).join('')}</ul>`;
  return `<nav class="chapter-nav" aria-label="${label}">${render(chapters)}</nav>`;
}

function page(post, editions) {
  const inChinese = post.language === 'zh-CN';
  const contents = inChinese ? '目录' : 'Contents';
  const collectionLinks = collectionNavigation(post);
  const chapterLinks = chapterNavigation(post.chapters, contents);
  const alternateLinks = editions.filter(edition => edition !== post).map(edition =>
    `  <link rel="alternate" hreflang="${edition.language}" href="${origin}${edition.url}">\n`).join('');
  const math = post.body.includes('katex');
  return `<!doctype html>
<html lang="${post.language}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="description" content="${escape(post.description ?? post.title)}">
  <title>${escape(post.title)} · ACCIO</title>
  <link rel="canonical" href="${origin}${post.url}">
${alternateLinks}  <link rel="icon" href="/assets/favicon.svg" type="image/svg+xml">
${math ? '  <link rel="stylesheet" href="/assets/katex.min.css">\n' : ''}  <link rel="stylesheet" href="/assets/blog.css?v=blog-theme">
  <script>try { if (localStorage.getItem('notes-theme') === 'dark') document.documentElement.dataset.theme = 'dark'; } catch {}</script>
  <script src="/assets/profile.js?v=20261117b" defer></script>
</head>
<body>
  <a class="skip-link" href="#notes">${inChinese ? '跳至正文' : 'Skip to article'}</a>
  <header class="blog-header">
    <div class="blog-header-inner">
      <a class="blog-brand" href="/blog/">ACCIO</a>
      <nav aria-label="Site">
        <a href="/">Home</a>
        <a href="/research/">Research</a>
        <button class="theme-toggle blog-theme-toggle" type="button" aria-label="Switch to dark theme" title="Switch to dark theme" aria-pressed="false">
          <svg class="moon-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M21 13a9 9 0 0 1-10-10 9 9 0 1 0 10 10Z"/></svg>
          <svg class="sun-icon" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5M17.5 17.5 19 19M5 19l1.5-1.5M17.5 6.5 19 5"/></svg>
        </button>
      </nav>
    </div>
  </header>
  <div class="blog-layout">
    <aside class="collection-sidebar">${collectionLinks}</aside>
    <main class="blog-main">
      <details class="mobile-collections"><summary>Collections</summary>${collectionLinks}</details>
      <article class="blog-article" id="notes" tabindex="-1">
        <h1>${escape(post.title)}</h1>
${editionNavigation(editions, post)}        <details class="mobile-chapters"><summary>${contents}</summary>${chapterLinks}</details>
${post.body.trim()}
      </article>
    </main>
    <aside class="chapter-sidebar">${chapterLinks}</aside>
  </div>
</body>
</html>
`;
}

const articles = collections.flatMap(collection => collection.articles);
const editions = articles.flatMap(article => article.editions);
editions.forEach(prepare);
for (const { editions } of articles) {
  for (const post of editions) {
    fs.writeFileSync(path.join(root, post.output), page(post, editions));
    console.log(`${post.url} (${post.chapters.length} chapters)`);
  }
}

const alias = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>${escape(english.title)} · ACCIO</title>
  <link rel="canonical" href="${origin}${english.url}">
  <script>location.replace('${english.url}' + location.search + location.hash);</script>
  <noscript><meta http-equiv="refresh" content="0;url=${english.url}"></noscript>
</head>
<body><a href="${english.url}">${escape(english.title)}</a></body>
</html>
`;
for (const file of ['blog/en/index.html', 'blog/en/reinforcement-learning.html']) {
  fs.writeFileSync(path.join(root, file), alias);
}

const routes = ['/', '/research/', ...editions.map(post => post.url)];
const sitemap = `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${routes.map(route => `  <url><loc>${origin}${route}</loc></url>`).join('\n')}
</urlset>
`;
fs.writeFileSync(path.join(root, 'sitemap.xml'), sitemap);
