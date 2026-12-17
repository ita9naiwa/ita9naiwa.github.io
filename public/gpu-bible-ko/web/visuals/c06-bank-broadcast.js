GPUFigures.add({
  id: 'c06-bank-broadcast',
  title: 'Shared memory의 한 bank가 동시에 처리할 수 있는 읽기 요청은?',
  printCaption: '8개 lane이 bank 0의 서로 다른 word 4개를 읽는다. 두 lane씩 한 번의 broadcast로 데이터를 받으므로 8개 lane을 모두 처리하려면 wavefront 4개가 필요하다.',
  controls: [
    {label: 'Pitch (word 단위)', options: ['1', '8', '16', '32', '33'], initial: 3},
    {label: 'Word당 lane 수', options: ['1', '2', '4', '8'], initial: 1}
  ],
  height: 341,
  render([stride, group], {rect, text, line, C}) {
    const pitch = [1, 8, 16, 32, 33][stride];
    const readers = 2 ** group;
    const words = Array.from({length: 8}, (_, l) => Math.floor(l / readers) * pitch);
    const queues = new Map();
    for (const word of words) {
      const bank = word % 32;
      if (!queues.has(bank)) queues.set(bank, new Set());
      queues.get(bank).add(word);
    }
    const degree = Math.max(...Array.from(queues.values(), q => q.size));
    let svg = text(16, 20, 'Lane', 16, C.muted, 'start');
    svg += text(16, 53, 'Word', 16, C.muted, 'start');
    for (let l = 0; l < 8; l++) {
      const x = 149 + 63 * l;
      svg += text(x, 20, l, 16, C.muted);
      const stripe = Math.floor(l / readers) % 2;
      svg += rect(x - 30, 35, 60, 36, stripe ? C.lilac : C.sky);
      svg += text(x, 53, words[l], 18, stripe ? C.purple : C.blue, 'middle', 600);
    }
    svg += line(16, 86, 624, 86);
    svg += text(16, 106, 'Bank', 16, C.muted, 'start');
    const rowHeight = 171 / 8;
    const width = 504 / queues.size;
    for (let w = 0; w < 8; w++) {
      const y = 125 + rowHeight * w;
      if (w < degree) svg += text(16, y + rowHeight / 2, 'Wavefront ' + (w + 1), 15, C.muted, 'start');
      else svg += line(117, y + rowHeight - 2, 621, y + rowHeight - 2, C.rule, 1, '2 4');
    }
    [...queues].forEach(([bank, q], col) => {
      const center = 117 + (col + 0.5) * width;
      svg += text(center, 106, bank, 17, C.ink, 'middle', 600);
      [...q].forEach((word, w) => {
        const stripe = (word / pitch) % 2;
        const y = 125 + rowHeight * w;
        svg += rect(center - width / 2 + 2, y, width - 4, rowHeight - 2, stripe ? C.lilac : C.sky, 'none', 2);
        const label = readers > 1 ? 'W' + word + ' × ' + readers : 'W' + word;
        svg += text(center, y + (rowHeight - 2) / 2, label, 16, stripe ? C.purple : C.blue, 'middle', 600);
      });
    });
    svg += line(16, 303, 624, 303);
    const distinct = 8 / readers;
    svg += text(16, 322, distinct + ' distinct word' + (distinct > 1 ? 's' : '') + ' across ' + queues.size +
      ' bank' + (queues.size > 1 ? 's' : ''), 18, C.ink, 'start', 600);
    svg += text(624, 322, degree + ' wavefront' + (degree === 1 ? '' : 's'), 18, degree === 1 ? C.teal : C.orange, 'end', 600);
    const note = (readers > 1 ? 'W0을 한 번 읽으면 lane ' + readers + '개에 전달된다. ' : '각 lane이 서로 다른 word를 요청한다. ') +
      'Bank는 병렬로 동작하므로 가장 긴 대기열이 wavefront 수를 결정한다.';
    return {svg, note};
  }
});
