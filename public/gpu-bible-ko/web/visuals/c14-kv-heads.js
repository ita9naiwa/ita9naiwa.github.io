GPUFigures.add({
  id: 'c14-kv-heads',
  title: 'Query head가 KV를 공유하면 요청을 몇 개 담을 수 있을까?',
  printCaption: 'KV head가 여덟 개이고 요청당 8,192 token이면 80층 모델의 BF16 cache 하나에 2.5 GiB가 든다. 200 GiB에는 BF16 cache 80개 또는 FP8 cache 160개가 들어간다.',
  controls: [
    {label: 'KV head 수', options: ['1', '4', '8', '16', '32', '64'], initial: 2},
    {label: '요청당 token 수', options: ['2,048', '4,096', '8,192', '16,384', '32,768', '65,536'], initial: 2}
  ],
  height: 294,
  render([index, length], {dot, line, text, C}) {
    const heads = [1, 4, 8, 16, 32, 64][index];
    const tokens = 2048 * 2 ** length;
    const group = 64 / heads;
    const elements = 2 * heads * 128 * 80 * tokens;
    const budget = 200 * 2 ** 30;
    let svg = text(23, 19, '64 query heads', 18, C.ink, 'start', 700);
    svg += text(614, 19, group + ' per KV head', 18, C.muted, 'end', 600);
    for (let h = 0; h < heads; h++) {
      const mid = 32 + 9 * (h + 0.5) * group;
      const color = h % 2 ? C.teal : C.blue;
      for (let j = 0; j < group; j++) {
        const x = 32 + 9 * (h * group + j + 0.5);
        svg += line(x, 47, mid, 107, color, 1.2);
        svg += dot(x, 47, 3.3, color);
      }
      svg += dot(mid, 107, group === 1 ? 3.6 : 6, color);
    }
    const kind = heads === 1 ? 'MQA' : heads === 64 ? 'MHA' : 'GQA';
    svg += text(23, 133, kind + '   ·   ' + heads + ' KV head' + (heads === 1 ? '' : 's'), 18, C.blue, 'start', 700);
    svg += text(614, 133, '80 layers   ×   head dim 128', 17, C.muted, 'end');
    svg += line(23, 155, 617, 155, C.rule);
    for (const [x, label] of [[24, 'KV type'], [238, 'Token당'], [417, '요청당'], [615, '200 GiB에 수용']]) {
      svg += text(x, 179, label, 17, C.muted, x === 24 ? 'start' : 'end', 600);
    }
    for (const [bytes, y, color] of [[2, 217, C.blue], [1, 261, C.teal]]) {
      const size = elements * bytes;
      const unit = size < 2 ** 30 ? ' MiB' : ' GiB';
      const amount = size < 2 ** 30 ? size / 2 ** 20 : size / 2 ** 30;
      svg += text(24, y, bytes === 2 ? 'BF16' : 'FP8', 20, color, 'start', 700);
      svg += text(238, y, size / tokens / 1024 + ' KiB', 19, color, 'end', 600);
      svg += text(417, y, amount + unit, 19, color, 'end', 600);
      svg += text(615, y, Math.floor(budget / size).toLocaleString('en-US'), 23, color, 'end', 700);
    }
    return {svg, note: '각 KV head는 layer마다 token별 key 하나와 value 하나를 저장한다. Cache 예산 200 GiB에서 가중치, page padding, scale metadata는 제외했다.'};
  }
});
