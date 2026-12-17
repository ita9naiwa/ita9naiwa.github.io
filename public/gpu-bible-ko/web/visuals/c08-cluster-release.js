GPUFigures.add({
  id: 'c08-cluster-release',
  title: '어느 CTA가 이 shared memory stage를 반환해야 할까?',
  printCaption: '4 × 2 cluster에서 CTA 2와 행 또는 열이 같은 CTA는 자신까지 다섯 개다. 각각 두 group이므로 총 열 번의 도착 중 한 번이 아직 남았다.',
  controls: [
    {label: 'Barrier 소유자', min: 0, max: 7, initial: 2},
    {label: '도착 수', min: 0, max: 10, initial: 9}
  ],
  height: 298,
  render([owner, arrivals], {rect, line, text, dot, C}) {
    const x = owner % 4, y = Math.floor(owner / 4);
    const peers = []; // Each CTA in the row/column union signals twice.
    for (let i = 0; i < 8; i++) {
      if (i % 4 === x || Math.floor(i / 4) === y) peers.push(i);
    }
    let svg = text(216, 19, '4 × 2 cluster  ·  CTA당 consumer group 2개', 18, C.ink, 'middle', 600);
    const legend = [[C.blue, '소유자'], [C.teal, '행'], [C.purple, '열'], [C.muted, '기타']];
    legend.forEach(([color, name], i) => {
      svg += dot(28 + 101 * i, 50, 5, color) + text(40 + 101 * i, 50, name, 16, color, 'start', 600);
    });
    for (let i = 0; i < 8; i++) {
      const left = 13 + 103 * (i % 4), top = 74 + 85 * Math.floor(i / 4);
      const index = peers.indexOf(i);
      const type = i === owner ? 0 : index < 0 ? 3 : i % 4 === x ? 2 : 1;
      const color = legend[type][0];
      svg += rect(left, top, 95, 76, [C.sky, C.mint, C.lilac, C.faint][type], i === owner ? C.blue : 'none', 6, 2);
      svg += text(left + 47, top + 21, 'CTA ' + i, 17, color, 'middle', 650);
      if (index === -1) {
        svg += text(left + 47, top + 51, '—', 19, C.muted);
      } else {
        for (let wg = 0; wg < 2; wg++) {
          const cx = left + 30 + 35 * wg;
          const arrived = 2 * index + wg < arrivals;
          svg += dot(cx, top + 51, 13, arrived ? color : C.paper, color, 1.5);
          svg += text(cx, top + 51, wg, 15, arrived ? C.paper : color, 'middle', 650);
        }
      }
    }
    const pending = 10 - arrivals;
    svg += line(437, 13, 437, 241, C.rule);
    svg += text(539, 27, 'CTA ' + owner + ' · empty', 19, C.ink, 'middle', 600);
    for (let i = 0; i < 10; i++) {
      const a = 2 * Math.PI * i / 10;
      svg += dot(539 + Math.sin(a) * 69, 130 - Math.cos(a) * 69, 10, i < arrivals ? C.teal : C.paper, i < arrivals ? C.teal : C.orange, 2);
    }
    svg += text(539, 119, pending, 34, pending ? C.orange : C.teal, 'middle', 700);
    svg += text(539, 148, '남음', 16, C.ink);
    svg += text(539, 232, pending ? '대기' : '반환 완료', 20, pending ? C.orange : C.teal, 'middle', 700);
    svg += text(320, 274, '(행 4 + 열 2 − 소유자 1) × 2 group = 도착 10회', 19, C.ink, 'middle', 600);
    const note = pending
      ? '채운 원은 신호를 보낸 group이다. 다음 차례는 group ' + (arrivals % 2) + ', 소속은 CTA ' + peers[Math.floor(arrivals / 2)] + '이다. 대각선의 CTA는 신호를 보내지 않는다.'
      : '소유자가 도착 신호 10개를 모두 받았다. 소유자는 두 집합에 모두 속하지만 로컬 group 두 개는 한 번씩만 센다.';
    return {svg, note};
  }
});
