GPUFigures.add({
  id: 'c04-copy-drain',
  title: 'cp.async prefetch가 멈춘 뒤 마지막 tile들을 읽어도 될까?',
  printCaption: 'Stage가 네 개이고 매번 발행 전에 기다릴 때 빈 commit을 생략하면 wait_group 2 이후 여덟 tile 중 여섯 개만 완료가 보장된다.',
  controls: [
    {label: 'Pipeline 단계 수', options: ['2', '3', '4'], initial: 2},
    {label: 'Drain 방식', options: ['Commit 생략', '빈 commit', '모두 대기'], initial: 0}
  ],
  height: 340,
  render([index, policy], {rect, text, line, C}) {
    const stages = index + 2;
    const tiles = 8;
    const prefetch = stages - 1;
    const wait = stages - 2;
    const unsafe = [];
    let svg = text(16, 17, '발행 전 대기  ·  ' + prefetch + (prefetch === 1 ? '회 prologue commit' : '회 prologue commit'), 18, C.ink, 'start', 600);
    svg += text(624, 17, 'wait_group ' + wait, 18, C.blue, 'end', 600, true);
    const labels = ['Tile k', 'Commits C', 'Wait N', '준비 수'];
    labels.forEach((label, i) => {
      svg += text(16, 59 + 37 * i, label, 17, C.muted, 'start', 600);
    });

    for (let k = 0; k < tiles; k++) {
      const x = 168 + 60 * k;
      const draining = k + prefetch >= tiles;
      const commits = policy === 1 ? prefetch + k : Math.min(tiles, prefetch + k);
      const n = policy === 2 && draining ? 0 : wait;
      const ready = Math.min(tiles, commits - n);
      const safe = k < ready;
      if (!safe) unsafe.push(k);
      if (draining) svg += rect(x - 29, 40, 58, 150, C.sand, 'none', 3);
      [k, commits, n, ready].forEach((value, i) => {
        const color = i === 3 ? (safe ? C.teal : C.red) : (i === 2 ? C.blue : C.ink);
        svg += text(x, 59 + 37 * i, value, 19, color, 'middle', i === 3 ? 700 : 500);
      });
      svg += rect(x - 26, 202, 52, 34, safe ? C.mint : C.rose, safe ? C.teal : C.red);
      svg += text(x, 219, safe ? '예' : '아니요', 17, safe ? C.teal : C.red, 'middle', 600);
    }
    svg += text(16, 219, 'k 준비?', 17, C.ink, 'start', 600);
    svg += line(16, 252, 624, 252);
    svg += rect(16, 269, 21, 18, C.sand, C.orange, 2);
    svg += text(47, 278, 'Drain  ·  새로 발행할 tile 없음', 17, C.orange, 'start');
    svg += text(624, 278, 'C − N > k이면 k 읽기', 18, C.ink, 'end', 600);
    svg += text(320, 318, unsafe.length ? '완료 보장 없음 · ' + (unsafe.length === 1 ? 'tile ' : 'tile ') + unsafe.join(', ')
      : '여덟 tile 모두 완료 보장', 19, unsafe.length ? C.red : C.teal, 'middle', 600);

    const note = unsafe.length ? 'Commit 수가 8에서 멈춘다. 빈 commit으로 C를 늘리거나 drain에서 모든 그룹을 기다려 보자.'
      : wait === 0 ? 'Stage가 두 개이면 wait_group 0이 이전 commit을 모두 기다린다. 빈 그룹이 필요 없다.'
      : policy === 1 ? '여덟 복사를 이미 모두 발행했더라도 빈 commit 한 번이면 다음 wait에서 완료를 보장하는 범위가 한 tile 늘어난다.'
      : '마지막 wait_group 0은 남은 모든 복사의 완료를 보장한다. 다른 thread가 쓴 값을 읽기 전에는 여전히 CTA barrier가 필요하다.';
    return {svg, note};
  }
});
