GPUFigures.add({
  id: 'c04-buffer-reuse',
  title: 'Epilogue는 언제 버퍼 0을 덮어쓸 수 있을까?',
  printCaption: 'Tile 2가 버퍼 0을 재사용하기 전에 N = 1로 read wait를 하면 엔진이 tile 0의 읽기를 마쳤음을 보장한다. Tile 1은 여전히 처리 중일 수 있다.',
  controls: [{label: '다음 tile', min: 2, max: 5, initial: 2},
    {label: 'Read wait N', options: ['0','1','2'], initial: 1}],
  height: 325,
  render([t,n], {text, block, rect, arrow, C}) {
    const target = t%2, complete = t-n;
    let svg = text(16, 20, '쓰기 전 · tile ' + t, 21, C.ink, 'start', 650)
      + text(624, 20, 'wait_group.read ' + n, 19, C.ink, 'end', 650, true);
    for (let buf = 0; buf < 2; ++buf) {
      const x = 20 + 316*buf;
      const prev = buf === target ? t-2 : t-1;
      const ready = prev < complete;
      const conflict = !ready && buf === target;
      const ink = ready ? C.teal : conflict ? C.red : C.orange;
      const fill = ready ? C.mint : conflict ? C.rose : C.sand;
      svg += text(x+142, 68, '버퍼 ' + buf, 21, C.ink, 'middle', 600)
        + rect(x, 90, 284, 84, fill, ink, 5, 1.5)
        + text(x+142, 115, 'Tile ' + prev, 23, ink, 'middle', 650)
        + text(x+142, 149, ready ? '읽기 완료' : '읽기 진행 가능', 19, ink, 'middle', 550);
      if (buf === target) {
        svg += arrow(x+142, 177, x+142, 207, ink, 3)
          + block(x, 209, 284, 40, (ready ? '쓰기 가능 · tile ' : '쓰기 위험 · tile ') + t, fill, ink, 20);
      } else {
        svg += text(x+142, 229, ready ? '겹침 없음' : '쓰기와 겹쳐 실행 가능', 19, C.muted);
      }
    }
    svg += text(320, 289, '완료가 보장된 읽기   ' + t + ' − ' + n + ' = ' + complete
      + '    ·    필요 수   ' + (t-1), 19, C.ink, 'middle', 600);
    return {svg, note: ['모든 읽기가 끝나길 기다리면 두 버퍼의 작업이 직렬화된다.',
      '발행 thread가 대기를 마치고 block이 동기화된 뒤 쓰기에 재사용할 수 있는 버퍼는 ' + target + '.',
      '두 읽기가 모두 진행 중일 수 있다. Block이 덮어쓰려는 버퍼를 엔진이 읽고 있을 수 있다.'][n]};
  }
});
