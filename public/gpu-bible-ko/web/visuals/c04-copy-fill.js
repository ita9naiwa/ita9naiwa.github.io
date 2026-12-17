GPUFigures.add({
  id: 'c04-copy-fill',
  title: 'src_size는 16 B 복사를 어떻게 바꿀까?',
  printCaption: 'Shared memory에서 각 행은 16 B를 차지한다. BF16 값이 세 개 남으면 6바이트를 읽고 마지막 10바이트는 0으로 채운다.',
  controls: [{label: '두 번째 행에 남은 BF16 값의 개수', min: 0, max: 8, initial: 3}],
  height: 300,
  render([n], {text, rect, line, C}) {
    let svg = text(16, 20, '유효 입력', 19, C.muted, 'start', 600)
      + text(304, 20, 'Shared memory', 19, C.ink, 'middle', 650)
      + text(494, 20, '복사', 18, C.blue, 'middle', 650)
      + text(586, 20, '0으로 채움', 18, C.teal, 'middle', 650);
    const rows = [['8 BF16', 16], [n + ' BF16', 2*n], ['1 FP32', 4], ['없음', 0]];
    rows.forEach(([label, bytes], i) => {
      const y = 60 + 47*i;
      if (i === 1) svg += rect(8, y-22, 624, 44, C.faint, C.rule);
      svg += text(16, y, label, 20, C.ink, 'start', i === 1 ? 700 : 500);
      for (let j = 0; j < 16; ++j) {
        const x = 144 + 20*j;
        svg += rect(x, y-15, 18, 30, j < bytes ? C.blue : C.mint, 'none', 2);
        if (j >= bytes) svg += text(x+9, y, 0, 17, C.teal);
      }
      svg += text(494, y, bytes + ' B', 19, C.blue, 'middle', 650)
        + text(586, y, 16-bytes + ' B', 19, C.teal, 'middle', 650);
    });
    svg += line(16, 234, 624, 234)
      + text(320, 266, 'src_size = ' + n + ' × 2 = ' + 2*n + ' bytes', 22, C.blue, 'middle', 650, true);
    return {svg, note: '한 칸은 1바이트다. 두 번째 복사가 원본에서 읽는 양은 ' + 2*n +
      ' B다. 대상 범위는 여전히 16 B이고 두 주소 모두 16 B에 정렬해야 한다.'};
  }
});
