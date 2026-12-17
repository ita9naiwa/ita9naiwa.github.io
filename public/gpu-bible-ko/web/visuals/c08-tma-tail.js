GPUFigures.add({
  id: 'c08-tma-tail',
  title: 'TMA box의 가장자리에서 shared memory에는 무엇이 들어갈까?',
  printCaption: 'K = 4100일 때 padding을 넣은 BF16 pitch는 8208 B다. 마지막 TMA box의 각 행에는 데이터 값 4개와 padding 위치를 포함해 0이 60개 들어간다.',
  controls: [
    {label: '논리적 너비 K', min: 4097, max: 4160, initial: 4100},
    {label: 'BF16 행 pitch', options: ['빈틈없이', '8의 배수'], initial: 1}
  ],
  height: 322,
  render([k, pad], {rect, text, arrow, line, C}) {
    const pitch = pad ? Math.ceil(k / 8) * 8 : k;
    const bytes = 2 * pitch, valid = bytes % 16 === 0;
    const tail = k - 4096, zeros = 64 - tail;
    let svg = text(320, 18, '논리적 K = ' + k + '   ·   Pitch = ' + pitch + ' × 2 B = ' + bytes + ' B', 20, C.ink, 'middle', 600);
    svg += text(320, 46, valid ? '마지막 box의 한 행 · 열 4096~4159' : 'Pitch를 16으로 나눈 나머지 ' + bytes % 16 + ' B', 17, valid ? C.muted : C.red);
    // Each cell is one column of the same row. Gaps mark groups of eight.
    const x = i => 20 + 9 * i + 3 * Math.floor(i / 8);
    svg += text(20, 83, '원본 행', 18, C.ink, 'start', 600);
    svg += text(620, 83, tail + ' data   ·   ' + (pitch - k) + ' pad   ·   ' + (4160 - pitch) + '개는 pitch 밖', 17, C.ink, 'end');
    for (let i = 0; i < 64; i++) {
      const real = i < tail, padding = !real && 4096 + i < pitch;
      svg += rect(x(i), 101, 8, 30, real ? C.teal : padding ? C.sand : C.faint, padding ? C.orange : 'none', 1);
      if (padding) svg += line(x(i) + 1, 128, x(i) + 7, 104, C.orange, 1.3);
      if (valid) svg += rect(x(i), 207, 8, 30, real ? C.teal : C.sky, 'none', 1);
    }
    if (valid) {
      svg += arrow(31, 144, 31, 192, C.blue, 3);
      svg += text(51, 166, 'TMA', 17, C.blue, 'start', 600);
      svg += text(620, 166, zeros ? '열 번호가 K 미만인 값만 읽는다' : '64개 열이 모두 범위 안이다', 17, C.muted, 'end');
      svg += text(20, 260, 'Shared memory', 18, C.ink, 'start', 600);
      svg += text(620, 260, tail + '개 복사   ·   ' + zeros + '개는 0으로 채움', 18, C.blue, 'end', 600);
      svg += text(320, 302, 'Box 전체 · 128행 × 64열 × 2 B = 16,384 B', 18, C.ink, 'middle', 600);
    } else {
      svg += rect(20, 166, 600, 89, C.rose, C.red);
      svg += text(320, 192, '잘못된 행 pitch', 21, C.red, 'middle', 600);
      svg += text(320, 229, 'TMA 전송 없음', 17, C.red);
      svg += text(320, 302, '다음 정렬 pitch = ' + (Math.ceil(k / 8) * 8) + '개 원소', 18, C.ink, 'middle', 600);
    }
    const note = !valid
      ? 'Tensor map이 stride 검사를 통과하지 못한다. 행마다 ' + (8 - (k % 8)) + '개 BF16 ' + (k % 8 === 7 ? '원소' : '원소') + '만큼 padding을 추가하자. 논리적 너비는 그대로 K = ' + k + '이다.'
      : '한 묶음이 한 행의 여덟 열을 나타낸다. ' + (zeros
        ? 'TMA가 초록색 값을 복사하고 파란 칸을 0으로 채운다. 빗금 친 padding과 pitch 바깥의 열은 모두 건너뛴다.'
        : '64개 값이 모두 메모리에서 온다. K를 줄여 오른쪽 끝에 0이 채워지는 과정을 보자.');
    return {svg, note};
  }
});
