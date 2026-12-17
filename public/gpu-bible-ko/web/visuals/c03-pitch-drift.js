GPUFigures.add({
  id: 'c03-pitch-drift',
  title: '왜 두 번째 행에서 sector가 하나 더 필요할까?',
  printCaption: '행마다 FP32 픽셀 1,001개를 빈틈없이 저장했다. 행 1~7의 주황색 띠를 따라가 보자. 행이 바뀔 때마다 첫 warp가 다섯 번째 sector에서 word를 하나씩 더 쓴다. 마지막 아홉 픽셀은 어느 행에서나 두 sector에 걸친다.',
  controls: [
    {label: '행 너비', min: 992, max: 1024, initial: 1001, suffix: '픽셀'},
    {label: 'Row pitch', options: ['빈틈없이', '32 B로 올림', '128 B로 올림'], initial: 0}
  ],
  height: 332,
  render([width, policy], {rect, line, text, C}) {
    const alignment = [4, 32, 128][policy];
    const pitch = Math.ceil(4 * width / alignment) * alignment;
    const full = Math.floor(width / 32);
    const tail = width % 32;
    const height = 1001;
    const requests = Math.ceil(width / 32) * height;
    const fmt = n => n.toLocaleString('en-US');
    const x = 110, sectorWidth = 73;

    let svg = text(16, 17, 'FP32  ·  ' + fmt(pitch) + ' B pitch', 18, C.ink, 'start', 600);
    svg += text(624, 17, full + '회 전체 요청 + 행당 잔여 픽셀 ' + tail + (tail === 1 ? '개' : '개'), 17, C.muted, 'end');
    svg += text(20, 52, '행', 15, C.muted);
    svg += text(72, 52, '이동량', 15, C.muted);
    svg += text(293, 52, '첫 warp  ·  한 칸은 32 B', 17, C.ink, 'middle', 600);
    svg += text(520, 52, 'Full', 16, C.muted);
    svg += text(590, 52, 'Tail', 16, C.muted);

    let sectors = 0;
    for (let r = 0; r < height; r++) {
      const shift = (r * pitch) % 32;
      const warpSectors = Math.ceil((shift + 128) / 32);
      const tailSectors = tail ? Math.ceil((shift + tail * 4) / 32) : 0;
      sectors += full * warpSectors + tailSectors;
      if (r >= 8) continue;

      const y = 79 + 26 * r;
      svg += text(20, y, r, 16, C.ink);
      svg += text(72, y, shift + ' B', 16, C.muted);
      for (let s = 0; s < 5; s++) {
        const start = x + sectorWidth * s;
        svg += rect(start, y - 9, sectorWidth - 3, 18, C.faint, C.rule, 2);
        const first = Math.max(0, shift - s * 32);
        const end = Math.min(32, shift + 128 - s * 32);
        if (end > first) {
          const scale = (sectorWidth - 3) / 32;
          svg += rect(start + first * scale, y - 9, (end - first) * scale, 18, s === 4 ? C.orange : C.blue, 'none', 1);
        }
      }
      svg += text(520, y, warpSectors, 17, shift ? C.orange : C.blue, 'middle', 600);
      svg += text(590, y, tail ? tailSectors : '–', 17, C.muted);
    }
    svg += line(16, 282, 624, 282);
    svg += text(16, 307, fmt(sectors) + ' sectors / ' + fmt(requests) + ' requests', 18, C.ink, 'start', 600);
    svg += text(624, 307, (sectors / requests).toFixed(3) + ' sectors/req', 19, C.blue, 'end', 600);

    const useful = width * height * 4;
    const percent = (100 * useful / (32 * sectors)).toFixed(2);
    const note = '1,001행 전체에서 유효 바이트 / 요청한 sector 바이트는 ' + fmt(useful) + ' / ' + fmt(32 * sectors) + ' (' +
      percent + '%). 행마다 추가한 padding은 ' + (pitch - 4 * width) + ' B다.';
    return {svg, note};
  }
});
