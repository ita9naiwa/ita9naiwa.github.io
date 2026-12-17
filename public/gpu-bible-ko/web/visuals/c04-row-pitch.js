GPUFigures.add({
  id: 'c04-row-pitch',
  title: '어느 행에서 16 B 복사를 시작할 수 있을까?',
  printCaption: '행마다 BF16 값이 1,004개이면 다음 행까지 2,008바이트를 이동한다. 홀수 행의 첫 16 B 복사는 항상 16 B 경계에 걸친다.',
  controls: [{label: '행당 BF16 값 수', options: ['1000','1001','1002','1004','1008'], initial: 3}],
  height: 340,
  render([index], {rect, line, text, C}) {
    const k = [1000, 1001, 1002, 1004, 1008][index], pitch = k * 2;
    const left = 148, byte = 11;
    let svg = text(16, 20, '행 시작점', 19, C.ink, 'start', 650)
      + text(324, 20, '각 행의 첫 16 B', 19, C.ink, 'middle', 650)
      + text(624, 20, 'Mod 16', 19, C.ink, 'end', 650);
    for (let r = 0; r < 4; ++r) {
      const start = r * pitch, offset = start % 16;
      const top = 54 + r*53, color = offset ? C.orange : C.teal;
      svg += text(16, top+15, start + ' B', 20, C.ink, 'start', 550)
        + rect(left, top, byte*32, 30, C.faint, 'none', 0)
        + text(624, top+15, offset + ' B', 20, color, 'end', 650);
      for (let j = 0; j < 8; ++j) {
        const x = left + byte * (offset + 2*j);
        svg += rect(x+1, top, byte*2-2, 30, color, 'none', 2);
      }
    }
    for (let i = 0; i <= 2; ++i) {
      const x = left + byte*16*i;
      svg += line(x, 42, x, 256, C.ink, 2, '4 3')
        + text(x, 273, i*16+' B', 17, C.muted);
    }
    svg += text(320, 313, 'Pitch = ' + pitch + ' B = ' + Math.floor(pitch/16) + ' × 16 B + ' + pitch%16 + ' B',
      20, C.ink, 'middle', 650);
    return {svg, note: '각 행은 첫 바이트가 속한 16 B 구간부터 표시했다. 색칠한 칸 하나가 BF16 값 하나다. ' +
      (pitch%16 ? '주황색 복사는 경계에서 벗어난 위치에서 시작한다. 16 B씩 이동해도 정렬이 계속 어긋난다.'
        : 'Pitch가 16 B의 배수이므로 모든 행이 경계에서 시작한다.')};
  }
});
