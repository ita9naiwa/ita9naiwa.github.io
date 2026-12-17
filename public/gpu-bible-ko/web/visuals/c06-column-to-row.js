GPUFigures.add({
  id: 'c06-column-to-row',
  title: '열을 행으로 바꾸기',
  printCaption: '첫 번째 단계에서 lane 0~3이 열 0의 첫 네 원소를 행 0으로 복사한다. Lane 2는 tile[2, 0]의 값 17을 gOut[0, 2]로 옮긴다.',
  controls: [{label: 'Lane', options: ['0','1','2','3'], initial: 2}],
  height: 374,
  render([lane], {text, rect, path, arrow, C}) {
    const values = ['a','b','17','d'];
    let svg = text(15, 22, 'Shared memory', 22, C.blue, 'start', 700)
      + text(15, 51, 'tile의 열 0', 20, C.ink, 'start')
      + text(602, 22, 'Global memory', 22, C.teal, 'end', 700)
      + text(602, 51, 'gOut의 행 0', 20, C.ink, 'end');
    for (let i = 0; i < 4; ++i) {
      const on = i === lane, ink = on ? C.orange : C.muted;
      const y = 131 + 49*i, x = 324 + 79*i;
      const weight = on ? 750 : 500;
      // The height of a read becomes the horizontal position of its store.
      svg += text(68, y, 'row ' + i, 18, ink, 'end', weight)
        + rect(78, y - 22, 68, 44, on ? C.sand : C.sky, on ? ink : C.rule, 5, on ? 2.4 : 1)
        + text(112, y, values[i], 24, on ? ink : C.blue, 'middle', 700)
        + text(x, 82, 'col ' + i, 18, ink, 'middle', weight)
        + rect(x - 37, 96, 74, 41, on ? C.sand : C.mint, on ? ink : C.rule, 5, on ? 2.4 : 1)
        + text(x, 116, values[i], 24, on ? ink : C.teal, 'middle', 700);
      const ty = y + 32, w = on ? 3.8 : 1.8;
      svg += path('M148 ' + y + ' H163 Q172 ' + y + ' 172 ' + (y+9)
        + ' V' + (ty-9) + ' Q172 ' + ty + ' 181 ' + ty
        + ' H' + (x-11) + ' Q' + x + ' ' + ty + ' ' + x + ' ' + (ty-11), on ? ink : '#879db0', w)
        + arrow(x, ty-11, x, 140, on ? ink : '#879db0', w)
        + rect(190, ty-16, 80, 32, on ? C.orange : C.paper, on ? C.orange : C.rule, 15)
        + text(230, ty, 'lane ' + i, 18, on ? C.paper : C.muted, 'middle', weight);
    }
    svg += text(237, 352, 'tile[' + lane + ', 0]', 22, C.blue, 'end', 650, true)
      + arrow(258, 352, 349, 352, C.orange, 3)
      + text(367, 352, 'gOut[0, ' + lane + ']', 22, C.teal, 'start', 650, true);
    return {svg, note: 'Lane ' + lane + '에서 값 ' + values[lane] + '을 shared memory tile의 행 ' + lane
      + '에서 출력의 열 ' + lane + '로 복사한다. Lane 4~31이 같은 행의 나머지를 채운다.'};
  }
});
