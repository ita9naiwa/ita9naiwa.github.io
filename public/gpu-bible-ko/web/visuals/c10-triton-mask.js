GPUFigures.add({
  id: 'c10-triton-mask',
  title: 'Triton program 하나가 다음 행까지 덮어쓸 수 있을까?',
  printCaption: 'D = 5일 때 program 1은 H의 offset 5~9를 맡는다. Store mask가 없으면 padding으로 넣은 0 세 개를 행 2의 offset 10~12에도 쓰려 한다.',
  controls: [
    {label: '행 너비 D', min: 3, max: 8, initial: 5},
    {label: 'Store mask', options: ['cols < D', '없음'], initial: 1}
  ],
  height: 331,
  render([d, missing], {rect, text, line, arrow, C}) {
    const block = 2 ** Math.ceil(Math.log2(d));
    const risk = missing ? block - d : 0;
    const left = 82, width = 540 / (2 * d);
    let svg = text(320, 19, 'Program 1  ·  BLOCK = ' + block + '  ·  H + ' + d + ' + cols', 19, C.ink, 'middle', 650);
    svg += text(68, 60, 'cols', 17, C.muted, 'end', 600);
    svg += text(68, 101, 'h', 17, C.muted, 'end', 600);
    svg += text(68, 224, 'Offset', 16, C.muted, 'end', 600);
    svg += line(352, 44, 352, 249, C.ink, 1.5, '4 3');
    for (let j = 0; j < 2 * d; j++) {
      const x = left + width * j, mid = x + width / 2;
      const valid = j < d, inBlock = j < block;
      const writes = inBlock && (valid || missing);
      const color = valid ? C.blue : writes ? C.red : C.muted;
      if (inBlock) {
        svg += text(mid, 60, j, 17, color, 'middle', 600);
        svg += rect(x + 2, 82, width - 4, 38, valid ? C.sky : C.faint);
        svg += text(mid, 101, valid ? j + 1 : 0, 19, color, 'middle', 650);
        if (writes) {
          svg += arrow(mid, 129, mid, 196, color, 2.5);
        } else {
          svg += line(mid, 129, mid, 160, C.muted, 1.5, '4 3');
          svg += line(mid - 7, 161, mid + 7, 161, C.muted, 2.5);
        }
      }
      svg += rect(x + 2, 202, width - 4, 44, writes ? color : C.faint, 'none', 3);
      svg += text(mid, 224, d + j, 17, writes ? C.paper : C.muted, 'middle', 600);
    }
    svg += text(217, 268, 'H의 행 1  ·  담당', 18, C.blue, 'middle', 650);
    svg += text(487, 268, 'H의 행 2  ·  이웃', 18, risk ? C.red : C.muted, 'middle', 650);
    svg += text(320, 309, risk ? risk + (risk === 1 ? '개 store가' : '개 store가') + ' 행 경계를 넘는다' : '모든 store가 행 1 안에 머문다', 20, risk ? C.red : C.teal, 'middle', 650);
    const note = risk
      ? 'Masked load가 끝부분을 0으로 채운다. Store mask가 없으면 그 0을 쓰면서 program 2와 충돌할 수 있다. 해당 H offset은 ' + (2 * d) + '이다.'
      : d === block ? 'Block과 행의 크기가 정확히 맞는다. 너비가 2의 거듭제곱이 아니면 padding이 생긴다.'
        : '같은 조건으로 양쪽을 모두 보호한다. 끝부분은 load할 때 0을 받고 store를 발행하지 않으므로 행 2는 program 2만 쓴다.';
    return {svg, note};
  }
});
