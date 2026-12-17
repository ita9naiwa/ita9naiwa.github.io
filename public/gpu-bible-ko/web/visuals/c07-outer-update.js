GPUFigures.add({
  id: 'c07-outer-update',
  title: '이 입력 네 개로 어떤 곱 네 개를 구할까?',
  printCaption: 'k = 3에서 같은 입력 네 개로 C의 이웃한 원소 네 개에 각각 30, 42, 20, 28을 더한다.',
  controls: [
    { label: '출력 행', options: ['17', '18'], initial: 0 },
    { label: '출력 열', options: ['2', '3'], initial: 0 }
  ],
  height: 246,
  render([r,c], {text,rect,arrow,C}) {
    const a = [6,4], b = [5,7];
    let svg = text(63,36,'k = 3',23,C.ink,'middle',700);
    for (let i=0; i<2; i++) {
      const x=205+124*i, y=118+76*i;
      svg += rect(8,y-28,110,56,r===i?C.blue:C.sky)
        + text(63,y-12,'A['+(17+i)+', 3]',19,r===i?C.paper:C.blue)
        + text(63,y+13,a[i],20,r===i?C.paper:C.blue,'middle',700)
        + arrow(121,y,145,y,C.blue,2)
        + rect(x-54,4,108,56,c===i?C.teal:C.mint)
        + text(x,20,'B[3, '+(2+i)+']',19,c===i?C.paper:C.teal)
        + text(x,45,b[i],20,c===i?C.paper:C.teal,'middle',700)
        + arrow(x,63,x,86,C.teal,2);
      for (let j=0; j<2; j++) {
        const col=205+124*j, hit=r===i && c===j;
        svg += rect(col-54,y-28,108,56,hit?C.orange:r===i?C.sky:c===j?C.mint:C.faint)
          + text(col,y,a[i]*b[j],26,hit?C.paper:r===i?C.blue:c===j?C.teal:C.ink,'middle',700);
      }
    }
    svg += text(510,36,'한 번의 갱신',20,C.muted,'middle',600)
      + text(510,94,'C['+(17+r)+', '+(2+c)+']',24,C.ink,'middle',700)
      + text(510,144,a[r]+' × '+b[c]+' = '+(a[r]*b[c]),25,C.orange,'middle',700)
      + text(510,193,'누적값에 더할 항',19,C.ink);
    return {svg, note:'파란 입력은 행 전체에, 초록 입력은 열 전체에 쓰인다. 각 칸은 k = 3에서 더하는 값이다.'};
  }
});
