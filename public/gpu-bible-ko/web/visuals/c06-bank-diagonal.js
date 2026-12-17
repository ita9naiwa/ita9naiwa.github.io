GPUFigures.add({
  id: 'c06-bank-diagonal',
  title: 'Tile 한 열을 읽을 때 쓰이는 bank는 1개일까, 32개일까?',
  printCaption: '숫자는 shared memory의 word offset이다. Stride가 32이면 읽기 네 번이 모두 bank 0으로 향한다. 33이면 읽을 때마다 오른쪽으로 bank 하나씩 이동한다.',
  controls: [{label: 'Lane', options: ['0','1','2','3'], initial: 2}],
  height: 336,
  render([lane], {text, rect, line, C}) {
    let svg = line(320, 5, 320, 276, C.rule);
    for (const [x, pitch, color, tint] of [[5,32,C.blue,C.sky],[332,33,C.teal,C.mint]]) {
      svg += text(x+151, 23, pitch + ' word/행', 22, color, 'middle', 700)
        + text(x+8, 59, 'Bank', 18, C.muted, 'start', 650);
      for (const [j,b] of [0,1,2,3,31].entries()) {
        const left = x + 59 + j*45 + (b===31 ? 21 : 0);
        svg += text(left+21, 59, b, 19, color, 'middle', 700);
        for (let r=0; r<4; ++r) {
          const y = 79 + r*43, n = 32*r+b;
          const hit = n === pitch*r, picked = hit && r===lane;
          svg += rect(left, y, 42, 40, picked ? C.orange : hit ? tint : C.faint,
            hit ? (picked ? C.orange : color) : C.rule, 4, hit ? 2 : 1)
            + text(left+21, y+20, n, 18, picked ? C.paper : hit ? color : C.muted, 'middle', hit ? 700 : 450);
          if (b===31) svg += text(left-12,y+16,'…',17,C.muted);
          if (b===0) svg += text(x+53,y+20,'L'+r,18,r===lane ? C.orange : C.ink,'end',650);
        }
      }
      const word = lane*pitch;
      svg += text(x+151, 275, 'Word ' + word + '  →  bank ' + word%32, 20, color, 'middle', 700);
    }
    svg += text(320, 315, '두 layout 모두 lane ' + lane + '의 읽기 위치는 tile[' + lane + ', 0]이다.', 21, C.ink, 'middle', 600);
    return {svg, note: 'L0~L3은 처음 네 lane이다. 가로띠 하나는 word 32개를 담는다. 행마다 padding 한 word를 넣으면 강조된 lane '
      + lane + '의 word offset이 ' + 32*lane + '에서 ' + 33*lane + '로 바뀐다.'};
  }
});
