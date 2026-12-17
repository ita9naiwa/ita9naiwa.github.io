GPUFigures.add({
  id: 'c07-bf16-tail',
  title: '정렬된 행에 마지막 tile까지 들어갈까?',
  printCaption: 'K = 4,100이면 마지막 tile에 실제 값이 네 개 있다. 4,104까지 padding하면 16 B vector 하나가 완성된다. 4,128까지 채우면 행 안에서 vector 네 개를 모두 안전하게 읽을 수 있다.',
  controls: [{label:'K', min:4097, max:4128, initial:4100}],
  height: 308,
  render([k], {text,rect,C}) {
    const tail=k-4096, padded=Math.ceil(tail/8)*8;
    let svg=text(12,20,'열 4096~4127에 해당하는 tile',21,C.ink,'start',650)
      +text(627,20,'한 칸 = BF16 값 하나',18,C.muted,'end');
    for(let g=0;g<4;g++) {
      svg+=text(207+119*g,58,'16 B',18,C.ink,'middle',650);
    }
    for(const [y,label,n] of [[91,'Packed',tail],[162,'Vector',padded],[233,'Tile',32]]) {
      svg+=text(12,y-7,label,19,C.ink,'start',650)
        +text(12,y+16,'Stride '+(4096+n),17,C.muted,'start');
      for(let g=0;g<4;g++) {
        const x=152+119*g;
        const fits=(g+1)*8<=n;
        svg+=rect(x-3,y-15,117,30,C.paper,fits?C.rule:C.red,3,1.4);
        for(let j=0;j<8;j++) {
          const i=g*8+j;
          svg+=rect(x+14*j,y-6,12,12,i<tail?C.blue:i<n?C.teal:C.rose,'none',1);
        }
      }
      svg+=text(385,y+32,(n-tail)+'개는 0으로 채움    ·    '+(32-n)+'개는 행 밖',17,C.muted);
    }
    for(const [x,fill,label] of [[50,C.blue,'Data'],[198,C.teal,'저장된 0'],[404,C.rose,'경계 검사 필요']]) {
      svg+=rect(x,282,20,18,fill,fill===C.rose?C.red:'none',2)
        +text(x+31,291,label,18,C.ink,'start');
    }
    const mis=k%8;
    return {svg,note:'열 4096~4127이 마지막 tile이다. '+(mis?'빈틈없이 배치하면 행 1의 시작점이 16 B 경계를 '+(2*mis)+' B만큼 지난다.':'빈틈없이 배치해도 16 B 정렬이 유지된다.')+' 행을 벗어난 위치는 접근을 막고 0을 채워야 한다.'};
  }
});
