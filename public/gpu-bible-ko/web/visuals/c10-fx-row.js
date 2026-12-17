GPUFigures.add({
  id: 'c10-fx-row',
  title: 'h에서 출발한 두 경로는 어디서 만날까?',
  printCaption: '위쪽 경로는 행 전체에 쓸 scale 하나를 구한다. 곱셈에는 이 scale과 h의 원래 원소가 모두 필요하다. 가중치를 곱하기 직전에 graph break가 생기면 n을 메모리에 써야 한다.',
  controls: [{label:'Capture',options:['Graph 하나','가중치 적용 전 분리'],initial:0}],
  height: 253,
  render([split], {text, rect, arrow, block, line, dot, C}) {
    let svg = text(11,131,'x, r',19,C.ink,'start',650)+arrow(47,131,68,131)
      +block(70,111,107,40,'h = x + r',C.sky,C.blue,20)
      +line(124,111,124,47,C.teal,2.5)
      +arrow(124,47,165,47,C.teal,2.5)
      +arrow(177,131,361,131,C.blue,2.5)
      +text(262,110,'각 열의 h',18,C.blue,'middle',600);
    ['pow(2)','mean','add(eps)','rsqrt'].forEach((op,i)=>{
      const x=167+119*i;
      svg+=block(x,27,96,40,op,C.mint,C.teal,19);
      if(i<3) svg+=arrow(x+96,47,x+117,47,C.teal);
    });
    svg+=line(572,67,572,131,C.teal,2.5)+arrow(572,131,454,131,C.teal,2.5)
      +text(511,108,'row scale',18,C.teal,'middle',600)
      +block(363,111,89,40,'mul',C.lilac,C.purple,20)
      +arrow(407,151,407,210,C.purple,2.5)
      +text(388,167,'n',20,C.purple,'end',700)
      +block(363,211,126,38,'mul(w)',C.lilac,C.purple,20)
      +arrow(489,230,550,230,C.purple,2.5)
      +text(565,230,'y',22,C.purple,'middle',700);
    if(split) {
      svg+=line(10,186,629,186,C.red,2,'7 4')
        +text(15,169,'Graph 1이 n 쓰기',19,C.red,'start',600)
        +text(15,218,'Graph 2가 n 읽기',19,C.red,'start',600);
    } else {
      svg+=text(15,194,'같은 kernel이',19,C.muted,'start',500)
        +text(15,221,'즉시 n 사용 가능',19,C.muted,'start',500);
    }
    return {svg,note:split ? '8,192 × 8,192 BF16 원소의 n을 쓰고 읽으면 총 256 MiB를 전송한다.' : 'FX graph가 하나면 fusion이 가능하다. 그래도 생성된 kernel이 reduction 후에 h를 다시 읽을 수 있다.'};
  }
});
