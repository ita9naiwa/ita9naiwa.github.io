GPUFigures.add({
  id: 'c10-residual-cache',
  title: 'Thread 0은 residual을 어디에 보관할까?',
  printCaption: 'Thread 0은 반올림한 합을 호출자용으로 저장하고 복사본을 register에 둔다. 이 값의 제곱이 행 reduction에 더해지고 두 번째 loop가 복사본을 재사용한다.',
  controls: [{label:'열',options:['0','1','2','3','4'],initial:0}],
  height: 316,
  render([j], {text, block, arrow, line, dot, C}) {
    const v = [3,4,0,0,0][j], lanes = [102,310,529];
    let svg = text(18,23,'Loop 1',19,C.ink,'start',650)
      +block(234,3,152,40,'hq = '+v,C.sky,C.blue,21)
      +line(310,43,310,56,C.ink,2)+dot(310,56,3)
      +line(lanes[0],56,lanes[2],56,C.ink,2);
    const traces = [
      ['rH_tmp['+j+']','mH[0, '+j+']','호출자',C.orange,C.sand],
      ['rH_cache[0, '+j+']','Register에 보관','',C.blue,C.sky],
      ['hf × hf = '+v*v,'local_sq','Row reduction',C.teal,C.mint]
    ];
    traces.forEach(([src,dest,label,color,fill],i)=>{
      const x=lanes[i];
      svg+=arrow(x,56,x,76,color,2)
        +block(x-94,78,188,40,src,fill,color,20);
      if(i===1) {
        svg+=arrow(x,118,x,260,color,2.5)
          +block(x-91,150,182,38,dest,C.paper,color,19);
      } else {
        svg+=arrow(x,118,x,148,color,2)
          +block(x-94,150,188,40,dest,fill,color,20)
          +text(x,213,label,19,color,'middle',650);
      }
    });
    svg+=arrow(529,231,529,260,C.teal,2.5)
      +text(18,285,'Loop 2',19,C.ink,'start',650)
      +block(132,262,492,44,'y[0, '+j+']  =  '+v+' × rstd × w['+j+']',C.faint,C.ink,21);
    return {svg,note:'Block이 각 부분합을 모아 rstd를 계산한다. 4,096열짜리 한 행이 두 tile에 걸쳐 있다. 예시의 다섯 열은 모두 tile 0의 thread 0이 맡는다.'};
  }
});
