GPUFigures.add({
  id:'c01-copy-unroll',
  title:'Unrolling을 더 늘려도 효과가 없는 시점은 언제일까?',
  printCaption:'CuTe Python에서 K를 4에서 8로 늘리면 작은 grid의 대역폭은 1,465 GB/s 늘고 큰 grid에서는 492 GB/s 줄어든다. 복사하는 배열은 같다.',
  controls:[{label:'Kernel',options:['CuTe Python','C++'],initial:0}],
  height:322,
  render([lang],{text,line,rect,dot,C}){
    const data=[[[1265,2050,3232,4697,5655],[4029,5227,6257,5765,5846]],
      [[1273,2024,3260,3602,3995],[4101,5304,6446,6143,6040]]][lang];
    const x=i=>89+127*i,y=b=>252-b*0.03;
    let svg=text(14,17,'GB/s',19,C.ink,'start',600);
    for(let b=0;b<=6000;b+=2000){
      svg+=text(63,y(b),b,17,C.muted,'end')+line(72,y(b),616,y(b),C.rule);
    }
    for(let i=0;i<5;i++)svg+=text(x(i),273,'K = '+(1<<i),18,C.ink);
    data.forEach((series,j)=>{
      const ink=j?C.blue:C.teal;
      const legend=159+j*241;
      svg+=line(legend,17,legend+34,17,ink,3,j?'':'6 4')
        +text(legend+45,17,'148 × '+(j?8:2)+' CTAs',19,ink,'start',600);
      series.forEach((v,i)=>{
        if(i)svg+=line(x(i-1),y(series[i-1]),x(i),y(v),ink,3,j?'':'6 4');
        svg+=dot(x(i),y(v),5,ink,C.paper,1.5)
          +rect(x(i)-23,y(v)+(j?-30:7),46,22,C.paper)
          +text(x(i),y(v)+(j?-19:18),v,18,ink,'middle',600);
      });
    });
    svg+=text(320,305,'B300   ·   읽기와 쓰기 합계 2 GiB',18,C.muted);
    return {svg,note:'K를 두 배로 늘릴 때마다 독립적으로 실행할 수 있는 load가 늘어난다. 이 실험에서 작은 grid는 K = 16, 큰 grid는 K = 4에서 가장 빠르다.'};
  }
});
