GPUFigures.add({
  id: 'c10-bucket-waste',
  title: 'Bucket마다 padding이 얼마나 추가될까?',
  printCaption: '길이가 1~2,048일 때 간격을 512로 두면 padding이 24.9% 추가된다. 범위를 거의 균등하게 여섯 개로 나누면 overhead가 16.6%로 줄어든다. 짧은 요청이 많을 때는 짧은 쪽 bucket의 폭을 훨씬 좁게 잡는 편이 유리하다.',
  controls: [
    {label:'요청 길이',options:['균등 분포','짧은 요청'],initial:0},
    {label:'Bucket 구분',options:['간격 512','64부터 2의 거듭제곱','최소 padding'],initial:0}
  ],
  height: 352,
  render([short,plan], {text,rect,line,C}) {
    const bounds = [[512,1024,1536,2048],[64,128,256,512,1024,2048],
      short ? [2,10,40,146,512,2048] : [341,682,1023,1364,1706,2048]][plan];
    const buckets = bounds.map(size=>({size,real:0,padding:0,count:0}));
    let real=0, padding=0;
    for (let k=1;k<=2048;k++) {
      const n=short ? Math.floor(2048/k) : k;
      const b=buckets.find(b=>b.size>=n);
      b.count++;
      b.real+=n;
      b.padding+=b.size-n;
      real+=n;
      padding+=b.size-n;
    }
    const px=336/Math.max(...buckets.map(b=>b.real+b.padding));
    let svg=text(17,23,'Bucket',18,C.ink,'start',600)
      +text(156,23,'호출 수',18,C.ink,'end',600)
      +text(193,23,'유효 token',18,C.teal,'start',600)
      +text(509,23,'Padding',18,C.orange,'end',600)
      +text(625,23,'추가분',18,C.orange,'end',600);
    buckets.forEach((b,i)=>{
      const y=53+39*i;
      svg+=text(79,y,b.size,19,C.ink,'end',600)
        +text(156,y,b.count,18,C.muted,'end')
        +rect(173,y-12,b.real*px,24,C.teal,'none',0)
        +rect(173+b.real*px,y-12,b.padding*px,24,C.orange,'none',0)
        +text(625,y,b.padding.toLocaleString('en-US'),18,C.orange,'end',600);
    });

    if(buckets.length===4) svg+=text(320,231,'각 막대는 한 bucket의 전체 위치 수다.',19,C.muted);
    svg+=line(17,273,624,273,C.rule)
      +text(320,297,real.toLocaleString('en-US')+'개 유효 token  +  '+padding.toLocaleString('en-US')+'개 padding token',20,C.ink,'middle',600)
      +text(320,331,'Overhead  =  '+(100*padding/real).toFixed(1)+'%',22,C.orange,'middle',700);
    return {svg,note:'막대 길이는 요청 수와 bucket 크기의 곱에 비례한다. 가장 긴 막대를 기준으로 축척을 정했다. Overhead는 전체 padding을 유효 token 수로 나눈 값이다.'};
  }
});
