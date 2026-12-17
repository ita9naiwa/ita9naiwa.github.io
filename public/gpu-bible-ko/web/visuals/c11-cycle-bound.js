GPUFigures.add({
  id: 'c11-cycle-bound',
  title: 'EX2의 작업을 덜어 내면 언제 실행 시간 하한이 낮아질까?',
  printCaption: 'Head 너비가 64이고 score tile이 128 × 128일 때 지수 연산의 ¼을 EX2 밖에서 처리하면 cycle당 결과 16개 기준으로 768 cycle이 남는다. Cycle당 32개라면 EX2에는 512 cycle이 걸리고, 행렬 곱셈에는 cycle당 7,482 FLOP 기준으로 561 cycle이 걸린다.',
  controls: [
    {label:'Head 너비',options:['64','128','256'],initial:0},
    {label:'Cycle당 EX2',options:['16','32'],initial:0},
    {label:'Cycle당 행렬 FLOP',options:['7,482','8,192'],initial:0}
  ],
  height: 306,
  render([d,r,m],{rect,text,line,C}) {
    const width=64*2**d, rate=16*2**r, mmaRate=m?8192:7482;
    const mma=4*128*128*width/mmaRate, smem=3*128*128*width/8192;
    const exp=128*128/rate, after=exp*.75;
    const beforeBound=Math.max(mma,smem,exp), finalBound=Math.max(mma,smem,after);
    const px=337/beforeBound;
    let svg=text(320,17,'SM당 cycle   ·   128 × 128 score   ·   d = '+width,20,C.ink,'middle',650);
    const labels=['MMA','SMEM 읽기','EX2로 100%','EX2로 75%'];
    [mma,smem,exp,after].forEach((n,i)=>{
      const y=62+45*i, color=[C.blue,C.teal,C.orange,C.orange][i];
      svg+=text(157,y,labels[i],19,color,'end',600)
        +rect(174,y-14,n*px,28,color,'none',2)
        +text(610,y,Math.round(n).toLocaleString('en-US'),20,color,'end',650);
    });
    const x=174+mma*px;
    svg+=line(x,41,x,219,C.ink,1.8,'5 4')
      +text(320,249,'하한   '+Math.round(beforeBound)+' → '+Math.round(finalBound)+' cycles',22,C.ink,'middle',700)
      +text(320,284,'완전히 겹친다고 가정하고 다항식 비용은 제외',19,C.muted);
    return {svg,note:'점선은 MMA 시간이다. 주황색 막대는 두 가지 대안이다. '+(finalBound<beforeBound?'지수 연산의 ¼을 다른 연산으로 구현하면 하한이 낮아진다.':'EX2 작업량만 줄여서는 하한이 바뀌지 않는다.')};
  }
});
