GPUFigures.add({
  id:'c14-prefill',
  title:'Prompt가 다음 token을 얼마나 늦출까?',
  printCaption:'80 ms짜리 prefill을 네 chunk로 나누면 출력 token 사이의 최대 간격이 90 ms에서 30 ms로 줄어든다. 두 방식 모두 총 120 ms가 걸린다.',
  controls:[{label:'Prefill chunk 수',min:2,max:4,initial:4}],
  height:304,
  render([n],{text,rect,dot,line,C}){
    const x=t=>35+t*4.75;
    let svg=rect(22,13,20,20,C.teal)+text(51,23,'D prefill',19,C.ink,'start')
      +rect(205,13,20,20,C.blue)+text(234,23,'B decode',19,C.ink,'start')
      +dot(412,23,7,C.orange)+text(429,23,'Token 준비',19,C.ink,'start');
    for(const t of [0,30,60,90,120]){
      svg+=line(x(t),82,x(t),249,C.rule,1,'4 4')
        +text(x(t),267,t,18,C.muted);
    }
    for(const [count,y] of [[1,96],[n,202]]){
      const chunk=80/count;
      svg+=text(34,y-34,count===1?'One prefill':count+' chunks',20,C.ink,'start',650)
        +text(607,y-34,'최대 간격   '+Number((chunk+10).toFixed(1))+' ms',20,C.orange,'end',600);
      let t=0;
      for(let i=0;i<4;i++){
        if(i<count){
          svg+=rect(x(t),y-14,chunk*4.75-1,28,C.teal,'none',2);
          t+=chunk;
        }
        svg+=rect(x(t),y-14,46.5,28,C.blue,'none',2);
        t+=10;
        svg+=line(x(t),y+14,x(t),y+24,C.orange,2)+dot(x(t),y+27,5,C.orange);
      }
    }
    svg+=text(320,291,'이전 token 이후 경과 시간(ms)',18,C.muted);
    return {svg,note:'각 decode 단계에는 10 ms가 걸린다. Prefill을 '+n+'등분하면 prefill이 끝나는 시점은 '+(80+10*(n-1))+' ms다. 추가 비용은 없다고 가정한다.'};
  }
});
