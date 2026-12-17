GPUFigures.add({
  id:'c03-fp32-steps',
  title:'왜 0.1을 더했는데 합이 0.125 늘어날까?',
  printCaption:'합이 524,288일 때 FP32 간격은 0.0625다. 0.1을 더하면 첫 번째 눈금보다 두 번째 눈금에 더 가까워서 저장되는 합은 0.125 늘어난다.',
  controls:[{label:'초깃값',options:['2¹⁸','2¹⁹','2²⁰','2²¹'],initial:1}],
  height:266,
  render([k],{text,line,rect,dot,arrow,C}){
    const base=2**(18+k),step=2**(k-5),input=Math.fround(0.1);
    const inc=Math.fround(base+input)-base;
    const x=v=>60+2080*v;
    let svg=text(16,20,'합   '+base.toLocaleString('en-US'),21,C.ink,'start',600)
      +text(624,20,'FP32 간격   '+step,20,C.muted,'end',600)
      +text(x(input),65,'+0.1',21,C.orange,'middle',700)
      +line(x(0),127,x(0.25),127,C.muted,2);
    for(let j=0;j<=0.25/step;j++){
      const pos=x(j*step);
      svg+=line(pos,117,pos,137,C.muted,2);
      if(j%2===0||step>=0.0625)
        svg+=text(pos,163,j*step,18,C.ink);
    }
    svg+=line(x(input),82,x(input),127,C.orange,2,'4 3')
      +dot(x(input),127,6,C.orange)
      +arrow(x(input),99,x(inc),99,C.blue,2.6)
      +line(x(inc),99,x(inc),127,C.blue,2)
      +dot(x(inc),127,7,C.blue)
      +text(320,195,'초깃값 대비 증가량',18,C.muted)
      +rect(16,218,608,42,C.sky)
      +text(320,239,'저장한 증가량   '+inc+'     ·     '+(inc/step)+' FP32 step'+(inc===step?'':'s'),20,C.blue,'middle',600);
    return {svg,note:'주황색은 저장된 입력값, 파란색은 표현 가능한 가장 가까운 합이다. 입력은 약 '+(input/step).toFixed(1)+'눈금에 해당한다. 따라서 '+(inc?'합의 증가량은 '+inc:'합이 바뀌지 않는다')+'.'};
  }
});
