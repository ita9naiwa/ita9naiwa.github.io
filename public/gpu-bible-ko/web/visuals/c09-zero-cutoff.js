GPUFigures.add({
  id:'c09-zero-cutoff',
  title:'어떤 입력이 반올림하면 0이 될까?',
  printCaption:'MXFP4에서는 입력 64개 중 35개가 0으로 반올림된다. NVFP4로 scale을 따로 쓰면 group 0과 2의 값이 모두 살아남는다. Outlier가 있는 group의 값 아홉 개만 사라진다.',
  controls:[{label:'입력 index',min:0,max:63,initial:32}],
  height:343,
  render([idx],{rect,text,C}){
    const base=i=>i===19?12:(2*(i%16)-15)*[100,100,1,50][i>>4]/2000;
    const g=idx>>4;
    let svg=text(12,21,'Group',19,C.ink,'start',600);
    for(let i=0;i<4;i++)svg+=text(163+i*133,21,i+'  ·  '+i*16+'–'+(16*i+15),17,C.muted,'middle',600);
    for(const [f,scales,y] of [['MXFP4',[2,2,1/16,1/16],48],['NVFP4',[1/8,2,1/512,1/16],144]]){
      const span=f==='MXFP4'?2:1;
      svg+=text(12,y+20,f,19,C.ink,'start',650);
      for(let j=0;j<4;j+=span){
        const x=98+j*133, w=133*span-4;
        svg+=rect(x,y,w,42,C.faint,C.rule,4)
          +text(x+w/2,y+63,scales[j]===1/512?'S = 2⁻⁹':'S = '+scales[j],17,C.muted,'middle',600);
      }
      for(let i=0;i<64;i++){
        const zero=Math.abs(base(i))<=scales[i>>4]/4, x=102+(i>>4)*133+7.5*(i%16);
        svg+=rect(x,y+6,6,30,zero?C.red:C.teal,'none',1);
        if(i===idx)svg+=rect(x-1,y+2,8,38,'none',C.ink,1,2);
      }
    }
    svg+=rect(97,235,14,14,C.red)+text(119,242,'0으로 반올림',17,C.red,'start',600)
      +rect(356,235,14,14,C.teal)+text(378,242,'0이 아닌 값 유지',17,C.teal,'start',600)
      +text(320,284,'Index '+idx+'   ·   크기 '+Math.abs(base(idx)),21,C.ink,'middle',650)
      +text(320,320,'0이 되는 경계     MXFP4 '+[0.5,0.5,0.015625,0.015625][g]+'     NVFP4 '+['0.03125','0.5','0.000488…','0.015625'][g],18,C.muted);
    return {svg,note:'테두리로 표시한 입력은 index '+idx+', 소속 group은 '+g+'이다. 각 scale은 테두리로 구분한 한 block에 적용된다. 크기가 해당 scale의 ¼ 이하면 0으로 반올림된다.'};
  }
});
