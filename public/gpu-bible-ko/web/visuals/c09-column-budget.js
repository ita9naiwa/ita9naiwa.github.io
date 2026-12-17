GPUFigures.add({
  id:'c09-column-budget',
  title:'Scale 때문에 TMEM 할당량이 두 배가 되는 조건은?',
  printCaption:'두 후보 모두 누적합을 224개 열에 저장한다. 너비가 224이면 B scale의 두 번째 group을 추가할 때 요청량이 256열을 넘는다. 너비 112의 stage 두 개는 딱 맞는다.',
  controls:[{label:'너비 × stage 수',options:['256 × 1','192 × 2','224 × 1','112 × 2','256 × 2'],initial:2}],
  height:332,
  render([choice],{rect,text,line,C}){
    let svg='';
    const compare=choice===3?2:3;
    for(const [id,y] of [[choice,20],[compare,164]]){
      const [n,s]=[[256,1],[192,2],[224,1],[112,2],[256,2]][id];
      const sb=16*Math.ceil(n/128),used=n*s+16+sb;
      const allocated=used>512?null:used>256?512:256;
      const color=allocated===null?C.red:allocated===512?C.orange:C.teal;
      svg+=text(18,y,'N = '+n+'   ·   '+s+(s===1?' stage':' stages'),20,C.ink,'start',650)
        +text(618,y,allocated?'예약 '+allocated+'열':'512열 초과',20,color,'end',650);
      const x=40,top=y+39;
      svg+=rect(x,top,512,36,C.faint,C.rule,1);
      if(allocated)svg+=rect(x,top,allocated,36,C.sand,'none',1);
      for(let j=0;j<s;j++){
        svg+=rect(x+n*j,top,n-1,36,C.blue,'none',1)
          +text(x+n*j+n/2,top+18,n,18,C.paper,'middle',650);
      }
      svg+=rect(x+n*s,top,16,36,C.purple,'none',0)
        +rect(x+n*s+16,top,sb,36,C.teal,'none',0);
      for(const v of [0,256,512])svg+=line(x+v,top-6,x+v,top+41,C.ink,1.5)
        +text(x+v,top-17,v,16,C.muted);
      svg+=text(18,y+106,n*s+'열 C',18,C.blue,'start',650)
        +text(142,y+106,'+ 16 SFA',18,C.purple,'start',650)
        +text(269,y+106,'+ '+sb+' SFB',18,C.teal,'start',650)
        +text(618,y+106,'= '+used+'열',19,color,'end',650);
    }
    svg+=line(18,144,621,144,C.rule)
      +text(320,308,'SM에는 512개 열이 있다. 황갈색은 예약했지만 사용하지 않는 영역이다.',17,C.muted);
    return {svg,note:'Accumulator stage는 한 세트의 scale을 공유한다. K tile 깊이가 256이면 최대 128개 출력 열을 묶은 group마다 SFB 열 16개가 추가된다. 비독점 할당에서는 요청량을 2의 거듭제곱으로 올림한다.'};
  }
});
