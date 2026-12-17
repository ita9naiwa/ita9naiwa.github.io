GPUFigures.add({
  id:'c09-four-products',
  title:'C[70, 5]에 기여하는 곱은?',
  printCaption:'행 70, 열 5의 값에 기여하는 곱은 네 개뿐이다. 첫 tile에서 17, 두 번째에서 53을 더해 K = 128일 때 70이 된다.',
  controls:[{label:'Reduction 길이 K', options:['64','128'],initial:1}],
  height:339,
  render([both],{rect,line,text,arrow,C}){
    let svg='';
    ['K 위치','A의 행 70','B의 열 5','곱','Tile 합'].forEach((s,i)=>{
      svg+=text(14,[54,94,135,183,254][i],s,18,C.muted,'start',600);
    });
    for(let t=0;t<2;t++){
      const x=130+252*t, active=!t||both;
      const color=active?(t?C.teal:C.blue):C.muted, fill=active?(t?C.mint:C.sky):C.faint;
      svg+=rect(x,4,240,201,fill)
        +text(x+120,24,active?'Tile '+t+'   ·   K '+64*t+'–'+(64*t+63):'K = 64 범위 밖',19,color,'middle',650);
      for(let j=0;j<2;j++){
        const cx=x+60+j*120, a=2*t+j+1,b=a+4;
        svg+=text(cx,54,t*64+j,19,color,'middle',600);
        if(!active)continue;
        svg+=rect(cx-43,75,86,78,C.paper)+text(cx,94,a,22,C.ink)
          +text(cx,135,b,22,C.ink)+text(cx-26,135,'×',20,C.muted)
          +line(cx-42,158,cx+42,158,color,2)+text(cx,183,a*b,23,color,'middle',700)
          +arrow(cx,208,cx+(j?-33:33),232,color,2);
      }
      if(active){
        svg+=rect(x+36,236,168,36,color)
          +text(x+120,254,t?'21 + 32 = 53':'5 + 12 = 17',20,C.paper,'middle',600);
      }
    }
    svg+=line(12,286,622,286,C.rule)
      +text(320,312,'C[70, 5]   =   '+(both?'17 + 53   =   70':'17'),23,C.ink,'middle',700);
    return {svg,note:both?'두 tile이 같은 출력 칸에 기여한다. 결과가 53이면 첫 tile의 기여분이 사라진 것이다.':'위치 2~63의 기여분은 0이다. Tile이 하나뿐이면 매 tile에서 합을 새로 시작해도 정답이 나온다.'};
  }
});
