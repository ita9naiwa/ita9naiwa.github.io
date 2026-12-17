GPUFigures.add({
  id: 'c11-sparse-reverse',
  title: '각 KV gradient에 기여하는 query는?',
  printCaption: '각 행에는 query block이 선택한 key가 표시된다. K1 열을 아래로 읽으면 Q0과 Q2가 나온다. 두 ID는 역방향 목록의 위치 1과 2에 들어간다. 비어 있는 K2 열은 offset 3을 반복한다.',
  controls: [{label:'KV block',options:['K0','K1','K2','K3','K4'],initial:1}],
  height: 396,
  render([k], {rect,text,line,arrow,C}) {
    const keys=[[1,4],[0,4],[1,3]], ids=[], offsets=[0];
    for(let j=0;j<5;j++) {
      keys.forEach((row,i)=>{ if(row.includes(j)) ids.push(i); });
      offsets.push(ids.length);
    }
    const lo=offsets[k], hi=offsets[k+1], empty=lo===hi;
    const color=empty ? C.orange : C.blue;
    let svg=text(172,18,'Forward와 dQ',20,C.ink,'middle',650)
      +text(497,18,'dK와 dV',20,C.ink,'middle',650);
    for(let j=0;j<5;j++){
      const x=89+j*55, y=53+j*34;
      svg+=text(x,54,'K'+j,18,j===k?color:C.muted,'middle',600)
        +rect(377,y-15,242,31,j===k?(empty?C.sand:C.sky):C.faint)
        +text(401,y,'K'+j,19,j===k?color:C.ink,'start',600)
        +arrow(472,y,448,y,j===k?color:C.muted,2)
        +text(493,y,ids.slice(offsets[j],offsets[j+1]).map(i=>'Q'+i).join(', ')||'비어 있음',19,j===k?color:C.ink,'start',600);
      keys.forEach((row,i)=>{
        const active=row.includes(j), cy=90+i*45;
        svg+=rect(x-25,cy-20,50,40,active?(j===k?color:C.mint):C.faint,j===k?color:C.rule,3)
          +text(x,cy,active?'1':'0',20,active?(j===k?C.paper:C.teal):C.muted,'middle',600);
        if(j===0) svg+=text(12,cy,'Q'+i,19,C.ink,'start',600);
      });
    }
    svg+=line(16,222,624,222,C.rule)
      +text(18,248,'위치',18,C.muted,'start',600)
      +text(18,285,'Query ID',19,C.ink,'start',600);
    ids.forEach((id,i)=>{
      const x=160+i*76, selected=i>=lo && i<hi;
      svg+=text(x,248,i,18,C.muted)
        +rect(x-36,265,72,40,selected?C.blue:C.faint)
        +text(x,285,id,21,selected?C.paper:C.ink,'middle',650);
    });
    for(const boundary of new Set([lo,hi])) {
      const x=122+boundary*76;
      svg+=line(x,257,x,312,color,3);
    }
    svg+=text(18,334,'Offsets',19,C.ink,'start',600);
    offsets.forEach((v,i)=>{
      const focus=i===k||i===k+1;
      svg+=rect(124+76*i,317,72,34,focus?(empty?C.sand:C.sky):C.faint)
        +text(160+76*i,334,v,20,focus?color:C.muted,'middle',650);
    });
    svg+=text(320,378,'K'+k+'   ·   '+hi+' − '+lo+' = '+(hi-lo)+'개 query '+(hi-lo===1?'block 기여':'block 기여'),20,color,'middle',650);
    return {svg,note:'K'+k+'의 slice 범위는 '+lo+'부터 시작하며, 포함되지 않는 끝 경계는 '+hi+'이다. '+(empty?'이 key block을 선택한 query가 없다.':'선택된 각 query block은 dK와 dV 모두에 기여한다.')};
  }
});
