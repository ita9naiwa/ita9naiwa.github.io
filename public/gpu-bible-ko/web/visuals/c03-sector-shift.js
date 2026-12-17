GPUFigures.add({
  id:'c03-sector-shift',
  title:'다섯 번째 sector는 언제 사라질까?',
  printCaption:'Warp load를 float 하나만큼 옮기면 word 하나가 sector 4로 넘어간다. Float 여덟 개만큼 옮기면 warp는 sector 0을 완전히 벗어난다. 두 경우 모두 바이트 128의 cache line 경계를 넘는다.',
  controls:[{label:'가운데 행의 offset',min:0,max:8,initial:1,suffix:' floats'}],
  height:262,
  render([shift],{text,rect,line,C}){
    let svg=text(14,18,'Start',18,C.muted,'start')+text(585,18,'Sectors',18,C.muted);
    for(let s=0;s<5;s++) svg+=text(125+s*90,18,'S'+s,20,C.ink,'middle',600);
    [0,shift,8].forEach((delta,row)=>{
      const y=60+row*62;
      svg+=text(14,y,4*delta+' B',20,C.ink,'start',600);
      let count=0;
      for(let s=0;s<5;s++){
        const x=81+90*s;
        let words=0;
        for(let w=0;w<8;w++){
          const used=8*s+w>=delta && 8*s+w<delta+32;
          words+=Number(used);
          svg+=rect(x+w*10.5,y-14,9.5,28,used?(s===4?C.orange:C.blue):C.faint,used?'none':C.rule,1);
        }
        if(words) count++;
        svg+=text(x+41,y+30,words,17,words?(s===4?C.orange:C.blue):C.muted);
      }
      svg+=text(585,y,count,24,count===5?C.orange:C.ink,'middle',700);
    });
    svg+=line(438,35,438,229,C.orange,2,'4 3')+text(438,245,'128 B',18,C.orange,'middle',600);
    return {svg,note:'띠 하나가 FP32 word 하나다. Sector 아래 숫자의 합은 32다. 가운데 요청의 바이트 범위는 '+(4*shift)+'~'+(4*shift+127)+'.'};
  }
});
