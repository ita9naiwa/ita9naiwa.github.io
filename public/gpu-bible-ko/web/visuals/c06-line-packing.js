GPUFigures.add({
  id: 'c06-line-packing',
  title: '128 B line 하나에 몇 행이 들어갈까?',
  printCaption: '행당 64 B이면 128 B line마다 두 행이 들어간다. Chunk 0은 행 순서대로 group 0, 4, 1, 5, 2, 6, 3, 7에 놓인다. 같은 bank 네 개를 두 번 읽는 경우는 없다.',
  controls: [
    {label:'행당 바이트 수', options:['32','64','128'], initial:1},
    {label:'Layout', options:['기본','Swizzle 적용'], initial:1}
  ],
  height: 394,
  render([w,sw], {rect,text,line,C}) {
    const chunks=2<<w, rowsPerLine=8/chunks, groups=[], dy=244/chunks;
    let svg=text(8,23,'Banks',18,C.ink,'start',600)
      +text(8,58,'Group',18,C.ink,'start',600);
    for(let g=0;g<8;++g) {
      svg+=text(107+66*g,23,4*g+'–'+(4*g+3),17,C.muted)
        +text(107+66*g,58,g,19,C.ink,'middle',650);
    }
    for(let r=0;r<8;++r) {
      const l=Math.floor(r/rowsPerLine),start=(r%rowsPerLine)*chunks;
      const h=Math.min(dy-4,62), y=78+(l+.5)*dy;
      const key=sw ? (l&(chunks-1)) : 0;
      if(start===0)svg+=text(62,y,128*l+' B',16,C.muted,'end',550);
      const x=76+66*start;
      svg+=rect(x,y-h/2,66*chunks-4,h,r%2?C.mint:C.sky,r%2?C.teal:C.blue,4);
      for(let k=0;k<chunks;++k) {
        const g=start+(key^k),cx=107+g*66;
        if(k===0) {
          groups.push(g);
          svg+=rect(cx-30,y-h/2+1,60,h-2,C.orange,'none',3)
            +text(cx,y,'r'+r,18,C.paper,'middle',700);
        } else svg+=text(cx,y,'k'+k,16,r%2?C.teal:C.blue);
      }
      if (start===0 && l+1<chunks) svg+=line(6, y+dy/2, 601,y+dy/2,C.rule,0.7);
    }
    const degree=8/new Set(groups).size;
    svg+=text(320,340,'행별 chunk 0   →   '+groups.join('   '),20,C.orange,'middle',650)
      +text(320,375,chunks+' lines   ·   '+degree+' wavefront'+(degree===1?'':'s')+' (읽기 8회)',21,C.ink,'middle',650);
    return {svg,note:'가로띠 하나가 128 B line이다. 각 행에서 강조한 칸은 논리적으로 첫 번째 chunk다. 한 행에는 chunk가 '+
      chunks+'개 들어간다. 나머지 칸의 숫자도 그 위치에 놓인 chunk를 나타낸다.'};
  }
});
