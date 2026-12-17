GPUFigures.add({
  id:'c02-tile-edge',
  title:"각 축의 마지막 tile",
  printCaption:"8×8 grid는 1,000행 500열의 경계를 넘어간다. Block (7,7)의 유효 범위는 104행 52열이다.",
  controls:[{"label":"Block 행","min":0,"max":7,"initial":7},{"label":"Block 열","min":0,"max":7,"initial":7}],
  height:300,
  render([r,c],{grid,text,rect,line,C}){
    const h=r===7?104:128,w=c===7?52:64;
    let svg=text(145,21,'Block grid',21,C.ink,'middle',650)
      +grid(28,48,8,8,29,29,(i,j,x,y)=>{
        const on=i===r&&j===c;
        return rect(x,y,26,26,C.rose,'none',2)+rect(x,y,j===7?21:26,i===7?21:26,on?C.teal:C.mint,'none',2)
          +(on?rect(x-1,y-1,28,28,'none',C.ink,2,2):'');
      });
    svg+=text(451,21,'Block ('+r+', '+c+')',21,C.ink,'middle',650)
      +rect(308,48,292,165,C.rose,'none',3)
      +rect(308,48,292*w/64,165*h/128,C.mint,'none',3)
      +text(308+146*w/64,48+82*h/128,h+' × '+w,21,C.teal,'middle',650)
      +text(454,244,(h*w).toLocaleString('en-US')+'칸 유효',20,C.teal,'middle',600)
      +text(454,276,(8192-h*w).toLocaleString('en-US')+'칸 제외',18,C.red);
    return {svg,note:'Block의 시작 좌표는 행 '+128*r+', 열 '+64*c+'. 분홍색은 행렬 밖의 칸이다.'};
  }
});
