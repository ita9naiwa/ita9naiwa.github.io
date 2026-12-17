GPUFigures.add({
  id:'c02-engine',
  title:'Engine은 layout에 무엇을 더할까?',
  printCaption:'같은 row-major layout에서 좌표 (1, 2)의 offset은 항상 6이다. Base pointer를 바꾸면 offset은 그대로이고 FP32 원소의 주소만 달라진다.',
  controls:[{label:'기준 주소',options:['1024','2048'],initial:0},{label:'열',min:0,max:3,initial:2}],height:222,
  render([k,c],{grid,block,arrow,text,C}){
    let base=1024*(1+k),offset=4+c;
    let svg=text(141,26,'Layout  ·  (2,4):(4,1)',19)
      +grid(20,53,4,2,61,44,(i,j,x,y)=>block(x,y,58,41,4*i+j,i&&c===j?C.blue:C.faint,i&&c===j?C.paper:C.ink,20))
      +arrow(275,97,326,97,C.blue)+text(475,26,'Engine  ·  FP32',19)
      +block(341,53,277,85,'ptr['+offset+']',C.mint,C.teal,26)
      +block(20,164,598,43,base+' B + '+offset+' elements × 4 B/element = '+(base+4*offset)+' B',C.sky,C.blue,19);
    return {svg,note:'행을 1로 고정하자. 열을 바꾸면 원소의 offset이 변한다. 기준 주소를 바꿔도 layout은 그대로다.'};
  }
});
