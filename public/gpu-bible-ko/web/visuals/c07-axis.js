GPUFigures.add({
  id:'c07-axis',
  title:'이웃한 lane은 어느 축을 따라 이동해야 할까?',
  printCaption:'Row-major GEMM에서 k를 고정하고 출력 열 번호를 늘리면 이웃 lane이 B의 연속된 값을 읽고 A의 값 하나를 공유한다.',
  controls:[{label:'이동 방향',options:['행','열'],initial:1}],height:242,
  render([k],{grid,rect,text,block,C}){
    let svg='';
    ['A[row, k]','B[k, col]','C[row, col]'].forEach((label,i)=>{
      const x0=38+212*i;
      svg+=text(x0+70,24,label,18)+grid(x0,48,8,8,18,17,(r,c,x,y)=>{
        const hit=i===0?c===3&&(!k||r===2):i===1?r===3&&(k||c===2):k?r===2:c===2;
        return rect(x,y,16,15,hit?(i===2?C.teal:C.blue):C.faint,'none',2);
      });
    });
    svg+=block(19,197,602,37,k?'A 공유  ·  B 연속  ·  C 연속':'A 간격 있음  ·  B 공유  ·  C 간격 있음',C.sky,C.blue);
    return {svg,note:'k = 3일 때의 lane 8개다. 각 lane이 출력 하나를 맡는다. '+(k?'이웃 lane은 stride가 1인 열 방향으로 이동한다.':'이웃 lane은 행을 바꿀 때마다 leading dimension만큼 이동한다.')};
  }
});
