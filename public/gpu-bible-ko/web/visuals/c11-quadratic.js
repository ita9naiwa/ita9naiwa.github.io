GPUFigures.add({
  id:'c11-quadratic',full:'ch09-fig01',
  title:'Score 행렬 하나에 드는 비용은?',
  printCaption:'N = 8192, d = 128에서 FP16 score 행렬과 확률 행렬을 각각 쓰고 읽으면 head당 512 MiB가 이동한다. Q, K, V, O를 한 번씩만 전송할 때의 기준량은 8 MiB다.',
  controls:[{label:'Tokens',options:['1024','2048','4096','8192','16384'],initial:3}],
  steps:['행렬 하나','메모리 왕복','Tile 단위 처리'],printStep:1,height:230,
  render([k],{text,block,rect,grid,C},step){
    const n=1024*2**k, size=2*4**k;
    let svg=grid(40,38,6,6,24,24,(r,c,x,y)=>rect(x,y,22,22,step!==2||r===2&&c===3?C.blue:C.sky))
      +text(112,19,'N = '+n,17)+text(112,204,step===2?'Tile 하나':'N × N',18,C.blue)
      +text(422,34,['S · FP16','S와 P · FP16','Q, K, V, O · FP16'][step],22);
    const labels=[['S'],['S 쓰기','S 읽기','P 쓰기','P 읽기'],['Q','K','V','O']][step];
    labels.forEach((label,i)=>svg+=block(234+i*96,65,step?92:380,55,label,i%2&&step===1?C.sky:C.mint,i%2&&step===1?C.blue:C.teal));
    svg+=text(422,151,[n+'² × 2 B', '4 × '+size+' MiB', '4 × '+n+' × 128 × 2 B'][step],20,C.muted)
      +text(422,195,[size,size*4,2**k][step]+' MiB',26,C.ink,'middle',700);
    return {svg,note:['Sequence 길이를 두 배로 늘려 보자. 두 축이 각각 두 배가 되므로 S는 네 배의 공간을 차지한다.','두 행렬을 메모리에 만들면 쓰기 두 번과 읽기 두 번이 필요하다. Q, K, V, O의 전송은 별도다.','S와 P tile을 칩 안에 두면 두 행렬의 메모리 왕복이 사라진다. 여기서는 필수 전송량만 센다. Tile로 나눠 계산하면 K와 V를 여러 번 읽을 수 있다.'][step]};
  }
});
