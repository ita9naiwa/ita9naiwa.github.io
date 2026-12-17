GPUFigures.add({
  id:'c16-wave',full:'ch16-fig03',
  title:'마지막 wave에 얼마나 많은 작업이 들어갈까?',
  printCaption:'SM 148개가 wave마다 각각 tile 하나씩 총 160개를 처리한다면 두 번째 wave에서 slot 12개만 쓰고 136개는 빈다. 두 wave의 utilization 상한은 54.05%다.',
  controls:[{label:'Tile 수',min:148,max:296,initial:160}],height:218,
  render([t],{text,block,rect,grid,C}){
    let svg='';
    for(let i=0;i<2;i++){
      let filled=i?t-148:148;
      svg+=text(18,45+i*76,'Wave '+(i+1),17,C.muted,'start')
        +grid(99,16+i*76,37,4,12,15,(r,c,x,y)=>rect(x,y,10,13,r*37+c<filled?i?C.teal:C.blue:C.faint,'none',2))
        +text(615,45+i*76,filled,20,C.ink,'end');
    }
    let waves=Math.ceil(t/148);
    svg+=block(18,165,598,43,t+' / '+waves*148+' slots = '+(100*t/(waves*148)).toFixed(2)+'% utilization',C.sky,C.blue,19);
    return {svg,note:t===148?'Wave 한 번에 모든 SM이 찬다. Tile 하나를 추가해 두 번째 wave를 만들어 보자.':'각 tile의 비용이 같다면 마지막 wave에서 slot '+(296-t)+'개가 빈다. Split-K는 더 작은 조각으로 나눠 처리할 수 있지만 부분 결과를 합쳐야 한다.'};
  }
});
