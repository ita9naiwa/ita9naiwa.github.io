GPUFigures.add({
  id:'c13-launch',
  title:'cuda.core에서 한 번만 실행하는 부분은?',
  printCaption:'CUDA C++ 프로그램을 컴파일하고 kernel handle을 보관한다. 이후 실행할 때마다 stream, 실행 구성과 인자를 다시 전달한다.',
  steps:['컴파일','실행','반복'],printStep:2,controls:[],height:202,
  render([],{text,block,arrow,C},s){
    let svg=block(19,28,152,52,'CUDA C++',C.faint)+arrow(181,54,226,54,C.blue)
      +block(235,28,171,52,'NVRTC',C.sky,C.blue)+arrow(416,54,453,54,C.blue)
      +block(463,28,157,52,'Kernel',C.mint,C.teal);
    if(s)svg+=arrow(542,87,542,122,C.teal)+block(463,131,157,48,'Launch '+s,C.mint,C.teal)
      +block(19,131,387,48,'Stream  +  grid / block  +  pointers',C.sand,C.orange)
      +arrow(416,155,453,155,C.orange);
    else svg+=text(320,151,'컴파일한 kernel handle 보관',20,C.teal);
    return {svg,note:['반복 실행 시간을 재기 전에 소스를 빌드하고 kernel 이름으로 handle을 찾는다.','Kernel handle은 코드를 가리키고 인자는 이번 호출에서 쓸 데이터를 가리킨다.','같은 handle에 새 인자를 전달한다. 실행 경로에서 컴파일을 생략할 수 있다.'][s]};
  }
});
