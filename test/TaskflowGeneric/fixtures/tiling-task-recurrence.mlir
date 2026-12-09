// A lexicographic inclusive scan. The carry crosses rows: splitting the outer
// axis is legal only when the next task consumes the previous final carry.
module {
  func.func @scan(%input: memref<4x2xi32> {amoeba.noalias},
                  %output: memref<4x2xi32> {amoeba.noalias}) {
    %initial = arith.constant 0 : i32
    %done = taskflow.task @Scan
      will_reads(%input : memref<4x2xi32>)
      will_writes(%output : memref<4x2xi32>) value_inputs(%initial : i32)
      [original_read_memrefs(%input : memref<4x2xi32>), original_write_memrefs(%output : memref<4x2xi32>)]
      : (memref<4x2xi32>, memref<4x2xi32>, i32) -> memref<4x2xi32> {
    ^bb0(%read: memref<4x2xi32>, %write: memref<4x2xi32>, %init: i32):
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %four = arith.constant 4 : index
      %two = arith.constant 2 : index
      %m = taskflow.counter from %zero to %four step %one : index
      %n = taskflow.counter parent(%m : index) from %zero to %two step %one : index
      %final = "taskflow.hyperblock"(%m, %n, %init)
          <{operandSegmentSizes = array<i32: 2, 1>}> ({
      ^bb0(%i: index, %j: index, %carry: i32):
        %value = memref.load %read[%i, %j] : memref<4x2xi32>
        %next = arith.addi %carry, %value : i32
        memref.store %next, %write[%i, %j] : memref<4x2xi32>
        "taskflow.hyperblock.yield"(%next, %next)
          <{operandSegmentSizes = array<i32: 1, 1>}> : (i32, i32) -> ()
      }) : (index, index, i32) -> i32
      taskflow.yield done_writes(%write : memref<4x2xi32>)
    }
    return
  }
}
