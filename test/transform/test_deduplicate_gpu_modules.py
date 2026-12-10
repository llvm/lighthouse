# RUN: %PYTHON %s | FileCheck %s

from mlir import ir
from mlir.dialects import transform

import lighthouse.dialects as lh_dialects

from lighthouse.dialects.transform import transform_ext
from lighthouse.schedule.builders import schedule_boilerplate


def run(name, payload):
    print(f"Test: {name}", flush=True)

    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()

        module = ir.Module.parse(payload)

        with schedule_boilerplate() as (sched, named_seq):
            transform_ext.deduplicate_gpu_modules(named_seq.bodyTarget)
            transform.yield_()

        sched.body.operations[0].apply(module.operation)
        print(module)


def kernel_module(name, body_op):
    return f"""
  gpu.module @{name} {{
    gpu.func @main_kernel(%arg0: memref<16xf32>) kernel {{
      %tid = gpu.thread_id x
      %0 = memref.load %arg0[%tid] : memref<16xf32>
      %1 = {body_op} %0, %0 : f32
      memref.store %1, %arg0[%tid] : memref<16xf32>
      gpu.return
    }}
  }}"""


DUPLICATE_KERNELS = f"""
module attributes {{gpu.container_module}} {{
  func.func @main(%a: memref<16xf32>, %b: memref<16xf32>) {{
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    gpu.launch_func @main_kernel::@main_kernel blocks in (%c1, %c1, %c1) threads in (%c16, %c1, %c1) args(%a : memref<16xf32>)
    gpu.launch_func @main_kernel_0::@main_kernel blocks in (%c1, %c1, %c1) threads in (%c16, %c1, %c1) args(%b : memref<16xf32>)
    gpu.launch_func @main_kernel_1::@main_kernel blocks in (%c1, %c1, %c1) threads in (%c16, %c1, %c1) args(%b : memref<16xf32>)
    gpu.launch_func @main_kernel_2::@main_kernel blocks in (%c1, %c1, %c1) threads in (%c16, %c1, %c1) args(%a : memref<16xf32>)
    return
  }}
  {kernel_module("main_kernel", "arith.addf")}
  {kernel_module("main_kernel_0", "arith.addf")}
  {kernel_module("main_kernel_1", "arith.mulf")}
  {kernel_module("main_kernel_2", "arith.addf")}
}}
"""


# Duplicates of the first kernel are redirected to it and erased; the
# different kernel is kept.
# CHECK-LABEL: Test: deduplicate_gpu_modules
# CHECK: gpu.launch_func  @main_kernel::@main_kernel {{.*}} args(%arg0
# CHECK: gpu.launch_func  @main_kernel::@main_kernel {{.*}} args(%arg1
# CHECK: gpu.launch_func  @main_kernel_1::@main_kernel {{.*}} args(%arg1
# CHECK: gpu.launch_func  @main_kernel::@main_kernel {{.*}} args(%arg0
# CHECK: gpu.module @main_kernel {
# CHECK: arith.addf
# CHECK-NOT: gpu.module @main_kernel_0
# CHECK: gpu.module @main_kernel_1 {
# CHECK: arith.mulf
# CHECK-NOT: gpu.module
run("deduplicate_gpu_modules", DUPLICATE_KERNELS)
