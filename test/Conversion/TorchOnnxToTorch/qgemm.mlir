// RUN: torch-mlir-opt %s -split-input-file -convert-torch-onnx-to-torch | FileCheck %s --implicit-check-not=torch.operator

// com.microsoft.QGemm: Y = alpha * (A' * B' + C'), quantized with y_scale and
// y_zero_point when they are given.

// Per-tensor B: the product runs on the integer values, and the int32 accumulator
// plus C is scaled by (a_scale * b_scale) / y_scale before the quantize at scale 1.0.
// CHECK-LABEL: @test_qgemm
func.func @test_qgemm(%a: !torch.vtensor<[2,4],si8>, %a_scale: !torch.vtensor<[],f32>, %a_zp: !torch.vtensor<[],si8>, %b: !torch.vtensor<[4,3],si8>, %b_scale: !torch.vtensor<[],f32>, %b_zp: !torch.vtensor<[],si8>, %c: !torch.vtensor<[3],si32>, %y_scale: !torch.vtensor<[],f32>, %y_zp: !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],si8> attributes {torch.onnx_meta.opset_version = 10 : si64} {
  %0 = torch.operator "onnx.QGemm"(%a, %a_scale, %a_zp, %b, %b_scale, %b_zp, %c, %y_scale, %y_zp) : (!torch.vtensor<[2,4],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[4,3],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[3],si32>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],si8>
  // CHECK-DAG: %[[A_SCALE:.+]] = torch.aten.item %arg1 : !torch.vtensor<[],f32> -> !torch.float
  // CHECK-DAG: %[[A_ZP:.+]] = torch.aten.item %arg2 : !torch.vtensor<[],si8> -> !torch.int
  // CHECK-DAG: %[[B_ZP:.+]] = torch.aten.item %arg5 : !torch.vtensor<[],si8> -> !torch.int
  // CHECK-DAG: %[[Y_SCALE:.+]] = torch.aten.item %arg7 : !torch.vtensor<[],f32> -> !torch.float
  // CHECK-DAG: %[[Y_ZP:.+]] = torch.aten.item %arg8 : !torch.vtensor<[],si8> -> !torch.int
  // CHECK-DAG: %[[ONE:.+]] = torch.constant.float 1.000000e+00
  // CHECK: %[[A:.+]] = torch.aten._make_per_tensor_quantized_tensor %arg0, %[[A_SCALE]], %[[A_ZP]] : !torch.vtensor<[2,4],si8>, !torch.float, !torch.int -> !torch.vtensor<[2,4],!torch.qint8>
  // CHECK: %[[B:.+]] = torch.aten._make_per_tensor_quantized_tensor %arg3, %[[ONE]], %[[B_ZP]] : !torch.vtensor<[4,3],si8>, !torch.float, !torch.int -> !torch.vtensor<[4,3],!torch.qint8>
  // CHECK: %[[MM:.+]] = torch.aten.mm %[[A]], %[[B]] : !torch.vtensor<[2,4],!torch.qint8>, !torch.vtensor<[4,3],!torch.qint8> -> !torch.vtensor<[2,3],si32>
  // CHECK: %[[ACC:.+]] = torch.aten.add.Tensor %[[MM]], %arg6, %{{.+}} : !torch.vtensor<[2,3],si32>, !torch.vtensor<[3],si32>, !torch.int -> !torch.vtensor<[2,3],si32>
  // CHECK: %[[AB:.+]] = torch.aten.mul.Tensor %arg4, %arg1 : !torch.vtensor<[],f32>, !torch.vtensor<[],f32> -> !torch.vtensor<[],f32>
  // CHECK: %[[MULTIPLIER:.+]] = torch.aten.div.Scalar %[[AB]], %[[Y_SCALE]] : !torch.vtensor<[],f32>, !torch.float -> !torch.vtensor<[],f32>
  // CHECK: %[[ACC_F32:.+]] = torch.aten.to.dtype %[[ACC]], {{.*}} -> !torch.vtensor<[2,3],f32>
  // CHECK: %[[Y:.+]] = torch.aten.mul.Tensor %[[ACC_F32]], %[[MULTIPLIER]] : !torch.vtensor<[2,3],f32>, !torch.vtensor<[],f32> -> !torch.vtensor<[2,3],f32>
  // CHECK: %[[OUT:.+]] = torch.quantized_decomposed.quantize_per_tensor %[[Y]], %[[ONE]], %[[Y_ZP]], {{.*}} -> !torch.vtensor<[2,3],si8>
  // CHECK: return %[[OUT]]
  return %0 : !torch.vtensor<[2,3],si8>
}

// -----

// A uint8 A is used as it is, as a quint8 tensor.
// CHECK-LABEL: @test_qgemm_u8s8
func.func @test_qgemm_u8s8(%a: !torch.vtensor<[2,4],ui8>, %a_scale: !torch.vtensor<[],f32>, %a_zp: !torch.vtensor<[],ui8>, %b: !torch.vtensor<[4,3],si8>, %b_scale: !torch.vtensor<[],f32>, %b_zp: !torch.vtensor<[],si8>, %c: !torch.vtensor<[3],si32>, %y_scale: !torch.vtensor<[],f32>, %y_zp: !torch.vtensor<[],ui8>) -> !torch.vtensor<[2,3],ui8> attributes {torch.onnx_meta.opset_version = 10 : si64} {
  %0 = torch.operator "onnx.QGemm"(%a, %a_scale, %a_zp, %b, %b_scale, %b_zp, %c, %y_scale, %y_zp) : (!torch.vtensor<[2,4],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>, !torch.vtensor<[4,3],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[3],si32>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[2,3],ui8>
  // CHECK: %[[A:.+]] = torch.aten._make_per_tensor_quantized_tensor %arg0, {{.*}} -> !torch.vtensor<[2,4],!torch.quint8>
  // CHECK: torch.aten.mm %[[A]], {{.*}} : !torch.vtensor<[2,4],!torch.quint8>, !torch.vtensor<[4,3],!torch.qint8> -> !torch.vtensor<[2,3],si32>
  // CHECK: torch.quantized_decomposed.quantize_per_tensor {{.*}} -> !torch.vtensor<[2,3],ui8>
  return %0 : !torch.vtensor<[2,3],ui8>
}

// -----

// No bias: C is a `none` operand, y_scale and y_zero_point stay at 7 and 8.
// CHECK-LABEL: @test_qgemm_no_bias
func.func @test_qgemm_no_bias(%a: !torch.vtensor<[2,4],si8>, %a_scale: !torch.vtensor<[],f32>, %a_zp: !torch.vtensor<[],si8>, %b: !torch.vtensor<[4,3],si8>, %b_scale: !torch.vtensor<[],f32>, %b_zp: !torch.vtensor<[],si8>, %y_scale: !torch.vtensor<[],f32>, %y_zp: !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],si8> attributes {torch.onnx_meta.opset_version = 10 : si64} {
  %none = torch.constant.none
  %0 = torch.operator "onnx.QGemm"(%a, %a_scale, %a_zp, %b, %b_scale, %b_zp, %none, %y_scale, %y_zp) : (!torch.vtensor<[2,4],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[4,3],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.none, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],si8>
  // CHECK-DAG: %[[Y_SCALE:.+]] = torch.aten.item %arg6 : !torch.vtensor<[],f32> -> !torch.float
  // CHECK-DAG: %[[Y_ZP:.+]] = torch.aten.item %arg7 : !torch.vtensor<[],si8> -> !torch.int
  // CHECK: %[[MM:.+]] = torch.aten.mm
  // CHECK-NOT: torch.aten.add.Tensor
  // CHECK: torch.aten.div.Scalar %{{.+}}, %[[Y_SCALE]]
  // CHECK: %[[ACC_F32:.+]] = torch.aten.to.dtype %[[MM]],
  // CHECK: torch.quantized_decomposed.quantize_per_tensor %{{.+}}, %{{.+}}, %[[Y_ZP]],
  return %0 : !torch.vtensor<[2,3],si8>
}

// -----

// Without y_scale and y_zero_point the result is f32: (acc + C) * (a_scale * b_scale).
// CHECK-LABEL: @test_qgemm_float_output
func.func @test_qgemm_float_output(%a: !torch.vtensor<[2,4],si8>, %a_scale: !torch.vtensor<[],f32>, %a_zp: !torch.vtensor<[],si8>, %b: !torch.vtensor<[4,3],si8>, %b_scale: !torch.vtensor<[],f32>, %b_zp: !torch.vtensor<[],si8>, %c: !torch.vtensor<[3],si32>) -> !torch.vtensor<[2,3],f32> attributes {torch.onnx_meta.opset_version = 10 : si64} {
  %0 = torch.operator "onnx.QGemm"(%a, %a_scale, %a_zp, %b, %b_scale, %b_zp, %c) : (!torch.vtensor<[2,4],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[4,3],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[3],si32>) -> !torch.vtensor<[2,3],f32>
  // CHECK: %[[MM:.+]] = torch.aten.mm
  // CHECK: %[[ACC:.+]] = torch.aten.add.Tensor %[[MM]], %arg6,
  // CHECK: %[[AB:.+]] = torch.aten.mul.Tensor %arg4, %arg1 : !torch.vtensor<[],f32>, !torch.vtensor<[],f32> -> !torch.vtensor<[],f32>
  // CHECK-NOT: torch.aten.div.Scalar
  // CHECK: %[[ACC_F32:.+]] = torch.aten.to.dtype %[[ACC]],
  // CHECK: %[[Y:.+]] = torch.aten.mul.Tensor %[[ACC_F32]], %[[AB]] : !torch.vtensor<[2,3],f32>, !torch.vtensor<[],f32> -> !torch.vtensor<[2,3],f32>
  // CHECK-NOT: quantize_per_tensor
  // CHECK: return %[[Y]]
  return %0 : !torch.vtensor<[2,3],f32>
}

// -----

// transA and transB transpose A and B before the product.
// CHECK-LABEL: @test_qgemm_transposed
func.func @test_qgemm_transposed(%a: !torch.vtensor<[4,2],si8>, %a_scale: !torch.vtensor<[],f32>, %a_zp: !torch.vtensor<[],si8>, %b: !torch.vtensor<[3,4],si8>, %b_scale: !torch.vtensor<[],f32>, %b_zp: !torch.vtensor<[],si8>, %c: !torch.vtensor<[3],si32>, %y_scale: !torch.vtensor<[],f32>, %y_zp: !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],si8> attributes {torch.onnx_meta.opset_version = 10 : si64} {
  %0 = torch.operator "onnx.QGemm"(%a, %a_scale, %a_zp, %b, %b_scale, %b_zp, %c, %y_scale, %y_zp) {torch.onnx.transA = 1 : si64, torch.onnx.transB = 1 : si64} : (!torch.vtensor<[4,2],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[3,4],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[3],si32>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],si8>
  // CHECK: %[[AT:.+]] = torch.aten.transpose.int %arg0, %{{.+}}, %{{.+}} : !torch.vtensor<[4,2],si8>, !torch.int, !torch.int -> !torch.vtensor<[2,4],si8>
  // CHECK: %[[BT:.+]] = torch.aten.transpose.int %arg3, %{{.+}}, %{{.+}} : !torch.vtensor<[3,4],si8>, !torch.int, !torch.int -> !torch.vtensor<[4,3],si8>
  // CHECK: %[[A:.+]] = torch.aten._make_per_tensor_quantized_tensor %[[AT]],
  // CHECK: %[[B:.+]] = torch.aten._make_per_tensor_quantized_tensor %[[BT]],
  // CHECK: torch.aten.mm %[[A]], %[[B]] : !torch.vtensor<[2,4],!torch.qint8>, !torch.vtensor<[4,3],!torch.qint8> -> !torch.vtensor<[2,3],si32>
  return %0 : !torch.vtensor<[2,3],si8>
}

// -----

// alpha scales a_scale, as in onnxruntime: ((alpha * a_scale) * b_scale) / y_scale.
// CHECK-LABEL: @test_qgemm_alpha
func.func @test_qgemm_alpha(%a: !torch.vtensor<[2,4],si8>, %a_scale: !torch.vtensor<[],f32>, %a_zp: !torch.vtensor<[],si8>, %b: !torch.vtensor<[4,3],si8>, %b_scale: !torch.vtensor<[],f32>, %b_zp: !torch.vtensor<[],si8>, %c: !torch.vtensor<[3],si32>, %y_scale: !torch.vtensor<[],f32>, %y_zp: !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],si8> attributes {torch.onnx_meta.opset_version = 10 : si64} {
  %0 = torch.operator "onnx.QGemm"(%a, %a_scale, %a_zp, %b, %b_scale, %b_zp, %c, %y_scale, %y_zp) {torch.onnx.alpha = 5.000000e-01 : f32} : (!torch.vtensor<[2,4],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[4,3],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[3],si32>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],si8>
  // CHECK: %[[ALPHA:.+]] = torch.constant.float 5.000000e-01
  // CHECK: %[[ALPHA_A:.+]] = torch.aten.mul.Scalar %arg1, %[[ALPHA]] : !torch.vtensor<[],f32>, !torch.float -> !torch.vtensor<[],f32>
  // CHECK: %[[AB:.+]] = torch.aten.mul.Tensor %arg4, %[[ALPHA_A]] : !torch.vtensor<[],f32>, !torch.vtensor<[],f32> -> !torch.vtensor<[],f32>
  // CHECK: torch.aten.div.Scalar %[[AB]],
  return %0 : !torch.vtensor<[2,3],si8>
}

// -----

// Per-column b_scale with one constant zero point keeps the integer product; the
// multiplier has one value per column.
// CHECK-LABEL: @test_qgemm_per_column_uniform_zp
func.func @test_qgemm_per_column_uniform_zp(%a: !torch.vtensor<[2,4],si8>, %a_scale: !torch.vtensor<[],f32>, %a_zp: !torch.vtensor<[],si8>, %b: !torch.vtensor<[4,3],si8>, %b_scale: !torch.vtensor<[3],f32>, %c: !torch.vtensor<[3],si32>, %y_scale: !torch.vtensor<[],f32>, %y_zp: !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],si8> attributes {torch.onnx_meta.opset_version = 10 : si64} {
  %b_zp = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<3xsi8>} : () -> !torch.vtensor<[3],si8>
  %0 = torch.operator "onnx.QGemm"(%a, %a_scale, %a_zp, %b, %b_scale, %b_zp, %c, %y_scale, %y_zp) : (!torch.vtensor<[2,4],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[4,3],si8>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],si8>, !torch.vtensor<[3],si32>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],si8>
  // CHECK-DAG: %[[ZERO:.+]] = torch.constant.int 0
  // CHECK-DAG: %[[ONE:.+]] = torch.constant.float 1.000000e+00
  // CHECK: %[[B:.+]] = torch.aten._make_per_tensor_quantized_tensor %arg3, %[[ONE]], %[[ZERO]] : !torch.vtensor<[4,3],si8>, !torch.float, !torch.int -> !torch.vtensor<[4,3],!torch.qint8>
  // CHECK: %[[MM:.+]] = torch.aten.mm %{{.+}}, %[[B]]
  // CHECK: %[[AB:.+]] = torch.aten.mul.Tensor %arg4, %arg1 : !torch.vtensor<[3],f32>, !torch.vtensor<[],f32> -> !torch.vtensor<[3],f32>
  // CHECK: %[[MULTIPLIER:.+]] = torch.aten.div.Scalar %[[AB]], %{{.+}} : !torch.vtensor<[3],f32>, !torch.float -> !torch.vtensor<[3],f32>
  // CHECK: torch.aten.mul.Tensor %{{.+}}, %[[MULTIPLIER]] : !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[2,3],f32>
  return %0 : !torch.vtensor<[2,3],si8>
}

// -----

// The same with uint8 B, whose zero point is 128 in every column.
// CHECK-LABEL: @test_qgemm_per_column_uniform_zp_u8
func.func @test_qgemm_per_column_uniform_zp_u8(%a: !torch.vtensor<[2,4],ui8>, %a_scale: !torch.vtensor<[],f32>, %a_zp: !torch.vtensor<[],ui8>, %b: !torch.vtensor<[4,3],ui8>, %b_scale: !torch.vtensor<[3],f32>, %c: !torch.vtensor<[3],si32>, %y_scale: !torch.vtensor<[],f32>, %y_zp: !torch.vtensor<[],ui8>) -> !torch.vtensor<[2,3],ui8> attributes {torch.onnx_meta.opset_version = 10 : si64} {
  %b_zp = torch.operator "onnx.Constant"() {torch.onnx.value = dense<128> : tensor<3xui8>} : () -> !torch.vtensor<[3],ui8>
  %0 = torch.operator "onnx.QGemm"(%a, %a_scale, %a_zp, %b, %b_scale, %b_zp, %c, %y_scale, %y_zp) : (!torch.vtensor<[2,4],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>, !torch.vtensor<[4,3],ui8>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],ui8>, !torch.vtensor<[3],si32>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[2,3],ui8>
  // CHECK-DAG: %[[ZP:.+]] = torch.constant.int 128
  // CHECK: torch.aten._make_per_tensor_quantized_tensor %arg3, %{{.+}}, %[[ZP]] : !torch.vtensor<[4,3],ui8>, !torch.float, !torch.int -> !torch.vtensor<[4,3],!torch.quint8>
  // CHECK: torch.aten.mm {{.*}} : !torch.vtensor<[2,4],!torch.quint8>, !torch.vtensor<[4,3],!torch.quint8> -> !torch.vtensor<[2,3],si32>
  return %0 : !torch.vtensor<[2,3],ui8>
}

// -----

// Zero points that differ between columns: the product of the dequantized
// inputs. The bias of shape [M, 1] broadcasts with the per-column scales to [M, N].
// CHECK-LABEL: @test_qgemm_per_column_mixed_zp
func.func @test_qgemm_per_column_mixed_zp(%a: !torch.vtensor<[2,4],si8>, %a_scale: !torch.vtensor<[],f32>, %a_zp: !torch.vtensor<[],si8>, %b: !torch.vtensor<[4,3],si8>, %b_scale: !torch.vtensor<[3],f32>, %c: !torch.vtensor<[2,1],si32>, %y_scale: !torch.vtensor<[],f32>, %y_zp: !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],si8> attributes {torch.onnx_meta.opset_version = 10 : si64} {
  %b_zp = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[0, 1, 2]> : tensor<3xsi8>} : () -> !torch.vtensor<[3],si8>
  %0 = torch.operator "onnx.QGemm"(%a, %a_scale, %a_zp, %b, %b_scale, %b_zp, %c, %y_scale, %y_zp) : (!torch.vtensor<[2,4],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[4,3],si8>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],si8>, !torch.vtensor<[2,1],si32>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],si8>
  // CHECK-DAG: %[[A_SCALE:.+]] = torch.aten.item %arg1 : !torch.vtensor<[],f32> -> !torch.float
  // CHECK-DAG: %[[Y_SCALE:.+]] = torch.aten.item %arg6 : !torch.vtensor<[],f32> -> !torch.float
  // CHECK-DAG: %[[ZP:.+]] = torch.vtensor.literal(dense<[0, 1, 2]> : tensor<3xsi8>) : !torch.vtensor<[3],si8>
  // CHECK: %[[A:.+]] = torch.quantized_decomposed.dequantize_per_tensor %arg0, %[[A_SCALE]], {{.*}} -> !torch.vtensor<[2,4],f32>
  // CHECK: %[[B:.+]] = torch.quantized_decomposed.dequantize_per_channel %arg3, %arg4, %[[ZP]], {{.*}} -> !torch.vtensor<[4,3],f32>
  // CHECK: %[[MM:.+]] = torch.aten.mm %[[A]], %[[B]] : !torch.vtensor<[2,4],f32>, !torch.vtensor<[4,3],f32> -> !torch.vtensor<[2,3],f32>
  // CHECK: %[[BIAS_SCALE:.+]] = torch.aten.mul.Scalar %arg4, %[[A_SCALE]] : !torch.vtensor<[3],f32>, !torch.float -> !torch.vtensor<[3],f32>
  // CHECK: %[[C:.+]] = torch.aten.to.dtype %arg5, {{.*}} -> !torch.vtensor<[2,1],f32>
  // CHECK: %[[BIAS:.+]] = torch.aten.mul.Tensor %[[C]], %[[BIAS_SCALE]] : !torch.vtensor<[2,1],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[2,3],f32>
  // CHECK: %[[Y:.+]] = torch.aten.add.Tensor %[[MM]], %[[BIAS]], %{{.+}} : !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.int -> !torch.vtensor<[2,3],f32>
  // CHECK: torch.quantized_decomposed.quantize_per_tensor %[[Y]], %[[Y_SCALE]], {{.*}} -> !torch.vtensor<[2,3],si8>
  return %0 : !torch.vtensor<[2,3],si8>
}

// -----

// transB with per-column b_scale: N is dimension 0 of B, and the scales apply
// to the columns of the transposed B.
// CHECK-LABEL: @test_qgemm_transB_per_column
func.func @test_qgemm_transB_per_column(%a: !torch.vtensor<[2,4],si8>, %a_scale: !torch.vtensor<[],f32>, %a_zp: !torch.vtensor<[],si8>, %b: !torch.vtensor<[3,4],si8>, %b_scale: !torch.vtensor<[3],f32>, %c: !torch.vtensor<[3],si32>, %y_scale: !torch.vtensor<[],f32>, %y_zp: !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],si8> attributes {torch.onnx_meta.opset_version = 10 : si64} {
  %b_zp = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<3xsi8>} : () -> !torch.vtensor<[3],si8>
  %0 = torch.operator "onnx.QGemm"(%a, %a_scale, %a_zp, %b, %b_scale, %b_zp, %c, %y_scale, %y_zp) {torch.onnx.transB = 1 : si64} : (!torch.vtensor<[2,4],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[3,4],si8>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],si8>, !torch.vtensor<[3],si32>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],si8>
  // CHECK: %[[BT:.+]] = torch.aten.transpose.int %arg3, %{{.+}}, %{{.+}} : !torch.vtensor<[3,4],si8>, !torch.int, !torch.int -> !torch.vtensor<[4,3],si8>
  // CHECK: %[[B:.+]] = torch.aten._make_per_tensor_quantized_tensor %[[BT]], {{.*}} -> !torch.vtensor<[4,3],!torch.qint8>
  // CHECK: torch.aten.mm %{{.+}}, %[[B]] : !torch.vtensor<[2,4],!torch.qint8>, !torch.vtensor<[4,3],!torch.qint8> -> !torch.vtensor<[2,3],si32>
  // CHECK: %[[AB:.+]] = torch.aten.mul.Tensor %arg4, %arg1 : !torch.vtensor<[3],f32>, !torch.vtensor<[],f32> -> !torch.vtensor<[3],f32>
  // CHECK: %[[MULTIPLIER:.+]] = torch.aten.div.Scalar %[[AB]], %{{.+}} : !torch.vtensor<[3],f32>, !torch.float -> !torch.vtensor<[3],f32>
  // CHECK: torch.aten.mul.Tensor %{{.+}}, %[[MULTIPLIER]] : !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[2,3],f32>
  return %0 : !torch.vtensor<[2,3],si8>
}
