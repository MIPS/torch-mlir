// RUN: torch-mlir-opt %s -split-input-file -verify-diagnostics -convert-torch-onnx-to-torch

// y_scale without y_zero_point.
func.func @qgemm_y_scale_without_zero_point(%a: !torch.vtensor<[2,4],si8>, %as: !torch.vtensor<[],f32>, %az: !torch.vtensor<[],si8>, %b: !torch.vtensor<[4,3],si8>, %bs: !torch.vtensor<[],f32>, %bz: !torch.vtensor<[],si8>, %c: !torch.vtensor<[3],si32>, %ys: !torch.vtensor<[],f32>) -> !torch.vtensor<[2,3],si8> attributes {torch.onnx_meta.opset_version = 10 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QGemm"(%a, %as, %az, %b, %bs, %bz, %c, %ys) : (!torch.vtensor<[2,4],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[4,3],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[3],si32>, !torch.vtensor<[],f32>) -> !torch.vtensor<[2,3],si8>
  return %0 : !torch.vtensor<[2,3],si8>
}

// -----

// A 16-bit input.
func.func @qgemm_16_bit_input(%a: !torch.vtensor<[2,4],si16>, %as: !torch.vtensor<[],f32>, %az: !torch.vtensor<[],si16>, %b: !torch.vtensor<[4,3],si8>, %bs: !torch.vtensor<[],f32>, %bz: !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],f32> attributes {torch.onnx_meta.opset_version = 10 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QGemm"(%a, %as, %az, %b, %bs, %bz) : (!torch.vtensor<[2,4],si16>, !torch.vtensor<[],f32>, !torch.vtensor<[],si16>, !torch.vtensor<[4,3],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],f32>
  return %0 : !torch.vtensor<[2,3],f32>
}

// -----

// A per-column b_zero_point that is not a constant, with a per-tensor
// b_scale.
func.func @qgemm_per_column_zero_point_per_tensor_scale(%a: !torch.vtensor<[2,4],si8>, %as: !torch.vtensor<[],f32>, %az: !torch.vtensor<[],si8>, %b: !torch.vtensor<[4,3],si8>, %bs: !torch.vtensor<[],f32>, %bz: !torch.vtensor<[3],si8>) -> !torch.vtensor<[2,3],f32> attributes {torch.onnx_meta.opset_version = 10 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QGemm"(%a, %as, %az, %b, %bs, %bz) : (!torch.vtensor<[2,4],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[4,3],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[3],si8>) -> !torch.vtensor<[2,3],f32>
  return %0 : !torch.vtensor<[2,3],f32>
}

// -----

// A per-column b_scale whose length is neither 1 nor N.
func.func @qgemm_b_scale_length(%a: !torch.vtensor<[2,4],si8>, %as: !torch.vtensor<[],f32>, %az: !torch.vtensor<[],si8>, %b: !torch.vtensor<[4,3],si8>, %bs: !torch.vtensor<[2],f32>, %bz: !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],f32> attributes {torch.onnx_meta.opset_version = 10 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QGemm"(%a, %as, %az, %b, %bs, %bz) : (!torch.vtensor<[2,4],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[4,3],si8>, !torch.vtensor<[2],f32>, !torch.vtensor<[],si8>) -> !torch.vtensor<[2,3],f32>
  return %0 : !torch.vtensor<[2,3],f32>
}
