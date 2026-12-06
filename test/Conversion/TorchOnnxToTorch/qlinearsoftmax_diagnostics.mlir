// RUN: torch-mlir-opt %s -split-input-file -verify-diagnostics -convert-torch-onnx-to-torch

// Before opset 13 a Softmax normalizes over every dimension from `axis` on,
// which is not a softmax along one axis unless it is the last.
func.func @qlinear_softmax_opset11_inner_axis(%arg0: !torch.vtensor<[3,5,7],ui8>, %arg1: !torch.vtensor<[],f32>, %arg2: !torch.vtensor<[],ui8>, %arg3: !torch.vtensor<[],f32>, %arg4: !torch.vtensor<[],ui8>) -> !torch.vtensor<[3,5,7],ui8> attributes {torch.onnx_meta.opset_version = 11 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearSoftmax"(%arg0, %arg1, %arg2, %arg3, %arg4) {torch.onnx.axis = 1 : si64, torch.onnx.opset = 11 : si64} : (!torch.vtensor<[3,5,7],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[3,5,7],ui8>
  return %0 : !torch.vtensor<[3,5,7],ui8>
}

// -----

func.func @qlinear_softmax_axis_out_of_range(%arg0: !torch.vtensor<[3,5,7],ui8>, %arg1: !torch.vtensor<[],f32>, %arg2: !torch.vtensor<[],ui8>, %arg3: !torch.vtensor<[],f32>, %arg4: !torch.vtensor<[],ui8>) -> !torch.vtensor<[3,5,7],ui8> attributes {torch.onnx_meta.opset_version = 13 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearSoftmax"(%arg0, %arg1, %arg2, %arg3, %arg4) {torch.onnx.axis = 3 : si64, torch.onnx.opset = 13 : si64} : (!torch.vtensor<[3,5,7],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[3,5,7],ui8>
  return %0 : !torch.vtensor<[3,5,7],ui8>
}

// -----

// The opset attribute is required: it decides how `axis` is read.
func.func @qlinear_softmax_no_opset(%arg0: !torch.vtensor<[3,5,7],ui8>, %arg1: !torch.vtensor<[],f32>, %arg2: !torch.vtensor<[],ui8>, %arg3: !torch.vtensor<[],f32>, %arg4: !torch.vtensor<[],ui8>) -> !torch.vtensor<[3,5,7],ui8> attributes {torch.onnx_meta.opset_version = 13 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearSoftmax"(%arg0, %arg1, %arg2, %arg3, %arg4) {torch.onnx.axis = -1 : si64} : (!torch.vtensor<[3,5,7],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[3,5,7],ui8>
  return %0 : !torch.vtensor<[3,5,7],ui8>
}
