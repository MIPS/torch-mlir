// RUN: torch-mlir-opt %s -split-input-file -verify-diagnostics -convert-torch-onnx-to-torch

// A weight scale that is neither per tensor nor one value per output channel.
func.func @test_qlinearconv_weight_scale_size_mismatch(%arg0: !torch.vtensor<[1,3,8,8],si8>, %arg1: !torch.vtensor<[],f32>, %arg2: !torch.vtensor<[],si8>, %arg3: !torch.vtensor<[4,3,1,1],si8>, %arg4: !torch.vtensor<[3],f32>, %arg5: !torch.vtensor<[3],si8>, %arg6: !torch.vtensor<[],f32>, %arg7: !torch.vtensor<[],si8>) -> !torch.vtensor<[1,4,8,8],si8> attributes {torch.onnx_meta.opset_version = 10 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearConv"(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7) {torch.onnx.kernel_shape = [1 : si64, 1 : si64]} : (!torch.vtensor<[1,3,8,8],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>, !torch.vtensor<[4,3,1,1],si8>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si8>) -> !torch.vtensor<[1,4,8,8],si8>
  return %0 : !torch.vtensor<[1,4,8,8],si8>
}
