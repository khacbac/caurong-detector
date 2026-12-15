| Mode | Runtime | Size (MB) | Batch (frames) | Latency / batch (ms, mean · p95) | ms / frame | Frames/s | 8 cams @ 15 s |
|---|---|---|---|---|---|---|---|
| engine | openvino_int8 | 9.93 | 1 | 170 · 180 | 170 | 5.87 | yes |
| engine | openvino_int8 | 9.93 | 2 | 309 · 342 | 154 | 6.48 | yes |
| engine | openvino_int8 | 9.93 | 4 | 695 · 751 | 174 | 5.76 | yes |
| engine | openvino_int8 | 9.93 | 8 | 1337 · 1487 | 167 | 5.98 | yes |
| engine | openvino_fp16 | 18.58 | 1 | 164 · 190 | 164 | 6.11 | yes |
| engine | openvino_fp16 | 18.58 | 2 | 317 · 349 | 158 | 6.31 | yes |
| engine | openvino_fp16 | 18.58 | 4 | 698 · 752 | 174 | 5.73 | yes |
| engine | openvino_fp16 | 18.58 | 8 | 1418 · 1503 | 177 | 5.64 | yes |
| engine | openvino_fp32 | 36.51 | 1 | 173 · 191 | 173 | 5.79 | yes |
| engine | openvino_fp32 | 36.51 | 2 | 333 · 354 | 166 | 6.01 | yes |
| engine | openvino_fp32 | 36.51 | 4 | 650 · 673 | 162 | 6.16 | yes |
| engine | openvino_fp32 | 36.51 | 8 | 1413 · 1498 | 177 | 5.66 | yes |
| engine | onnx_fp32 | 36.8 | 1 | 828 · 881 | 828 | 1.21 | yes |
| engine | onnx_fp32 | 36.8 | 2 | 1739 · 1881 | 870 | 1.15 | yes |
| engine | onnx_fp32 | 36.8 | 4 | 3500 · 3823 | 875 | 1.14 | yes |
| engine | onnx_fp32 | 36.8 | 8 | 7268 · 7931 | 908 | 1.10 | yes |
| engine | onnx_fp16 | 18.74 | 1 | 922 · 995 | 922 | 1.08 | yes |
| engine | onnx_fp16 | 18.74 | 2 | 2005 · 2269 | 1002 | 1.00 | yes |
| engine | onnx_fp16 | 18.74 | 4 | 4130 · 4504 | 1033 | 0.97 | yes |
| engine | onnx_fp16 | 18.74 | 8 | out of memory | | | |
| engine | pytorch | 19.38 | 1 | 937 · 997 | 937 | 1.07 | yes |
| engine | pytorch | 19.38 | 2 | 2049 · 2140 | 1024 | 0.98 | yes |
| engine | pytorch | 19.38 | 4 | 4170 · 4252 | 1042 | 0.96 | yes |
| engine | pytorch | 19.38 | 8 | 9254 · 9384 | 1157 | 0.86 | yes |
| grpc | openvino_int8 | 9.93 | 1 | 169 · 183 | 169 | 5.91 | yes |
| grpc | openvino_int8 | 9.93 | 2 | 331 · 341 | 166 | 6.04 | yes |
| grpc | openvino_int8 | 9.93 | 4 | 645 · 680 | 161 | 6.20 | yes |
| grpc | openvino_int8 | 9.93 | 8 | 1448 · 1511 | 181 | 5.53 | yes |
