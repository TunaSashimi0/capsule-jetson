Previous checkpoint, ONNX and TensorRT engine archived before switching to models/trained/best.pt.
SHA256 hashes are in manifest.json. Original working copies were retained for rollback.
Active detector: http://10.0.0.35:8000
The new PyTorch checkpoint was loaded with CUDA FP16 and both cameras verified.
The previous collector was stopped.
The tested API settings are in replacement-detector-settings.json and configs/detector-test.json.
Camera focus was restored to bus 10 position 280 and bus 9 position 220.
The existing container was switched through its settings API; its startup environment is unchanged until recreated.
Repository .env.jetson, default paths and deployment templates now point to best.pt.
