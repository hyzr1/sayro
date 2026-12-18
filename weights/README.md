# Released weights

These are the actual learned tensors for three experimental decoder heads. They share the same frozen base. To restore the standalone ONNX models from the repo root with the repo dependencies installed, run

    python download.py
    python build.py
    python weights/restore.py

The build step writes models/three.onnx. Restoration writes models/fit2.onnx and models/fit3.onnx from weights2.npy and weights3.npy, and models/distill.onnx from distill.npz. Each restored file matched the local experiment byte for byte at export. SHA256SUMS lists the restored files. No training or GPU is required to restore them.

The preferred listening sample called version 3 used the original full decoder downloaded by download.py. It is separate from fit3. The Smooth build uses build_smooth.py. Speaker conditioning and audio are excluded.

The optional timing weights are tracked at voice/turn.npy and voice/projection.npz and loaded by the local demo. They are experimental and not validated on production calls.
