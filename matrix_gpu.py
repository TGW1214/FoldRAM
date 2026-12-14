"""CUDA packed sign inference for the fixed FoldRAM digit classifier.

Uses NVRTC and nvcuda from the local CUDA-enabled PyTorch installation and
NVIDIA driver. The kernel launches run on the current PyTorch stream. Compile
and warm up once before capturing a CUDA graph. No nvcc or disk JIT is needed.
"""
import ctypes as C
from functools import lru_cache
import os
from pathlib import Path

import torch

P = C.c_void_p
I = C.c_int
U = C.c_uint
S = C.c_size_t
Str = C.c_char_p


def _call(lib, name, args, result=I):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, result
    return fn


def _compile(source, capability):
    lib = Path(torch.__file__).resolve().parent / "lib"
    major, minor = torch.version.cuda.split(".")[:2]
    api = major + (minor if major == "11" else "0")
    with os.add_dll_directory(str(lib)):
        # NVRTC loads the builtins by basename, so preload the matching DLL
        # from this torch distribution, without changing PATH or a CUDA SDK.
        builtins = C.WinDLL(str(lib / f"nvrtc-builtins64_{api}.dll"))
        rtc = C.WinDLL(str(lib / f"nvrtc64_{api}_0.dll"))

        def check(code):
            if code:
                why = _call(rtc, "nvrtcGetErrorString", [I], Str)(code).decode()
                raise RuntimeError(f"NVRTC: {why}")

        program = P()
        create = _call(rtc, "nvrtcCreateProgram", [P, Str, Str, I, P, P])
        check(create(C.byref(program), source, b"matrix_gpu.cu", 0, None, None))
        try:
            options = (Str * 2)(f"--gpu-architecture=sm_{capability}".encode(),
                                b"--std=c++17")
            rc = _call(rtc, "nvrtcCompileProgram", [P, I, P])(program, len(options), options)
            size = S()
            if rc:
                check(_call(rtc, "nvrtcGetProgramLogSize", [P, P])(program, C.byref(size)))
                log = C.create_string_buffer(size.value)
                check(_call(rtc, "nvrtcGetProgramLog", [P, P])(program, log))
                raise RuntimeError(f"NVRTC compilation failed ({rc}): {log.value.decode(errors='replace')}")
            check(_call(rtc, "nvrtcGetCUBINSize", [P, P])(program, C.byref(size)))
            cubin = C.create_string_buffer(size.value)
            check(_call(rtc, "nvrtcGetCUBIN", [P, P])(program, cubin))
            return cubin
        finally:
            _call(rtc, "nvrtcDestroyProgram", [P])(C.byref(program))


@lru_cache(maxsize=None)
def _kernels(device):
    """Keep the CUDA module loaded for the lifetime of this device's graphs."""
    major, minor = torch.cuda.get_device_capability(device)
    if major < 8 or os.name != "nt":
        raise RuntimeError("This implementation needs Windows and NVIDIA SM 8.0 or newer")
    source = Path(__file__).with_suffix(".cu").read_bytes()
    cubin = _compile(source, 10 * major + minor)
    driver = C.WinDLL("nvcuda.dll", winmode=0x800)
    error = _call(driver, "cuGetErrorString", [I, P])

    def check(code):
        if code:
            message = Str()
            error(code, C.byref(message))
            raise RuntimeError(f"CUDA driver error {code}: {message.value!r}")

    module = P()
    check(_call(driver, "cuModuleLoadData", [P, P])(C.byref(module), cubin))
    function = _call(driver, "cuModuleGetFunction", [P, P, Str])
    symbols = {}
    for name in ("pack", "hidden", "classify"):
        symbols[name] = P()
        check(function(C.byref(symbols[name]), module, name.encode()))
    launch = _call(driver, "cuLaunchKernel", [P, U, U, U, U, U, U, U, P, P, P])

    def run(name, blocks, threads, stream, *args):
        argv = (P * len(args))(*(C.addressof(value) for value in args))
        check(launch(symbols[name], blocks, 1, 1, threads, 1, 1, 0, stream, argv, None))

    return run


def _check_tensor(x, shape, dtype, device):
    if (x.shape != shape or x.dtype != dtype or x.device != device or not x.is_cuda
            or not x.is_contiguous()):
        raise ValueError(f"Expected contiguous {dtype} tensor of shape {shape} on {device}")


class PackedGPU:
    """Layers are (out x ceil(in/32) int32 words, int32 threshold, input width).

    The first input feature occupies the least significant bit of each row.
    The final layer has no threshold. Map positive signs to set bits.
    """
    @classmethod
    def from_file(cls, path):
        """Load packed rows and affine constants without expanding any weights."""
        import foldmatrix as fm
        layers, scale, bias = fm.split_layers(fm.read_model(path))

        def upload(view, dtype=torch.int32):
            return torch.frombuffer(bytearray(view), dtype=dtype).to("cuda")

        packed = [(upload(w).view(-1, (n+31)//32), upload(t) if t is not None else None, n)
                  for w, t, n in layers]
        return cls(packed, upload(scale, torch.float32), upload(bias, torch.float32))

    def __init__(self, layers, scale, bias):
        self.device = device = scale.device
        _check_tensor(scale, (10,), torch.float32, device)
        _check_tensor(bias, (10,), torch.float32, device)
        if len(layers) != 4:
            raise ValueError("Expected three sign layers and a ten-class output")
        self.hidden = []
        self.storage_bytes = scale.nbytes + bias.nbytes
        with torch.cuda.device(device):
            self._run = _kernels(device)
            for j, (weight, threshold, width) in enumerate(layers):
                if width != (784 if j == 0 else 1024):
                    raise ValueError("Expected input widths 784, 1024, 1024, 1024")
                _check_tensor(weight, (10 if j == 3 else 1024, (width + 31) // 32),
                              torch.int32, device)
                if j == 3:
                    self.head = weight
                else:
                    _check_tensor(threshold, (1024,), torch.int32, device)
                    if j == 0:
                        weight = torch.nn.functional.pad(weight, (0, 7))
                        weight[:, 24].bitwise_and_(0xFFFF)
                    # 8 rows, four 256-bit K tiles, 2 half-tiles, 4 words.
                    weight = (weight.view(128, 8, 4, 2, 4)
                              .permute(0, 2, 1, 4, 3).contiguous())
                    self.hidden.append((weight, threshold, width))
                    self.storage_bytes += threshold.nbytes
                self.storage_bytes += weight.nbytes
            self.scale, self.bias = scale, bias

    def __call__(self, images):
        n = images.shape[0]
        _check_tensor(images, (n, 784), torch.uint8, self.device)
        if torch.cuda.current_device() != self.device.index:
            raise ValueError("Select the model device before launching inference")
        if n > (1 << 26):
            raise ValueError("Batch is too large")
        scores = images.new_empty((n, 10), dtype=torch.float32)
        if n == 0:
            return scores
        stream = torch.cuda.current_stream().cuda_stream
        scratch = images.new_empty((2, n, 32), dtype=torch.int32)
        src = P(scratch.data_ptr())
        dst = P(src.value + n * 128)
        self._run("pack", n, 256, stream, P(images.data_ptr()), src)
        for w, t, width in self.hidden:
            self._run("hidden", ((n + 15) // 16) * 64, 64, stream,
                      src, P(w.data_ptr()), P(t.data_ptr()), dst, I(n), I(width))
            src, dst = dst, src
        self._run("classify", n, 320, stream, src, P(self.head.data_ptr()),
                  P(self.scale.data_ptr()), P(self.bias.data_ptr()), P(scores.data_ptr()))
        return scores
