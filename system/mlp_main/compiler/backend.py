class TimedCompiled:
    def __init__(self, compiled, profile):
        self.compiled = compiled
        self.profile = profile
        self.signature = None
        self.calls = 0

    def __call__(self, src, tgt, seg):
        if tgt is not None or src.size(0) != 1 or seg.size(0) != 1:
            raise ValueError('Compiled expert requires inference forward batch=1')
        signature = (tuple(src.shape), tuple(seg.shape), str(src.dtype), str(seg.dtype),
                     str(src.device), str(seg.device))
        if self.signature is not None and signature != self.signature:
            raise ValueError('Static compiled expert input signature changed; refusing recompilation')
        self.signature = signature
        if not self.calls:
            print('ETBERT: first compiled forward starts (compile cost recorded in its initialization/request scope)', flush=True)
            with self.profile.stage('compile_first_call_s'):
                result = self.compiled(src, None, seg)
        else:
            result = self.compiled(src, None, seg)
        self.calls += 1
        self.profile.compile_metadata['compile_forward_calls'] = self.calls
        return result


def compile_model(model, torch, device, profile):
    if device.type != 'cuda':
        raise ValueError('This experiment requires CUDA; no automatic CPU fallback')
    if not callable(getattr(torch, 'compile', None)):
        raise RuntimeError('torch.compile is unavailable. Requires a compatible PyTorch 2.x + CUDA/Triton installation; no automatic dependency upgrades.')
    if getattr(model, 'training', False):
        raise ValueError('Compile requires model.eval()')
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError('Compiled model parameters must remain FP32')
    buffers = model.buffers() if hasattr(model, 'buffers') else []
    if any(buffer.is_floating_point() and buffer.dtype != torch.float32 for buffer in buffers):
        raise ValueError('Compiled floating-point buffers must remain FP32')
    if torch.backends.cuda.matmul.allow_tf32:
        raise ValueError('TF32 matmul is enabled; refusing to change the original precision policy')
    if torch.get_float32_matmul_precision() != 'highest':
        raise ValueError('Requires existing float32 matmul precision=highest')
    dynamo = getattr(torch, '_dynamo', None)
    if dynamo is None:
        import importlib
        dynamo = importlib.import_module('torch._dynamo')
    if dynamo.config.suppress_errors:
        raise ValueError('Dynamo suppress_errors must be False; no silent eager fallback')
    profile.compile_metadata = dict(compile_requested=True, compile_enabled=False,
        compile_max_autotune=bool(getattr(profile,'compile_autotune',False)),
        compile_backend='inductor', compile_fullgraph=True, compile_dynamic=False,
        compile_cuda_graphs=False, compile_forward_calls=0,
        torch_version=str(torch.__version__), cuda_version=str(torch.version.cuda),
        compile_cost_in_makespan=getattr(profile,'compile_scope','request')=='request',
        compile_cost_in_service_initialization=getattr(profile,'compile_scope','request')=='initialization',
        compile_cache_note='Existing PyTorch disk caches are not cleared; actual invocation/warmup costs are measured, not assumed cold.')
    print('ETBERT: configuring torch.compile, FP32/batch1, CUDA Graphs disabled', flush=True)
    with profile.stage('compile_setup_s'):
        compiled = torch.compile(model, backend='inductor', fullgraph=True, dynamic=False,
                                 options={'triton.cudagraphs': False, 'max_autotune': bool(getattr(profile,'compile_autotune',False))})
    profile.compile_metadata['compile_enabled'] = True
    return TimedCompiled(compiled, profile)
