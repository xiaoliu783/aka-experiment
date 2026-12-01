"""grid_add: DDP fp32 main-grad accumulation (main_grad.add_(param.grad)).

Target is the pinned Megatron's DistributedDataParallel._make_backward_post_hook.
The hook body is re-stamped from the pinned checkout (5be9626) line by line --
it differs from the version AKA targeted (cudagraph_wgrad_ready_event,
is_gtp_weight_remat, the two-argument register_grad_ready) -- and only the
`param.main_grad.add_(param.grad.data)` call is routed to the vendored kernel
when the dimension is one the campaign specialised.
"""
import os

import torch

from .. import ext
from ..base import OpPatch, bump, Fallback

_MM = 'megatron.core.distributed.distributed_data_parallel'


def _graph_capturing():
    from megatron.core.transformer.cuda_graphs import is_graph_capturing
    return is_graph_capturing()


_DBG = os.environ.get('AKA_DEBUG_LOG', '')
_CALLS = {'n': 0}


def _dbg(msg):
    if not _DBG:
        return
    with open(_DBG, 'a') as fh:
        fh.write('pid=%d add#%d %s\n' % (os.getpid(), _CALLS['n'], msg))


class Patch(OpPatch):
    name = 'grad_add'
    enable_key = 'add'
    targets = [(_MM, 'DistributedDataParallel._make_backward_post_hook')]

    def wrap(self, orig, target):
        def _make_backward_post_hook(self, param):
            def hook(*unused):
                if _graph_capturing():
                    return
                if param in self.param_to_bucket_group:
                    assert param.requires_grad
                    cudagraph_wgrad_ready_event = getattr(
                        param, '_cudagraph_wgrad_ready_event', None)
                    if (self.ddp_config.overlap_grad_reduce
                            and cudagraph_wgrad_ready_event is None):
                        if not getattr(param, 'is_gtp_weight_remat', False):
                            assert param.grad is not None, (
                                'param.grad being None is not safe when '
                                'overlap_grad_reduce is True')
                    if param.grad is not None and (
                        not param.grad_added_to_main_grad
                        or getattr(param, 'zero_out_wgrad', False)
                    ):
                        mg, gr = param.main_grad, param.grad.data
                        done = False
                        if (mg.dtype == torch.float32
                                and gr.dtype == torch.bfloat16
                                and mg.numel() == gr.numel()):
                            try:
                                _CALLS['n'] += 1
                                if _DBG:
                                    _dbg('enter n=%d contig=%s/%s grad_contig=%s'
                                         % (mg.numel(), mg.is_contiguous(),
                                            type(mg).__name__,
                                            gr.is_contiguous()))
                                ext.add_ip(mg, gr)
                                if _DBG:
                                    _dbg('exit  n=%d' % mg.numel())
                                bump('grad_add')
                                done = True
                            except Fallback:
                                if _DBG:
                                    _dbg('fallback n=%d' % mg.numel())
                                pass
                        if not done:
                            mg.add_(gr)
                            bump('grad_add_aten')
                    param.grad = None
                    if self.ddp_config.overlap_grad_reduce:
                        self.param_to_bucket_group[param].register_grad_ready(
                            param, self.force_all_reduce)

            return hook

        return _make_backward_post_hook
