import torch


class NativeScaler:
    def __init__(self, enabled):
        self._scaler = torch.GradScaler("cuda", enabled=enabled)

    def __call__(
        self,
        loss,
        optimizer,
        *,
        clip_grad,
        parameters,
        create_graph=False,
    ):
        """Backward, unscale, clip to ``clip_grad`` and step; the gradient norm before clipping."""
        self._scaler.scale(loss).backward(create_graph=create_graph)
        self._scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
        self._scaler.step(optimizer)
        self._scaler.update()
        return norm

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)
