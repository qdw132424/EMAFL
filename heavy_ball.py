import torch
import torch.optim as optim

class HeavyBallOptimizer(optim.Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.9):
        defaults = dict(lr=lr, momentum=momentum)
        super(HeavyBallOptimizer, self).__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for i, param in enumerate(group['params']):
                if param.grad is None:
                    continue
                grad = param.grad.data
                state = self.state[param]

                if len(state) == 0:
                    state['step'] = 0
                    state['velocity'] = torch.zeros_like(param.data)

                velocity = state['velocity']
                momentum = group['momentum']
                lr = group['lr']

                state['step'] += 1
                velocity.mul_(momentum).add_((1 - momentum) * grad)
                param.data.add_(-lr * grad.add(velocity))

        return loss
