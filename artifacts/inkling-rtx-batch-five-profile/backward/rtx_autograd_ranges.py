"""Label autograd nodes in a diagnostic step, including fresh reentrant graphs."""
import functools
import torch


def attach(outputs, push, pop):
    if isinstance(outputs, (torch.Tensor, torch.autograd.graph.GradientEdge)):
        outputs = (outputs,)
    todo = []
    for output in outputs:
        root = output.node if isinstance(output, torch.autograd.graph.GradientEdge) else output.grad_fn
        if root is not None:
            todo.append(root)
    seen = set()
    handles = []
    while todo:
        node = todo.pop()
        if node in seen:
            continue
        seen.add(node)
        edges = tuple(n for n, _ in node.next_functions if n is not None)
        todo.extend(edges)
        name = node.name().split("::")[-1]
        adjacent = ",".join(n.name().split("::")[-1] for n in edges[:3])
        def before(grads, label=f"halo.node.{name}|{adjacent}"):
            g = next((x for x in grads if x is not None), None)
            if g is not None:
                label += f"|{g.dtype}:{tuple(g.shape)}:{tuple(g.stride())}"
            push(label)
        def after(*_):
            pop()
        handles.extend((node.register_prehook(before),node.register_hook(after)))
    return handles


def enable(active, push, pop):
    restores = []
    for name in ("backward", "grad"):
        original = getattr(torch.autograd, name)
        @functools.wraps(original)
        def wrapped(*args, _original=original, **kwargs):
            if not active():
                return _original(*args, **kwargs)
            outputs = args[0] if args else kwargs.get("tensors", kwargs.get("outputs"))
            handles = attach(outputs, push, pop)
            try:
                return _original(*args, **kwargs)
            finally:
                for handle in handles:
                    handle.remove()
        setattr(torch.autograd, name, wrapped)
        restores.append((torch.autograd,name,original))
    return restores
