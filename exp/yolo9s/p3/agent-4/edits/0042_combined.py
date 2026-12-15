"""Blend [0][1] anchor BN 1 percent toward pooled calibration moments for drift correction."""
def edit(model, ctx):
    import torch, cv2, numpy as np
    from libreyolo.preprocess.yolo9 import preprocess_numpy
    stats = {}
    def observe(b, inputs):
        v, u = torch.var_mean(inputs[0].float(), (0,2,3), unbiased=False)
        stats[b] = stats.get(b, 0) + torch.stack([u, v + u.square()])
    handles = [b.register_forward_pre_hook(observe) for b in model.head.anchor_convs[0][1].modules()
               if isinstance(b, torch.nn.BatchNorm2d)]
    paths = list(ctx.calib_image_paths(256, seed=42))
    model.eval()
    for i in range(0,len(paths),8):
        batch = np.stack([preprocess_numpy(cv2.imread(str(p))[:,:,::-1])[0] for p in paths[i:i+8]])
        model(torch.from_numpy(batch).to(next(model.parameters())))
    for h in handles:
        h.remove()
    for b, moments in stats.items():
        u, q = moments / (len(paths)//8)
        b.running_mean.lerp_(u.to(b.running_mean), 1/100)
        b.running_var.lerp_((q-u.square()).clamp_min(0).to(b.running_var), 1/100)
