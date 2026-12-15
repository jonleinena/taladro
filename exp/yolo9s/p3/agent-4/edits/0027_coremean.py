"""Blend [0][0] anchor BN 2 percent toward pooled calibration moments for drift correction."""
def edit(model, ctx):
    import torch, cv2, numpy as np
    from libreyolo.preprocess.yolo9 import preprocess_numpy
    stats = {}
    def observe(b, inputs):
        bsize = inputs[0].shape[-1]//4
        v, u = torch.var_mean(inputs[0].float()[:,:,bsize:-bsize,bsize:-bsize], (0,2,3), unbiased=False)
        stats[b] = stats.get(b, 0) + torch.stack([u, v + u.square()])
    handles = [b.register_forward_pre_hook(observe) for b in model.head.anchor_convs[0][0].modules()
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
        b.running_mean.lerp_(u.to(b.running_mean), 2/100)
