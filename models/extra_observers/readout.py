"""Earthformer head for nearest interpolation, 3x3 convolution and scalar output."""
import torch
from torch.nn import functional as F

def project(x,decoder,linear):
    up=decoder.upsample
    conv=up.conv
    b,t,h,w,c=x.shape
    assert not decoder.num_conv_layers and not up.temporal_upsample
    assert conv.kernel_size==(3,3) and conv.padding==(1,1) and linear.out_features==1
    # Project the 9 kernel taps before resizing. No full-size 64-channel tensor.
    with torch.autocast(x.device.type,enabled=False):
        # Fold scatters from the source pixel, opposite to cross-correlation.
        kernel=(linear.weight@conv.weight.flatten(1)).reshape(c,9).T.flip(0)
        bias=F.linear(conv.bias,linear.weight,linear.bias)
    taps=F.linear(x,kernel).reshape(b*t,h,w,9).permute(0,3,1,2)
    out=F.fold(up.up(taps).flatten(2),up.target_size[1:],3,padding=1)
    return (out+bias.to(out.dtype)).reshape(b,*up.target_size,1)
