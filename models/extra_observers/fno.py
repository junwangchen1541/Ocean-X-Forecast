"""SST implementation of the 2D Fourier neural operator, Li et al., ICLR 2021."""
import torch
from torch import nn
from torch.nn import functional as F

class Layer(nn.Module):
    def __init__(self,width,modes):
        super().__init__()
        self.weight=nn.Parameter(torch.rand(2*modes,modes,width,width,dtype=torch.cfloat)/width**2)
        self.local=nn.Conv2d(width,width,1)
        self.modes=modes
    def forward(self,x):
        k=self.modes
        modes=torch.fft.rfft2(x,norm='ortho')
        retained=torch.cat((modes[:,:,:k,:k],modes[:,:,-k:,:k]),2)
        filtered=torch.einsum('bihw,hwio->bohw',retained,self.weight)
        # irfft2 pads the longitude axis, retain both latitude frequency bands.
        band=x.new_zeros((*x.shape[:3],k),dtype=modes.dtype)
        band[:,:,:k]=filtered[:,:,:k]
        band[:,:,-k:]=filtered[:,:,k:]
        return self.local(x)+torch.fft.irfft2(band,s=x.shape[-2:],norm='ortho')

class FNO(nn.Module):
    supports_amp=False
    def __init__(self,width=32,modes=12,shape=(180,360)):
        super().__init__()
        self.lift=nn.Conv2d(31,width,1)
        self.blocks=nn.ModuleList([Layer(width,modes) for _ in range(4)])
        self.head=nn.Sequential(nn.Conv2d(width,128,1),nn.GELU(),nn.Conv2d(128,30,1))
        grid=torch.meshgrid(*(torch.linspace(0,1,n) for n in shape),indexing='ij')
        self.register_buffer('xy',torch.stack(grid))
    def forward_static(self,x,mask):
        inp=torch.cat((x,mask.expand(len(x),1,-1,-1),self.xy.expand(len(x),-1,-1,-1)),1)
        z=self.lift(inp)
        for i,block in enumerate(self.blocks):
            z=block(z)
            if i<3:z=F.gelu(z)
        return self.head(z).sigmoid()
