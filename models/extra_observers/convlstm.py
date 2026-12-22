"""OpenSTL ConvLSTM cells. Static ocean mask and autoregressive patch rollout."""
import torch
from torch import nn
from torch.nn import functional as F
from .stl.convlstm_modules import ConvLSTMCell

class ConvLSTM(nn.Module):
    def __init__(self,patch=8,width=16):
        super().__init__()
        self.patch=patch
        self.cells=nn.ModuleList([ConvLSTMCell(d,width,23,45,5,1,False) for d in [2*patch**2,width]])
        for cell in self.cells:
            # Upstream declares unused conv_o/conv_last. Exclude them from AdamW.
            cell.conv_o.requires_grad_(False)
            cell.conv_last.requires_grad_(False)
        self.head=nn.Conv2d(width,patch**2,1,bias=False)
    def forward_static(self,x,mask):
        b,t,h,w=x.shape
        def patches(y):
            return F.pixel_unshuffle(F.pad(y,(0,(-w)%self.patch,0,(-h)%self.patch)),self.patch)
        water=patches(mask[None,None]).expand(b,-1,-1,-1)
        hist=patches(x.flatten(0,1)[:,None]).unflatten(0,(b,t))
        zero=x.new_zeros(b,self.cells[0].num_hidden,*hist.shape[-2:])
        states=[(zero,zero)]*len(self.cells)
        out=[]
        for k in range(t+29):
            obs=hist[:,k] if k<t else pred*water
            z=torch.cat((obs,water),1)
            for i,cell in enumerate(self.cells):
                states[i]=cell(z,*states[i])
                z=states[i][0]
            if k>=t-1:
                pred=self.head(z).float()
                out.append(pred)
        return F.pixel_shuffle(torch.stack(out,1).flatten(0,1),self.patch).reshape(b,30,*[n*self.patch for n in water.shape[-2:]])[:,:,:h,:w]
