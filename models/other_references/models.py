"""Small OISST adaptations. All forecasts consume only the 28-day history and static mask."""
import math
import torch
from torch import nn
import torch.nn.functional as F

def expand_time(t,like):
    return t.to(like.dtype).reshape(-1,1,1,1)

class Block(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.a=nn.Sequential(nn.GroupNorm(8,w),nn.SiLU(),nn.Conv2d(w,w,3,padding=1))
        self.b=nn.Sequential(nn.GroupNorm(8,w),nn.SiLU(),nn.Conv2d(w,w,3,padding=1))
        self.film=nn.Linear(64,2*w)
    def forward(self,x,cond):
        a,b=self.film(cond).chunk(2,dim=1)
        y=self.a(x)*(1+a[:,:,None,None])+b[:,:,None,None]
        return x+self.b(y)

class Net(nn.Module):
    """Shared U-Net family with a scalar time embedding and periodic longitude halo."""
    def __init__(self,channels,out,width=48,drop=0.):
        super().__init__()
        w=width
        self.drop=drop
        self.register_buffer("freq",math.pi*2**torch.arange(8,dtype=torch.float32))
        self.time=nn.Sequential(nn.Linear(16,64),nn.SiLU(),nn.Linear(64,64))
        self.input=nn.Conv2d(channels*4,w,3,padding=1)
        self.fine=Block(w)
        self.down=nn.Conv2d(w,2*w,4,2,1)
        self.mid=nn.ModuleList([Block(2*w) for _ in range(3)])
        self.up=nn.Conv2d(2*w,w,1)
        self.merge=Block(w)
        self.out=nn.Sequential(nn.GroupNorm(8,w),nn.SiLU(),nn.Conv2d(w,4*out,3,padding=1),nn.PixelShuffle(2))
    def forward(self,x,t):
        t=t.reshape(-1,1)*self.freq
        emb=self.time(torch.cat([t.sin(),t.cos()],1))
        x=F.pixel_unshuffle(F.pad(x,(8,8,0,0),mode='circular'),2)
        a=self.fine(self.input(x.contiguous(memory_format=torch.channels_last)),emb)
        h=self.down(a)
        for block in self.mid:
            h=block(h,emb)
            # DYffusion uses a stochastic interpolator at both training and sampling time.
            if self.drop:h=F.dropout2d(h,self.drop,training=True)
        h=F.interpolate(self.up(h),size=a.shape[-2:],mode='bilinear',align_corners=False)
        return self.out(self.merge(h+a,emb))[:,:,:,8:-8].float()

class Codec(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.PixelUnshuffle(2),nn.Conv2d(120,64,3,padding=1),
            nn.SiLU(),nn.Conv2d(64,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,24,1))
        self.decoder=nn.Sequential(nn.Conv2d(24,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,64,3,padding=1),
            nn.SiLU(),nn.Conv2d(64,120,3,padding=1),nn.PixelShuffle(2))

def mse(pred,target,area):
    return ((pred.float()-target.float()).square()*area).sum((-1,-2)).mean()

class Forecast(nn.Module):
    def __init__(self,name,width=48):
        super().__init__()
        self.name=name
        if name=="dyffusion":
            self.bridge=Net(3,1,width,drop=.15)
            self.net=Net(30,1,width)
        elif name=="latent":
            self.codec=Codec()
            self.register_buffer("center",torch.zeros(1,24,1,1))
            self.register_buffer("scale",torch.ones(1,24,1,1))
            self.net=Net(24+29,24,width)
        elif name in ("ddpm","residual"):
            c=6 if name=="residual" else 30
            self.net=Net(c+29,c,width)
        else:raise ValueError(name)
    def phases(self):
        return ["codec","forecast"] if self.name=="latent" else ["bridge","forecast"] if self.name=="dyffusion" else ["forecast"]
    def set_phase(self,phase):
        if phase not in self.phases():raise ValueError(phase)
        self.zero_grad(set_to_none=True)
        self.requires_grad_(False)
        part=self.net if phase=="forecast" else getattr(self,phase)
        return part.requires_grad_(True)
    def interpolate(self,start,end,mask,t):
        f=expand_time(t,start)
        delta=self.bridge(torch.cat((start,end,mask),1),t)
        return ((1-f)*start+f*end+4*f*(1-f)*delta)*mask
    @torch.no_grad()
    def normalize_latent(self,batches,area):
        # Called only after loading the best reconstruction checkpoint.
        w=F.avg_pool2d(area[None,None],2)*4
        n=0
        a=torch.zeros_like(self.center)
        b=torch.zeros_like(a)
        for y in batches:
            z=self.codec.encoder(y).float()
            n+=len(z)
            a.add_((z*w).sum((0,2,3),keepdim=True))
            b.add_((z.square()*w).sum((0,2,3),keepdim=True))
        self.center.copy_(a/n)
        self.scale.copy_((b/n-self.center.square()).clamp_min(1e-5).sqrt())
    def loss(self,h,y,mask,area,phase):
        b=len(h)
        mask=mask.expand(b,1,-1,-1)
        rows=torch.arange(b,device=h.device)
        def randint(n):return torch.randint(n,(b,),device=h.device)
        if phase=="codec":
            z=self.codec.encoder(y)
            return mse(self.codec.decoder(z),y,area)+1e-5*z.float().square().mean()
        if self.name=="dyffusion":
            start,end=h[:,-1:],y[:,-1:]
            if phase=="bridge":
                day=1+randint(29)
                return mse(self.interpolate(start,end,mask,day/30),y[rows,day-1][:,None],area)
            day=randint(30)
            with torch.no_grad():
                current=self.interpolate(start,end,mask,day/30)
            future=self.net(torch.cat((h,current,mask),1),day/30)
            return mse(future,end,area)
        if self.name=="latent":
            with torch.no_grad():
                target=(self.codec.encoder(y).float()-self.center)/self.scale
            area=4*F.avg_pool2d(area[None,None],2)
            h=F.avg_pool2d(h,2)
            mask=F.avg_pool2d(mask,2)
        elif self.name=="residual":
            # Random teacher-forced block, with a rolling history during sampling.
            seq=torch.cat((h,y),1)
            offset=6*randint(5)
            window=seq[rows[:,None],offset[:,None]+torch.arange(34,device=h.device)]
            h=window[:,:28]
            target=window[:,28:]-h[:,-1:]
        else:target=y
        # Cosine diffusion with velocity prediction.
        t=(randint(100)+1)/100
        theta=expand_time(t,target)*(math.pi/2)
        a,s=theta.cos(),theta.sin()
        eps=torch.randn_like(target)
        noisy=a*target+s*eps
        v=self.net(torch.cat([h,noisy,mask],1),t)
        return mse(v,a*eps-s*target,area)
    def reverse(self,h,mask,channels):
        z=torch.randn(len(h),channels,*h.shape[-2:],device=h.device)
        for k in range(5,0,-1):
            t=h.new_full((len(h),),k/5)
            v=self.net(torch.cat((h,z,mask),1),t)
            # Deterministic DDIM in velocity coordinates, equal angle increments.
            z=math.cos(math.pi/10)*z-math.sin(math.pi/10)*v
        return z
    @torch.no_grad()
    def sample(self,h,mask,*,scored_only=False):
        if scored_only and self.name!="dyffusion":
            return self.sample(h,mask)[:,[0,2,6,13,29]]
        b=len(h)
        mask=mask.expand(b,1,-1,-1)
        if self.name=="ddpm":return self.reverse(h,mask,30)*mask
        if self.name=="latent":
            z=self.reverse(F.avg_pool2d(h,2),F.avg_pool2d(mask,2),24)
            return self.codec.decoder(z*self.scale+self.center).float()*mask
        if self.name=="residual":
            out=[]
            for _ in range(5):
                block=(h[:,-1:]+self.reverse(h,mask,6))*mask
                out.append(block)
                h=torch.cat((h[:,6:],block),1)
            return torch.cat(out,1)
        start=h[:,-1:]
        current=start
        for i,j in zip((0,1,3,7,14),(1,3,7,14,30)):
            t=h.new_full((b,),i/30)
            end=self.net(torch.cat((h,current,mask),1),t)*mask
            # Cold sampling through intermediate states, then refine from final endpoint.
            if j<30:
                nxt=self.interpolate(start,end,mask,h.new_full((b,),j/30))
                prev=start if i==0 else self.interpolate(start,end,mask,t)
                current=current+nxt-prev
        # Draw the same dropout masks for scored dates in both output modes.
        order=[1,3,7,14]
        if not scored_only:order+=[i for i in range(1,30) if i not in order]
        days=h.new_tensor(order)/30
        out=[]
        for ts in days.split(4):
            repeat=lambda v:v.repeat_interleave(len(ts),0)
            y=self.interpolate(repeat(start),repeat(end),repeat(mask),ts.repeat(b))
            out.append(y.reshape(b,len(ts),*h.shape[-2:]))
        result=torch.cat([*out,end],1)
        if scored_only:return result
        return result[:,[order.index(i) for i in range(1,30)]+[29]]
