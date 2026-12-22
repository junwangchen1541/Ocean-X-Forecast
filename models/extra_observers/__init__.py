"""Extra OISST references, independent of the frozen four-adapter manifest."""
import json
from pathlib import Path
from types import SimpleNamespace
from importlib import import_module
import torch
from torch import nn
from ..observer_baselines import Observer

NAMES=json.loads(Path(__file__).with_name('catalog.json').read_text())


def training_key(name):
    """Keep original Earthformer checkpoints available for explicit historical replay."""
    return name+'_sst' if name in ('earthformer','predrnnv2') else name


def build(name,shape=(180,360)):
    if name not in NAMES:raise ValueError(name)
    if name=='convlstm':
        from .convlstm import ConvLSTM
        return ConvLSTM()
    if name=='fno':
        from .fno import FNO
        return FNO(shape=shape)
    if name in ('simvp','tau'):
        from .simvp import OfficialSimVPAdapter
        return OfficialSimVPAdapter(in_channels=2,horizon=30,history=28,spatial_shape=shape,
                                    kind='tau' if name=='tau' else 'gsta')
    return import_module('.'+name,__package__).build_model(in_channels=2,horizon=30,history=28,
        spatial_shape=shape,task='sst',config=SimpleNamespace(latent_dim=96))

class Extra(Observer):
    def __init__(self,name,bound):
        nn.Module.__init__(self)
        self.register_buffer('bound',torch.tensor(float(bound)))
        if name == 'earthformer_sst':
            self.model = build('earthformer')
            self.model.use_sst_regression(bound)
        elif name == 'predrnnv2_sst':
            self.model = build('predrnnv2')
            self.model.use_sst_regression()
        else:
            self.model=build(name)
        self.supports_amp=getattr(self.model,'supports_amp',True)
        self.name=name
        if name in ('predrnnv2','predrnnv2_sst'):
            self.model.configure_training_schedule(3600)

    def forward(self,history,mask):
        if self.name!='predrnnv2_sst':
            return super().forward(history,mask)
        # SST anomalies are already centered and expressed in degrees Celsius.
        with torch.autocast(history.device.type,enabled=False):
            x=torch.stack((history.float()*mask,mask.expand_as(history)),2)
            return self.model(x)*mask

    def training_loss(self,history,mask,area,truth,scale,step):
        indices=[0,2,6,13,29]
        if self.name=='predrnnv2_sst':
            self.model.training_step_index=step-1
            with torch.autocast(history.device.type,enabled=False):
                x=torch.stack((history.float()*mask,mask.expand_as(history)),2)
                _,aux=self.model(x,targets=truth.float()*mask,target_valid=mask.expand_as(truth),area=area)
                return aux['reconstruction']+aux['decouple']
        if self.name=='predrnnv2':
            def normalize(y):
                return (y/(2*self.bound)+.5).clamp(0,1)*mask
            self.model.training_step_index=step-1
            inp=torch.stack((normalize(history),mask.expand_as(history)),2)
            with torch.autocast(history.device.type,dtype=torch.bfloat16,
                                enabled=history.is_cuda and torch.cuda.is_bf16_supported()):
                _,aux=self.model(inp,targets=normalize(truth),target_valid=mask.expand_as(truth),area=area)
            # Upstream reconstruction uses unclipped fields and includes history.
            return aux['reconstruction']+aux['decouple']
        pred=self(history,mask)
        diff=(pred[:,indices]-truth[:,indices])/scale
        return (diff.square()*area).sum((-2,-1)).mean()
