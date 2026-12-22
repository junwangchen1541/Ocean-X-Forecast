# Ocean-X-Forecast distribution, adapted for the OISST benchmark. See THIRD_PARTY.md.
# Adapted OpenSTL rollout. Batch the loss projection and omit it at inference.
import torch
import torch.nn as nn
import torch.nn.functional as F

from .predrnnv2_modules import SpatioTemporalLSTMCellv2


class PredRNNv2_Model(nn.Module):
    r"""PredRNNv2 Model

    Implementation of `PredRNN: A Recurrent Neural Network for Spatiotemporal
    Predictive Learning <https://arxiv.org/abs/2103.09504v4>`_.

    """

    def __init__(self, num_layers, num_hidden, configs, **kwargs):
        super(PredRNNv2_Model, self).__init__()
        T, C, H, W = configs.in_shape

        self.configs = configs

        self.frame_channel = configs.patch_size * configs.patch_size * C
        self.num_layers = num_layers
        self.num_hidden = num_hidden
        cell_list = []

        height = H // configs.patch_size
        width = W // configs.patch_size
        self.MSE_criterion = nn.MSELoss()

        for i in range(num_layers):
            in_channel = self.frame_channel if i == 0 else num_hidden[i - 1]
            cell_list.append(
                SpatioTemporalLSTMCellv2(in_channel, num_hidden[i], height, width,
                                         configs.filter_size, configs.stride, configs.layer_norm))
        self.cell_list = nn.ModuleList(cell_list)
        self.conv_last = nn.Conv2d(num_hidden[num_layers - 1], self.frame_channel, kernel_size=1,
                                   stride=1, padding=0, bias=False)
        # shared adapter
        adapter_num_hidden = num_hidden[0]
        self.adapter = nn.Conv2d(
            adapter_num_hidden, adapter_num_hidden, 1, stride=1, padding=0, bias=False)

    def forward(self, frames_tensor, mask_true, **kwargs):
        return_loss = kwargs.get('return_loss', True)
        # [batch, length, height, width, channel] -> [batch, length, channel, height, width]
        device = frames_tensor.device
        frames = frames_tensor.permute(0, 1, 4, 2, 3).contiguous()
        mask_true = mask_true.permute(0, 1, 4, 2, 3).contiguous()

        batch = frames.shape[0]
        height = frames.shape[3]
        width = frames.shape[4]

        next_frames = []
        h_t = []
        c_t = []
        deltas = []
        for width_hidden in self.num_hidden:
            zeros=frames.new_zeros(batch,width_hidden,height,width)
            h_t.append(zeros)
            c_t.append(zeros)
        memory=h_t[0]
        if getattr(self,'static_ocean',False):
            # Interleaved field / static support within each 8x8 patch.
            support=frames[:,0,1::2]
        for t in range(self.configs.total_length-1):
            net=frames[:,t] if t==0 else torch.where(mask_true[:,t-1].bool(),frames[:,t],x_gen)
            for i,cell in enumerate(self.cell_list):
                h_t[i],c_t[i],memory,dc,dm=cell(net,h_t[i],c_t[i],memory)
                if return_loss:deltas.extend((dc,dm))
                net=h_t[i]
            x_gen=self.conv_last(net)
            if getattr(self,'static_ocean',False):
                x_gen=torch.stack((x_gen[:,::2]*support,support),dim=2).flatten(1,2)
            next_frames.append(x_gen)
        if return_loss:
            # Shared 1x1 projections commute with concatenation across dates/layers.
            projected=self.adapter(torch.cat(deltas,0)).flatten(2)
            normal=F.normalize(projected,dim=2).unflatten(0,(-1,2,batch))
            decouple_loss=torch.cosine_similarity(normal[:,0],normal[:,1],dim=-1).abs().mean()

        # [length, batch, channel, height, width] -> [batch, length, height, width, channel]
        next_frames = torch.stack(next_frames, dim=0).permute(1, 0, 3, 4, 2).contiguous()
        if return_loss:
            loss = self.MSE_criterion(next_frames, frames_tensor[:, 1:]) + \
                self.configs.decouple_beta * decouple_loss
        else:
            loss = None

        return next_frames, loss
