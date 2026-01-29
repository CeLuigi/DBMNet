# 2020.06.09-Changed for building GhostNet
#            Huawei Technologies Co., Ltd. <foss@huawei.com>
"""
Creates a GhostNet Model as defined in:
GhostNet: More Features from Cheap Operations By Kai Han, Yunhe Wang, Qi Tian, Jianyuan Guo, Chunjing Xu, Chang Xu.
https://arxiv.org/abs/1911.11907
Modified from https://github.com/d-li14/mobilenetv3.pytorch and https://github.com/rwightman/pytorch-image-models
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch import distributions
from torch.hub import load_state_dict_from_url
#from torchvision.models.utils import load_state_dict_from_url

__all__ = ['ghostnet1.0']


model_urls = { 'ghostnet1.0':
                   'https://github.com/huawei-noah/CV-backbones/releases/download/ghostnet_pth/ghostnet_1x.pth',}


def _make_divisible(v, divisor, min_value=None):
    """
    This function is taken from the original tf repo.
    It ensures that all layers have a channel number that is divisible by 8
    It can be seen here:
    https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet/mobilenet.py
    """
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def hard_sigmoid(x, inplace: bool = False):
    if inplace:
        return x.add_(3.).clamp_(0., 6.).div_(6.)
    else:
        return F.relu6(x + 3.) / 6.


class SqueezeExcite(nn.Module):
    def __init__(self, in_chs, se_ratio=0.25, reduced_base_chs=None,
                 act_layer=nn.ReLU, gate_fn=hard_sigmoid, divisor=4, **_):
        super(SqueezeExcite, self).__init__()
        self.gate_fn = gate_fn
        reduced_chs = _make_divisible((reduced_base_chs or in_chs) * se_ratio, divisor)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_reduce = nn.Conv2d(in_chs, reduced_chs, 1, bias=True)
        self.act1 = act_layer(inplace=True)
        self.conv_expand = nn.Conv2d(reduced_chs, in_chs, 1, bias=True)

    def forward(self, x):
        x_se = self.avg_pool(x)
        x_se = self.conv_reduce(x_se)
        x_se = self.act1(x_se)
        x_se = self.conv_expand(x_se)
        x = x * self.gate_fn(x_se)
        return x


class ConvBnAct(nn.Module):
    def __init__(self, in_chs, out_chs, kernel_size,
                 stride=1, act_layer=nn.ReLU):
        super(ConvBnAct, self).__init__()
        self.conv = nn.Conv2d(in_chs, out_chs, kernel_size, stride, kernel_size // 2, bias=False)
        self.bn1 = nn.BatchNorm2d(out_chs)
        self.act1 = act_layer(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn1(x)
        x = self.act1(x)
        return x


class GhostModule(nn.Module):
    def __init__(self, inp, oup, kernel_size=1, ratio=2, dw_size=3, stride=1, relu=True):
        super(GhostModule, self).__init__()
        self.oup = oup
        init_channels = math.ceil(oup / ratio)
        new_channels = init_channels * (ratio - 1)

        self.primary_conv = nn.Sequential(
            nn.Conv2d(inp, init_channels, kernel_size, stride, kernel_size // 2, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True) if relu else nn.Sequential(),
        )

        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size // 2, groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            nn.ReLU(inplace=True) if relu else nn.Sequential(),
        )

    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1, x2], dim=1)
        return out[:, :self.oup, :, :]


class GhostBottleneck(nn.Module):
    """ Ghost bottleneck w/ optional SE"""

    def __init__(self, in_chs, mid_chs, out_chs, dw_kernel_size=3,
                 stride=1, act_layer=nn.ReLU, se_ratio=0.):
        super(GhostBottleneck, self).__init__()
        has_se = se_ratio is not None and se_ratio > 0.
        self.stride = stride

        # Point-wise expansion
        self.ghost1 = GhostModule(in_chs, mid_chs, relu=True)

        # Depth-wise convolution
        if self.stride > 1:
            self.conv_dw = nn.Conv2d(mid_chs, mid_chs, dw_kernel_size, stride=stride,
                                     padding=(dw_kernel_size - 1) // 2,
                                     groups=mid_chs, bias=False)
            self.bn_dw = nn.BatchNorm2d(mid_chs)

        # Squeeze-and-excitation
        if has_se:
            self.se = SqueezeExcite(mid_chs, se_ratio=se_ratio)
        else:
            self.se = None

        # Point-wise linear projection
        self.ghost2 = GhostModule(mid_chs, out_chs, relu=False)

        # shortcut
        if (in_chs == out_chs and self.stride == 1):
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_chs, in_chs, dw_kernel_size, stride=stride,
                          padding=(dw_kernel_size - 1) // 2, groups=in_chs, bias=False),
                nn.BatchNorm2d(in_chs),
                nn.Conv2d(in_chs, out_chs, 1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_chs),
            )

    def forward(self, x):
        residual = x

        # 1st ghost bottleneck
        x = self.ghost1(x)

        # Depth-wise convolution
        if self.stride > 1:
            x = self.conv_dw(x)
            x = self.bn_dw(x)

        # Squeeze-and-excitation
        if self.se is not None:
            x = self.se(x)

        # 2nd ghost bottleneck
        x = self.ghost2(x)

        x += self.shortcut(residual)
        return x


class PSTN(nn.Module):
    def __init__(self, pretrained=True):
        super(PSTN, self).__init__()
        self.S = 5
        self.transformer = AffineTransformer()
        self.classifier = ghostnet(pretrained=pretrained)
        self.localization = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=7),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
            nn.Conv2d(8, 16, kernel_size=5),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
            nn.Conv2d(16, 32, kernel_size=5),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True)
            )

        # Regressor for the 3 * 2 affine matrix
        self.fc_loc_mu = nn.Sequential(
            nn.Linear(32 * 10 * 10, 100),
            nn.ReLU(True),
            nn.Linear(100, 3 * 2)
        )

        self.fc_loc_beta = nn.Sequential(
            nn.Linear(32 * 10 * 10, 100),
            nn.ReLU(True),
            nn.Linear(100, 3 * 2),
            nn.Softplus()
        )

        # Initialize the weights/bias with identity transformation
        nn.init.zeros_(self.fc_loc_mu[-1].weight)
        self.fc_loc_mu[-1].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

        # initialize beta network
        nn.init.zeros_(self.fc_loc_beta[-2].weight)
        self.fc_loc_beta[-2].bias.data.copy_(
            torch.tensor([-20.0], dtype=torch.float).repeat(6))

    def forward_localizer(self, x, x_high_res):
        if x_high_res is None: 
            x_high_res = x
        batch_size, c, h, w = x_high_res.shape
        _, _, small_h, small_w = x.shape
        
        theta_mu, beta = self.compute_theta_beta(x)

        # repeat x in the batch dim so we avoid for loop
        # (this doesn't do anything for N=1)
        x_high_res = x_high_res.unsqueeze(1).repeat(1, 1, 1, 1, 1).view(batch_size, c, h, w)
        theta_mu_upsample = theta_mu.view(batch_size, 6) # mean is the same for all S: [bs * N, theta_dim]
        beta_upsample = beta.view(batch_size, 6) # variance is also the same, difference comes in through sampling
        alpha_upsample = torch.ones_like(theta_mu_upsample) # upsample scalar alpha

        # make the T-dist object and sample it here? 
        # it's apparently ok to generate distribution anew in each forward pass (e.g. https://github.com/kampta/pytorch-distributions/blob/master/gaussian_vae.py
        # maybe we could do this more efficiently because of the independence assumptions within theta? 
        T_dist = distributions.studentT.StudentT(df= 2* alpha_upsample, loc=theta_mu_upsample, scale=torch.sqrt(beta_upsample / alpha_upsample))
        theta_samples = T_dist.rsample([self.S]) # shape: [self.S, batch_size, self.theta_dim]
        theta_samples = theta_samples.view([self.S * batch_size, 6])

        # repeat for the number of samples
        x_high_res = x_high_res.repeat(self.S, 1, 1, 1)
        x_high_res = x_high_res.view([self.S * batch_size, c, h, w])
        x = self.transformer(x_high_res, theta_samples, small_image_shape=(h, w))

        # theta samples: [S, bs, nr_params]
        return x, theta_samples, (theta_mu, beta)

    def compute_theta_beta(self, x):
        batch_size = x.shape[0]
        x = self.localization(x)
        x = x.view(batch_size, -1)

        theta_mu = self.fc_loc_mu(x)
        beta = self.fc_loc_beta(x)
        return theta_mu, beta

    def forward(self, x):
        batch_size = x.shape[0]
        x, thetas, beta = self.forward_localizer(F.interpolate(x, scale_factor=.5), x)
        x_trans = x

        x = self.classifier(x)

        x = torch.stack(x.split([batch_size] * self.S))
        x = x.view(self.S, -1)

        if self.training:
            # calculate mean across samples
            x = x.mean(dim=0)
            x = x.view(batch_size, -1)
            # x shape: [bs, nr_classes]

        else:
            x = torch.log(torch.tensor(1.0 / float(self.S))) + torch.logsumexp(x, dim=0)
            x = x.view(batch_size, -1)

        return x, x_trans.detach() #, thetas, beta


class AffineTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        print("Affine transformer")

    def _make_affine_matrix(self, theta, scale_x, scale_y, translation_x, translation_y):
        # theta is rotation angle in radians
        a = scale_x * torch.cos(theta)
        b = - torch.sin(theta)
        c = translation_x

        d = torch.sin(theta)
        e = scale_y * torch.cos(theta)
        f = translation_y

        param_tensor = torch.stack([a, b, c, d, e, f], dim=-1)

        affine_matrix = param_tensor.view([-1, 2, 3])
        return affine_matrix

    def _make_affine_parameters(self, params):
        if params.shape[-1] == 1:  # only learn rotation
            angle = params[:, 0]
            scale = torch.ones([params.shape[0]], device=params.device)
            translation_x = torch.zeros([params.shape[0]], device=params.device)
            translation_y = torch.zeros([params.shape[0]], device=params.device)
            affine_matrix = self._make_affine_matrix(angle, scale, scale, translation_x, translation_y)

        if params.shape[-1] == 2:  # only perform crop - fix scale and rotation.
            theta = torch.zeros([params.shape[0]], device=params.device)
            scale_x = 0.5 * torch.ones([params.shape[0]], device=params.device)
            scale_y = 0.5 * torch.ones([params.shape[0]], device=params.device)
            translation_x = params[:, 0]
            translation_y = params[:, 1]
            affine_matrix = self._make_affine_matrix(theta, scale_x, scale_y, translation_x, translation_y)

        elif params.shape[-1] == 3:  # crop with learned scale, isotropic, and tx/tx
            theta = torch.zeros([params.shape[0]], device=params.device)
            scale_x = params[:, 0]
            scale_y = params[:, 0]
            translation_x = params[:, 1]
            translation_y = params[:, 2]
            affine_matrix = self._make_affine_matrix(theta, scale_x, scale_y, translation_x, translation_y)

        elif params.shape[-1] == 4:  # "full afffine" with isotropic scale
            theta = params[:, 0]
            scale = params[:, 1]
            scale_x, scale_y = scale, scale
            translation_x = params[:, 2]
            translation_y = params[:, 3]
            affine_matrix = self._make_affine_matrix(theta, scale_x, scale_y, translation_x, translation_y)

        elif params.shape[-1] == 5:  # "full afffine" with anisotropic scale
            theta = params[:, 0]
            scale_x = params[:, 1]
            scale_y = params[:, 2]
            translation_x = params[:, 3]
            translation_y = params[:, 4]
            affine_matrix = self._make_affine_matrix(theta, scale_x, scale_y, translation_x, translation_y)

        elif params.shape[-1] == 6: # full affine, raw parameters
            affine_matrix = params.view([-1, 2, 3])

        return affine_matrix # [S * bs, 2, 3]

    def forward(self, x, params, small_image_shape):
        
        affine_params = self._make_affine_parameters(params)
        big_grid = F.affine_grid(affine_params, x.size(), align_corners=True)

        small_grid = F.interpolate(big_grid.permute(0,3,1,2), size=small_image_shape, mode="nearest").permute(0,2, 3, 1)
        x = F.grid_sample(x, small_grid, align_corners=True)
        return x


class GhostNet(nn.Module):
    def __init__(self, cfgs, num_classes=1000, width=1.0, dropout=0.2, stn=False):
        super(GhostNet, self).__init__()
        # setting of inverted residual blocks
        self.cfgs = cfgs
        self.dropout = dropout

        # building first layer
        output_channel = _make_divisible(16 * width, 4)
        self.conv_stem = nn.Conv2d(3, output_channel, 3, 2, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(output_channel)
        self.act1 = nn.ReLU(inplace=True)
        input_channel = output_channel

        # building inverted residual blocks
        stages = []
        block = GhostBottleneck
        for cfg in self.cfgs:
            layers = []
            for k, exp_size, c, se_ratio, s in cfg:
                output_channel = _make_divisible(c * width, 4)
                hidden_channel = _make_divisible(exp_size * width, 4)
                layers.append(block(input_channel, hidden_channel, output_channel, k, s,
                                    se_ratio=se_ratio))
                input_channel = output_channel
            stages.append(nn.Sequential(*layers))

        output_channel = _make_divisible(exp_size * width, 4)
        stages.append(nn.Sequential(ConvBnAct(input_channel, output_channel, 1)))
        input_channel = output_channel

        self.blocks = nn.Sequential(*stages)

        # building last several layers
        output_channel = 1280
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.conv_head = nn.Conv2d(input_channel, output_channel, 1, 1, 0, bias=True)
        self.act2 = nn.ReLU(inplace=True)
        self.classifier = nn.Linear(output_channel, num_classes)

    def forward(self, x):
        x = self.conv_stem(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = self.blocks(x)
        x = self.global_pool(x)
        x = self.conv_head(x)
        x = self.act2(x)
        x = x.view(x.size(0), -1)
        if self.dropout > 0.:
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.classifier(x)
        return x


def ghostnet(pretrained:bool=True, progress: bool = True, **kwargs):
    """
    Constructs a GhostNet model
    """
    cfgs = [
        # k, t, c, SE, s
        # stage1
        [[3, 16, 16, 0, 1]],
        # stage2
        [[3, 48, 24, 0, 2]],
        [[3, 72, 24, 0, 1]],
        # stage3
        [[5, 72, 40, 0.25, 2]],
        [[5, 120, 40, 0.25, 1]],
        # stage4
        [[3, 240, 80, 0, 2]],
        [[3, 200, 80, 0, 1],
         [3, 184, 80, 0, 1],
         [3, 184, 80, 0, 1],
         [3, 480, 112, 0.25, 1],
         [3, 672, 112, 0.25, 1]
         ],
        # stage5
        [[5, 672, 160, 0.25, 2]],
        [[5, 960, 160, 0, 1],
         [5, 960, 160, 0.25, 1],
         [5, 960, 160, 0, 1],
         [5, 960, 160, 0.25, 1]
         ]
    ]
    model = GhostNet(cfgs, **kwargs)
    if pretrained:
        if model_urls['ghostnet1.0'] is None:
            raise ValueError(f"No checkpoint is available for model type ghostnet1.0")
        state_dict = load_state_dict_from_url(model_urls['ghostnet1.0'], progress=progress)
        model.load_state_dict(state_dict)
    return model



