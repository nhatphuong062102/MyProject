import os.path as osp

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from dassl.engine import TRAINER_REGISTRY # , TrainerX
from utils.trainer import TrainerX
from dassl.metrics import compute_accuracy
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler

from clip_w_local import clip_clear as clip
from clip_w_local.simple_tokenizer import SimpleTokenizer as _Tokenizer
import numpy as np
from tqdm import tqdm
from PIL import Image
from .zsclip_contra import entropy_select_topk2, CUSTOM_TEMPLATES
import os
import json
from copy import deepcopy
from timm.models.layers import DropPath, Mlp
# from timm.layers import DropPath, Mlp
from utils.bonder import CrossAttnBlock
from utils.loss import SupConLoss

_tokenizer = _Tokenizer()
softmax = nn.Softmax(dim=1).cuda()

import numpy as np


def entropy_select_topk(p, top_k, label, num_of_local_feature):
    """
    Extract non-Top-K regions and calculate entropy.
    """
    label_repeat = label.repeat_interleave(num_of_local_feature)
    p = F.softmax(p, dim=-1)
    pred_topk = torch.topk(p, k=top_k, dim=1)[1]
    contains_label = pred_topk.eq(torch.tensor(label_repeat).unsqueeze(1)).any(dim=1)
    selected_p = p[~contains_label]

    if selected_p.shape[0] == 0:
        return torch.tensor([0]).cuda()
    return -torch.mean(torch.sum(selected_p * torch.log(selected_p+1e-5), 1))


def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict())

    return model


# [MỚI] Hàm load CLIP có thích ứng kích thước ảnh theo cfg.INPUT.SIZE
# def load_clip_to_cpu_resized(cfg):
#     model = load_clip_to_cpu(cfg)
#     model = clip.adapt_visual_to_input_size(model, cfg.INPUT.SIZE)
#     return model

# [MỚI] Công tắc huấn luyện positional embedding của image encoder.
# True = mở positional embedding để huấn luyện. False = đóng băng như cũ, mọi hành vi không đổi
# Train và eval dùng chung file nên đồng bộ tự động.
# TRAIN_POS_EMBED = True


def get_dense_logits2(image_features, local_image_features, all_text_features, mean_text_features, topk=50):
    base_logits = image_features @ mean_text_features.T   # [bs, 512] * [N, 512] -> [bs, N]
    image_features = image_features.unsqueeze(1)  # [bs, 1, 512]
    all_image_features = local_image_features
    w = torch.einsum('bmd,bnd->bmn', image_features, all_image_features) # [bs, 1, 197]

    mean_text_features = mean_text_features.unsqueeze(0) # [n_desc, N, 512]
    _,n_cls,d = mean_text_features.shape
    all_text_features = all_text_features.reshape(-1, n_cls, d)
    v = torch.einsum('mcd,ncd->mnc', mean_text_features, all_text_features)  #  [1, N, 512] * [n_desc, N, 512] -> [1, n_desc, N]
    v = F.softmax(v, dim=1)
    sim = torch.einsum('bmd,ncd->bcmn', all_image_features, all_text_features)  # [bs, 197, 512] * [n_desc, N, 512] -> [bs, N, 197, n_desc]
    sim, idx = sim.topk(dim=2, k=topk)    # [bs, N, k, n_desc]
    idx = idx[:, 0, :, 0].unsqueeze(1)
    w = torch.gather(w, dim=2, index=idx)
    w = F.softmax(w, dim=-1)
    weight = torch.einsum('bdm,dnc->bcmn', w,v) # [bs, N, 197, n_desc]
    mat = sim * weight
    
    bias_logits = torch.sum(mat, dim=(-2,-1))
    logits = base_logits + bias_logits
    return logits


def get_description_aware_alignment(image_features, local_image_features, all_text_features, mean_text_features, kalign=10):
    """
    beta tinh theo t_{c,0},
    KHONG base_logits.

    image_features        : [bs, d]         Global image embeddings
    local_image_features  : [bs, N, d]      Zlocal - local image embeddings
    all_text_features     : [n_disc, C, d]  Tc - refined text embeddings, index 0 = t_{c,0}
    mean_text_features    : [C, d]          Text embeddings trung binh cua tung class
    kalign                : so vung anh cuc bo top-k cho moi description, mac dinh kalign = 10

    return:
    uc : [bs, C]  alignment score
    """
    if not hasattr(get_description_aware_alignment, "_printed"):
        print("DALA0 - get_description_aware_alignment()")
        print(f"k_align = {kalign}")
        get_description_aware_alignment._printed = True

    n_desc, n_cls, d = all_text_features.shape

    # Eq.1-2
    sim = torch.einsum('bnd,icd->bcin', local_image_features, all_text_features)   # [bs,C,n_disc,N]
    N = sim.shape[-1]
    assert kalign <= N, (
        f"kalign ({kalign}) must be less than or equal to the number of local image regions N ({N})."
    )
    topk_sim, _ = sim.topk(dim=-1, k=kalign)                                       # [bs,C,n_disc,kalign]
    l_ci = topk_sim.mean(dim=-1)                                                   # [bs,C,n_disc]

    # Eq.3: beta_i = softmax_i h(t_{c,i}, t_{c,0})
    label_desc = all_text_features[0:1]                                            # [1, C, d]
    sim_desc = (all_text_features * label_desc).sum(dim=-1)                        # [n_disc, C]
    beta = F.softmax(sim_desc, dim=0)

    # Eq.4
    beta_b = beta.transpose(0, 1).unsqueeze(0)                                  # [1, C, n_disc]
    uc = (l_ci * beta_b).sum(dim=-1)                                            # [bs, C]
    return uc


def get_description_aware_alignment_v1(image_features, local_image_features, all_text_features, mean_text_features, kalign=10):
    """
    beta tinh theo t_{c,0},
    DUNG base_logits.

    image_features        : [bs, d]         Global image embeddings
    local_image_features  : [bs, N, d]      Zlocal - local image embeddings
    all_text_features     : [n_disc, C, d]  Tc - refined text embeddings, index 0 = t_{c,0}
    mean_text_features    : [C, d]          Text embeddings trung binh cua tung class
    kalign                : so vung anh cuc bo top-k cho moi description, mac dinh kalign = 10

    return:
    uc : [bs, C]  alignment score
    """
    if not hasattr(get_description_aware_alignment_v1, "_printed"):
        print("DALA1 - get_description_aware_alignment_v1()")
        get_description_aware_alignment_v1._printed = True

    n_desc, n_cls, d = all_text_features.shape

    # base_logits: global image feature vs mean text feature
    base_logits = image_features @ mean_text_features.T                   # [bs, C]

    # Eq.1-2
    sim = torch.einsum('bnd,icd->bcin', local_image_features, all_text_features)   # [bs,C,n_disc,N]
    N = sim.shape[-1]
    assert kalign <= N, (
        f"kalign ({kalign}) must be less than or equal to the number of local image regions N ({N})."
    )
    topk_sim, _ = sim.topk(dim=-1, k=kalign)                                       # [bs,C,n_disc,kalign]
    l_ci = topk_sim.mean(dim=-1)                                                   # [bs,C,n_disc]

    # Eq.3: beta_i = softmax_i h(t_{c,i}, t_{c,0})
    label_desc = all_text_features[0:1]                                            # [1, C, d]
    sim_desc = (all_text_features * label_desc).sum(dim=-1)                        # [n_disc, C]
    beta = F.softmax(sim_desc, dim=0)

    # Eq.4
    beta_b = beta.transpose(0, 1).unsqueeze(0)                                  # [1, C, n_disc]
    uc = (l_ci * beta_b).sum(dim=-1)                                            # [bs, C]

    logits = base_logits + uc
    return logits


def get_description_aware_alignment_v2(image_features, local_image_features, all_text_features, mean_text_features, kalign=10):
    """
    beta tinh theo mean_text_features 
    DUNG base_logits

    image_features        : [bs, d]        global image embedding
    local_image_features  : [bs, N, d]     Zlocal - local image embeddings
    all_text_features     : [n_disc, C, d] Tc - refined text embeddings
    mean_text_features    : [C, d]         Text embedding trung binh cua tung class
    kalign                : so vung anh cuc bo top-k duoc chon cho moi description, mac dinh kalign = 10

    return:
    logits : [bs, C]  = base_logits + uc
    """
    if not hasattr(get_description_aware_alignment_v2, "_printed"):
        print("DALA2 - get_description_aware_alignment_v2()")
        get_description_aware_alignment_v2._printed = True

    n_disc, n_cls, d = all_text_features.shape

    # base_logits: global image feature vs mean text feature
    base_logits = image_features @ mean_text_features.T                   # [bs, C]

    # Eq.1-2: local alignment (khong doi so voi ban truoc)
    sim = torch.einsum('bnd,icd->bcin', local_image_features, all_text_features)  # [bs,C,n_disc,N]
    N = sim.shape[-1]
    assert kalign <= N, (
        f"kalign ({kalign}) must be less than or equal to the number of local image regions N ({N})."
    )
    topk_sim, _ = sim.topk(dim=-1, k=kalign)                                      # [bs,C,n_disc,kalign]
    l_ci = topk_sim.mean(dim=-1)                                                  # [bs,C,n_disc]

    # Eq.3 (bien the): beta_i = softmax_i h(t_{c,i}, mean_text_c)
    mean_text_expand = mean_text_features.unsqueeze(0)                     # [1, C, d]
    sim_desc = (all_text_features * mean_text_expand).sum(dim=-1)          # [n_disc, C]  cosine vi da normalize
    beta = F.softmax(sim_desc, dim=0)                                      # softmax theo truc n_disc

   # Eq.4
    beta_b = beta.transpose(0, 1).unsqueeze(0)                             # [1, C, n_disc]
    uc = (l_ci * beta_b).sum(dim=-1)                                       # [bs, C]

    logits = base_logits + uc
    return logits


def get_description_aware_alignment_v3(image_features, local_image_features, all_text_features, mean_text_features, kalign=10):
    """
    beta tinh theo mean_text_features 
    KHONG base_logits

    image_features        : [bs, d]        global image embedding
    local_image_features  : [bs, N, d]     Zlocal - local image embeddings
    all_text_features     : [n_disc, C, d] Tc - refined text embeddings
    mean_text_features    : [C, d]         Text embedding trung binh cua tung class
    kalign                : so vung anh cuc bo top-k duoc chon cho moi description, mac dinh kalign = 10

    return:
    logits : [bs, C]  = base_logits + uc
    """
    if not hasattr(get_description_aware_alignment_v3, "_printed"):
        print("DALA3 - get_description_aware_alignment_v3()")
        get_description_aware_alignment_v3._printed = True

    n_disc, n_cls, d = all_text_features.shape

    # Eq.1-2: local alignment (khong doi so voi ban truoc)
    sim = torch.einsum('bnd,icd->bcin', local_image_features, all_text_features)  # [bs,C,n_disc,N]
    N = sim.shape[-1]
    assert kalign <= N, (
        f"kalign ({kalign}) must be less than or equal to the number of local image regions N ({N})."
    )
    topk_sim, _ = sim.topk(dim=-1, k=kalign)                                      # [bs,C,n_disc,kalign]
    l_ci = topk_sim.mean(dim=-1)                                                  # [bs,C,n_disc]

    # Eq.3 (bien the): beta_i = softmax_i h(t_{c,i}, mean_text_c)
    mean_text_expand = mean_text_features.unsqueeze(0)                     # [1, C, d]
    sim_desc = (all_text_features * mean_text_expand).sum(dim=-1)          # [n_disc, C]  cosine vi da normalize
    beta = F.softmax(sim_desc, dim=0)                                      # softmax theo truc n_disc

   # Eq.4
    beta_b = beta.transpose(0, 1).unsqueeze(0)                             # [1, C, n_disc]
    uc = (l_ci * beta_b).sum(dim=-1)                                       # [bs, C]

    return uc


def get_supc_loss(g_img_feats, id_loc_feats, ood_loc_feats, text_stu, text_tea, label, n_class=99, topk=50):
    bs, k, d = id_loc_feats.shape
    _, n_disc, _ = text_tea.shape
    id_ex_label = label.unsqueeze(1).repeat(1, k)
    ood_ex_label = torch.full((bs,), n_class).cuda()
    text_ex_label = label.unsqueeze(1).repeat(1, n_disc)

    features = torch.cat([id_loc_feats, ood_loc_feats], dim=0)
    res_label = torch.cat([label, ood_ex_label], dim=0)

    loss = SupConLoss(temperature=0.5, base_temperature=0.5)(features=features, labels=res_label)
    return loss


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x, _, _, _ = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x

class Adapter(nn.Module):
    def __init__(self, d_model=None, scale=1.0, down_rate=8):
        super().__init__()

        self.scale = scale
        if scale == -1.0:
            # learnable scale
            self.scale = nn.Parameter(torch.ones(1, dtype=torch.float16), requires_grad=True)
        
        self.down_proj = nn.Linear(d_model, d_model // down_rate)
        self.non_linear_func = nn.GELU()
        self.up_proj = nn.Linear(d_model // down_rate, d_model)

        self.down_proj.half()
        self.up_proj.half()

        self._init_param()

    def _init_param(self):
        with torch.no_grad():
            nn.init.xavier_uniform_(self.down_proj.weight)
            nn.init.zeros_(self.up_proj.weight)
            nn.init.zeros_(self.down_proj.bias)
            nn.init.zeros_(self.up_proj.bias)

    def forward(self, x):
        residual = x

        down = self.down_proj(x)
        down = self.non_linear_func(down)
        up = self.up_proj(down)

        return up * self.scale + residual


class Adapter_Learner(nn.Module):
    def __init__(self, dim=768, layer_id=[11], attn=True, mlp=True, scale=1.0, down_rate=8):
        super().__init__()

        _adapter = Adapter(dim, scale, down_rate)

        # default: both vision/langauge transformers have 12 layers
        # should be modified if more layers are used, e.g., ViT-L
        if attn:
            self.adapt_attn = nn.ModuleList([deepcopy(_adapter) if i in layer_id else nn.Identity() for i in range(12)])
        else:
            self.adapt_attn = nn.ModuleList([nn.Identity() for _ in range(12)])

        if mlp:
            self.adapt_mlp = nn.ModuleList([deepcopy(_adapter) if i in layer_id else nn.Identity() for i in range(12)])
        else:
            self.adapt_mlp = nn.ModuleList([nn.Identity() for _ in range(12)])

    def forward(self, x, layer_id = None, pos = None):
        assert pos in ['attn', 'mlp']
        if pos == 'attn':
            return self.adapt_attn[layer_id](x)
        else:
            return self.adapt_mlp[layer_id](x)

class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
                # Adapter module for vision transformer
        if cfg.Adapter.Visual:
            self.visual_adapter_learner = Adapter_Learner(
                    clip_model.visual.ln_post.weight.shape[0],
                    cfg.Adapter.Layer_ID, cfg.Adapter.Attn, cfg.Adapter.MLP, 
                    cfg.Adapter.Scale, cfg.Adapter.Down_Rate
                )
        else:
            self.visual_adapter_learner = None

        # Adapter module for text transformer
        if cfg.Adapter.Text:
            self.text_adapter_learner = Adapter_Learner(
                    clip_model.ln_final.weight.shape[0],
                    cfg.Adapter.Layer_ID, cfg.Adapter.Attn, cfg.Adapter.MLP, 
                    cfg.Adapter.Scale, cfg.Adapter.Down_Rate
                )
        else:
            self.text_adapter_learner = None

        self.adapter_learners = nn.ModuleDict({
                "visual_adapter_learner": self.visual_adapter_learner,
                "text_adapter_learner": self.text_adapter_learner
            })

        self.device = torch.device("cuda")
        clip_model.to(self.device)
        self.image_encoder = clip_model.visual
        self.zs_img_encoder = deepcopy(clip_model.visual)
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        self.image_features_store = []
        self.cfg = cfg

        description_file = os.path.join('./description', 'BTXRD-7class-v1-g.json')
        # description_file = os.path.join('./description', 'BTXRD-7class-v2-g.json')
        # description_file = os.path.join('./description', f'{cfg.DATASET.NAME}.json')
        # description_file = os.path.join('./description', f'{cfg.DATASET.NAME}-15b.json')  #BTXRD-15b hiện giờ là BTXRD.json (để dễ chạy nhiều dataset khác nhau)
        print(f'Using description file: {description_file}')
        llm_descriptions = json.load(open(description_file))
        text_features = []
        template = CUSTOM_TEMPLATES[cfg.DATASET.NAME]
        all_prompt = []
        print(classnames)
        for classname in classnames:
            prompts = []
            prompt = template.format(classname.replace("_", " "))
            prompts.append(prompt)

            # get descriptions
            for i in range(50):
                prompt_desc = prompt + ' ' + llm_descriptions[classname.replace("_", " ")][i]
                prompts.append(prompt_desc)
            prompts = torch.cat([clip.tokenize(p) for p in prompts]).cuda()
            all_prompt.append(prompts)

            with torch.no_grad():
                with torch.cuda.amp.autocast():
                    text_features.append(clip_model.encode_text(prompts)) # n_desc x d
        self.all_prompt = torch.cat(all_prompt)

        #text_features = torch.cat(text_features)
        text_features = torch.cat(text_features).to(clip_model.dtype)   # (n_cls x n_desc) x d
        _, d = text_features.shape
        self.ndisc = 51
        text_features = text_features.view(self.ndisc, -1, d)
        self.all_text_features_tea = text_features / text_features.norm(dim=-1, keepdim=True)
        text_features = text_features.mean(dim=0)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        self.text_prototypes = self.all_text_features_tea    # ndisc, C, d

        self.text_features_tea = text_features

        # Bonder
        if cfg.is_bonder:
            self.bonder = CrossAttnBlock(512, drop=0.1, attn_drop=0.1)    #Dropout cho bonder
            self.bonder.to(self.dtype)

    def forward(self, image, mask=None, labels = None):
        updated_proto = None
        # teacher model
        with torch.no_grad():
            image_features_tea, local_image_features_tea, _ = self.zs_img_encoder(image.to(self.dtype))
            image_features_tea = image_features_tea / image_features_tea.norm(dim=-1, keepdim=True)
        
        image_features, local_image_features, _  = self.image_encoder(image.to(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        local_image_features = local_image_features / local_image_features.norm(dim=-1, keepdim=True)

        text_prototypes = self.text_prototypes.detach()
        n_disc, c, d = text_prototypes.shape
        id_loc_feats = None
        ood_loc_feats = None
        l2p = None
        l2p_tea = None
        if labels is not None and self.cfg.is_bonder:
            bs = labels.shape[0]
            l2p = text_prototypes[torch.arange(n_disc).view(-1, 1).expand(n_disc, bs), labels, :]
            l2p_tea = self.all_text_features_tea[torch.arange(n_disc).view(-1, 1).expand(n_disc, bs), labels, :]
            l2p = torch.transpose(l2p, 0, 1)
            l2p_tea = torch.transpose(l2p_tea, 0, 1)

            sim = local_image_features @ (l2p.mean(dim=1, keepdim=True).transpose(1,2))
            sim = sim.squeeze(-1)
            _, idx = torch.topk(input=sim, k=self.cfg.topk)
            _, idx_ood = torch.topk(input=sim, k=self.cfg.topk, largest=False)


            l2p_loc = l2p[:, 1:, :]
            selected_loc_img_feats = torch.gather(local_image_features, 1, idx.unsqueeze(-1).expand(-1, -1, d))

            id_loc_feats = selected_loc_img_feats
            ood_loc_feats = torch.gather(local_image_features, 1, idx_ood.unsqueeze(-1).expand(-1, -1, d))
            
            text_bias = self.bonder(l2p_loc, selected_loc_img_feats.detach())
            text_bias = text_bias / text_bias.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            alpha = self.cfg.lambda_value
            updated_proto = self.text_prototypes

            
            contra_labels = torch.arange(c).view(-1,1).cuda()
            mask = torch.eq(labels.unsqueeze(1), contra_labels.T).to(self.dtype).cuda()
            update_features = torch.matmul(mask.view(bs, c).transpose(0,1).unsqueeze(0).repeat(n_disc-1,1,1), text_bias.transpose(1, 0))
            proto_mask = torch.zeros(c, dtype=torch.int).cuda()
            proto_mask[labels] = 1
            proto_mask = proto_mask.view(1, -1, 1).repeat(n_disc, 1, d)
            update_features = torch.cat([self.text_prototypes[0:1, :, :], update_features], dim=0)
            updated_proto = (1-proto_mask) * updated_proto + proto_mask * (alpha * updated_proto + (1-alpha) * update_features)

            updated_proto_norm = updated_proto / updated_proto.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            updated_proto_mean = updated_proto_norm.mean(dim=0)
            updated_proto_mean_norm = updated_proto_mean / updated_proto_mean.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        else:
            updated_proto_norm = self.text_prototypes / self.text_prototypes.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            updated_proto_mean = updated_proto_norm.mean(dim=0)
            updated_proto_mean_norm = updated_proto_mean / updated_proto_mean.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        logit_scale = self.logit_scale.exp()

        logits = logit_scale * get_description_aware_alignment(image_features.detach(), local_image_features.detach(), updated_proto_norm, updated_proto_mean_norm, kalign=self.cfg.kalign)
        logits_local = logit_scale * get_description_aware_alignment(image_features, local_image_features, self.all_text_features_tea.detach(), self.text_features_tea.detach(), kalign=self.cfg.kalign)

        return logits, logits_local, image_features_tea, image_features, updated_proto_norm, id_loc_feats, ood_loc_feats, l2p, l2p_tea


@TRAINER_REGISTRY.register()
class LocProto(TrainerX):
    """Local regularized Context Optimization (LoCoOp).
    """

    def check_cfg(self, cfg):
        assert cfg.TRAINER.LOCOOP.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        # self.lambda_value = cfg.lambda_value
        self.top_k = cfg.topk
        self.label = []

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)
        # clip_model = load_clip_to_cpu_resized(cfg)   # [MỚI] nội suy positional embedding theo cfg.INPUT.SIZE

        if cfg.TRAINER.LOCOOP.PREC == "fp32" or cfg.TRAINER.LOCOOP.PREC == "amp":
            # CLIP's default precision is fp16
            clip_model.float()

        print("Building custom CLIP")
        self.model = CustomCLIP(cfg, classnames, clip_model)


        print("Turning off gradients in both the image and the text encoder")
        for name, param in self.model.named_parameters():
            # if ('image_encoder.transformer.resblocks.11.attn' in name or 'bonder' in name
            #         or (TRAIN_POS_EMBED and name == 'image_encoder.positional_embedding')):   # [MỚI] mở thêm positional embedding
            if 'image_encoder.transformer.resblocks.11.attn' in name or 'bonder' in name: # or 'attnpool' in name
                param.requires_grad_(True)
            else:
                param.requires_grad_(False)

        # Double check
        enabled = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                enabled.add(name)
        print(f"Parameters to be updated: {enabled}")

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model.adapter_learners, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        # NOTE: only give prompt_learner to the optimizer
        if "ViT" in cfg.MODEL.BACKBONE.NAME:
            self.optim = build_optimizer(self.model.image_encoder.transformer.resblocks[-1].attn, cfg.OPTIM)
            self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
            self.register_model("attn_learner", self.model.image_encoder.transformer.resblocks[-1].attn, self.optim,
                                self.sched)
            
            if cfg.is_bonder:
                cfg.OPTIM2 = deepcopy(cfg.OPTIM)
                # cfg.OPTIM2.LR = cfg.OPTIM.LR        # Phiên bản LR dùng chung
                # cfg.OPTIM2.LR = 1e-3                # Phiên bản riêng cho bonder
                cfg.OPTIM2.LR = 1.4e-3                # tăng lr ứng với bs 16
                # cfg.OPTIM2.LR = 2e-3                # tăng lr ứng với bs 32
                self.optim2 = build_optimizer(self.model.bonder, cfg.OPTIM2)
                self.sched2 = build_lr_scheduler(self.optim2, cfg.OPTIM2)
                self.register_model("bonder_learner", self.model.bonder, self.optim2,
                                    self.sched2)

            # [MỚI] Mở positional embedding của image encoder để huấn luyện.
            # Bọc cùng một Parameter trong nn.ParameterList để đăng ký như bonder: nhờ vậy optimizer, scheduler
            # và checkpoint ("pos_embed_learner") đều xử lý được; không đăng ký thì checkpoint sẽ KHÔNG lưu positional embedding.
            # if TRAIN_POS_EMBED:
            #     self.pe_holder = nn.ParameterList([self.model.image_encoder.positional_embedding])
            #     cfg.OPTIM3 = deepcopy(cfg.OPTIM)                                # [MỚI] bản sao riêng cho positional embedding
            #     # cfg.OPTIM3.LR = cfg.OPTIM.LR                                  # cùng LR với attn (cfg.OPTIM.LR)
            #     cfg.OPTIM3.LR = 8e-5                                          # [MỚI] LR riêng cho positional embedding
            #     self.optim3 = build_optimizer(self.pe_holder, cfg.OPTIM3)
            #     self.sched3 = build_lr_scheduler(self.optim3, cfg.OPTIM3)
            #     self.register_model("pos_embed_learner", self.pe_holder, self.optim3, self.sched3)
            #     print(f"[TRAIN_POS_EMBED] positional embedding {tuple(self.pe_holder[0].shape)}: "
            #           f"requires_grad={self.pe_holder[0].requires_grad}, lr={cfg.OPTIM3.LR:.1e}")

        elif "RN" in cfg.MODEL.BACKBONE.NAME:
            self.optim = build_optimizer(self.model.image_encoder.attnpool, cfg.OPTIM)
            self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
            self.register_model("attn_learner", self.model.image_encoder.attnpool, self.optim, self.sched)

        self.scaler = GradScaler() if cfg.TRAINER.LOCOOP.PREC == "amp" else None

        # Note that multi-gpu training could be slow because CLIP's size is
        # big, which slows down the copy operation in DataParallel
        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)

        prec = self.cfg.TRAINER.LOCOOP.PREC

        if prec == "amp":
            with autocast():
                output, output_local, img_feat_tea, img_feat_stu, text_stu = self.model(image)
                # calculate CoOp loss
                loss_id = F.cross_entropy(output, label)
                loss_distil_img = F.l1_loss(img_feat_tea, img_feat_stu,
                                      reduction='mean') * 10
                loss_distil_text = F.l1_loss(self.model.all_text_features_tea, text_stu,
                                      reduction='mean') * 25
                loss = loss_id + loss_distil_img + loss_distil_text

            self.optim.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optim)
            self.scaler.update()
        else:
            output, output_local, img_feat_tea, img_feat_stu, text_stu, id_loc_feats, ood_loc_feats, l2p, l2p_tea = self.model(image, labels=label)
            all_text_features_tea = self.model.all_text_features_tea.clone()
            loss_id = F.cross_entropy(output, label)
            loss_distil_img = F.l1_loss(img_feat_tea, img_feat_stu,
                                    reduction='mean') * 10            
            loss_distil_text = F.l1_loss(all_text_features_tea, text_stu,
                                    reduction='mean') * 30
            loss_id2 = F.cross_entropy(output_local, label)
            loss_supc = get_supc_loss(img_feat_stu, id_loc_feats, ood_loc_feats, l2p, l2p_tea, label, topk=self.top_k) * 0.5

            loss = loss_id + loss_id2 + loss_distil_img + loss_distil_text + loss_supc
            self.model_backward_and_update(loss)

        output_ens = output_local + 0.08 * output

        loss_summary = {
            "loss": loss.item(),
            "loss_id": loss_id.item(),
            "loss_id2": loss_id2.item(),
            "loss_distil_img": loss_distil_img.item(),
            "loss_distil_text": loss_distil_text.item(),
            "loss_supc": loss_supc.item(),
            "acc": compute_accuracy(output_ens, label)[0].item(),
        }

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        self.model.text_prototypes = text_stu.detach()
        return loss_summary

    def parse_batch_train(self, batch):
        input = batch["img"]
        label = batch["label"]
        input = input.to(self.device)
        label = label.to(self.device)
        return input, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()

        # By default, the best model is loaded
        model_file = "model-best.pth.tar"

        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)

        for name in names:
            model_path = osp.join(directory, name, model_file)

            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]

            # Ignore fixed token vectors
            if "token_prefix" in state_dict:
                del state_dict["token_prefix"]

            if "token_suffix" in state_dict:
                del state_dict["token_suffix"]

            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            # set strict=False
            self._models[name].load_state_dict(state_dict, strict=False)


    @torch.no_grad()
    def test(self, split=None):
        """A generic testing pipeline."""
        self.model.image_features_store = []
        self.set_model_mode("eval")
        self.evaluator.reset()

        if split is None:
            split = self.cfg.TEST.SPLIT

        if split == "val" and self.val_loader is not None:
            data_loader = self.val_loader
        elif split == "test":
            split = "test"  # in case val_loader is None
            data_loader = self.test_loader
        else:
            split = "train"
            data_loader = self.train_loader_x

        print(f"Evaluate on the *{split}* set")

        if self.cfg.use_refined:
            self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
            print("Load refined text embedding")

        for batch_idx, batch in enumerate(tqdm(data_loader)):
            input, label = self.parse_batch_test(batch)

            multi_crop = input.dim() == 5
            if multi_crop:
                bsz, k_crops = input.shape[0], input.shape[1]
                input = input.view(bsz * k_crops, *input.shape[2:])

            output = self.model_inference(input)
            if len(output) >= 2:
                if self.cfg.use_refined:
                    output = output[1] + 0.08 * output[0]
                else:
                    output = output[1]

            if multi_crop:
                output = output.view(bsz, k_crops, -1)
                crop3_logits = output[:, :3, :]
                full_view = output[:, 3, :]

                crop3_avg = crop3_logits.max(dim=1)[0]               # (B, C) - logit lớn nhất qua 3 crop
                output = 0.7 * crop3_avg + 0.3 * full_view

            self.label.append(label)
            self.evaluator.process(output, label)

        results = self.evaluator.evaluate()
    
        for k, v in results.items():
            tag = f"{split}/{k}"
            self.write_scalar(tag, v, self.epoch)
    
        return list(results.values())[0]


    @torch.no_grad()
    def test_ood(self, data_loader, T):
        """Test-time OOD detection pipeline."""
        self.model.image_features_store = []
        to_np = lambda x: x.data.cpu().numpy()
        concat = lambda x: np.concatenate(x, axis=0)

        self.set_model_mode("eval")
        self.evaluator.reset()

        glmcm_score = []
        mcm_score = []
        for batch_idx, batch in enumerate(tqdm(data_loader)):
            (images, labels, *id_flag) = batch
            if isinstance(images, str):
                images, label = self.parse_batch_test(batch)
            else:
                images = images.cuda()
            images = images.cuda()

            multi_crop = images.dim() == 5
            if multi_crop:
                bsz, k_crops = images.shape[0], images.shape[1]
                images = images.view(bsz * k_crops, *images.shape[2:])

            output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
            if self.cfg.use_refined:
                output = output_local + 0.08 * output
            else:
                output = output_local.clone()     #Nếu không clone() thì cả hai cùng trỏ 1 chỗ, hai dòng chia bên dưới sẽ thành chia 10.000
                # output = output_local
            output /= 100.0
            output_local /= 100.0

            if multi_crop:
                output = output.view(bsz, k_crops, -1)
                crop3_logits = output[:, :3, :]
                full_view = output[:, 3, :]

                crop3_max = crop3_logits.max(dim=1)[0]                    # (B, C)
                output = 0.7 * crop3_max + 0.3 * full_view

            smax_global = F.softmax(output / T, dim=-1)
            smax_global = to_np(smax_global)
            mcm_global_score = -np.max(smax_global, axis=1)
            mcm_score.append(mcm_global_score)

        return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()



    """==================== OOD SCORING ====== START ========================="""

    """Hàm test_ood() sử dụng ENERGY SCORE"""
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    
    #     if not hasattr(self, "_printed_T"):
    #         print(f"[ENERGY score] T = {T}")
    #         self._printed_T = True
        
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     energy_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output + 0.8 * output_local
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             crop3_logits = output[:, :3, :]
    #             full_view = output[:, 3, :]

    #             crop3_max = crop3_logits.max(dim=1)[0]                    # (B, C)
    #             output = 0.7 * crop3_max + 0.3 * full_view

    #         # Energy score: E(x) = -T * logsumexp(u_c / T)
    #         energy_batch = -T * to_np(torch.logsumexp(output / T, dim=-1))
    #         energy_score.append(energy_batch)

    #     return concat(energy_score)[:len(data_loader.dataset)].copy(), concat(energy_score)[:len(data_loader.dataset)].copy(), concat(energy_score)[:len(data_loader.dataset)].copy(), concat(energy_score)[:len(data_loader.dataset)].copy()


    """Hàm test_ood() sử dụng ENTROPY SCORE"""
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""

    #     if not hasattr(self, "_printed_T"):
    #         print(f"[ENTROPY score] T = {T}")
    #         self._printed_T = True
    
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     entropy_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output + 0.8 * output_local
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             crop3_logits = output[:, :3, :]
    #             full_view = output[:, 3, :]

    #             crop3_max = crop3_logits.max(dim=1)[0]                    # (B, C)
    #             output = 0.7 * crop3_max + 0.3 * full_view

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         # Predictive entropy: H cao -> khả năng OOD cao
    #         entropy_batch = -np.sum(smax_global * np.log(smax_global + 1e-12), axis=1)
    #         entropy_score.append(entropy_batch)

    #     return concat(entropy_score)[:len(data_loader.dataset)].copy(), concat(entropy_score)[:len(data_loader.dataset)].copy(), concat(entropy_score)[:len(data_loader.dataset)].copy(), concat(entropy_score)[:len(data_loader.dataset)].copy()


    """Hàm test_ood() sử dụng GEN SCORE"""
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     gen_score = []
    #     gamma = 0.1

    #     if not hasattr(self, "_printed_T"):
    #         print(f"[GEN score] T = {T}, gamma = {gamma}")
    #         self._printed_T = True
    
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output + 0.8 * output_local
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             crop3_logits = output[:, :3, :]
    #             full_view = output[:, 3, :]

    #             crop3_max = crop3_logits.max(dim=1)[0]                    # (B, C)
    #             output = 0.7 * crop3_max + 0.3 * full_view

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         # GEN thấp -> phân phối lệch (peaked) -> ID; GEN cao -> phân phối đều -> OOD
    #         gen_batch = np.sum(np.power(smax_global, gamma) * np.power(1 - smax_global, gamma), axis=1)
    #         gen_score.append(gen_batch)

    #     return concat(gen_score)[:len(data_loader.dataset)].copy(), concat(gen_score)[:len(data_loader.dataset)].copy(), concat(gen_score)[:len(data_loader.dataset)].copy(), concat(gen_score)[:len(data_loader.dataset)].copy()


    """==================== OOD SCORING ======  END  ========================="""



    """==================== FUSION VIEW ====== START ========================="""

    """----------- 3 CROP và 1 FULL - LOGITS --------------"""

    """Hàm test() cho transform tạo 3 CROP và 1 FULL - kết hợp dựa trên LOGITS """
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.08 * output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)          # (B, 4, C): 3 crop + 1 full
    #             crop3_avg = output[:, :3, :].mean(dim=1)          # raw logits, không softmax
    #             full_view = output[:, 3, :]
    #             output = 0.7 * crop3_avg + 0.3 * full_view

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()
    
    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)
    
    #     return list(results.values())[0]


    """Hàm test_ood() cho transform tạo 3 CROP và 1 FULL - kết hợp dựa trên LOGITS """
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.08 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = 0.7 * output[:, :3, :].mean(dim=1) + 0.3 * output[:, 3, :]   # combine trên logits thô

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()


    """----------- 3 CROP và 1 FULL - SOFTMAX --------------"""

    """Hàm test() cho transform tạo 3 CROP và 1 FULL - kết hợp dựa trên SOFTMAX """
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.08 * output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = F.softmax(output, dim=-1)
    #             crop3_avg = output[:, :3, :].mean(dim=1)
    #             full_view = output[:, 3, :]
    #             output = 0.7 * crop3_avg + 0.3 * full_view

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()
    
    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)
    
    #     return list(results.values())[0]


    """Hàm test_ood() cho transform tạo 3 CROP và 1 FULL - kết hợp dựa trên SOFTMAX """
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.08 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         smax_global = F.softmax(output / T, dim=-1)
    #         if multi_crop:
    #             smax_global = smax_global.view(bsz, k_crops, -1)
    #             smax_global = 0.7 * smax_global[:, :3, :].mean(dim=1) + 0.3 * smax_global[:, 3, :]

    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()


    """----------- 3 CROP và 1 FULL - CONFIDENCE --------------"""

    """Hàm test() cho transform tạo 3 CROP và 1 FULL - kết hợp dựa trên độ tự tin CONFIDENCE """
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.08 * output[0]      #origin
    #                 #output = output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)            # (B, 4, C)
    #             crop3_logits = output[:, :3, :]                     # (B, 3, C)
    #             full_view = output[:, 3, :]                          # (B, C)

    #             probs3 = F.softmax(crop3_logits, dim=-1)
    #             conf = probs3.max(dim=-1, keepdim=True)[0]          # (B, 3, 1)
    #             weights = conf / conf.sum(dim=1, keepdim=True)       # (B, 3, 1), tổng=1 theo 3 crop
    #             crop3_avg = (crop3_logits * weights).sum(dim=1)      # weighted trên logits, không phải probs

    #             output = 0.7 * crop3_avg + 0.3 * full_view

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()
    
    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)
    
    #     return list(results.values())[0]
    

    """Hàm test_ood() cho transform tạo 3 CROP và 1 FULL - kết hợp dựa trên độ tự tin CONFIDENCE """
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.08 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)                 # (B, 4, C)
    #             crop3_logits = output[:, :3, :]                          # (B, 3, C)
    #             full_view = output[:, 3, :]                               # (B, C)

    #             probs3 = F.softmax(crop3_logits / T, dim=-1)
    #             conf = probs3.max(dim=-1, keepdim=True)[0]               # (B, 3, 1)
    #             weights = conf / conf.sum(dim=1, keepdim=True)
    #             crop3_avg = (crop3_logits * weights).sum(dim=1)           # weighted trên logits thô

    #             output = 0.7 * crop3_avg + 0.3 * full_view

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()



    """----------- 3 CROP và 1 FULL - MAX - BASELINE --------------"""

    """Hàm test() cho transform tạo 3 CROP và 1 FULL - kết hợp dựa trên dự đoán lớn nhất MAX -- BASELINE"""
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.08 * output[0]      #origin
    #                 #output = output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             crop3_logits = output[:, :3, :]
    #             full_view = output[:, 3, :]

    #             crop3_avg = crop3_logits.max(dim=1)[0]               # (B, C) - logit lớn nhất qua 3 crop
    #             output = 0.7 * crop3_avg + 0.3 * full_view

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()
    
    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)
    
    #     return list(results.values())[0]


    """Hàm test_ood() cho transform tạo 3 CROP và 1 FULL - kết hợp dựa trên dự đoán lớn nhất MAX -- BASELINE """
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.08 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             crop3_logits = output[:, :3, :]
    #             full_view = output[:, 3, :]

    #             crop3_max = crop3_logits.max(dim=1)[0]                    # (B, C)
    #             output = 0.7 * crop3_max + 0.3 * full_view

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()



    """----------- 3 CROP và 1 FULL - CHIA ĐỀU - LOGITS --------------"""

    """Hàm test() cho transform tạo 3 CROP và 1 FULL - CHIA ĐỀU - LOGITS """
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.08 * output[0]      #origin
    #                 #output = output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = output.mean(dim=1)

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()
    
    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)
    
    #     return list(results.values())[0]


    """Hàm test_ood() cho transform tạo 3 CROP và 1 FULL - CHIA ĐỀU - LOGITS"""
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.08 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = output.mean(dim=1)   # trung bình đều trên logits thô, qua cả 4 view

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()



    """----------- 3 CROP và 1 FULL - CHIA ĐỀU - SOFTMAX --------------"""
    
    """Hàm test() cho transform tạo 3 CROP và 1 FULL - CHIA ĐỀU - SOFTMAX"""
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.08 * output[0]      #origin
    #                 #output = output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = F.softmax(output, dim=-1).mean(dim=1)

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()
    
    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)
    
    #     return list(results.values())[0]


    """Hàm test_ood() cho transform tạo 3 CROP và 1 FULL - CHIA ĐỀU - SOFTMAX"""
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.08 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         smax_global = F.softmax(output / T, dim=-1)
    #         if multi_crop:
    #             smax_global = smax_global.view(bsz, k_crops, -1)
    #             smax_global = smax_global.mean(dim=1)   # trung bình đều trên probs, qua cả 4 view

    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()


    """----------- 3 CROP và 1 FULL - CHIA ĐỀU - CONFIDENCE --------------"""

    """Hàm test() cho transform tạo 3 CROP và 1 FULL - CHIA ĐỀU - CONFIDENCE"""
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.08 * output[0]      #origin
    #                 #output = output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             probs = F.softmax(output, dim=-1)
    #             conf = probs.max(dim=-1, keepdim=True)[0]
    #             weights = conf / conf.sum(dim=1, keepdim=True)
    #             output = (output * weights).sum(dim=1)

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()
    
    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)
    
    #     return list(results.values())[0]


    """Hàm test_ood() cho transform tạo 3 CROP và 1 FULL - CHIA ĐỀU - CONFIDENCE"""
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.08 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)               # (B, 4, C)
    #             probs = F.softmax(output / T, dim=-1)
    #             conf = probs.max(dim=-1, keepdim=True)[0]              # (B, 4, 1)
    #             weights = conf / conf.sum(dim=1, keepdim=True)          # tổng=1 qua cả 4 view
    #             output = (output * weights).sum(dim=1)                   # weighted trên logits thô

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()



    """----------- 3 CROP và 1 FULL - CHIA ĐỀU - MAX --------------"""

    """Hàm test() cho transform tạo 3 CROP và 1 FULL - CHIA ĐỀU - MAX"""
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.08 * output[0]      #origin
    #                 #output = output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = output.max(dim=1)[0]

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()
    
    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)
    
    #     return list(results.values())[0]


    """Hàm test_ood() cho transform tạo 3 CROP và 1 FULL - CHIA ĐỀU - MAX"""
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.08 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = output.max(dim=1)[0]   # max qua cả 4 view, trên logits thô

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()


    """==================== FUSION VIEW ====== END ========================="""



    """==================== TEST ====== START ========================="""

    """Hàm test() cho transform CENTER-CROP và RESIZE thẳng về 224 x 224 """
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)
    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.05 * output[0]
    #             else:
    #                 output = output[1]
    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()

    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)

    #     return list(results.values())[0]



    """Hàm test() cho transform tạo 3 CROP - kết hợp dựa trên LOGITS """ 
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.05 * output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = output.mean(dim=1)

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()

    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)

    #     return list(results.values())[0]


    """Hàm test() cho transform tạo 3 CROP - kết hợp dựa trên SOFTMAX """
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.05 * output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = F.softmax(output, dim=-1).mean(dim=1)

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()

    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)

    #     return list(results.values())[0]

    
    """Hàm test() cho transform tạo 3 CROP - kết hợp dựa trên độ tự tin dự đoán CONFIDENCE """
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.05 * output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             probs = F.softmax(output, dim=-1)
    #             conf = probs.max(dim=-1, keepdim=True)[0]       
    #             weights = conf / conf.sum(dim=1, keepdim=True)
    #             output = (output * weights).sum(dim=1)         # weighted average trên logits, không phải probs

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()

    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)

    #     return list(results.values())[0]
    

    """Hàm test() cho transform tạo 3 CROP - kết hợp dựa trên dự đoán lớn nhất MAX """
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.05 * output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = output.max(dim=1)[0]     # (B, C) - lấy logit cao nhất mỗi class qua 3 crop

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()

    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)

    #     return list(results.values())[0]



    """Hàm test() cho transform tạo 3 CROP và 1 FULL - kết hợp dựa trên LOGITS """
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.05 * output[0]      #origin
    #                 #output = output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)          # (B, 4, C): 3 crop + 1 full
    #             crop3_avg = output[:, :3, :].mean(dim=1)          # raw logits, không softmax
    #             full_view = output[:, 3, :]
    #             output = 0.7 * crop3_avg + 0.3 * full_view

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()
    
    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)
    
    #     return list(results.values())[0]


    """Hàm test() cho transform tạo 3 CROP và 1 FULL - kết hợp dựa trên SOFTMAX """
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.05 * output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = F.softmax(output, dim=-1)
    #             crop3_avg = output[:, :3, :].mean(dim=1)
    #             full_view = output[:, 3, :]
    #             output = 0.7 * crop3_avg + 0.3 * full_view

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()
    
    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)
    
    #     return list(results.values())[0]


    """Hàm test() cho transform tạo 3 CROP và 1 FULL - kết hợp dựa trên độ tự tin CONFIDENCE """
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.05 * output[0]      #origin
    #                 #output = output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)            # (B, 4, C)
    #             crop3_logits = output[:, :3, :]                     # (B, 3, C)
    #             full_view = output[:, 3, :]                          # (B, C)

    #             probs3 = F.softmax(crop3_logits, dim=-1)
    #             conf = probs3.max(dim=-1, keepdim=True)[0]          # (B, 3, 1)
    #             weights = conf / conf.sum(dim=1, keepdim=True)       # (B, 3, 1), tổng=1 theo 3 crop
    #             crop3_avg = (crop3_logits * weights).sum(dim=1)      # weighted trên logits, không phải probs

    #             output = 0.7 * crop3_avg + 0.3 * full_view

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()
    
    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)
    
    #     return list(results.values())[0]
    

    """Hàm test() cho transform tạo 3 CROP và 1 FULL - kết hợp dựa trên dự đoán lớn nhất MAX -- CHỌN """
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.05 * output[0]      #origin
    #                 #output = output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             crop3_logits = output[:, :3, :]
    #             full_view = output[:, 3, :]

    #             crop3_avg = crop3_logits.max(dim=1)[0]               # (B, C) - logit lớn nhất qua 3 crop
    #             output = 0.7 * crop3_avg + 0.3 * full_view

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()
    
    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)
    
    #     return list(results.values())[0]



    """Hàm test() cho transform tạo 3 CROP và 1 FULL - CHIA ĐỀU - LOGITS """
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.05 * output[0]      #origin
    #                 #output = output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = output.mean(dim=1)

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()
    
    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)
    
    #     return list(results.values())[0]

    
    """Hàm test() cho transform tạo 3 CROP và 1 FULL - CHIA ĐỀU - SOFTMAX"""
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.05 * output[0]      #origin
    #                 #output = output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = F.softmax(output, dim=-1).mean(dim=1)

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()
    
    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)
    
    #     return list(results.values())[0]


    """Hàm test() cho transform tạo 3 CROP và 1 FULL - CHIA ĐỀU - CONFIDENCE"""
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.05 * output[0]      #origin
    #                 #output = output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             probs = F.softmax(output, dim=-1)
    #             conf = probs.max(dim=-1, keepdim=True)[0]
    #             weights = conf / conf.sum(dim=1, keepdim=True)
    #             output = (output * weights).sum(dim=1)

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()
    
    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)
    
    #     return list(results.values())[0]


    """Hàm test() cho transform tạo 3 CROP và 1 FULL - CHIA ĐỀU - MAX"""
    # @torch.no_grad()
    # def test(self, split=None):
    #     """A generic testing pipeline."""
    #     self.model.image_features_store = []
    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     if split is None:
    #         split = self.cfg.TEST.SPLIT

    #     if split == "val" and self.val_loader is not None:
    #         data_loader = self.val_loader
    #     elif split == "test":
    #         split = "test"  # in case val_loader is None
    #         data_loader = self.test_loader
    #     else:
    #         split = "train"
    #         data_loader = self.train_loader_x

    #     print(f"Evaluate on the *{split}* set")

    #     if self.cfg.use_refined:
    #         self.model.text_prototypes = torch.load(osp.join(self.output_dir, 'proto.pth'))
    #         print("Load refined text embedding")

    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         input, label = self.parse_batch_test(batch)

    #         multi_crop = input.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = input.shape[0], input.shape[1]
    #             input = input.view(bsz * k_crops, *input.shape[2:])

    #         output = self.model_inference(input)
    #         if len(output) >= 2:
    #             if self.cfg.use_refined:
    #                 output = output[1] + 0.05 * output[0]      #origin
    #                 #output = output[0]
    #             else:
    #                 output = output[1]

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = output.max(dim=1)[0]

    #         self.label.append(label)
    #         self.evaluator.process(output, label)

    #     results = self.evaluator.evaluate()
    
    #     for k, v in results.items():
    #         tag = f"{split}/{k}"
    #         self.write_scalar(tag, v, self.epoch)
    
    #     return list(results.values())[0]


    """====================== TEST ====== END ============================"""



    """===================== TEST OOD ====== START ========================="""

    """Hàm test_ood() cho transform CENTER-CROP và RESIZE thẳng về 224 x 224"""
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()
    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.05 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0
    #         smax_global = to_np(F.softmax(output/T, dim=-1))  
    #         smax_local = to_np(F.softmax(output_local/T, dim=-1))
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()



    """Hàm test_ood() cho transform tạo 3 CROP - kết hợp dựa trên LOGITS """
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.05 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1).mean(dim=1)   # average raw logits trước softmax

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()


    """Hàm test_ood() cho transform tạo 3 CROP - kết hợp dựa trên SOFTMAX """
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.05 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         smax_global = F.softmax(output / T, dim=-1)
    #         if multi_crop:
    #             smax_global = smax_global.view(bsz, k_crops, -1).mean(dim=1)   # average probs sau softmax

    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()

        
    """Hàm test_ood() cho transform tạo 3 CROP - kết hợp dựa trên độ tự tin dự đoán CONFIDENCE """
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.05 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)                # (B, k, C)
    #             probs = F.softmax(output / T, dim=-1)
    #             conf = probs.max(dim=-1, keepdim=True)[0]               # (B, k, 1)
    #             weights = conf / conf.sum(dim=1, keepdim=True)
    #             output = (output * weights).sum(dim=1)                   # weighted trên logits thô

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()
        

    """Hàm test_ood() cho transform tạo 3 CROP - kết hợp dựa trên dự đoán lớn nhất MAX """
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.05 * output
                
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1).max(dim=1)[0]    # (B, C)

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()



    """Hàm test_ood() cho transform tạo 3 CROP và 1 FULL - kết hợp dựa trên LOGITS """
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.05 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = 0.7 * output[:, :3, :].mean(dim=1) + 0.3 * output[:, 3, :]   # combine trên logits thô

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()
        

    """Hàm test_ood() cho transform tạo 3 CROP và 1 FULL - kết hợp dựa trên SOFTMAX """
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.05 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         smax_global = F.softmax(output / T, dim=-1)
    #         if multi_crop:
    #             smax_global = smax_global.view(bsz, k_crops, -1)
    #             smax_global = 0.7 * smax_global[:, :3, :].mean(dim=1) + 0.3 * smax_global[:, 3, :]

    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()
        

    """Hàm test_ood() cho transform tạo 3 CROP và 1 FULL - kết hợp dựa trên độ tự tin CONFIDENCE """
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.05 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)                 # (B, 4, C)
    #             crop3_logits = output[:, :3, :]                          # (B, 3, C)
    #             full_view = output[:, 3, :]                               # (B, C)

    #             probs3 = F.softmax(crop3_logits / T, dim=-1)
    #             conf = probs3.max(dim=-1, keepdim=True)[0]               # (B, 3, 1)
    #             weights = conf / conf.sum(dim=1, keepdim=True)
    #             crop3_avg = (crop3_logits * weights).sum(dim=1)           # weighted trên logits thô

    #             output = 0.7 * crop3_avg + 0.3 * full_view

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()


    """Hàm test_ood() cho transform tạo 3 CROP và 1 FULL - kết hợp dựa trên dự đoán lớn nhất MAX -- CHỌN """
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.05 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             crop3_logits = output[:, :3, :]
    #             full_view = output[:, 3, :]

    #             crop3_max = crop3_logits.max(dim=1)[0]                    # (B, C)
    #             output = 0.7 * crop3_max + 0.3 * full_view

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()


    """Hàm test_ood() cho transform tạo 3 CROP và 1 FULL - CHIA ĐỀU - LOGITS"""
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.05 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = output.mean(dim=1)   # trung bình đều trên logits thô, qua cả 4 view

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()


    """Hàm test_ood() cho transform tạo 3 CROP và 1 FULL - CHIA ĐỀU - SOFTMAX"""
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.05 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         smax_global = F.softmax(output / T, dim=-1)
    #         if multi_crop:
    #             smax_global = smax_global.view(bsz, k_crops, -1)
    #             smax_global = smax_global.mean(dim=1)   # trung bình đều trên probs, qua cả 4 view

    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()


    """Hàm test_ood() cho transform tạo 3 CROP và 1 FULL - CHIA ĐỀU - CONFIDENCE"""
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.05 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)               # (B, 4, C)
    #             probs = F.softmax(output / T, dim=-1)
    #             conf = probs.max(dim=-1, keepdim=True)[0]              # (B, 4, 1)
    #             weights = conf / conf.sum(dim=1, keepdim=True)          # tổng=1 qua cả 4 view
    #             output = (output * weights).sum(dim=1)                   # weighted trên logits thô

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()


    """Hàm test_ood() cho transform tạo 3 CROP và 1 FULL - CHIA ĐỀU - MAX"""
    # @torch.no_grad()
    # def test_ood(self, data_loader, T):
    #     """Test-time OOD detection pipeline."""
    #     self.model.image_features_store = []
    #     to_np = lambda x: x.data.cpu().numpy()
    #     concat = lambda x: np.concatenate(x, axis=0)

    #     self.set_model_mode("eval")
    #     self.evaluator.reset()

    #     glmcm_score = []
    #     mcm_score = []
    #     for batch_idx, batch in enumerate(tqdm(data_loader)):
    #         (images, labels, *id_flag) = batch
    #         if isinstance(images, str):
    #             images, label = self.parse_batch_test(batch)
    #         else:
    #             images = images.cuda()
    #         images = images.cuda()

    #         multi_crop = images.dim() == 5
    #         if multi_crop:
    #             bsz, k_crops = images.shape[0], images.shape[1]
    #             images = images.view(bsz * k_crops, *images.shape[2:])

    #         output, output_local, _, _, _, _, _, _, _ = self.model_inference(images)
    #         if self.cfg.use_refined:
    #             output = output_local + 0.05 * output
    #         else:
    #             output = output_local
    #         output /= 100.0
    #         output_local /= 100.0

    #         if multi_crop:
    #             output = output.view(bsz, k_crops, -1)
    #             output = output.max(dim=1)[0]   # max qua cả 4 view, trên logits thô

    #         smax_global = F.softmax(output / T, dim=-1)
    #         smax_global = to_np(smax_global)
    #         mcm_global_score = -np.max(smax_global, axis=1)
    #         mcm_score.append(mcm_global_score)

    #     return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(mcm_score)[:len(data_loader.dataset)].copy()


    """========================== TEST OOD ======= END ============================"""
    

    @torch.no_grad()
    def test_ood1(self, data_loader, T):
        """Test-time OOD detection pipeline."""
        # self.model.image_features_store = []
        to_np = lambda x: x.data.cpu().numpy()
        concat = lambda x: np.concatenate(x, axis=0)

        self.set_model_mode("eval")
        self.evaluator.reset()

        glmcm_score = []
        mcm_score = []
        loc_score = []
        for batch_idx, batch in enumerate(tqdm(data_loader)):
            (images, labels, *id_flag) = batch
            if isinstance(images, str):
                images, label = self.parse_batch_test(batch)
                labels = label
            else:
                images = images.cuda()
                labels = labels.cuda()
            images = images.cuda()
            output, output_local, zs_output, zs_local = self.model_inference(images)
            pred = torch.argmax(output, dim=-1)
            batch_size, num_of_local_feature, _ = output_local.shape
            output_local_ = zs_local.view(batch_size * num_of_local_feature, -1)

            selected = entropy_select_topk2(p=output_local_, top_k=self.cfg.topk, label=labels)
            selected = selected.view(batch_size, num_of_local_feature)
            attention_mask = torch.zeros((batch_size, 1), dtype=torch.bool, device=output.device)
            attention_mask = torch.cat((attention_mask, selected), dim=1)
            output2, _, zs_output2, _ = self.model_inference(images, mask=attention_mask)

            output /= 100.0
            output_local /= 100.0
            output2 /= 100.0
            smax_global0 = to_np(F.softmax(output/T, dim=-1))
            smax_global = to_np(output)
            smax_local = to_np(F.softmax(output_local/T, dim=-1))
            smax_global2 = to_np(output2)
            mcm_global_score = -np.max(smax_global, axis=1)
            mcm_global_score0 = -np.max(smax_global0, axis=1)
            contr_score = -np.max(np.abs(smax_global+0.5*(to_np(zs_output)-to_np(zs_output2))), axis=1)
            mcm_local_score = -np.max(smax_local, axis=(1, 2))
            mcm_score.append(mcm_global_score)
            glmcm_score.append(contr_score)
            loc_score.append(mcm_local_score)

        return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(glmcm_score)[:len(data_loader.dataset)].copy(), concat(loc_score)[:len(data_loader.dataset)].copy()

    @torch.no_grad()
    def test_visualize(self, img_path, label):
        """code for visualization results"""
        self.set_model_mode("eval")
        self.evaluator.reset()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, preprocess = clip.load("ViT-B/16", device=device)

        image = preprocess(Image.open(img_path)).unsqueeze(0).to(device)
        output, output_local = self.model_inference(image)

        num_regions = output_local.shape[1]
        label = torch.tensor(label).cuda()
        label_repeat = label.repeat_interleave(num_regions)
        output_local = F.softmax(output_local, dim=-1)

        output_local = output_local.view(num_regions, -1)

        # -----top 200--------
        pred_topk = torch.topk(output_local, k=200, dim=1)[1]
        contains_label = pred_topk.eq(torch.tensor(label_repeat).unsqueeze(1)).any(dim=1)

        return contains_label
