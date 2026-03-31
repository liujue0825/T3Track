import torch

from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
from . import BaseActor
from ...utils.ce_utils import generate_mask_cond, adjust_keep_rate
from ...utils.heapmap_utils import generate_heatmap


class OSTrackActor(BaseActor):
    """ Actor for training OSTrack models """

    def __init__(self, net, objective, loss_weight, settings, cfg=None):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.bs = self.settings.batchsize  # batch size
        self.cfg = cfg

    def __call__(self, data):
        """
        args:
            data - The input data, should contain the fields 'template', 'search', 'gt_bbox'.
            template_images: (N_t, batch, 3, H, W)
            search_images: (N_s, batch, 3, H, W)
        returns:
            loss    - the training loss
            status  -  dict containing detailed losses
        """
        # forward pass
        forward_out_dict, backward_out_dict = self.forward_pass(data)

        # compute losses
        loss, status = self.compute_losses(forward_out_dict, backward_out_dict, data)

        return loss, status

    def forward_pass(self, data):
        # currently only support 1 template and 1 search region
        assert len(data['template_images']) == 2
        assert len(data['search_images']) == 1

        template_list = []
        for i in range(len(data['template_images'])):
            template_img_i = data['template_images'][i].view(-1, *data['template_images'].shape[2:])
            # template_att_i = data['template_att'][i].view(-1, *data['template_att'].shape[2:])
            template_list.append(template_img_i)

        search_img = data['search_images'][0].view(-1, *data['search_images'].shape[2:])  # (batch, 3, 320, 320)
        # search_att = data['search_att'][0].view(-1, *data['search_att'].shape[2:])  # (batch, 320, 320)

        box_mask_z = None
        ce_keep_rate = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            box_mask_z = generate_mask_cond(self.cfg, template_list[0].shape[0], template_list[0].device,
                                            data['template_anno'][0])

            ce_start_epoch = self.cfg.TRAIN.CE_START_EPOCH
            ce_warm_epoch = self.cfg.TRAIN.CE_WARM_EPOCH
            ce_keep_rate = adjust_keep_rate(data['epoch'], warmup_epochs=ce_start_epoch,
                                            total_epochs=ce_start_epoch + ce_warm_epoch,
                                            ITERS_PER_EPOCH=1,
                                            base_keep_rate=self.cfg.MODEL.BACKBONE.CE_KEEP_RATIO[0])

        if len(template_list) == 1:
            template_list = template_list[0]

        # 前向跟踪结果
        forward_dict = self.net(template=template_list[0],
                                search=search_img,
                                ce_template_mask=box_mask_z,
                                ce_keep_rate=ce_keep_rate,
                                return_last_attn=False,
                                infer=False)
        # 反向跟踪结果
        backward_dict = self.net(template=template_list[1],
                                 search=search_img,
                                 ce_template_mask=box_mask_z,
                                 ce_keep_rate=ce_keep_rate,
                                 return_last_attn=False,
                                 infer=False)

        return forward_dict, backward_dict

    def compute_losses(self, forward_out_dict, backward_out_dict, gt_dict, return_status=True):
        """
        forward_out_dict: 前向跟踪结果
        backward_out_dict: 反向跟踪结果
        """
        pred_dict = [forward_out_dict, backward_out_dict]
        total_status = {}

        # generate gt gaussian map
        gt_gaussian_maps = generate_heatmap(gt_dict['search_anno'], self.cfg.DATA.SEARCH.SIZE,
                                            self.cfg.MODEL.BACKBONE.STRIDE)
        # get GT
        gt_bbox = gt_dict['search_anno'][0]  # (Ns, batch, 4) (x1,y1,w,h) -> (batch, 4)
        gt_gaussian_maps = gt_gaussian_maps[-1].unsqueeze(1)

        # NOTE: tracking loss
        tracking_loss = torch.tensor(0., dtype=torch.float).cuda()
        avg_iou = 0.0
        pred_boxes_vec_list = []
        for i in range(len(pred_dict)):
            # Get boxes
            pred_boxes = pred_dict[i]['pred_boxes']
            if torch.isnan(pred_boxes).any():
                raise ValueError("Network outputs is NAN! Stop Training")
            num_queries = pred_boxes.size(1)
            pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4)  # (B,N,4) --> (BN,4) (x1,y1,x2,y2)
            gt_boxes_vec = box_xywh_to_xyxy(gt_bbox)[:, None, :].repeat((1, num_queries, 1)).view(-1, 4).clamp(
                min=0.0,
                max=1.0)  # (B,4) --> (B,1,4) --> (B,N,4)
            pred_boxes_vec_list.append(pred_boxes_vec)
            # compute giou and iou
            try:
                giou_loss, iou = self.objective['giou'](pred_boxes_vec, gt_boxes_vec)  # (BN,4) (BN,4)
            except:
                giou_loss, iou = torch.tensor(0.0).cuda(), torch.tensor(0.0).cuda()

            # compute l1 loss
            try:
                l1_loss = self.objective['l1'](pred_boxes_vec, gt_boxes_vec)  # (BN,4) (BN,4)
            except:
                l1_loss = torch.tensor(0.0).cuda()

            # compute location loss
            if 'score_map' in pred_dict[i]:
                location_loss = self.objective['focal'](pred_dict[i]['score_map'], gt_gaussian_maps)
            else:
                location_loss = torch.tensor(0.0, device=l1_loss.device)

            # weighted sum
            tracking_loss += self.loss_weight['giou'] * giou_loss + self.loss_weight['l1'] * l1_loss + self.loss_weight[
                'focal'] * location_loss
            avg_iou += iou

        # NOTE: consistency loss
        consist_loss = torch.tensor(0., dtype=torch.float).cuda()
        consist_loss += self.objective['consist'](pred_boxes_vec_list[0], pred_boxes_vec_list[1])
        consist_loss += self.objective['consist'](forward_out_dict['score_map'], backward_out_dict['score_map'])
        consist_loss += self.objective['consist'](forward_out_dict['backbone_feat'][:, 64:, :], backward_out_dict['backbone_feat'][:, 64:, :])
        consist_loss = consist_loss * 5

        total_loss = tracking_loss + consist_loss

        if return_status:
            avg_iou = avg_iou / len(pred_dict)
            mean_iou = avg_iou.detach().mean()
            status = {f"Loss/tracking": tracking_loss.item(),
                      f"Loss/consist": consist_loss.item(),
                      f"Loss/total": total_loss.item(),
                      f"IoU": mean_iou.item()}
            total_status.update(status)
            return total_loss, total_status
        else:
            return total_loss
