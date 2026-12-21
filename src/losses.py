import torch
import torch.nn.functional as F


def partial_bce(logits, targets, known):
    """BCE computed only on observed (known) labels."""
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    denom = known.sum().clamp(min=1.0)
    return (loss * known).sum() / denom


def ilrb_loss(model, s, labels, known, perm):
    """Image-level representation blending (simplified ILRB).

    For every ordered pair (target image j, source image i = perm[j]):
    if class c is unknown for j but known positive for i, blend j's semantic
    representation with i's: s_mix = alpha * s_j + (1 - alpha) * s_i, and
    supervise the blended representation with a positive pseudo label.
    """
    device = s.device
    b, c, d = s.shape
    index = torch.arange(b, device=device)
    loss_terms = []
    count = 0
    pair = torch.stack([index, perm], dim=0)  # target j, source i
    # two orientations: j<-i and i<-j
    for target_idx, source_idx in [(index, perm), (perm, index)]:
        tgt_unknown = ~known[target_idx].bool()                     # [B, C]
        sel = tgt_unknown & known[source_idx].bool() & (labels[source_idx] > 0.5)
        if sel.sum() == 0:
            continue
        tgt_b, tgt_c = sel.nonzero(as_tuple=True)
        src_b = source_idx[tgt_b]
        s_t = s[tgt_b, tgt_c]
        s_s = s[src_b, tgt_c]
        alpha = model.alpha
        s_mix = alpha * s_t + (1.0 - alpha) * s_s
        logits_mix = model.classify_semantic(s_mix, tgt_c)
        target = torch.ones_like(logits_mix)
        loss_terms.append(F.binary_cross_entropy_with_logits(logits_mix, target, reduction="sum"))
        count += int(sel.sum())
    if count == 0:
        return s.new_zeros(())
    return torch.stack(loss_terms).sum() / count


def plrb_loss(model, s, known, bank_means, bank_valid, subsample=1.0, generator=None):
    """Prototype-level representation blending (simplified PLRB).

    On unknown positions of classes that have valid prototypes, sample one
    prototype and blend: s_mix = beta * s + (1 - beta) * p, supervising the
    blended representation with a positive pseudo label.
    """
    if bank_means is None:
        return s.new_zeros(())
    device = s.device
    b, c, d = s.shape
    unknown = ~known.bool()
    valid = torch.as_tensor(bank_valid, device=device, dtype=torch.bool).unsqueeze(0).expand(b, c)
    sel = unknown & valid
    if sel.sum() == 0:
        return s.new_zeros(())
    if subsample < 1.0:
        rnd = torch.rand(sel.shape, device=device, generator=generator)
        sel = sel & (rnd < subsample)
        if sel.sum() == 0:
            return s.new_zeros(())
    b_idx, c_idx = sel.nonzero(as_tuple=True)
    # sample one prototype index per selected position
    proto = bank_means.to(device)  # [C, K, d]
    k = proto.shape[1]
    k_idx = torch.randint(0, k, (len(b_idx),), device=device, generator=generator)
    p = proto[c_idx, k_idx]
    s_sel = s[b_idx, c_idx]
    beta = model.beta
    s_mix = beta * s_sel + (1.0 - beta) * p
    logits_mix = model.classify_semantic(s_mix, c_idx)
    target = torch.ones_like(logits_mix)
    return F.binary_cross_entropy_with_logits(logits_mix, target)


def partial_supcon_loss(z, labels, known, temperature=0.1):
    """Class-wise supervised contrastive loss under partial labels.

    z: [B, C, P] L2-normalized embeddings; labels, known: [B, C].
    For each class, anchors/positives are samples whose label is known positive,
    negatives are samples whose label is known negative.
    """
    b, c, p = z.shape
    device = z.device
    total, n_classes = z.new_zeros(()), 0
    for cls in range(c):
        k = known[:, cls].bool()
        pos = k & (labels[:, cls] > 0.5)
        neg = k & (labels[:, cls] <= 0.5)
        if pos.sum() < 2 or neg.sum() < 1:
            continue
        pool_idx = (pos | neg).nonzero(as_tuple=True)[0]
        if len(pool_idx) < 3:
            continue
        feats = z[pool_idx, cls]                       # [M, P]
        is_pos = pos[pool_idx]                         # [M]
        sim = feats @ feats.t() / temperature          # [M, M]
        eye = torch.eye(len(pool_idx), device=device, dtype=torch.bool)
        sim = sim.masked_fill(eye, -1e9)
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        # for each anchor, positives are other positive samples
        pos_mask = is_pos.unsqueeze(1) & is_pos.unsqueeze(0) & (~eye)
        pos_cnt = pos_mask.sum(1)
        valid_anchor = is_pos & (pos_cnt > 0)
        if valid_anchor.sum() == 0:
            continue
        mean_log_pos = (log_prob * pos_mask.float()).sum(1) / pos_cnt.clamp(min=1)
        loss = -(mean_log_pos * valid_anchor.float()).sum() / valid_anchor.float().sum()
        total = total + loss
        n_classes += 1
    if n_classes == 0:
        return z.new_zeros(())
    return total / n_classes
