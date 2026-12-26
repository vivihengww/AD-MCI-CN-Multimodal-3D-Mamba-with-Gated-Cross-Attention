"""Input-space IG: differentiate through resizing, never assign deep features to voxels."""
import numpy as np
import torch
from .preprocessing import resize_native


def class_log_odds(logits, class_index):
    other=[i for i in range(logits.shape[-1]) if i!=class_index]
    return logits[0,class_index]-torch.logsumexp(logits[0,other],dim=0)


def integrated_gradients(model, native, reference, class_index, *, clinical_texts=None,
                         pooled_text=None, spatial_size=(256,256,128), intervals=(2,4,8,16,32,64,128)):
    """One normalized preprocessed MRI. Caller supplies and documents the reference.

    Returns the attribution on the SAME native array grid and a convergence report.
    This utility is not a claim of disease-specific explanation validity.
    """
    if native.shape!=reference.shape or native.ndim!=3 or not torch.isfinite(native).all() or not torch.isfinite(reference).all():raise ValueError('Reference/native arrays must be matching finite 3D tensors')
    model.eval();device=next(model.parameters()).device;delta=native-reference
    def score(v):return class_log_odds(model(resize_native(v,spatial_size)[None].to(device),clinical_texts,pooled_text=pooled_text),class_index)
    with torch.no_grad():endpoint=float(score(native)-score(reference))
    cache={};previous=None;stages=[];attribution=None
    for n in intervals:
        for a in np.linspace(0,1,n+1):
            a=float(a)
            if a not in cache:
                v=(reference+a*delta).detach().requires_grad_(True);cache[a]=torch.autograd.grad(score(v),v)[0].detach()
        average=sum(cache[float(a)]*(.5 if j in [0,n] else 1.)/n for j,a in enumerate(np.linspace(0,1,n+1)))
        attribution=delta*average;error=abs(float(attribution.double().sum())-endpoint)
        stage=dict(intervals=n,absolute_completeness_error=error,relative_completeness_error=error/max(abs(endpoint),1e-12),completeness_pass=bool(error<=1e-6 or error/max(abs(endpoint),1e-12)<=.05),stability_pass=False)
        if previous is not None:
            a=previous.double().flatten();b=attribution.double().flatten();den=a.norm()*b.norm();cos=float(a@b/den) if den else float(torch.equal(a,b));l1=float((a-b).abs().sum()/b.abs().sum().clamp_min(1e-30));stage.update(cosine=cos,relative_L1_change=l1,stability_pass=cos>=.95 and l1<=.1)
        stages.append(stage)
        if stage['completeness_pass'] and stage['stability_pass']:break
        previous=attribution.detach()
    report=dict(converged=bool(stages[-1]['completeness_pass'] and stages[-1]['stability_pass']),stages=stages,endpoint_score_difference=endpoint,coordinate_grid='Native preprocessed NIfTI array; retain its affine',qualification='Convergence does not establish anatomical or disease specificity')
    return attribution.detach(),report
