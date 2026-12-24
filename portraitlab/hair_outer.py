"""Exterior flyaways along the crown AND the sides of long hair.

Both automatic and painted searches share the same subject exclusion. Paint
adds search permission on background; it is never permission to erase a person.
"""
from dataclasses import dataclass
import math
import cv2
import numpy as np
from .hair_auto import _image, _mask, _ellipse, _ridges
from .hair_segment import HairSegmenter
from .hair_refine import _accessories
from .hair_safety import subject_guard, constrain_hair_mask


@dataclass
class HairAnalysis:
    removal: np.ndarray
    subject: np.ndarray
    search: np.ndarray
    context: np.ndarray


def _soften(selected, guard):
    # Detected pixels include the photographic strand, including its edge.
    # Feathering inside this support retains a third of the original strand
    # even at strength 100. Keep the exact authorized support fully opaque;
    # the repair backend matches its boundary and the strength slider supplies
    # the intentional blend. This never expands permission toward the subject.
    result = (selected != 0).astype(np.float32)
    result[guard] = 0
    return result


def _lines(response, allowed, distance, face_width, minimum=1.7, hair_evidence=None, close=True):
    candidate = ((response >= minimum) & allowed).astype(np.uint8)
    if close:
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, _ellipse(1))
    candidate[~allowed] = 0
    thickness = cv2.distanceTransform(candidate, cv2.DIST_L2, 5)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    selected = np.zeros_like(candidate)
    for label in range(1,count):
        x,y,w,h,area = stats[label]
        if max(w,h) < max(5,face_width*.012) or area < 5: continue
        component = labels[y:y+h,x:x+w] == label
        if hair_evidence is not None:
            evidence=hair_evidence[y:y+h,x:x+w][component]
            if np.count_nonzero(evidence) < max(2,min(10,area*.08)): continue
        if distance[y:y+h,x:x+w][component].min() > max(10,face_width*.075): continue
        if np.quantile(thickness[y:y+h,x:x+w][component],.95) > max(2.8,face_width*.009): continue
        yy,xx = np.nonzero(component)
        values = np.linalg.eigvalsh(np.cov(np.stack((xx,yy)).astype(np.float32)))
        slender = values[-1]/max(.25,values[0]) >= 2.1
        network = max(w,h)>max(18,face_width*.055) and area/max(1,w*h)<.58
        if slender or network: selected[y:y+h,x:x+w][component] = 1
    return selected


class ProtectedHairDetector:
    def analyze(self,rgb,hair_probability,face_boxes=(),skin_mask=None,foreground_alpha=None,*,protection_alpha=None,detailed=False):
        source = _image(rgb); shape=source.shape[:2]
        probability = _mask(hair_probability,shape,'Hair probability')
        alpha = _mask(foreground_alpha,shape,'Portrait alpha')
        boxes = HairSegmenter._face_boxes(face_boxes)
        guard = subject_guard(source,probability,alpha,boxes,skin_mask)
        if protection_alpha is not None:
            # The detailed model may add protection, never withdraw the
            # subject exclusion supplied by the existing portrait model.
            guard |= subject_guard(source,probability,protection_alpha,boxes,skin_mask)
        if detailed and boxes:
            # High-resolution alpha can reveal lines right against the solid
            # hairstyle. Keep an extra boundary margin before authorizing
            # these newly detected filaments; they cannot shave the outline.
            margin=max(2,min(4,round(min(box[2] for box in boxes)*.004)))
            guard=cv2.dilate(guard.astype(np.uint8),_ellipse(margin))!=0
        search = np.zeros(shape,np.uint8);selected=np.zeros(shape,np.uint8)
        if not boxes:
            return HairAnalysis(selected.astype(np.float32),guard,search,np.ones(shape,np.uint8))
        for x,y,fw,fh in boxes:
            if min(fw,fh)<30: continue
            # Accessory protection also applies to a manually painted search.
            ax0,ay0=max(0,int(x-fw*.8)),max(0,int(y-fh*1.2))
            ax1,ay1=min(shape[1],int(x+fw*1.8)),min(shape[0],int(y+fh*.8))
            local_prob=probability[ay0:ay1,ax0:ax1];local_alpha=alpha[ay0:ay1,ax0:ax1]
            hair=((local_prob>.55)&(local_alpha>.85)).astype(np.uint8)
            if np.count_nonzero(hair)<fw*fh*.02: continue
            accessory=_accessories(source[ay0:ay1,ax0:ax1],local_alpha,hair,
                                   guard[ay0:ay1,ax0:ax1].astype(np.uint8),fw)
            guard[ay0:ay1,ax0:ax1] |= accessory != 0
            x0,y0=max(0,math.floor(x-fw*1.15)),max(0,math.floor(y-fh*1.35))
            x1,y1=min(shape[1],math.ceil(x+fw*2.15)),min(shape[0],math.ceil(y+fh*3.5))
            scale=min(1.,1300/max(1,x1-x0))
            size=(max(1,round((x1-x0)*scale)),max(1,round((y1-y0)*scale)))
            pixels=cv2.resize(source[y0:y1,x0:x1],size,interpolation=cv2.INTER_AREA)
            prob=cv2.resize(probability[y0:y1,x0:x1],size)
            matte=cv2.resize(alpha[y0:y1,x0:x1],size)
            protected=cv2.resize(guard[y0:y1,x0:x1].astype(np.uint8),size,interpolation=cv2.INTER_NEAREST)!=0
            # Hair core alone anchors the search; shoulders/hands cannot start
            # a hair search merely because they belong to the portrait matte.
            candidate_core=((prob>.2)&protected).astype(np.uint8)
            count,labels,stats,_=cv2.connectedComponentsWithStats(candidate_core,8)
            anchor=np.zeros(candidate_core.shape,np.uint8)
            hx0=max(0,int((x-fw*.45-x0)*scale));hx1=min(size[0],int((x+fw*1.45-x0)*scale))
            hy0=max(0,int((y-fh*1.1-y0)*scale));hy1=min(size[1],int((y+fh*.4-y0)*scale))
            anchor[hy0:hy1,hx0:hx1]=1
            core=np.zeros_like(candidate_core)
            for label in range(1,count):
                component=labels==label
                if np.count_nonzero(component & (anchor!=0)) >= max(20,fw*fh*scale*scale*.012):
                    core[component]=1
            if not np.any(core): continue
            distance=cv2.distanceTransform(1-core,cv2.DIST_L2,5)
            allowed=(distance<=max(24,fw*scale*.6))&~protected
            # Include fine model-supported strands beyond the coarse hair mask.
            semantic=cv2.dilate((prob>.08).astype(np.uint8),_ellipse(fw*scale*.14))!=0
            allowed &= semantic | (matte>.006)
            native=cv2.resize(allowed.astype(np.uint8),(x1-x0,y1-y0),interpolation=cv2.INTER_NEAREST)
            search[y0:y1,x0:x1] |= native
            samples=pixels[(prob>.55)&protected]
            if len(samples)<20: continue
            colors=np.vstack((np.percentile(samples,[10,50,90],axis=0),[[245,245,240]]))
            response=_ridges(pixels,max(3,min(12,fw*scale*.022)),colors)
            gray=cv2.cvtColor(pixels,cv2.COLOR_RGB2GRAY).astype(np.float32)
            texture=cv2.boxFilter(np.abs(gray-cv2.GaussianBlur(gray,(0,0),2)),-1,(21,21))
            threshold=1.6+np.minimum(3.,texture*.7)
            found=_lines(response,allowed,distance,fw*scale,minimum=threshold,
                         hair_evidence=(matte>.025)|((matte>.004)&(prob>.008)))
            if detailed:
                # A fine matting model supplies actual filament evidence even
                # when the coarse hair parser misses a faint detached wisp.
                # Opening removes broad opaque regions; only narrow positive
                # alpha ridges with photographic line contrast can authorize
                # additional pixels. The immutable subject guard still wins.
                opened=cv2.morphologyEx(matte,cv2.MORPH_OPEN,_ellipse(max(3,fw*scale*.012)))
                filaments=(matte-opened>.015)&(matte>.02)&allowed
                evidence_distance=np.where(matte>.06,np.minimum(distance,fw*scale*.06),distance)
                fine=_lines(response,filaments,evidence_distance,fw*scale,minimum=1.1,
                            hair_evidence=matte>.025,close=False)
                found |= fine
            # Only the thin image evidence is expanded, not the whole soft
            # foreground halo. This avoids replacing intact background texture.
            found=cv2.dilate(found,_ellipse(max(1,fw*scale*.003)))
            found[~allowed]=0
            native=cv2.resize(found,(x1-x0,y1-y0),interpolation=cv2.INTER_NEAREST)
            selected[y0:y1,x0:x1] |= native
        search[guard]=0
        removal=_soften(selected,guard)
        context=cv2.dilate(((alpha>.005)|guard).astype(np.uint8),_ellipse(3))
        return HairAnalysis(removal,guard,search,context)

    def select(self,*args,**kwargs):
        return self.analyze(*args,**kwargs).removal


def select_painted_flyaways(rgb,painted,settings,analysis):
    """Paint selects a search zone, with mandatory subject and distance guards."""
    source=_image(rgb)
    selection=constrain_hair_mask(painted,analysis.subject,analysis.search)
    if not np.any(selection>.001): return np.zeros(selection.shape,np.float32)
    yy,xx=np.nonzero(selection>.001)
    width=max(1,settings.width*max(source.shape[:2])/1400)
    padding=max(10,math.ceil(width*3))
    x0,x1=max(0,int(xx.min())-padding),min(source.shape[1],int(xx.max())+padding+1)
    y0,y1=max(0,int(yy.min())-padding),min(source.shape[0],int(yy.max())+padding+1)
    response=_ridges(source[y0:y1,x0:x1],width)
    allowed=selection[y0:y1,x0:x1]>.001
    # Search was explicitly painted, so detached/faint lines do not need the
    # automatic attachment test. The same immutable subject guard still holds.
    distance=np.zeros(allowed.shape,np.float32)
    lines=_lines(response,allowed,distance,80,minimum=1.5)
    lines=cv2.dilate(lines,_ellipse(max(1,width*.3)))
    lines[~allowed]=0
    full=np.zeros(selection.shape,np.uint8);full[y0:y1,x0:x1]=lines
    return constrain_hair_mask(_soften(full,analysis.subject)*selection,analysis.subject,analysis.search)
